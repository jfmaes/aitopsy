"""Discovery coverage: genuine exports in crowded folders, exclusions before any read.

Synthetic profiles only: every home, config and state directory lives under the test's
temporary directory. Through the real CLI (``probe``, ``plan-run``, ``run
--incremental``):

* a genuine export sorted after hundreds of unrelated names is still admitted (names no
  export can have never count toward the drop-folder cap);
* configured exclusions and ``[privacy].restricted_terms`` hold before any read, at the
  top of a drop folder, nested inside an admitted export folder and inside
  ``~/.claude/projects``: no excluded or restricted path is opened or even listed, while
  look-alike neighbours stay admitted, and a restricted name is never echoed;
* more candidates than the cap are inspected in name order up to the cap, and the first
  uninspected position is reported as ``discovery_truncated`` in probe, plan and
  incremental output, deterministically;
* an ordinary occupied folder below the cap reports nothing.

Unit cases cover the explicit filter binding (``discover()`` keeps it, the next scan
replaces it, nothing leaks between scans), legacy and protocol-only plugins, archive
listings past the old name slice, bounded folder inspection, the drop-folder cap on
transcripts, workspace probes and walks, and one inspection per entry per scan.
"""

from __future__ import annotations

import functools
import io
import json
import os
import re
import sqlite3
import stat
import sys
import tarfile
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from typing import Any

import pytest

import aitopsy.sources._exports as exports
from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.cli import run as cli_run
from aitopsy.config import config_from_mapping
from aitopsy.discovery import TRUNCATED, configured_filter, scan
from aitopsy.discovery import scanner as scanner_mod
from aitopsy.discovery.session import active_session, scan_session
from aitopsy.domain.source import (
    ChangeSet,
    ChatManifest,
    DiscoveryRoots,
    NativeChatRef,
    SchemaMatch,
    SnapshotMethod,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
    StoreStatus,
)
from aitopsy.paths import resolve_paths
from aitopsy.snapshot import archive_unpack, frozen_files
from aitopsy.sources import aider as aider_mod
from aitopsy.sources import export_decoders
from aitopsy.sources._base import make_record
from aitopsy.sources.aider import AiderAdapter
from aitopsy.sources.chatgpt_export import ChatGPTExportAdapter
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.generic_export import GenericExportAdapter
from aitopsy.sources.registry import builtin_adapters
from aitopsy.sources.vscode_chat import VSCodeChatAdapter, _has_sessions

TERM = "acmeclient"
QUESTION = "How long should src/cache.py wait before retrying a failed request?"
ANSWER = "Set the cache pool timeout in src/cache.py to 30 seconds before retrying."
CONFIG = (
    '[inference]\nmode = "work_pull"\nworker_lane = "private"\n'
    f'[privacy]\nrestricted_terms = ["{TERM}"]\n'
    '[sources]\nexclude = ["*/private-notes", "*/private-notes/*", "*/skip-entry.json",'
    ' "*-skip"]\n'
)


# -- synthetic exports and sessions -----------------------------------------------------
def _chatgpt(cid: str) -> dict[str, Any]:
    def node(k: str, parent: str | None, kids: list[str], role: str | None, body: str,
             at: float) -> dict[str, Any]:
        msg = None if role is None else {"author": {"role": role}, "create_time": at,
                                         "content": {"content_type": "text", "parts": [body]}}
        return {"id": k, "parent": parent, "children": kids, "message": msg}

    return {"id": cid, "title": "Cache settings", "current_node": "p2", "mapping": {
        "p0": node("p0", None, ["p1"], None, "", 0.0),
        "p1": node("p1", "p0", ["p2"], "user", QUESTION, 1.0),
        "p2": node("p2", "p1", [], "assistant", ANSWER, 2.0)}}


def _claude(cid: str) -> dict[str, Any]:
    return {"uuid": cid, "name": "Cache settings", "chat_messages": [
        {"uuid": "m1", "sender": "human", "text": QUESTION, "created_at": "2026-03-10T11:00:00Z"},
        {"uuid": "m2", "sender": "assistant", "text": ANSWER,
         "created_at": "2026-03-10T11:01:00Z"}]}


def _grok(cid: str) -> dict[str, Any]:
    return {"conversation": {"id": cid, "title": "Cache settings"}, "responses": [
        {"response": {"_id": "q1", "message": QUESTION, "sender": "human",
                      "create_time": "2026-03-10T11:00:00Z"}},
        {"response": {"_id": "a1", "message": ANSWER, "sender": "assistant",
                      "create_time": "2026-03-10T11:01:00Z", "parent_response_id": "q1"}}]}


def _zip(path: Path, members: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data if isinstance(data, str) else json.dumps(data))
    return path


def chatgpt_zip(path: Path, cid: str) -> Path:
    return _zip(path, {"conversations.json": [_chatgpt(cid)], "chat.html": "<html></html>"})


def claude_zip(path: Path, cid: str) -> Path:
    return _zip(path, {"conversations.json": [_claude(cid)], "users.json": []})


def grok_zip(path: Path, cid: str) -> Path:
    return _zip(path, {"prod-grok-backend.json": {"conversations": [_grok(cid)]}})


def chatgpt_folder(path: Path, cid: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "conversations.json").write_text(json.dumps([_chatgpt(cid)]), encoding="utf-8")
    (path / "chat.html").write_text("<html></html>", encoding="utf-8")
    return path


def claude_session(home: Path, folder: str, n: int, workspace: Path) -> Path:
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = home / ".claude" / "projects" / folder / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [("user", QUESTION), ("assistant", ANSWER)]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"u{n}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text}, "timestamp": f"2026-03-0{i + 1}T10:00:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")
    return log


# -- real CLI and an open/listing witness ----------------------------------------------
class _Cli:
    def __init__(self, root: Path, config: str = CONFIG) -> None:
        self.state = root / "state"
        self.config = root / "config.toml"
        self.config.write_text(config, encoding="utf-8")

    def __call__(self, *argv: str) -> dict[str, Any]:
        out = io.StringIO()
        full = ["--json", "--state-dir", str(self.state), "--config", str(self.config)]
        with redirect_stderr(io.StringIO()):
            code = cli_run([*full, *argv], out=out)
        reply = json.loads(out.getvalue())
        assert code == 0, (argv, code, json.dumps(reply, default=str)[:2000])
        return reply["data"]


_WATCH: dict[str, Any] = {"on": False, "blocked": (), "opens": [], "lists": []}
_HOOKED: list[bool] = []


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not _WATCH["on"] or event not in ("open", "os.scandir", "os.listdir") or not args:
        return
    target = args[0]
    if not isinstance(target, (str, bytes, os.PathLike)):
        return
    path = os.path.normcase(os.path.abspath(os.fsdecode(target)))
    for blocked in _WATCH["blocked"]:
        if path == blocked or path.startswith(blocked + os.sep):
            _WATCH["opens" if event == "open" else "lists"].append(path)
            return


@contextmanager
def watching(*blocked: Path) -> Iterator[dict[str, Any]]:
    """Record every open (and directory listing) at or below ``blocked`` paths."""
    if not _HOOKED:
        sys.addaudithook(_audit)  # process-wide and permanent: inert unless watching
        _HOOKED.append(True)
    _WATCH.update(on=True, opens=[], lists=[],
                  blocked=tuple(os.path.normcase(os.path.abspath(b)) for b in blocked))
    try:
        yield _WATCH
    finally:
        _WATCH["on"] = False


def _ready(probe: dict[str, Any]) -> list[tuple[str, str]]:
    return sorted((c["adapter_id"], Path(c["path"]).name) for c in probe["stores"]["candidates"]
                  if c["status"] == "READY")


def _truncations(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in issues if i.get("code") == TRUNCATED]


def _frozen_rels(state: Path) -> list[str]:
    """Members of every directory snapshot the CLI froze for ``--state-dir state``."""
    snapshots = resolve_paths(state_dir=state, env=os.environ).snapshots_dir
    manifests = sorted(snapshots.glob("*/manifest.json"))
    assert manifests, f"no snapshot manifests under {snapshots}"
    rels: list[str] = []
    for manifest in manifests:
        rels += [e["rel"] for e in json.loads(manifest.read_text("utf-8")).get("files", [])]
    return rels


# -- CLI regressions --------------------------------------------------------------------
def test_genuine_export_sorted_after_hundreds_of_unrelated_names_is_admitted(
        tmp_path: Path) -> None:
    home = tmp_path / "home"
    drop = home / "Downloads"
    drop.mkdir(parents=True)
    for i in range(600):
        (drop / f"a{i:05d}.{('txt', 'pdf', 'png')[i % 3]}").touch()
    chatgpt_zip(drop / "z-last.zip", "crowded-1")
    cli = _Cli(tmp_path)
    probe = cli("probe", "--root", str(home), "--offline", "--no-record")
    assert _ready(probe) == [("chatgpt_export", "z-last.zip")]
    assert probe["stores"]["truncated"] is False and not probe["stores"]["issues"]
    plan = cli("plan-run", "--root", str(home))
    assert plan["accounting"]["chats_total"] == 1
    assert plan["ingest"]["discovery_truncated"] is False


def test_exclusions_and_configured_terms_hold_before_any_read(tmp_path: Path) -> None:
    home, work = tmp_path / "home", tmp_path / "work"
    drop = home / "Downloads"
    export = chatgpt_folder(drop / "chatgpt-2026", "kept-folder")
    hidden = [
        chatgpt_folder(export / "private-notes", "nested-excluded"),  # nested exclusion
        chatgpt_folder(export / TERM, "nested-restricted"),  # nested restricted folder
        chatgpt_folder(drop / "private-notes", "top-excluded"),
        chatgpt_zip(drop / "AcmeClient-backup.zip", "top-restricted"),
        drop / "skip-entry.json",
        claude_session(home, "-work-acmeclient-portal", 1, work / "portal").parent,
        claude_session(home, "private-notes", 2, work / "notes").parent,
    ]
    (drop / "skip-entry.json").write_text(json.dumps([_chatgpt("top-file-excluded")]))
    harmless = chatgpt_folder(export / "notes-acme-client", "nested-harmless")
    chatgpt_folder(drop / "private-notes-public", "kept-lookalike")
    (drop / "acme-client-notes.json").write_text(json.dumps([_chatgpt("kept-plain")]))
    claude_session(home, "-work-app", 3, work / "app")
    cli = _Cli(tmp_path)

    with watching(*hidden) as seen:
        probe = cli("probe", "--root", str(home), "--offline", "--no-record")
        assert (seen["opens"], seen["lists"]) == ([], [])
        plan = cli("plan-run", "--root", str(home))
        assert (seen["opens"], seen["lists"]) == ([], [])
        incremental = cli("run", "--incremental")
        assert (seen["opens"], seen["lists"]) == ([], [])
    # New restricted and admitted sources appear before the next incremental run.
    claude_session(home, "-work-acmeclient-portal", 4, work / "portal")
    late = chatgpt_zip(drop / "AcmeClient-later.zip", "late-restricted")
    claude_session(home, "-work-app", 5, work / "app")
    with watching(*hidden, late) as seen:
        again = cli("run", "--incremental")
        assert (seen["opens"], seen["lists"]) == ([], [])
    assert _ready(probe) == [("chatgpt_export", "acme-client-notes.json"),
                             ("chatgpt_export", "chatgpt-2026"),
                             ("chatgpt_export", "private-notes-public"),
                             ("claude_code", "projects")]
    stores = probe["stores"]
    assert {Path(p).name for p in stores["excluded"]} == {"private-notes", "skip-entry.json"}
    assert stores["restricted"] == 1 and stores["truncated"] is False
    assert TERM not in json.dumps(probe).lower()  # a restricted name is never echoed
    # Three exports (the folder export also counts its admitted look-alike period folder)
    # and the one admitted session; nothing excluded or restricted.
    assert plan["accounting"]["chats_total"] == 5
    assert plan["ingest"]["restricted_excluded"] == 1
    assert TERM not in json.dumps(plan).lower()
    rels = _frozen_rels(cli.state)
    assert any(rel.startswith(f"{harmless.name}/") for rel in rels)  # look-alike kept
    assert not any(rel.startswith(("private-notes/", f"{TERM}/", "-work-acmeclient"))
                   for rel in rels)
    for reply in (incremental, again):
        assert not _truncations(reply.get("issues", [])), reply.get("issues")


def test_drop_folder_cap_reports_first_uninspected_position_everywhere(tmp_path: Path) -> None:
    home = tmp_path / "home"
    drop = home / "Downloads"
    for i in range(1, 521):
        name = f"c{i:04d}"
        if i == 1:
            chatgpt_zip(drop / f"{name}.zip", "first-position")
        elif i == 500:
            claude_zip(drop / f"{name}.zip", "last-inspected")
        elif i == 501:
            grok_zip(drop / f"{name}.zip", "first-skipped")
        else:
            (drop / name).mkdir(parents=True)
            (drop / name / "readme.txt").write_text("unrelated download")
        (drop / f"{name}-notes.txt").write_text("never a candidate")  # irrelevant names
    denied = [chatgpt_folder(drop / "c0250-skip", "excluded-in-range"),
              chatgpt_folder(drop / f"c0300-{TERM}", "restricted-in-range"),
              drop / "c0501.zip"]
    cli = _Cli(tmp_path)
    with watching(*denied) as seen:
        probe = cli("probe", "--root", str(home), "--offline", "--no-record")
        repeat = cli("probe", "--root", str(home), "--offline", "--no-record")
        plan = cli("plan-run", "--root", str(home))
        incremental = cli("run", "--incremental")
        assert (seen["opens"], seen["lists"]) == ([], [])
    assert _ready(probe) == [("chatgpt_export", "c0001.zip"), ("claude_export", "c0500.zip")]
    (bound,) = _truncations(probe["stores"]["issues"])
    assert Path(bound["path"]) == drop and probe["stores"]["truncated"] is True
    assert "first 500 of 520 candidate entries" in bound["message"]
    assert "position 501 ('c0501.zip')" in bound["message"]
    assert (repeat["stores"]["candidates"], repeat["stores"]["issues"]) == (
        probe["stores"]["candidates"], probe["stores"]["issues"])  # deterministic
    assert plan["ingest"]["discovery_truncated"] is True
    assert _truncations(plan["ingest"]["issues"]) == [bound]
    assert plan["accounting"]["chats_total"] == 2
    assert _truncations(incremental["issues"]) == [bound]


def test_occupied_folder_below_the_cap_admits_every_export_without_noise(
        tmp_path: Path) -> None:
    home = tmp_path / "home"
    drop = home / "Downloads"
    for i in range(200):
        project = drop / f"project-{i:03d}"
        (project / "src").mkdir(parents=True)
        (project / "package.json").write_text(json.dumps({"name": f"p{i}", "version": "1.0"}))
        (project / "src" / "index.js").write_text("console.log('hi')\n")
    for i in range(60):
        _zip(drop / f"bundle-{i:02d}.zip", {"readme.md": "notes", "data.json": {"rows": [i]}})
    for i in range(40):
        (drop / f"settings-{i:02d}.json").write_text(json.dumps({"theme": "dark", "i": i}))
    for i in range(800):
        (drop / f"scan-{i:04d}.{('pdf', 'png', 'txt', 'exe')[i % 4]}").touch()
    chatgpt_folder(drop / "chatgpt-export", "occupied-chatgpt")
    claude_zip(drop / "claude-export.zip", "occupied-claude")
    grok_zip(drop / "grok-export.zip", "occupied-grok")
    (drop / "old-chats.json").write_text(json.dumps([_chatgpt("occupied-renamed")]))
    probe = _Cli(tmp_path)("probe", "--root", str(home), "--offline", "--no-record")
    assert _ready(probe) == [("chatgpt_export", "chatgpt-export"),
                             ("chatgpt_export", "old-chats.json"),
                             ("claude_export", "claude-export.zip"),
                             ("grok_export", "grok-export.zip")]
    assert probe["stores"]["truncated"] is False and probe["stores"]["issues"] == []


# -- explicit binding and scans that never share configuration ---------------------------
def test_scan_binds_configured_terms_that_discover_keeps_and_the_next_scan_replaces(
        tmp_path: Path) -> None:
    home, work = tmp_path / "home", tmp_path / "work"
    claude_session(home, f"-work-{TERM}-portal", 1, work / "portal")
    kept = claude_session(home, "-work-app", 2, work / "app")
    store = home / ".claude" / "projects"
    roots = DiscoveryRoots(home=str(home))
    restricted = config_from_mapping({"privacy": {"restricted_terms": [TERM]}})
    adapter = ClaudeCodeAdapter()
    secret = f"-work-{TERM}-portal/x.jsonl"

    first = scan(roots, [adapter], config=restricted)
    assert adapter._path_filter is first.path_filter
    list(adapter.discover(roots))  # a later discover() never resets the explicit binding
    members = adapter.member_filter(store)
    assert members is not None and not members(secret) and members("-work-app/x.jsonl")
    second = scan(roots, [adapter], config=config_from_mapping({}))  # no terms configured
    members = adapter.member_filter(store)
    assert adapter._path_filter is second.path_filter and members is not None
    assert members(secret)  # nothing of the first scan's configuration survives
    third = scan(roots, [adapter], config=restricted)
    (cand,) = third.by_status(StoreStatus.READY)
    snap = adapter.take_snapshot(adapter.snapshot_spec(cand, str(tmp_path / "snaps")))
    assert [rel for rel, _p in adapter.files(snap)] == [f"-work-app/{kept.name}"]
    assert cand.size_bytes == kept.stat().st_size  # restricted members are never sized
    list(adapter.discover(DiscoveryRoots(home=str(tmp_path / "elsewhere"))))
    assert adapter._path_filter is not third.path_filter  # other roots: their own filter


def test_legacy_bind_roots_plugin_still_receives_the_configured_filter(tmp_path: Path) -> None:
    class Legacy(ClaudeCodeAdapter):
        def bind_roots(self, roots):  # type: ignore[override]  # pre-filter signature
            super().bind_roots(roots)

    home = tmp_path / "home"
    claude_session(home, f"-work-{TERM}", 1, tmp_path / "w1")
    roots = DiscoveryRoots(home=str(home))
    adapter = Legacy()
    report = scan(roots, [adapter],
                  config=config_from_mapping({"privacy": {"restricted_terms": [TERM]}}))
    assert adapter._path_filter is report.path_filter
    (cand,) = report.candidates
    assert cand.status is StoreStatus.EMPTY  # its only session is restricted


class _PlainPlugin:
    """ABI v1 only: no BaseAdapter, no ``bind_roots``, no ``take_snapshot``."""

    descriptor = SourceDescriptor("plain_plugin", "Plain plugin", "cli")

    def __init__(self, stores: list[Path]) -> None:
        self.stores = stores
        self.fingerprinted: list[str] = []

    def discover(self, roots: DiscoveryRoots) -> Iterator[StoreCandidate]:
        for path in self.stores:
            yield StoreCandidate(f"plain-{path.name}", "plain_plugin", str(path), "dir",
                                 StoreStatus.READY, 1)

    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch:
        self.fingerprinted.append(Path(candidate.path).name)
        return SchemaMatch("plain_plugin", "v1", "fp", 1.0, True)

    def snapshot_spec(self, candidate: StoreCandidate, target_dir: str) -> SnapshotSpec:
        return SnapshotSpec(candidate.store_id, SnapshotMethod.FILE_COPY, candidate.path,
                            target_dir)

    def manifest(self, snap: Any) -> ChatManifest:
        chats = tuple(NativeChatRef(snap.store_id, snap.snapshot_id, rel, rel)
                      for rel, _p in frozen_files(snap))
        return ChatManifest(snap.snapshot_id, snap.store_id, "plain_plugin", chats, "now")

    def changes(self, snap: Any, cursor: Any) -> ChangeSet:
        return ChangeSet(snap.store_id, self.manifest(snap).chats, (), (), None)

    def read_chat(self, snap: Any, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        from aitopsy.domain.evidence import AuthorKind

        yield make_record(seq=0, locator=f"{ref.locator}#0", role="user",
                          author=AuthorKind.HUMAN_TYPED, text=QUESTION)


def test_kernel_filters_protocol_only_plugins_and_their_kernel_snapshots(
        tmp_path: Path) -> None:
    home = tmp_path / "home"
    store, refused = home / "plain", home / "private-notes"
    for folder in (store / "ok", store / TERM, store / "private-notes", refused):
        folder.mkdir(parents=True)
        (folder / "chat.jsonl").write_text('{"text": "x"}\n')
    plugin = _PlainPlugin([store, refused])
    cfg = config_from_mapping({"privacy": {"restricted_terms": [TERM]},
                               "sources": {"exclude": ["*/private-notes"]}})
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    conn = open_board(paths.board_path)
    from aitopsy.pipeline import ingest

    ledger.create_run(conn, "r1")
    with watching(store / TERM, store / "private-notes", refused) as seen:
        result = ingest(conn, paths, cfg, roots=[home], adapters={"plain_plugin": plugin},
                        run_id="r1")
    conn.close()
    assert (seen["opens"], seen["lists"]) == ([], [])
    assert plugin.fingerprinted == ["plain"]  # the refused candidate is never fingerprinted
    assert [Path(p).name for p in result.excluded_paths] == ["private-notes"]
    snaps = list((paths.snapshots_dir).glob("*/manifest.json"))
    (manifest,) = snaps
    assert [e["rel"] for e in json.loads(manifest.read_text("utf-8"))["files"]] == [
        "ok/chat.jsonl"]


# -- export inspection: relevance before caps, bounds, memo ------------------------------
def test_every_signature_needle_and_main_file_is_a_relevant_name() -> None:
    tables = (archive_unpack._PROVIDER_SIGNATURES, archive_unpack._NUMBERED_SIGNATURES,
              archive_unpack._WEAK_SIGNATURES)
    for table in tables:
        for _provider, needles in table:
            for needle in needles:
                if isinstance(needle, re.Pattern):
                    assert needle.pattern.endswith(r"\.json$"), needle.pattern
                else:
                    assert exports.signature_name(needle), needle
    for names in export_decoders.MAIN_FILES.values():
        assert all(exports.signature_name(name) for name in names)
    assert not exports.signature_name("photo.png") and exports.signature_name("a.json.bak")


def test_archive_signature_past_the_old_name_slice_is_found(tmp_path: Path) -> None:
    members: dict[str, Any] = {f"files/img-{i:05d}.png": "x" for i in range(5_200)}
    members.update({"conversations.json": [_chatgpt("late")], "chat.html": "<html/>"})
    big = _zip(tmp_path / "big.zip", members)
    assert exports.archive_provider(big) == "chatgpt"

    tar_path = tmp_path / "big.tar"
    with tarfile.open(tar_path, "w") as archive:
        for i in range(exports.MAX_ARCHIVE_NAMES + 5):
            info = tarfile.TarInfo(f"files/img-{i:05d}.png")
            archive.addfile(info, io.BytesIO(b""))
        for name in ("conversations.json", "chat.html"):
            info = tarfile.TarInfo(name)
            archive.addfile(info, io.BytesIO(b""))
    with scan_session() as session:
        assert exports.archive_provider(tar_path) is None
    (note,) = session.notes
    assert Path(note.path) == tar_path and "import-export" in note.message


def test_folder_inspection_prunes_refusals_bounds_peeks_and_reports(tmp_path: Path) -> None:
    roots = DiscoveryRoots(home=str(tmp_path))
    filt = configured_filter(roots.__class__(home=str(tmp_path), exclude=("*/private-notes",)),
                             config_from_mapping({"privacy": {"restricted_terms": [TERM]}}))
    only_nested = tmp_path / "only-nested"
    chatgpt_folder(only_nested / "private-notes", "nested")
    chatgpt_folder(only_nested / TERM, "nested-restricted")
    assert exports.dir_provider(only_nested) == "chatgpt"  # control: no filter
    with watching(only_nested / "private-notes", only_nested / TERM) as seen:
        assert exports.dir_provider(only_nested, path_filter=filt) is None
    assert (seen["opens"], seen["lists"]) == ([], [])

    many = tmp_path / "many-json"
    many.mkdir()
    for i in range(exports.MAX_PEEK_MEMBERS + 6):
        (many / f"a{i:03d}.json").write_text(json.dumps({"k": i}))
    (many / "zz-renamed.json").write_text(json.dumps([_chatgpt("renamed-late")]))
    with scan_session() as session:
        assert exports.dir_provider(many) is None
    (note,) = session.notes
    assert f"only the first {exports.MAX_PEEK_MEMBERS}" in note.message
    few = tmp_path / "few-json"
    few.mkdir()
    for i in range(exports.MAX_PEEK_MEMBERS - 1):
        (few / f"a{i:03d}.json").write_text(json.dumps({"k": i}))
    (few / "zz-renamed.json").write_text(json.dumps([_chatgpt("renamed-in-bound")]))
    with scan_session() as session:
        assert exports.dir_provider(few) == "chatgpt" and not session.notes


def test_folder_inspection_never_follows_symlinks(tmp_path: Path, require_symlinks: None) -> None:
    outside = chatgpt_folder(tmp_path / "outside", "outside")
    folder = tmp_path / "linked"
    folder.mkdir()
    (folder / "conversations.json").symlink_to(outside / "conversations.json")
    (folder / "chat.html").symlink_to(outside / "chat.html")
    (folder / "elsewhere").symlink_to(outside, target_is_directory=True)
    with watching(outside) as seen:
        assert exports.dir_provider(folder) is None
    assert (seen["opens"], seen["lists"]) == ([], [])


def test_each_drop_folder_entry_is_inspected_once_per_scan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drop = tmp_path / "home" / "Downloads"
    chatgpt_zip(drop / "export.zip", "memo-zip")
    (drop / "renamed.json").write_text(json.dumps([_chatgpt("memo-json")]))
    claude_zip(tmp_path / "claude.zip", "memo-folder")
    folder = drop / "claude-folder"
    folder.mkdir()
    with zipfile.ZipFile(tmp_path / "claude.zip") as archive:
        archive.extractall(folder)
    calls: Counter[str] = Counter()

    def counted(name: str, fn: Any) -> Any:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls[name] += 1
            return fn(*args, **kwargs)
        return wrapper

    for name in ("list_member_names", "peek_provider", "dir_provider"):
        monkeypatch.setattr(exports, name, counted(name, getattr(exports, name)))
    report = scan(DiscoveryRoots(home=str(tmp_path / "home")), builtin_adapters().values())
    assert sorted((c.adapter_id, Path(c.path).name) for c in report.candidates) == [
        ("chatgpt_export", "export.zip"), ("chatgpt_export", "renamed.json"),
        ("claude_export", "claude-folder")]
    assert calls == {"list_member_names": 1, "peek_provider": 1, "dir_provider": 1}
    assert active_session() is None  # the session never outlives its scan


def test_transcript_listing_counts_only_transcript_names(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for i in range(exports.MAX_TOP_LEVEL_ENTRIES + 50):
        (inbox / f"a{i:04d}.txt").touch()
    (inbox / "z-notes.md").write_text("## User\nPlease check src/cache.py\n## Assistant\nDone\n")
    (inbox / "z-skip.md").write_text("## User\nexcluded transcript\n")
    roots = DiscoveryRoots(home=str(tmp_path / "home"), extra_roots=(str(inbox),),
                           exclude=("*/z-skip.md",))
    with watching(inbox / "z-skip.md") as seen:
        report = scan(roots, [GenericExportAdapter()])
    assert seen["opens"] == [] and not report.truncated
    assert [Path(c.path).name for c in report.by_status(StoreStatus.READY)] == ["z-notes.md"]
    assert [Path(p).name for p in report.excluded] == ["z-skip.md"]


def test_unreadable_entry_never_hides_later_candidates(tmp_path: Path) -> None:
    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("needs POSIX permissions enforced for this user")
    drop = tmp_path / "home" / "Downloads"
    denied = drop / "a-denied"
    chatgpt_folder(denied, "denied")
    chatgpt_zip(drop / "z-export.zip", "after-denied")
    denied.chmod(0)
    try:
        report = scan(DiscoveryRoots(home=str(tmp_path / "home")), [ChatGPTExportAdapter()])
    finally:
        denied.chmod(stat.S_IRWXU)
    assert [Path(c.path).name for c in report.by_status(StoreStatus.READY)] == ["z-export.zip"]


# -- other built-in inspection bounds ---------------------------------------------------
def test_workspace_probe_counts_only_workspaces_that_can_hold_sessions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = tmp_path / "workspaceStorage"
    for i in range(5_100):
        (storage / f"a{i:05d}").mkdir(parents=True)
    sessions = storage / "zz-last" / "chatSessions"
    sessions.mkdir(parents=True)
    (sessions / "s.json").write_text(json.dumps({"sessionId": "s", "requests": []}))
    assert _has_sessions(storage)  # sorted past 5,000 workspaces without sessions
    adapter = VSCodeChatAdapter()
    adapter.bind_roots(DiscoveryRoots(home=str(tmp_path), exclude=("*/zz-last",)))
    assert not _has_sessions(storage, adapter.allows)  # an excluded workspace never counts
    import aitopsy.sources.vscode_chat as vscode_mod

    monkeypatch.setattr(vscode_mod, "_PROBE_ENTRIES", 100)  # work bound reached: admitted
    assert _has_sessions(storage, adapter.allows)  # its snapshot then checks every workspace


def test_aider_walk_bound_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "projects"
    for i in range(30):
        (root / f"p{i:02d}").mkdir(parents=True)
    monkeypatch.setattr(aider_mod, "bounded_walk",
                        functools.partial(scanner_mod.bounded_walk, max_entries=10))
    report = scan(DiscoveryRoots(home=str(tmp_path / "home"), roots=(str(root),)),
                  [AiderAdapter()])
    (bound,) = _truncations([i.__dict__ if hasattr(i, "__dict__") else
                             {"code": i.code, "path": i.path} for i in report.issues])
    assert Path(bound["path"]) == root and report.truncated


def test_candidate_limit_is_an_actionable_issue(tmp_path: Path) -> None:
    store = tmp_path / "home" / ".claude" / "projects"
    store.mkdir(parents=True)
    (store.parent / "history.jsonl").write_text("{}\n")
    report = scan(DiscoveryRoots(home=str(tmp_path / "home")), [ClaudeCodeAdapter()],
                  max_candidates=1)
    assert report.truncated and [i.code for i in report.issues] == [TRUNCATED]


def test_excluded_containers_are_never_listed(tmp_path: Path) -> None:
    home = tmp_path / "home"
    drop = home / "Downloads"
    chatgpt_zip(drop / "export.zip", "in-excluded-drop")
    workspaces = home / ".config" / "Cursor" / "User" / "workspaceStorage"
    (workspaces / "abc").mkdir(parents=True)
    (workspaces / "abc" / "state.vscdb").write_bytes(b"SQLite format 3\0")
    walked = tmp_path / "walked"
    (walked / "deep").mkdir(parents=True)
    (walked / "deep" / ".aider.chat.history.md").write_text("# aider chat\n")
    desk = chatgpt_zip(home / "Desktop" / "kept.zip", "control")
    roots = DiscoveryRoots(home=str(home), roots=(str(walked),),
                           exclude=(str(drop), str(home / ".config" / "Cursor"), str(walked)))
    with watching(drop, workspaces, walked) as seen:
        report = scan(roots, builtin_adapters().values())
    assert (seen["opens"], seen["lists"]) == ([], [])
    assert [Path(c.path) for c in report.by_status(StoreStatus.READY)] == [desk]
    assert {Path(p) for p in report.excluded} >= {drop, walked}


def test_board_stays_untouched_by_probe(tmp_path: Path) -> None:
    home = tmp_path / "home"
    chatgpt_zip(home / "Downloads" / "x.zip", "probe-only")
    cli = _Cli(tmp_path)
    cli("probe", "--root", str(home), "--offline", "--no-record")
    board = cli.state / "blackboard.sqlite"
    assert not board.exists() or not sqlite3.connect(board).execute(
        "SELECT name FROM sqlite_master").fetchall()
