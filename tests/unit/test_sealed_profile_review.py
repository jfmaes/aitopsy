"""Evidence review from a sealed copy of a real profile, and live honesty (CLI and MCP).

``browse_fixtures`` builds one real synthetic profile: two runs over synthetic sessions,
verified and synced to the SQLite knowledge base. Every test works on its own copy. A
sealed copy has every write permission removed (directories ``0500``, files ``0400``) after
its databases were closed cleanly; journal variants make the board, the projection and the
knowledge base WAL as well as rollback-journal files. Each read command must answer exactly
as on the live copy while the copy's listing, bytes, permission bits and modification times
stay unchanged. On a live profile a withdrawal that still sits only in ``-wal`` is honored by
a fresh CLI command and by an MCP server that was already running; a sealed server reopens
after the profile changed and refuses, with guidance, a copy it can no longer read honestly.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from browse_fixtures import build
from pull_session_fixtures import Cli

from aitopsy.board.connection import connect
from aitopsy.board.readonly import GUIDANCE, LIVE, SEALED, ReadRefusedError, access_of
from aitopsy.config import load_config
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context, serve
from aitopsy.mcp.tools import ToolContext, ToolUnavailable, call_tool
from aitopsy.paths import resolve_paths

posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permission bits (root ignores them)")
DBS = ("blackboard.sqlite", "projection.sqlite", "sinks/knowledge.sqlite")
VARIANTS: dict[str, dict[str, str]] = {
    "native": {},  # what aitopsy writes: a WAL board, rollback projection and knowledge base
    "wal": {"projection.sqlite": "WAL", "sinks/knowledge.sqlite": "WAL"},
    "rollback": {"blackboard.sqlite": "DELETE"},
}
NOTE = "75 seconds"  # the importer note: "... src/importer.py uses a timeout of 75 seconds."
QUERY = "importer timeout"


@pytest.fixture(scope="module")
def profile(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sealed-profile")
    build(root, "sqlite")
    return root


def _copy(profile: Path, tmp_path: Path) -> tuple[Path, Cli, str]:
    root = Path(shutil.copytree(profile, tmp_path / "env"))
    meta = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    return root, Cli(root / "state", root / "config.toml"), str(meta["key"])


def _settle(root: Path) -> None:
    """Leave every database as a finished aitopsy process does: no -wal/-shm left."""
    for rel in DBS:
        path = root / "state" / rel
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        assert not any(Path(f"{path}{s}").exists() for s in ("-wal", "-shm", "-journal"))


def _seal(root: Path) -> dict[Path, int]:
    modes = {p: stat.S_IMODE(p.lstat().st_mode)
             for p in [root, *root.rglob("*")] if not p.is_symlink()}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)
    return modes


def _unseal(modes: dict[Path, int]) -> None:
    for item, mode in modes.items():
        item.chmod(mode)


def _tree(root: Path) -> dict[str, tuple[Any, ...]]:
    out: dict[str, tuple[Any, ...]] = {}
    for item in sorted([root, *root.rglob("*")]):
        st = item.lstat()
        body = item.read_bytes() if stat.S_ISREG(st.st_mode) else None
        out[item.relative_to(root).as_posix()] = (
            stat.S_IFMT(st.st_mode), stat.S_IMODE(st.st_mode), st.st_mtime_ns, body)
    return out


def _importer(cli: Cli, key: str) -> dict[str, Any]:
    found = cli("search", QUERY, "--project", key)["results"]
    (hit,) = [r for r in found if r["source"] == "kb" and NOTE in json.dumps(r)]
    return hit


def _reads(key: str, ref: str, run: str) -> list[tuple[str, ...]]:
    return [
        ("search", QUERY, "--project", key),
        ("search", QUERY, "--project", key, "--max-lane", "private"),
        ("search", "--browse", "--project", key, "--limit", "25"),
        ("search", "--browse", "--project", key, "--limit", "0"),
        ("search", "--list-projects"),
        ("search", "--list-projects", "--with-evidence"),
        ("show", ref),
        ("show", ref, "--run", run, "--project", key),
        ("lessons", "--project", key),
        ("review-repeats", "--project", key),
        ("review-signals", "--project", key),
        ("review-signals", "--project", key, "--limit", "0"),
        ("review-loss", "--run", run, "--limit", "0"),
        ("verify", "--level", "all"),
        ("replay", "--verify", "--run", run),
        ("review-signals", "--list-sources", "--max-lane", "private"),
    ]


def _server(root: Path, key: str) -> ToolContext:
    config = root / "config.toml"
    cfg = load_config(config)
    return open_context(bind(cfg, project=key, max_lane="local_only", workspace=None),
                        resolve_paths(root / "state", config), cfg)


def _close(ctx: ToolContext | None) -> None:
    for conn in (ctx.board, ctx.projection) if ctx is not None else ():
        if conn is not None:
            conn.close()


def _search(ctx: ToolContext) -> str:
    return json.dumps(call_tool("aitopsy_search_local", {"query": QUERY}, ctx))


def _withdrawn(conn: sqlite3.Connection, conv: str) -> int:
    return int(conn.execute("SELECT count(*) FROM evidence_suppressions WHERE conv_id = ?",
                            (conv,)).fetchone()[0])


@posix_user
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_every_reader_answers_from_a_sealed_copy_exactly_as_live(
        profile: Path, tmp_path: Path, variant: str) -> None:
    root, cli, key = _copy(profile, tmp_path)
    for rel, mode in VARIANTS[variant].items():
        with closing(sqlite3.connect(root / "state" / rel)) as conn:
            assert conn.execute(f"PRAGMA journal_mode = {mode}").fetchone()[0] == mode.lower()
    hit = _importer(cli, key)
    ref = hit["citations"][0]
    reads = _reads(key, ref, hit["citation_runs"][ref])
    live = {args: cli(*args) for args in reads}
    _settle(root)
    modes = _seal(root)
    try:
        before = _tree(root)
        declared = {"blackboard.sqlite": "WAL", "projection.sqlite": "DELETE",
                    "sinks/knowledge.sqlite": "DELETE", **VARIANTS[variant]}
        for rel in DBS:
            with closing(connect(root / "state" / rel, readonly=True)) as conn:
                assert access_of(conn) == (SEALED if declared[rel] == "WAL" else LIVE)
        sealed = {args: cli(*args) for args in reads}
        doctor = {c["id"]: c for c in cli("doctor")["checks"]}
        assert _tree(root) == before  # no file, sidecar, byte, mode or mtime changed
    finally:
        _unseal(modes)
    assert sealed == live
    assert NOTE in json.dumps(sealed[reads[0]]) and NOTE in json.dumps(sealed[reads[6]])
    assert sealed[reads[6]]["verified"] and sealed[reads[7]]["verified"]
    assert sealed[reads[13]]["ok"] and sealed[reads[14]]["ok"]
    assert doctor["board.migrations"]["status"] == doctor["board.integrity"]["status"] == "pass"
    if variant != "rollback":
        assert doctor["board.wal"]["status"] == "pass"


def test_a_withdrawal_still_in_the_wal_is_honored_by_the_cli_and_a_running_server(
        profile: Path, tmp_path: Path) -> None:
    root, cli, key = _copy(profile, tmp_path)
    hit = _importer(cli, key)
    ref = hit["citations"][0]
    conv = ref.rsplit(":", 1)[0]
    board = root / "state" / "blackboard.sqlite"
    ctx = _server(root, key)  # already running before the withdrawal
    try:
        assert access_of(ctx.board) == LIVE and NOTE in _search(ctx)
        with closing(sqlite3.connect(board, isolation_level=None)) as pin:
            pin.execute("BEGIN")  # an older snapshot: no checkpoint can move past it
            pin.execute("SELECT count(*) FROM evidence_suppressions").fetchone()
            cli("suppress", "--conv-ids", conv)
            with closing(sqlite3.connect(f"{board.as_uri()}?mode=ro&immutable=1",
                                         uri=True)) as main_only:
                assert _withdrawn(main_only, conv) == 0  # the withdrawal is only in -wal
            with closing(connect(board, readonly=True)) as conn:
                assert access_of(conn) == LIVE and _withdrawn(conn, conv) >= 1
            assert NOTE not in json.dumps(cli("search", QUERY, "--project", key))
            assert NOTE not in _search(ctx)
            with pytest.raises(ToolUnavailable):
                call_tool("aitopsy_open_span", {"span_ref": ref, "context_turns": 0}, ctx)
            code, refused = cli.raw("show", ref)
            assert code == 6 and refused["error"]["details"]["rule"] == "evidence.withdrawn"
            pin.execute("ROLLBACK")
    finally:
        _close(ctx)


def _pending_wal(root: Path, cli: Cli, conv: str) -> None:
    """Replace the board by a copy whose last commit sits only in a -wal without -shm."""
    board = root / "state" / "blackboard.sqlite"
    keep = root / "kept"
    keep.mkdir()
    with closing(sqlite3.connect(board, isolation_level=None)) as pin:
        pin.execute("BEGIN")
        pin.execute("SELECT count(*) FROM evidence_suppressions").fetchone()
        cli("suppress", "--conv-ids", conv)
        shutil.copyfile(board, keep / "main")
        shutil.copyfile(f"{board}-wal", keep / "wal")
        pin.execute("ROLLBACK")
    _settle(root)
    shutil.copyfile(keep / "main", board)
    shutil.copyfile(keep / "wal", f"{board}-wal")
    shutil.rmtree(keep)


@posix_user
def test_a_sealed_server_reopens_after_a_change_and_refuses_what_it_cannot_read(
        profile: Path, tmp_path: Path) -> None:
    root, cli, key = _copy(profile, tmp_path)
    hit = _importer(cli, key)
    conv = hit["citations"][0].rsplit(":", 1)[0]
    other = next(r for r in cli("search", "--browse", "--project", key, "--limit", "25")[
        "results"] if r["span_ref"].rsplit(":", 1)[0] != conv)["span_ref"].rsplit(":", 1)[0]
    _settle(root)
    modes = _seal(root)
    ctx: ToolContext | None = None
    try:
        ctx = _server(root, key)
        first = ctx.board
        assert access_of(first) == SEALED and NOTE in _search(ctx)
        _unseal(modes)  # the owner withdraws on the live profile, then seals it again
        cli("suppress", "--conv-ids", conv)
        _settle(root)
        modes = _seal(root)
        assert NOTE not in _search(ctx)  # reopened: the sealed read saw the change
        assert ctx.board is not first and access_of(ctx.board) == SEALED
        _unseal(modes)
        _pending_wal(root, cli, other)
        modes = _seal(root)
        before = _tree(root)
        with pytest.raises(ToolUnavailable):
            call_tool("aitopsy_search_local", {"query": QUERY}, ctx)
        assert ctx.board is None
        assert ctx.extras["unreadable"] == {"blackboard.sqlite": GUIDANCE["pending_wal"]}
        frames = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "aitopsy_search_local", "arguments": {"query": QUERY}}},
        ]
        stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
        stdout, stderr = io.BytesIO(), io.StringIO()
        ctx.extras["unreadable"] = {}  # the refusal found during the served call: shown once
        assert serve(ctx.binding, ctx.paths, ctx.config, stdin=stdin, stdout=stdout,
                     stderr=stderr, context=ctx) == 0
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert replies[1]["result"]["structuredContent"] == {"error": {"code": "unavailable"}}
        assert stderr.getvalue() == (
            f"aitopsy mcp: blackboard.sqlite is unavailable: {GUIDANCE['pending_wal']}\n")
        code, payload = cli.raw("search", QUERY, "--project", key)
        assert code == 3 and payload["error"]["code"] == "read_refused"
        assert payload["error"]["details"]["reason"] == "pending_wal"
        with pytest.raises(ReadRefusedError) as launch:  # a new server says why, not serving
            _server(root, key)
        assert launch.value.reason == "pending_wal"
        assert _tree(root) == before
    finally:
        _close(ctx)
        _unseal(modes)


@posix_user
def test_writes_refuse_a_sealed_profile_without_unsealing_it(profile: Path,
                                                             tmp_path: Path) -> None:
    root, cli, key = _copy(profile, tmp_path)
    hit = _importer(cli, key)
    conv = hit["citations"][0].rsplit(":", 1)[0]
    _settle(root)
    modes = _seal(root)
    ctx: ToolContext | None = None
    try:
        before = _tree(root)
        code, payload = cli.raw("suppress", "--conv-ids", conv)
        assert code == 3 and payload["error"]["details"]["reason"] == "sealed_directory"
        ctx = _server(root, key)
        with pytest.raises(ToolUnavailable):  # the feedback write path is refused, not forced
            call_tool("aitopsy_record_feedback", {"target_id": hit["id"], "verdict": "helpful"},
                      ctx)
        assert NOTE in _search(ctx)  # reading continues
        assert _tree(root) == before  # no chmod, no sidecar, no row
    finally:
        _close(ctx)
        _unseal(modes)
    live = _server(root, key)  # the same profile, writable again: feedback is recorded
    try:
        reply = call_tool("aitopsy_record_feedback", {"target_id": hit["id"],
                                                      "verdict": "helpful"}, live)
        assert reply["recorded"] is True
    finally:
        _close(live)
