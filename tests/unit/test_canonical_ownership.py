"""Canonical federation: exact project scope, recorded owners, moves, purges and legacy rows.

Synthetic Git checkouts and disposable local stores only. Every write goes through
``federate`` (the ``federate-specs`` engine); the board is a temporary, migrated one.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from test_track2_federation import _git, _repo

from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.federation import federate, load_manifest
from aitopsy.federation.engine import _purge_copy, _row, _Targets
from aitopsy.paths import resolve_paths
from aitopsy.sinks.canonical import local_key
from aitopsy.sinks.markdown_vault import MarkdownVaultSink
from aitopsy.sinks.sqlite_kb import SqliteKbSink

DOC = "alpha/GUIDE.md"


def _route(route_id: str, kind: str, dest: Path, bucket: str = "general_dev",
           space: str = "engineering") -> dict[str, Any]:
    return {"route_id": route_id, "kind": kind, "destination": str(dest),
            "buckets": [bucket], "lanes": ["local_only"], "options": {"space": space}}


def _cfg(routes: list[dict[str, Any]] | None = None, sink: dict[str, Any] | None = None) -> Any:
    sink_cfg: dict[str, Any] = dict(sink or {})
    if routes is not None:
        sink_cfg["routes"] = routes
    return config_from_mapping({"privacy": {"buckets": ["general_dev", "research"]},
                                "sink": sink_cfg})


class Env:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.repo = _repo(tmp / "projects", "alpha", {"GUIDE.md": "# Guide\n\nTimeout is 75.\n",
                                                      "POLICY.md": "# Policy\n\nReview it.\n"})
        self.paths = resolve_paths(state_dir=tmp / "state")
        self.db = open_board(self.paths.board_path)
        self.manifest = tmp / "federation.toml"

    def run(self, cfg: Any, files: tuple[str, ...] = ("GUIDE.md", "POLICY.md"),
            bucket: str = "general_dev", **kwargs: Any) -> dict[str, Any]:
        self.manifest.write_text(
            f"[federation]\nprojects_root = {json.dumps(str(self.repo.parent))}\n"
            f'[[federation.sources]]\nrepo = "alpha"\npaths = {json.dumps(list(files))}\n'
            f'bucket = "{bucket}"\n', encoding="utf-8")
        return federate(self.db, self.paths, cfg, load_manifest(
            self.manifest, buckets=tuple(cfg.privacy.buckets)), **kwargs)

    def row(self, doc_key: str = DOC) -> sqlite3.Row:
        row = _row(self.db, doc_key)
        assert row is not None
        return row


@pytest.fixture()
def env(tmp_path: Path) -> Any:
    out = Env(tmp_path)
    yield out
    out.db.close()


def _holds(kind: str, dest: Path, source_key: str) -> bool:
    if not dest.exists():
        return False
    sink = SqliteKbSink(dest, readonly=True) if kind == "sqlite" else MarkdownVaultSink(dest)
    try:
        return sink.lookup(local_key(source_key)) is not None
    finally:
        if kind == "sqlite":
            sink.close()


def _statuses(out: dict[str, Any]) -> dict[str, str]:
    return {d["doc_key"]: d["status"] for d in out["documents"]}


@pytest.mark.parametrize("kind", ["sqlite", "markdown_vault"])
def test_sole_default_sink_records_exact_scope_and_owner(env: Env, kind: str) -> None:
    dest = env.tmp / ("kb.sqlite" if kind == "sqlite" else "vault")
    cfg = _cfg(sink={"kind": kind, "destination": str(dest)})
    planned = env.run(cfg, dry_run=True)
    assert set(_statuses(planned).values()) == {"would_upsert"} and not dest.exists()
    assert env.db.execute("SELECT COUNT(*) FROM canonical_docs").fetchone()[0] == 0
    out = env.run(cfg)
    assert out["ok"] and set(_statuses(out).values()) == {"created"}
    row = env.row()
    assert row["project_key"] == project_key_for_path(str(env.repo))
    assert row["workspace"] == str(env.repo) and row["route_id"] is None
    assert row["sink_kind"] == kind and row["destination"] == str(dest.resolve())
    assert len(row["destination_fp"]) == 64 and len(row["content_hash"]) == 64
    assert _holds(kind, dest, row["source_key"])
    if kind == "sqlite":
        kb = sqlite3.connect(dest)
        (stored,) = kb.execute("SELECT project_key FROM documents WHERE kind='canonical_doc' "
                               "AND artifact_id = ?", (row["source_key"],)).fetchone()
        kb.close()
        assert stored == row["project_key"]  # exact compartment, never the bare slug
    assert set(_statuses(env.run(cfg)).values()) == {"unchanged"}
    pruned = env.run(cfg, files=("POLICY.md",), purge_missing=True)
    assert pruned["ok"] and pruned["purged"] == [
        {"doc_key": DOC, "space": "default", "status": "purged"}]
    assert not _holds(kind, dest, row["source_key"]) and env.row()["status"] == "PURGED"


def test_duplicate_space_purges_and_reroutes_at_the_exact_owner(env: Env) -> None:
    main, other = env.tmp / "main.sqlite", env.tmp / "other.sqlite"
    cfg = _cfg([_route("main", "sqlite", main), _route("other", "sqlite", other, "research")])
    assert env.run(cfg)["ok"]
    first = env.row()
    assert first["route_id"] == "main" and _holds("sqlite", main, first["source_key"])
    # the bucket changes: the copy moves from "main" to "other" (same space name)
    moved = env.run(cfg, files=("GUIDE.md",), bucket="research")
    assert moved["ok"] and _statuses(moved)[DOC] == "re-routed"
    row = env.row()
    assert (row["route_id"], row["generation"], row["status"]) == ("other", 1, "SYNCED")
    assert not _holds("sqlite", main, first["source_key"])
    assert _holds("sqlite", other, row["source_key"])
    # leaving the manifest purges at the recorded owner only
    out = env.run(cfg, files=("POLICY.md",), bucket="research", purge_missing=True)
    assert out["ok"] and {p["doc_key"]: p["status"] for p in out["purged"]} == {DOC: "purged"}
    assert not _holds("sqlite", other, row["source_key"])


def test_repointed_local_route_moves_from_its_recorded_store(env: Env) -> None:
    old, new = env.tmp / "old-vault", env.tmp / "new-vault"
    assert env.run(_cfg([_route("main", "markdown_vault", old)]))["ok"]
    before = env.row()
    out = env.run(_cfg([_route("main", "markdown_vault", new)]))
    assert out["ok"] and _statuses(out)[DOC] == "re-routed"
    after = env.row()
    assert after["destination"] == str(new.resolve()) and after["generation"] == 1
    assert not _holds("markdown_vault", old, before["source_key"])
    assert _holds("markdown_vault", new, after["source_key"])


def test_failed_move_never_claims_success_and_recovers(env: Env) -> None:
    old = env.tmp / "old-vault"
    assert env.run(_cfg([_route("main", "markdown_vault", old)]))["ok"]
    source_key = env.row()["source_key"]
    blocker = env.tmp / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    out = env.run(_cfg([_route("main", "markdown_vault", blocker)]), files=("GUIDE.md",))
    assert not out["ok"] and _statuses(out)[DOC] == "failed"
    row = env.row()
    assert row["status"] == "PENDING" and row["generation"] == 1  # never SYNCED at old
    assert not _holds("markdown_vault", old, source_key)
    fixed = env.tmp / "fixed-vault"
    out = env.run(_cfg([_route("main", "markdown_vault", fixed)]), files=("GUIDE.md",))
    assert out["ok"] and env.row()["status"] == "SYNCED"
    assert _holds("markdown_vault", fixed, env.row()["source_key"])


def test_user_edited_copy_is_never_removed(env: Env) -> None:
    vault = env.tmp / "vault"
    cfg = _cfg([_route("main", "markdown_vault", vault)])
    assert env.run(cfg)["ok"]
    (note,) = [p for p in vault.rglob("*.md") if "Timeout is 75" in p.read_text("utf-8")]
    note.write_text(note.read_text("utf-8") + "\nMy own note.\n", encoding="utf-8")
    out = env.run(cfg, files=("POLICY.md",), purge_missing=True)
    assert not out["ok"] and out["purged"][0]["status"] == "failed"
    assert note.exists() and env.row()["status"] == "SYNCED"


def _make_legacy(env: Env) -> None:
    """Strip the 011 owner and scope columns, as a row synced by 0.1.0 would look."""
    env.db.execute("UPDATE canonical_docs SET project_key = NULL, workspace = NULL, "
                   "route_id = NULL, sink_kind = NULL, destination = NULL, "
                   "destination_fp = NULL, content_hash = NULL")


def test_legacy_rows_resolve_only_by_verified_owner(env: Env) -> None:
    main, other = env.tmp / "main.sqlite", env.tmp / "other.sqlite"
    cfg = _cfg([_route("main", "sqlite", main), _route("other", "sqlite", other, "research")])
    assert env.run(cfg)["ok"]
    _make_legacy(env)
    # two physical stores share the space: a read-only probe finds the single holder
    out = env.run(cfg, files=("POLICY.md",), purge_missing=True)
    assert out["ok"] and {p["doc_key"]: p["status"] for p in out["purged"]} == {DOC: "purged"}
    # the copy is gone from both stores: nothing proves the owner, so purge is refused
    policy = env.row("alpha/POLICY.md")
    kb = sqlite3.connect(main)
    kb.execute("DELETE FROM documents WHERE artifact_id = ?", (policy["source_key"],))
    kb.commit()
    kb.close()
    _make_legacy(env)
    refused = env.run(cfg, files=("GUIDE.md",), purge_missing=True)
    assert not refused["ok"]
    assert {p["doc_key"]: (p["status"], p.get("reason")) for p in refused["purged"]} == {
        "alpha/POLICY.md": ("purge_unroutable", "legacy_ambiguous")}
    assert env.row("alpha/POLICY.md")["status"] == "SYNCED"


def test_legacy_row_is_adopted_by_refederation_when_unambiguous(env: Env) -> None:
    kb = env.tmp / "kb.sqlite"
    cfg = _cfg([_route("main", "sqlite", kb)])
    assert env.run(cfg)["ok"]
    _make_legacy(env)
    planned = env.run(cfg, dry_run=True)
    assert set(_statuses(planned).values()) == {"would_upsert"}
    assert env.row()["destination_fp"] is None  # a dry run writes nothing
    out = env.run(cfg)
    assert out["ok"] and set(_statuses(out).values()) == {"updated"}
    row = env.row()
    assert row["route_id"] == "main" and row["project_key"] == project_key_for_path(
        str(env.repo)) and row["generation"] == 0  # same source key, refreshed in place


def test_remote_owner_changes_are_refused_not_guessed(env: Env) -> None:
    kb = env.tmp / "kb.sqlite"
    cfg = _cfg([_route("main", "sqlite", kb)])
    assert env.run(cfg)["ok"]
    env.db.execute("UPDATE canonical_docs SET route_id = 'remote', sink_kind = 'external_http', "
                   "destination = NULL, destination_fp = ? WHERE doc_key = ?", ("a" * 64, DOC))
    targets = _Targets(cfg, env.paths)
    assert _purge_copy(env.row(), targets) == "owner_missing"
    moved = _cfg([_route("main", "sqlite", kb),
                  {"route_id": "remote", "kind": "external_http",
                   "destination": "https://kb.example.test/api", "buckets": ["research"],
                   "lanes": ["local_only"], "options": {"space": "engineering"}}])
    assert _purge_copy(env.row(), _Targets(moved, env.paths)) == "destination_changed"
    assert _holds("sqlite", kb, env.row()["source_key"])  # nothing was touched


def test_same_name_checkouts_never_merge(env: Env) -> None:
    twin = _repo(env.tmp / "elsewhere", "alpha", {"GUIDE.md": "# Other guide\n"})
    kb = env.tmp / "kb.sqlite"
    env.manifest.write_text(
        f"[federation]\nprojects_root = {json.dumps(str(env.tmp))}\n"
        f'[[federation.sources]]\nrepo = {json.dumps(str(env.repo))}\npaths = ["GUIDE.md"]\n'
        'bucket = "general_dev"\n'
        f'[[federation.sources]]\nrepo = {json.dumps(str(twin))}\npaths = ["GUIDE.md"]\n'
        'bucket = "general_dev"\n', encoding="utf-8")
    cfg = _cfg([_route("main", "sqlite", kb)])
    out = federate(env.db, env.paths, cfg, load_manifest(env.manifest), purge_missing=True)
    assert [s["reason"] for s in out["skipped"]] == ["doc_key_conflict"]
    assert out["purge_held"] and env.row()["project_key"] == project_key_for_path(str(env.repo))
    _git(twin, "status")  # the twin checkout stays untouched and valid
