"""Wave 9 incremental delta: cursors, store selection, reservations, CLI flag rules."""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy import cli
from aitopsy.board import source_cursors as sc
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.source import (
    ChangeSet,
    ChatManifest,
    Cursor,
    NativeChatRef,
    Snapshot,
    SnapshotMethod,
    SourceDescriptor,
)
from aitopsy.errors import AccessError, InvariantError, UsageError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import delta
from aitopsy.pipeline.delta_sources import prepare_stores, validate_changes
from aitopsy.sources._base import BaseAdapter, make_record


class FakeAdapter(BaseAdapter):
    """Directory store of ``*.chat`` files (``role|text`` lines); ``bad-*`` is unreadable."""

    descriptor = SourceDescriptor("fakesrc", "Fake", "cli")
    freeze_patterns = ("*.chat",)

    def __init__(self, root: Path, *, locked: bool = False) -> None:
        self.root, self.locked = root, locked

    def candidate_paths(self, roots: Any) -> list[Path]:
        return [self.root]

    def fingerprint(self, candidate: Any) -> Any:
        if self.locked:
            raise PermissionError("store is locked")
        return super().fingerprint(candidate)

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs, bad = [], []
        for rel, _path in self.files(snapshot):
            name = rel.rsplit("/", 1)[-1][: -len(".chat")]
            (bad.append(name) if name.startswith("bad-") else
             refs.append(self.ref(snapshot, name, rel)))
        return refs, bad

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        path = dict(self.files(snapshot))[ref.locator]
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            role, _, text = line.partition("|")
            author = AuthorKind.ASSISTANT if role == "assistant" else AuthorKind.HUMAN_TYPED
            yield make_record(seq=i, locator=f"{ref.locator}#L{i + 1}", role=role,
                              author=author, text=text, meta={"author_verified": True})


def _chat(root: Path, name: str, *lines: str) -> Path:
    path = root / f"{name}.chat"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Any, AitopsyConfig, Path]]:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml", env={})
    conn = open_board(paths.board_path)
    root = tmp_path / "fake"
    root.mkdir()
    _chat(root, "chat-a", "user|please fix the loader import", "assistant|fixed the import")
    _chat(root, "chat-b", "user|deploy fails with 401 today", "assistant|check the token")
    yield conn, paths, AitopsyConfig(), root
    conn.close()


def _run(conn: sqlite3.Connection, paths: Any, cfg: AitopsyConfig, root: Path,
         **kw: Any) -> dict[str, Any]:
    return delta.execute_incremental(conn, paths, cfg, adapters={"fakesrc": FakeAdapter(root)},
                                     **kw)


def _cursor_row(conn: sqlite3.Connection) -> sqlite3.Row:
    return conn.execute("SELECT * FROM source_stores WHERE adapter_id = 'fakesrc'").fetchone()


def test_bootstrap_then_no_changes_then_append_edit_remove(env: Any) -> None:
    conn, paths, cfg, root = env
    first = _run(conn, paths, cfg, root)
    assert first["bootstrap"] is True and first["added"] == 2
    assert first["status"] == "TIER0_ONLY" and first["cursor_committed"] is False
    assert first["frozen_chats"] == 2
    # Staged work is resumed, never re-reserved, while it still owes units.
    again = _run(conn, paths, cfg, root)
    assert again["resumed"] is True and again["run_id"] == first["run_id"]
    with immediate(conn):  # account for the units as if workers finished them
        conn.execute("UPDATE segment_ledger SET state = 'EXCLUDED_USER' WHERE run_id = ?",
                     (first["run_id"],))
        conn.execute("UPDATE chat_ledger SET state = 'EXCLUDED_USER' WHERE run_id = ?",
                     (first["run_id"],))
    done = _run(conn, paths, cfg, root)
    assert done["status"] == "COMPLETED" and done["cursor_committed"] is True
    row = _cursor_row(conn)
    assert row["cursor_generation"] == 1 and len(row["cursor_scope_hash"]) == 64
    members = conn.execute("SELECT COUNT(*) FROM source_chat_members").fetchone()[0]
    assert members == 2
    runs_before = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    quiet = _run(conn, paths, cfg, root)
    assert quiet["status"] == "NO_CHANGES" and quiet["run_id"] is None
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == runs_before
    assert _cursor_row(conn)["cursor_generation"] == 1
    # append to chat-a, add chat-c: only those two are frozen
    with (root / "chat-a.chat").open("a", encoding="utf-8") as fh:
        fh.write("user|and add a retry with backoff\n")
    _chat(root, "chat-c", "user|a brand new session about caching", "assistant|ok")
    delta_run = _run(conn, paths, cfg, root)
    assert (delta_run["added"], delta_run["changed"], delta_run["bootstrap"]) == (1, 1, False)
    assert delta_run["frozen_chats"] == 2
    natives = {r[0] for r in conn.execute(
        "SELECT v.native_id FROM chat_ledger c JOIN conversations v ON v.conv_id = c.conv_id "
        "WHERE c.run_id = ?", (delta_run["run_id"],))}
    assert natives == {"chat-a", "chat-c"}


def test_removal_only_delta_completes_with_zero_units(env: Any) -> None:
    conn, paths, cfg, root = env
    cfg.inference.mode = "work_pull"
    _complete_baseline(conn, paths, cfg, root)
    (root / "chat-b.chat").unlink()
    out = _run(conn, paths, cfg, root)
    assert out["removed"] == 1 and out["frozen_chats"] == 0
    assert out["status"] == "COMPLETED" and out["cursor_committed"] is True
    assert out["accounting"]["chats_total"] == 0
    assert conn.execute("SELECT COUNT(*) FROM source_chat_members").fetchone()[0] == 1
    # history is preserved: the removed chat's conversation row survives
    assert conn.execute("SELECT 1 FROM conversations WHERE native_id = 'chat-b'").fetchone()


def _complete_baseline(conn: sqlite3.Connection, paths: Any, cfg: AitopsyConfig,
                       root: Path) -> None:
    out = _run(conn, paths, cfg, root)
    with immediate(conn):
        for table in ("segment_ledger", "chat_ledger"):
            conn.execute(f"UPDATE {table} SET state = 'EXCLUDED_USER' WHERE run_id = ?",
                         (out["run_id"],))
    assert _run(conn, paths, cfg, root)["cursor_committed"] is True


def test_unreadable_set_diff_is_a_change_and_scope_change_rebaselines(env: Any) -> None:
    conn, paths, cfg, root = env
    cfg.inference.mode = "work_pull"
    _complete_baseline(conn, paths, cfg, root)
    _chat(root, "bad-1", "user|garbled")
    out = _run(conn, paths, cfg, root)
    assert out["unreadable_changed"] == 1 and out["added"] == 0
    assert out["accounting"]["chat_states"] == {"UNPARSEABLE": 1}
    cfg.privacy.parameterize_hosts = False  # evidence-affecting scope change
    prepared = prepare_stores(conn, paths, cfg, store_id=None, harness=None,
                              adapters={"fakesrc": FakeAdapter(root)})
    assert [p.mode for p in prepared] == ["FULL"] and prepared[0].bootstrap


def test_explicit_selectors_fail_loudly(env: Any) -> None:
    conn, paths, cfg, root = env
    with pytest.raises(UsageError):
        _run(conn, paths, cfg, root, store_id="nope:missing")
    with pytest.raises(UsageError):
        _run(conn, paths, cfg, root, harness="not-a-harness")
    locked = {"fakesrc": FakeAdapter(root, locked=True)}
    store = sc.store_cursor(conn, "x")
    assert store is None
    with pytest.raises(AccessError):
        delta.execute_incremental(conn, paths, cfg, adapters=locked, harness="fakesrc")
    # unselected: the locked store is reported, never silently NO_CHANGES-as-success
    out = delta.execute_incremental(conn, paths, cfg, adapters=locked)
    assert out["status"] == "NO_CHANGES" and out["issues"][0]["code"] == "store_locked"


def test_validate_changes_rejects_inconsistent_sets() -> None:
    snap = Snapshot("snap-1", "st", SnapshotMethod.FILE_COPY, "p", "d" * 64, 1, "now")
    ref = NativeChatRef("st", "snap-1", "a", "a")
    manifest = ChatManifest("snap-1", "st", "fake", (ref,), "now")
    cur = Cursor("st", "{}", "now")
    validate_changes("st", snap, manifest, ChangeSet("st", (ref,), (), (), cur))
    for bad in (ChangeSet("st", (ref,), (ref,), (), cur), ChangeSet("st", (), (), ("a",), cur),
                ChangeSet("other", (ref,), (), (), cur), ChangeSet("st", (ref,), (), (), None)):
        with pytest.raises(InvariantError):
            validate_changes("st", snap, manifest, bad)


def _stage(conn: sqlite3.Connection, run_id: str, store: str, mode: str,
           base: int = 0) -> None:
    with immediate(conn):
        conn.execute("INSERT OR IGNORE INTO runs (run_id, created_at) VALUES (?, 'now')",
                     (run_id,))
        conn.execute(
            "INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES (?, 'fakesrc', 'r', 'dir', 'READY', 'now')", (store,))
        conn.execute("INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, "
                     "digest, created_at) VALUES (?, ?, 'file_copy', 'p', 'd', 'now')",
                     (f"snap-{store}", store))
        conn.execute(
            "INSERT INTO run_store_deltas VALUES (?, ?, ?, ?, 'STAGED', ?, ?, '{}', 'now', ?)",
            (run_id, store, f"snap-{store}", mode, base, "s" * 64,
             json.dumps({"removed": [], "members": {}})))


def test_commit_cursors_cas_and_pending_uniqueness(env: Any) -> None:
    conn = env[0]
    _stage(conn, "r1", "st-a", "DELTA")
    with pytest.raises(sqlite3.IntegrityError):  # one pending DELTA per store
        _stage(conn, "r2", "st-a", "DELTA")
    _stage(conn, "r3", "st-a", "FULL")  # FULL baselines are not index-guarded
    assert sc.commit_cursors(conn, "r1") == {"committed": 1, "abandoned": 0}
    assert sc.commit_cursors(conn, "r3") == {"committed": 0, "abandoned": 1}  # lost CAS
    _stage(conn, "r4", "st-a", "DELTA", base=0)  # stale base generation
    with pytest.raises(sc.CursorConflictError):
        sc.commit_cursors(conn, "r4")
    phase = conn.execute("SELECT phase FROM run_store_deltas WHERE run_id = 'r4'").fetchone()
    assert phase[0] == "STAGED" and not conn.in_transaction  # whole tx rolled back
    gen = conn.execute("SELECT cursor_generation FROM source_stores WHERE store_id = 'st-a'")
    assert gen.fetchone()[0] == 1


def test_partial_overlap_is_busy_and_stale_reservations_recover(env: Any) -> None:
    conn, paths, cfg, root = env
    store_id = prepare_stores(conn, paths, cfg, store_id=None, harness=None,
                              adapters={"fakesrc": FakeAdapter(root)})[0].store_id
    _stage(conn, "r-foreign", store_id, "DELTA")
    _stage(conn, "r-foreign", "st-elsewhere", "DELTA")
    with pytest.raises(delta.DeltaBusyError) as busy:
        _run(conn, paths, cfg, root)
    assert busy.value.code == "delta_busy" and busy.value.exit_code == 5
    with immediate(conn):  # crash: a reservation that never froze, long ago
        conn.execute("UPDATE runs SET status = 'PLANNED', "
                     "created_at = '2000-01-01T00:00:00.000000Z' WHERE run_id = 'r-foreign'")
    out = _run(conn, paths, cfg, root)
    assert out["run_id"] != "r-foreign" and out["bootstrap"] is True
    status = conn.execute("SELECT status FROM runs WHERE run_id = 'r-foreign'").fetchone()[0]
    assert status == "ABANDONED"
    phases = {r[0] for r in conn.execute(
        "SELECT phase FROM run_store_deltas WHERE run_id = 'r-foreign'")}
    assert phases == {"ABANDONED"}


def _cli(tmp_path: Path, *argv: str) -> tuple[int, dict[str, Any]]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.run([*argv, "--state-dir", str(tmp_path / "state")], out=out, err=err)
    text = out.getvalue()
    return code, (json.loads(text) if text.strip().startswith("{") else {})


@pytest.mark.parametrize("argv", [
    ("run", "--store", "x", "--json"),
    ("run", "--incremental", "--plan", "p1", "--json"),
    ("run", "--incremental", "--pilot", "--json"),
    ("--json", "mcp", "serve"),
    ("mcp", "serve", "--json"),
    ("replay", "--json"),
    ("replay", "--verify", "--refold", "--json"),
    ("adapter", "list", "extra", "--json"),
    ("adapter", "init", "demo", "--json"),
    ("adapter", "verify", "--json"),
    ("adapter", "init", "demo", "--kind", "source", "--roots", "x", "--json"),
])
def test_cli_rejects_conflicting_wave9_flags(tmp_path: Path, argv: tuple[str, ...]) -> None:
    code, payload = _cli(tmp_path, *argv)
    assert code == 2 and payload.get("ok") is False


def test_hook_session_end_delegates_without_stdin(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(conn: Any, paths: Any, config: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        seen["mode"] = config.inference.mode
        return {"status": "NO_CHANGES"}

    class _NoStdin(io.StringIO):
        def read(self, *a: Any) -> str:
            raise AssertionError("hook must never read stdin")

    monkeypatch.setattr(delta, "execute_incremental", fake)
    monkeypatch.setattr("sys.stdin", _NoStdin())
    code, payload = _cli(tmp_path, "hook", "session-end", "--harness", "codex", "--json")
    assert code == 0 and payload["data"]["status"] == "NO_CHANGES"
    assert seen["harness"] == "codex" and seen["store_id"] is None
    assert callable(seen["backend_factory"])
    cfg = tmp_path / "pull.toml"
    cfg.write_text('[inference]\nmode="work_pull"\nworker_lane="local_only"\n')
    code, _ = _cli(tmp_path, "hook", "session-end", "--config", str(cfg),
                   "--backend", "none", "--json")
    assert code == 0 and seen["mode"] == "none"
    code, _ = _cli(tmp_path, "hook", "session-end", "--config", str(cfg), "--json")
    assert code == 0 and seen["mode"] == "work_pull"


def test_schedule_runner_is_incremental(tmp_path: Path) -> None:
    from aitopsy.commands.bench_schedule import runner_argv

    paths = resolve_paths(state_dir=tmp_path / "s", config=tmp_path / "c.toml", env={})
    argv = runner_argv(cli.CommandContext(paths=paths, config=AitopsyConfig(), json=True))
    tail = argv[argv.index("run"):]
    assert tail[:3] == ["run", "--incremental", "--json"] and "--state-dir" in tail
    assert "--resume" not in argv


def test_mcp_serve_gets_raw_stdio_and_returns_its_own_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    calls: list[dict[str, Any]] = []

    def serve_stdio(args: Any, ctx: Any, *, stdin: Any, stdout: Any, stderr: Any) -> int:
        calls.append({"project": args.project, "lane": args.max_lane, "stdin": stdin,
                      "stdout": stdout})
        return 3

    fake = types.ModuleType("aitopsy.commands.mcp_cmd")
    fake.serve_stdio = serve_stdio  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aitopsy.commands.mcp_cmd", fake)
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(["mcp", "serve", "--project", "proj-a", "--max-lane", "local_only",
                    "--state-dir", str(tmp_path / "state")], out=out, err=err)
    assert code == 3 and out.getvalue() == "" and len(calls) == 1
    assert calls[0]["project"] == "proj-a" and calls[0]["lane"] == "local_only"
    assert calls[0]["stdout"] is sys.stdout.buffer and calls[0]["stdin"] is sys.stdin.buffer


def test_failed_incremental_run_releases_cursors_and_unblocks_next(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aitopsy.pipeline.finalize as fin

    conn, paths, cfg, root = env
    cfg.inference.mode = "work_pull"
    monkeypatch.setattr(fin, "verify_state", lambda *_a, **_k: {"ok": False, "accounting": {}})
    first = _run(conn, paths, cfg, root)
    with immediate(conn):
        for tbl in ("segment_ledger", "chat_ledger"):
            conn.execute(f"UPDATE {tbl} SET state = 'EXCLUDED_USER' WHERE run_id = ?",
                         (first["run_id"],))
    bad = _run(conn, paths, cfg, root)
    assert bad["status"] == "FAILED" and bad["cursor_committed"] is False
    assert _cursor_row(conn)["cursor_generation"] == 0
    phases = {r[0] for r in conn.execute("SELECT phase FROM run_store_deltas WHERE run_id = ?",
                                         (bad["run_id"],))}
    assert phases == {"ABANDONED"}
    monkeypatch.undo()
    _chat(root, "chat-c", "user|fresh session after failed run", "assistant|ok")
    good = _run(conn, paths, cfg, root)
    assert good["run_id"] != bad["run_id"] and good["added"] == 3
    with immediate(conn):  # even a leftover FAILED row still marked STAGED unblocks cleanly
        conn.execute("UPDATE runs SET status = 'FAILED' WHERE run_id = ?", (good["run_id"],))
    nxt = _run(conn, paths, cfg, root)
    assert nxt["run_id"] != good["run_id"] and nxt["added"] == 3
    assert {r[0] for r in conn.execute("SELECT phase FROM run_store_deltas WHERE run_id = ?",
                                       (good["run_id"],))} == {"ABANDONED"}


def test_all_ready_stores_failing_snapshot_raises(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, paths, cfg, root = env
    adapter = FakeAdapter(root)

    def _boom(_spec: Any) -> Any:
        raise OSError("io")

    monkeypatch.setattr(adapter, "take_snapshot", _boom)
    with pytest.raises(AccessError):
        delta.execute_incremental(conn, paths, cfg, adapters={"fakesrc": adapter})
