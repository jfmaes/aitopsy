"""Golden: incremental fidelity through the real CLI on synthetic stores.

* an unchanged built-in store is a proven no-op that decodes no chat at all;
* new sessions, same-size edits with a restored mtime, completed partial lines, scope
  changes and interrupted runs are never mistaken for that no-op;
* a store that cannot be read completely keeps its cursor and membership, is reported
  (explicit selections fail), and is never read as deleted chats;
* inconsistent receipts on the board disable the short path.
"""

from __future__ import annotations

import errno
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.commands._common import update_config
from aitopsy.pipeline import delta_sources
from aitopsy.snapshot import jsonl_freeze as jf
from aitopsy.sources._base import BaseAdapter

HOOK = ("hook", "session-end", "--harness", "claude_code")


def _dialog(tag: str) -> list[tuple[str, str]]:
    """A distinct two-turn session (distinct chats are never lineage duplicates)."""
    return [
        ("user", f"Keep the local build limit in src/{tag}/config.py at 10 while debugging."),
        ("assistant", f"Noted: the build limit in src/{tag}/config.py stays at 10 for now."),
    ]


def _sql(cli: gd.Cli, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(cli.state_dir / "blackboard.sqlite")
    try:
        with conn:
            return [tuple(row) for row in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def _cursor(cli: gd.Cli, adapter_id: str) -> list[tuple[Any, ...]]:
    return _sql(cli, "SELECT store_id, cursor_value, cursor_generation, cursor_scope_hash, "
                     "cursor_snapshot_id FROM source_stores WHERE adapter_id = ? "
                     "ORDER BY store_id", adapter_id)


def _settle(cli: gd.Cli, run_id: str) -> None:
    """Account for every unit ``run_id`` still owes as if workers had finished it."""
    for table in ("segment_ledger", "chat_ledger"):
        _sql(cli, f"UPDATE {table} SET state = 'EXCLUDED_USER' WHERE run_id = ? "
                  "AND state IN ('PENDING', 'LEASED', 'RETRY_PENDING')", run_id)


def _decodes(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    calls: Counter[str] = Counter()
    real = BaseAdapter.chat_digest

    def counted(self: BaseAdapter, snapshot: Any, ref: Any) -> str:
        calls[self.adapter_id] += 1
        return real(self, snapshot, ref)

    monkeypatch.setattr(BaseAdapter, "chat_digest", counted)
    return calls


def _committed(tmp_path: Path, sessions: int, *, codex: int = 0,
               repeat: int = 1) -> tuple[gd.Cli, Path, list[Path]]:
    """A board whose source cursors are committed for synthetic Claude (+ Codex) sessions."""
    home = tmp_path / "home"
    paths = [fr.claude_session(home, f"sess-{i:04d}", _dialog(f"s{i}") * repeat,
                               project=f"-work-p{i % 3}") for i in range(sessions)]
    for i in range(codex):
        fr.codex_rollout(home, f"cx-{i:04d}", _dialog(f"cx{i}"))
    cli = gd.pull_cli(tmp_path)
    cli("plan-run", "--root", str(home))  # names the explicit discovery scope
    boot = cli("run", "--incremental")
    assert boot["bootstrap"] is True and boot["status"] == "AWAITING_WORKERS", boot
    _settle(cli, boot["run_id"])
    done = cli("run", "--incremental")
    assert done["run_id"] == boot["run_id"] and done["cursor_committed"] is True, done
    return cli, home, paths


def test_unchanged_large_store_is_a_proven_noop_without_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = 240
    cli, _home, _paths = _committed(tmp_path, sessions, repeat=8)
    before = _cursor(cli, "claude_code")
    runs = _sql(cli, "SELECT COUNT(*) FROM runs")
    calls = _decodes(monkeypatch)
    for argv in (HOOK, ("run", "--incremental"), ("hook", "session-end"), ("run", "--resume")):
        out = cli(*argv)
        assert out["status"] == "NO_CHANGES" and out["run_id"] is None, (argv, out)
        assert out["stores_without_decode"] == out["stores"] == 1
        assert not [i for i in out.get("issues", ()) if str(i.get("code", "")).startswith(
            "snapshot")], out
    assert sum(calls.values()) == 0
    assert _cursor(cli, "claude_code") == before and _sql(cli, "SELECT COUNT(*) FROM runs") == runs
    # The decoding path reaches the same verdict on the same bytes: no bar is lowered.
    monkeypatch.setattr(delta_sources, "proven_unchanged", lambda *_a, **_k: None)
    full = cli(*HOOK)
    assert full["status"] == "NO_CHANGES" and calls["claude_code"] == sessions
    assert full["stores_without_decode"] == 0
    assert _cursor(cli, "claude_code") == before


def test_new_sessions_and_restored_mtime_edits_to_earlier_entries_are_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, paths = _committed(tmp_path, 6)
    target = paths[2]
    before = target.stat()
    data = target.read_bytes()
    edited = data.replace(b"at 10 while", b"at 91 while", 1)  # the first entry, same size
    assert edited != data and len(edited) == len(data)
    target.write_bytes(edited)
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    fr.claude_session(home, "sess-new1", _dialog("new1"))
    calls = _decodes(monkeypatch)
    out = cli(*HOOK)
    assert (out["added"], out["changed"], out["removed"]) == (1, 1, 0), out
    assert out["status"] == "AWAITING_WORKERS" and calls["claude_code"] == 7


def test_unseen_store_bootstraps_while_the_unchanged_one_is_proven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, _paths = _committed(tmp_path, 4)
    fr.codex_rollout(home, "cx-late", _dialog("cxlate"))
    calls = _decodes(monkeypatch)
    out = cli("run", "--incremental")
    assert out["bootstrap"] is True and out["added"] == 1, out
    assert calls["claude_code"] == 0 and calls["codex"] == 1


def test_partial_final_line_is_held_until_it_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _home, paths = _committed(tmp_path, 3)
    row = json.dumps({"type": "user", "uuid": "late-1", "sessionId": "sess-0001",
                      "timestamp": "2026-01-02T10:59:00Z", "cwd": "/work/demo",
                      "message": {"role": "user", "content": "Also pin the retry count to 3."}})
    data = (row + "\n").encode("utf-8")
    with paths[1].open("ab") as handle:
        handle.write(data[:25])  # a writer mid-append
    calls = _decodes(monkeypatch)
    held = cli(*HOOK)
    assert held["status"] == "NO_CHANGES" and sum(calls.values()) == 0, held
    with paths[1].open("ab") as handle:
        handle.write(data[25:])
    done = cli(*HOOK)
    assert (done["added"], done["changed"], done["removed"]) == (0, 1, 0), done


def test_scope_change_rebaselines_and_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _home, _paths = _committed(tmp_path, 5)
    calls = _decodes(monkeypatch)
    update_config(cli.config, {"privacy": {"parameterize_hosts": False}})
    out = cli(*HOOK)
    assert out["bootstrap"] is True and out["status"] != "NO_CHANGES", out
    assert calls["claude_code"] == 5


def test_interrupted_and_failed_runs_are_retried_never_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, _paths = _committed(tmp_path, 4)
    fr.claude_session(home, "sess-late1", _dialog("late1"))
    first = cli(*HOOK)
    assert first["status"] == "AWAITING_WORKERS" and first["added"] == 1, first
    again = cli(*HOOK)  # interrupted before its workers finished: resumed, never skipped
    assert again["resumed"] is True and again["run_id"] == first["run_id"]
    _settle(cli, first["run_id"])
    done = cli(*HOOK)
    assert done["run_id"] == first["run_id"] and done["cursor_committed"] is True, done
    calls = _decodes(monkeypatch)
    assert cli(*HOOK)["status"] == "NO_CHANGES" and sum(calls.values()) == 0
    fr.claude_session(home, "sess-late2", _dialog("late2"))
    failed = cli(*HOOK)
    _sql(cli, "UPDATE runs SET status = 'FAILED' WHERE run_id = ?", failed["run_id"])
    retry = cli(*HOOK)
    assert retry["run_id"] != failed["run_id"] and retry["added"] == 1, retry
    assert calls["claude_code"] > 0


def test_transient_unreadable_session_is_never_read_as_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, home, paths = _committed(tmp_path, 4, codex=1)
    claude = _cursor(cli, "claude_code")
    members = _sql(cli, "SELECT store_id, native_hash, conv_id FROM source_chat_members "
                        "ORDER BY 1, 2")
    codex_file = next((home / ".codex").rglob("*.jsonl"))
    unreadable = {paths[0]}
    real = jf.freeze_file

    def flaky(path: Path, dest: Path) -> dict[str, Any]:
        if path in unreadable:
            raise PermissionError(errno.EACCES, "temporarily unreadable", str(path))
        return real(path, dest)

    monkeypatch.setattr(jf, "freeze_file", flaky)
    monkeypatch.setattr(jf, "_try_reuse_frozen", lambda *_a, **_k: None)
    code, payload = cli.raw(*HOOK)
    assert code == 3 and payload["error"]["details"]["reason"] == "snapshot_incomplete"
    unreadable.add(codex_file)
    code, payload = cli.raw("run", "--incremental")  # every selected store is unusable
    assert code == 3, payload
    unreadable.discard(codex_file)
    fr.codex_rollout(home, "cx-late", _dialog("cxlate"))  # an unaffected store changes meanwhile
    out = cli("run", "--incremental")
    assert (out["added"], out["changed"], out["removed"]) == (1, 0, 0), out
    issue = next(i for i in out["issues"] if i.get("code") == "snapshot_incomplete")
    assert issue["adapter_id"] == "claude_code" and issue["unreadable_members"] == 1
    assert _cursor(cli, "claude_code") == claude
    monkeypatch.undo()  # the next attempt reads the session again
    retry = cli(*HOOK)
    assert retry["status"] == "NO_CHANGES" and retry["removed"] == 0, retry
    assert _sql(cli, "SELECT store_id, native_hash, conv_id FROM source_chat_members "
                     "ORDER BY 1, 2") == members


def test_full_plan_reports_an_unreadable_store_instead_of_dropping_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    paths = [fr.claude_session(home, f"sess-{i:04d}", _dialog(f"s{i}")) for i in range(3)]
    fr.codex_rollout(home, "cx-0000", _dialog("cx0"))
    real = jf.freeze_file

    def flaky(path: Path, dest: Path) -> dict[str, Any]:
        if path == paths[1]:
            raise OSError(errno.EIO, "transient I/O error", str(path))
        return real(path, dest)

    monkeypatch.setattr(jf, "freeze_file", flaky)
    cli = gd.pull_cli(tmp_path)
    plan = cli("plan-run", "--root", str(home))
    issues = [i for i in plan["ingest"]["issues"] if i.get("adapter_id") == "claude_code"]
    assert issues and "could not be read" in issues[0]["message"]
    assert issues[0]["code"] == "snapshot_incomplete"
    assert plan["accounting"]["chats_total"] == 1  # only the complete codex store


@pytest.mark.parametrize("tamper", ["cursor_value", "receipt", "manifest", "generation",
                                    "decoder"])
def test_inconsistent_receipts_disable_the_short_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    cli, _home, _paths = _committed(tmp_path, 3)
    if tamper == "cursor_value":
        (value,) = _sql(cli, "SELECT cursor_value FROM source_stores "
                             "WHERE adapter_id = 'claude_code'")[0]
        digests = json.loads(value)
        digests[sorted(digests)[0]] = "0" * 64
        _sql(cli, "UPDATE source_stores SET cursor_value = ? WHERE adapter_id = 'claude_code'",
             json.dumps(digests, sort_keys=True, separators=(",", ":")))
    elif tamper == "receipt":
        _sql(cli, "DELETE FROM run_store_deltas WHERE phase = 'COMMITTED'")
    elif tamper == "manifest":
        _sql(cli, "UPDATE snapshot_manifests SET manifest_hash = 'tampered'")
    elif tamper == "generation":
        _sql(cli, "UPDATE source_stores SET cursor_generation = cursor_generation + 1")
    else:  # an upgraded decoder: the cursor's digests came from other code
        monkeypatch.setattr(delta_sources, "_decoder_sources_digest", lambda: "f" * 64)
    calls = _decodes(monkeypatch)
    out = cli(*HOOK)
    assert calls["claude_code"] == 3, out
    if tamper == "cursor_value":
        assert out["changed"] == 1, out
    elif tamper == "decoder":
        assert out["bootstrap"] is True, out
    else:
        assert out["status"] == "NO_CHANGES", out
