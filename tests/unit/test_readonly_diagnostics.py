"""``doctor`` and ``probe --no-record`` never create, migrate or write the blackboard.

Every board here is a disposable synthetic file created under ``tmp_path`` with the
packaged migrations truncated to an older version; the real CLI runs offline.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from pull_session_fixtures import Cli

from aitopsy.board.connection import connect, utc_now_iso
from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.commands.probe_doctor import inspect_board

LATEST = len(load_migrations())
OLDER = sorted({7, 8, LATEST - 1})


def _board(state: Path, upto: int | None = None) -> Path:
    """A board migrated to ``upto`` (default: latest) with a store and an outbox row."""
    state.mkdir(parents=True, exist_ok=True)
    path = state / "blackboard.sqlite"
    conn = connect(path)
    try:
        migrate(conn, load_migrations()[: upto or LATEST])
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 'synthetic', ?, 'jsonl_dir', 'READY', ?)",
            (str(state), utc_now_iso()))
        conn.execute(
            "INSERT INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, payload_hash, "
            "created_at, updated_at) VALUES (?, 'markdown_vault', 'ar1', 'UPSERT', 'h', ?, ?)",
            ("a" * 64, utc_now_iso(), utc_now_iso()))
    finally:
        conn.close()  # last connection: SQLite checkpoints and removes -wal/-shm
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions(path: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        return [(int(v), str(c)) for v, c in conn.execute(
            "SELECT version, checksum FROM schema_migrations ORDER BY version")]


def _unchanged(path: Path, digest: str, versions: list[tuple[int, str]]) -> None:
    assert _digest(path) == digest  # the database file is byte-identical
    wal = Path(f"{path}-wal")
    assert not wal.exists() or wal.stat().st_size == 0  # no frame was ever written
    assert _versions(path) == versions


def _check(data: dict, cid: str) -> dict:
    return next(c for c in data["checks"] if c["id"] == cid)


def test_doctor_and_probe_never_create_an_absent_board(tmp_path: Path) -> None:
    cli = Cli(tmp_path / "state")
    data = cli("doctor", "--strict")
    migrations = _check(data, "board.migrations")
    assert migrations["status"] == "pass" and migrations["board"]["state"] == "missing"
    assert "first write command" in migrations["message"]
    assert _check(data, "board.wal")["status"] == "pass" and data["summary"]["fail"] == 0
    probe = cli("probe", "--offline", "--no-record", "--root", str(tmp_path / "empty-home"))
    assert probe["board"]["state"] == "missing" and probe["summary"]["recorded"] == 0
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("upto", OLDER)
def test_read_only_diagnostics_leave_an_old_board_byte_identical(tmp_path: Path,
                                                                 upto: int) -> None:
    path = _board(tmp_path / "state", upto)
    digest, versions = _digest(path), _versions(path)
    cli = Cli(tmp_path / "state")
    data = cli("doctor")
    migrations = _check(data, "board.migrations")
    pending = [f"{m.version:03d}_{m.name}" for m in load_migrations()[upto:]]
    assert migrations["status"] == "warn" and migrations["board"]["state"] == "outdated"
    assert migrations["board"]["version"] == upto and migrations["board"]["pending"] == pending
    assert "back up" in migrations["remediation"] and "aitopsy next" in migrations["remediation"]
    assert {c["id"] for c in data["checks"]} >= {"board.wal", "board.integrity",
                                                 "sources.permissions", "outbox.health"}
    assert _check(data, "outbox.health")["message"].startswith("1 pending")
    assert cli("doctor", "--strict")["status"] == "warn"  # outdated is not a failure
    probe = cli("probe", "--offline", "--no-record", "--root", str(tmp_path / "empty-home"))
    assert probe["board"]["state"] == "outdated"
    _unchanged(path, digest, versions)

    # The next write command migrates, and says so.
    upgraded = cli("next")
    assert upgraded["board_upgrade"]["migrated_from"] == upto
    assert upgraded["board_upgrade"]["applied"] == pending
    assert inspect_board(path).state == "current"
    assert cli("next")["board_upgrade"] is None


def _tamper(path: Path, sql: str, *params: object) -> None:
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(sql, params)
    conn.close()


@pytest.mark.parametrize(("case", "state"), [
    ("checksum", "checksum_mismatch"), ("newer", "newer"), ("gap", "broken"),
    ("foreign", "foreign"),
])
def test_damaged_or_foreign_boards_fail_and_are_never_opened_for_writing(
    tmp_path: Path, case: str, state: str
) -> None:
    state_dir = tmp_path / "state"
    if case == "foreign":
        state_dir.mkdir()
        path = state_dir / "blackboard.sqlite"
        _tamper(path, "CREATE TABLE notes (body TEXT)")
    else:
        path = _board(state_dir)
    if case == "checksum":
        _tamper(path, "UPDATE schema_migrations SET checksum = ? WHERE version = 3", "0" * 64)
    elif case == "newer":
        _tamper(path, "INSERT INTO schema_migrations VALUES (?, 'from_the_future', ?, ?)",
                LATEST + 1, "f" * 64, utc_now_iso())
    elif case == "gap":
        _tamper(path, "DELETE FROM schema_migrations WHERE version = 2")
    digest = _digest(path)
    cli = Cli(state_dir)
    data = cli("doctor")
    migrations = _check(data, "board.migrations")
    assert migrations["status"] == "fail" and migrations["board"]["state"] == state
    assert migrations["remediation"]
    code, payload = cli.raw("doctor", "--strict")
    assert code == 4 and payload["error"]["code"] == "verification_failed"
    code, payload = cli.raw("next")  # onboarding refuses to migrate or write it
    assert code == 4 and payload["error"]["details"]["board"]["state"] == state
    assert _digest(path) == digest


@pytest.mark.parametrize(("content", "state", "status"), [
    (b"", "uninitialized", "warn"),
    (b"definitely not a sqlite database " * 64, "broken", "fail"),
])
def test_empty_and_unreadable_files_are_classified(tmp_path: Path, content: bytes,
                                                   state: str, status: str) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    path = state_dir / "blackboard.sqlite"
    path.write_bytes(content)
    migrations = _check(Cli(state_dir)("doctor"), "board.migrations")
    assert (migrations["board"]["state"], migrations["status"]) == (state, status)
    assert path.read_bytes() == content


def test_current_board_passes_read_only(tmp_path: Path) -> None:
    path = _board(tmp_path / "state")
    digest, versions = _digest(path), _versions(path)
    data = Cli(tmp_path / "state")("doctor", "--strict")
    migrations = _check(data, "board.migrations")
    assert migrations["status"] == "pass" and migrations["board"]["state"] == "current"
    assert migrations["message"] == f"schema version {LATEST}/{LATEST}"
    assert _check(data, "board.integrity")["status"] == "pass"
    _unchanged(path, digest, versions)
