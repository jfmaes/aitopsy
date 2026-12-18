"""Shared fixtures: hermetic environment and a migrated blackboard with synthetic data."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in ("AITOPSY_STATE_DIR", "AITOPSY_CONFIG", "AITOPSY_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    for key in ("XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, str(tmp_path / "xdg" / key.lower()))
    # Native Windows uses the application data directories even with XDG set.
    # Keep one test's worker selection, cached answers and state out of the next.
    for key in ("APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))


@pytest.fixture()
def board(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    conn = open_board(tmp_path / "state" / "blackboard.sqlite")
    with immediate(conn):
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl_dir', 'READY', 'now')"
        )
        for conv, turns in (("c1", 120), ("c2", 10), ("c3", 0), ("c4", 10)):
            conn.execute(
                "INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
                "VALUES (?, 'st1', ?, ?)",
                (conv, conv, turns),
            )
    yield conn
    conn.close()


@pytest.fixture()
def run(board: sqlite3.Connection) -> str:
    ledger.create_run(board, "r1")
    ledger.freeze_run(board, "r1", [("c1", 120), ("c2", 10), ("c3", 0), ("c4", 10)])
    return "r1"


@pytest.fixture()
def require_symlinks(tmp_path: Path) -> None:
    """Only Windows accounts lacking CreateSymbolicLink privilege skip these cases."""
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to(tmp_path / "probe-target")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks permission to create symlinks")
        raise
    probe.unlink()
