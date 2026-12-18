"""Numbered SQL migration runner backed by a ``schema_migrations`` table.

Migrations live in ``aitopsy/board/sql/NNN_name.sql`` and are applied in order,
each inside its own ``BEGIN IMMEDIATE`` transaction. Re-running is a no-op.
The applied version and checksum are re-read *inside* the writer transaction, so
two processes racing to migrate the same board converge: the loser observes the
winner's row and skips instead of failing on a duplicate ``ALTER TABLE``.
Statements are split with :func:`sqlite3.complete_statement` and executed one by
one, because ``executescript()`` would implicitly COMMIT the writer transaction.
Foreign keys are switched off around each script (``PRAGMA foreign_keys`` is a
no-op inside a transaction) so table rebuilds can drop/rename parents, and
``PRAGMA foreign_key_check`` must come back empty before the version commits.
Applied migrations are checksummed; an edited, already-applied migration is a
failed invariant rather than a silent schema drift.

A migration may also own one data step (:data:`STEPS`), which runs first inside the same
writer transaction, before its statements: it commits, rolls back or is skipped by a race
loser together with the migration. ``013`` records the whole-conversation holds an older
build's re-imports may require (:mod:`aitopsy.board.withdrawal_upgrade`).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from aitopsy.board import withdrawal_upgrade
from aitopsy.board.connection import connect, utc_now_iso
from aitopsy.errors import InvariantError

_NAME_RE = re.compile(r"^(?P<version>\d{3})_(?P<name>[a-z0-9_]+)\.sql$")
# Data steps by (version, name): a synthetic migration with another name never runs one.
STEPS: dict[tuple[int, str], Callable[[sqlite3.Connection], object]] = {
    (13, "withdrawal_upgrade_holds"): withdrawal_upgrade.record,
}

_BOOTSTRAP = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    checksum    TEXT NOT NULL,
    applied_at  TEXT NOT NULL
)
"""


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


def load_migrations() -> list[Migration]:
    """Discover packaged migrations sorted by version (gaps or duplicates are errors)."""
    sql_dir = resources.files("aitopsy.board").joinpath("sql")
    found: list[Migration] = []
    for entry in sql_dir.iterdir():
        match = _NAME_RE.match(entry.name)
        if match is None:
            continue
        found.append(
            Migration(int(match["version"]), match["name"], entry.read_text(encoding="utf-8"))
        )
    found.sort(key=lambda m: m.version)
    expected = list(range(1, len(found) + 1))
    if [m.version for m in found] != expected:
        raise InvariantError(
            "packaged migrations must be numbered contiguously from 001",
            details={"versions": [m.version for m in found]},
        )
    return found


def applied_versions(conn: sqlite3.Connection) -> dict[int, str]:
    conn.execute(_BOOTSTRAP)
    rows = conn.execute("SELECT version, checksum FROM schema_migrations ORDER BY version")
    return {int(row[0]): str(row[1]) for row in rows}


def migrate(conn: sqlite3.Connection, migrations: list[Migration] | None = None) -> list[int]:
    """Apply pending migrations; return the versions applied by this call."""
    pending_source = migrations if migrations is not None else load_migrations()
    done = applied_versions(conn)
    for migration in pending_source:
        recorded = done.get(migration.version)
        if recorded is not None and recorded != migration.checksum:
            raise InvariantError(
                f"migration {migration.version:03d}_{migration.name} changed after being applied",
                details={"version": migration.version},
            )

    applied: list[int] = []
    for migration in pending_source:
        if migration.version in done:
            continue
        if conn.in_transaction:
            raise InvariantError("migrate() must not run inside an open transaction")
        if _apply(conn, migration):
            applied.append(migration.version)
    conn.execute("PRAGMA foreign_keys = ON")
    return applied


def split_statements(sql: str) -> list[str]:
    """Split a migration script into individually complete SQL statements."""
    statements: list[str] = []
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    if _has_sql(buffer):
        raise InvariantError(
            "migration script ends with an incomplete SQL statement",
            details={"tail": buffer.strip()[:200]},
        )
    return [stmt for stmt in statements if _has_sql(stmt)]


def _has_sql(text: str) -> bool:
    for line in text.splitlines():
        body = line.split("--", 1)[0].strip()
        if body and body != ";":
            return True
    return False


def _apply(conn: sqlite3.Connection, migration: Migration) -> bool:
    """Run one migration atomically with FKs off; return False if a racer applied it."""
    label = f"{migration.version:03d}_{migration.name}"
    statements = split_statements(migration.sql)
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT checksum FROM schema_migrations WHERE version = ?", (migration.version,)
        ).fetchone()
        if row is not None:
            if str(row[0]) != migration.checksum:
                raise InvariantError(
                    f"migration {label} changed after being applied",
                    details={"version": migration.version},
                )
            conn.execute("ROLLBACK")
            return False
        step = STEPS.get((migration.version, migration.name))
        if step is not None:
            step(conn)  # before any statement of this migration, in its transaction
        for statement in statements:
            conn.execute(statement)
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise InvariantError(
                f"migration {label} broke foreign keys",
                details={"violations": [tuple(row) for row in violations[:20]]},
            )
        conn.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at) "
            "VALUES (?, ?, ?, ?)",
            (migration.version, migration.name, migration.checksum, utc_now_iso()),
        )
        conn.execute("COMMIT")
        return True
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def schema_version(conn: sqlite3.Connection) -> int:
    versions = applied_versions(conn)
    return max(versions) if versions else 0


def open_board(path: str | Path) -> sqlite3.Connection:
    """Connect and bring the schema fully up to date (idempotent)."""
    conn = connect(path)
    try:
        migrate(conn)
    except BaseException:
        conn.close()
        raise
    return conn


__all__ = [
    "STEPS",
    "Migration",
    "applied_versions",
    "load_migrations",
    "migrate",
    "open_board",
    "schema_version",
    "split_statements",
]
