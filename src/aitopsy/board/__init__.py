"""SQLite WAL blackboard: the single CLI-owned source of run state.

Agents and LLM workers never open this database directly; they go through the
``aitopsy`` CLI (``work claim`` / ``work submit`` / ``show``).
"""

from aitopsy.board.connection import connect, immediate, pragmas, transaction
from aitopsy.board.ledger import AccountingReport, accounting, assert_fully_accounted
from aitopsy.board.migrate import load_migrations, migrate, open_board, schema_version
from aitopsy.board.objects import ObjectStore, canonical_json, json_hash, sha256_hex

__all__ = [
    "AccountingReport",
    "ObjectStore",
    "accounting",
    "assert_fully_accounted",
    "canonical_json",
    "connect",
    "immediate",
    "json_hash",
    "load_migrations",
    "migrate",
    "open_board",
    "pragmas",
    "schema_version",
    "sha256_hex",
    "transaction",
]
