"""``carry-withdrawals`` from an older board that re-imported a changed chat.

A board last migrated by 0.1.0 (schema 008/009) replaced a re-imported chat's events in
place and never moved a recorded turn range. Once such a chat holds more than one recorded
source revision, its withdrawn turn numbers may belong to an earlier version than today's
events, so the range is never anchored by today's hashes: the chat is withheld whole.
Boards with the 0.2.0 tables keep exact anchoring (their re-import moves ranges).

Every board is synthetic; canary text sits in columns the command must never read.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import carry_source as cs
from aitopsy.board import ledger
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.pipeline import carry_withdrawals as cw
from aitopsy.sources._util import conv_id_for

CANARY = "CANARY-revision-5b2e"
TEXTS = [f"turn {i} keeps the synthetic flag --keep-{i} in src/demo/mod{i}.py" for i in range(8)]
OPENING = "an opening question inserted ahead of every earlier turn"
OLD_STORE, NEW_STORE = "claude_code:aaaaaaaaaaaa", "claude_code:bbbbbbbbbbbb"
LEGACY = 9  # migrations 001-009: the 0.1.0 layout
CURRENT_TABLES = ("decision_outcomes", "outbox_successors", "map_unit_receipts",
                  "map_candidate_omissions", "map_turn_omissions")  # 010 and 012


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_board(path: Path, upto: int | None = None) -> sqlite3.Connection:
    conn = connect(path)
    migrations = load_migrations()
    migrate(conn, migrations[:upto] if upto else migrations)
    conn.execute("PRAGMA foreign_keys = OFF")  # synthetic rows skip unrelated parents
    return conn


def fresh_target(path: Path) -> sqlite3.Connection:
    conn = make_board(path)
    ledger.create_run(conn, "run_fresh")
    with immediate(conn):
        conn.execute("UPDATE runs SET status = 'FROZEN'")
        conn.execute("INSERT INTO work_packs (pack_id, run_id, kind, units_json, created_at, "
                     "updated_at) VALUES ('p1', 'run_fresh', 'map', '[]', 'now', 'now')")
    return conn


def add_chat(conn: sqlite3.Connection, native: str, texts: list[str], *,
             revision: str | None = None, store: str = OLD_STORE) -> str:
    """A conversation whose recorded events are ``texts`` at source ``revision``."""
    conv = conv_id_for("claude_code", native, store)
    conn.execute(
        "INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, status, "
        "discovered_at) VALUES (?, 'claude_code', ?, 'jsonl_dir', 'READY', 'now')",
        (store, f"/{CANARY}/root"))
    conn.execute(
        "INSERT INTO conversations (conv_id, store_id, snapshot_id, native_id, title, "
        "project_key, turn_count, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (conv, store, revision, native, CANARY, CANARY, len(texts), json.dumps({"c": CANARY})))
    for i, text in enumerate(texts):
        conn.execute(
            "INSERT INTO events (event_id, conv_id, turn_index, author_kind, text_hash) "
            "VALUES (?, ?, ?, 'human_typed', ?)", (f"{conv}-{i}", conv, i, h(text)))
    return conv


def froze(conn: sqlite3.Connection, run: str, conv: str, revision: str | None, *,
          pin: bool = True, segments: int = 1) -> None:
    """What a 0.1.0 ``plan-run`` records when it freezes ``conv`` at source ``revision``."""
    conn.execute("INSERT OR IGNORE INTO runs (run_id, status, created_at) "
                 "VALUES (?, 'COMPLETED', 'now')", (run,))
    conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, "
                 "updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, ?, 'now')",
                 (run, conv, 50 * max(segments, 1), segments))
    for i in range(segments):
        conn.execute(
            "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, "
            "state, updated_at, pinned_project, source_rev) "
            "VALUES (?, ?, ?, ?, ?, 'MAPPED_SIGNAL', 'now', ?, ?)",
            (run, conv, i, 50 * i, 50 * i + 50, CANARY, revision))
    if pin and revision is not None:
        conn.execute(
            "INSERT INTO run_evidence_pins (run_id, conv_id, pin_hash, source_revision, "
            "project_key, privacy_lane, turn_count) VALUES (?, ?, ?, ?, ?, 'local_only', 8)",
            (run, conv, h(f"{run}/{conv}/{revision}"), revision, CANARY))


def block(conn: sqlite3.Connection, conv: str, start: int = -1, end: int = -1) -> None:
    conn.execute(
        "INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, cohort, reason, "
        "suppressed_at) VALUES (?, ?, ?, ?, 'PROJECT_STOPPED', 'now')",
        (conv, start, end, CANARY))


def ref(conv: str, start: int, end: int | None = None) -> str:
    return f"{conv}:{start}-{start if end is None else end}#0-4@0a1b2c3d"


def tomb_decision(conn: sqlite3.Connection, decision: str, refs: list[str]) -> None:
    conn.execute(
        "INSERT INTO decision_records (decision_id, project_key, statement, span_refs_json, "
        "created_at) VALUES (?, ?, ?, ?, 'now')", (decision, CANARY, CANARY, json.dumps(refs)))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, evidence_digest, suppressed_at) "
        "VALUES (?, 'decision', ?, ?, 'BIO_CORRECTION', 'ACTIVE', NULL, 'now')",
        (CANARY, decision, CANARY))


def tomb_artifact(conn: sqlite3.Connection, artifact: str, refs: list[str]) -> None:
    conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "created_at, updated_at) VALUES (?, 'memory_map', ?, ?, 'local_only', 'RETRACTED', "
        "'now', 'now')", (artifact, CANARY, h(CANARY)))
    for one in refs:
        conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, role, verified) "
                     "VALUES (?, ?, 'pullback', 1)", (artifact, one))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, artifact_version, body_hash, evidence_hash, suppressed_at) "
        "VALUES (?, 'artifact', ?, ?, 'TIER0_COMPLIANCE', 'VERIFIED', 1, ?, ?, 'now')",
        (CANARY, artifact, CANARY, h(CANARY), h(artifact)))


def boards(tmp_path: Path, upto: int | None = LEGACY) -> tuple[sqlite3.Connection,
                                                               sqlite3.Connection]:
    old = make_board(tmp_path / "old" / "blackboard.sqlite", upto)
    new = fresh_target(tmp_path / "new" / "blackboard.sqlite")
    return old, new


def carry(tmp_path: Path, *, write: bool = False) -> dict[str, Any]:
    source = cs.read_source(tmp_path / "old")
    board = tmp_path / "new" / "blackboard.sqlite"
    return cw.commit(source, board) if write else cw.preview(source, board)


def rows(tmp_path: Path) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{tmp_path / 'new' / 'blackboard.sqlite'}?mode=ro&immutable=1",
                           uri=True)
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT c.native_id, e.turn_start, e.turn_end, e.cohort FROM evidence_suppressions e "
            "JOIN conversations c ON c.conv_id = e.conv_id ORDER BY 1, 2, 3, 4")]
    finally:
        conn.close()


def shifted_chat(old: sqlite3.Connection, native: str = "s-shift") -> str:
    """0.1.0 froze the chat at snap-1, the owner withdrew turn 2, a new transcript inserted
    an opening turn and 0.1.0 re-imported it at snap-2 without moving the range."""
    conv = add_chat(old, native, [OPENING, *TEXTS], revision="snap-2")
    froze(old, "run_1", conv, "snap-1")
    froze(old, "run_2", conv, "snap-2")
    block(old, conv, 2, 2)
    return conv


# -- the defect ----------------------------------------------------------------------------
def test_reimported_legacy_range_withholds_the_chat_not_a_shifted_turn(tmp_path: Path) -> None:
    old, new = boards(tmp_path)
    with immediate(old), immediate(new):
        conv = shifted_chat(old)
        add_chat(new, "s-shift", [OPENING, *TEXTS], store=NEW_STORE)
    old.close()
    new.close()
    source = cs.read_source(tmp_path / "old")
    assert source.revised == {conv} and conv not in source.turns  # today's hashes unused
    out = carry(tmp_path, write=True)
    assert out["matched"]["ranges"] == 1 and out["matched"]["ranges_exact"] == 0
    assert out["matched"]["ranges_withheld"] == out["matched"]["ranges_unanchored"] == 1
    assert out["target"]["conservative_blocks"] == 1 and out["target"]["range_blocks"] == 0
    assert rows(tmp_path) == [("s-shift", -1, -1, cw.CONSERVATIVE_COHORT)]
    assert carry(tmp_path)["target"]["additions"] == 0


def test_single_revision_legacy_ranges_keep_their_neighbours(tmp_path: Path) -> None:
    old, new = boards(tmp_path)
    with immediate(old), immediate(new):
        same = add_chat(old, "s-same", TEXTS, revision="snap-1")
        froze(old, "run_1", same, "snap-1")
        froze(old, "run_2", same, "snap-1")  # an unchanged rescan reuses the revision
        block(old, same, 2, 2)
        # A run that observed the chat as unparseable stamps no revision: not a second one.
        quiet = add_chat(old, "s-quiet", TEXTS, revision="snap-1")
        froze(old, "run_1", quiet, "snap-1")
        froze(old, "run_2", quiet, None, pin=False)
        block(old, quiet, 1, 1)
        add_chat(new, "s-same", [OPENING, *TEXTS], store=NEW_STORE)
        add_chat(new, "s-quiet", TEXTS, store=NEW_STORE)
    old.close()
    new.close()
    assert cs.read_source(tmp_path / "old").revised == set()
    out = carry(tmp_path, write=True)
    assert out["matched"]["ranges_exact"] == 2 and out["matched"]["ranges_moved"] == 1
    assert out["target"]["conservative_blocks"] == 0
    assert rows(tmp_path) == [("s-quiet", 1, 1, cw.COHORT), ("s-same", 3, 3, cw.COHORT)]


HISTORIES: dict[str, tuple[str | None, list[tuple[str, str, bool, int]]]] = {
    # current revision, then (run, revision, pinned, segments) per frozen run
    "pins_only": ("snap-2", [("run_1", "snap-1", True, 0), ("run_2", "snap-2", True, 0)]),
    "segments_only": ("snap-2", [("run_1", "snap-1", False, 1), ("run_2", "snap-2", False, 2)]),
    "after_last_run": ("snap-2", [("run_1", "snap-1", True, 1)]),
    "no_current_revision": (None, [("run_1", "snap-1", True, 1)]),
    "reverted": ("snap-1", [("run_1", "snap-1", True, 1), ("run_2", "snap-2", True, 1),
                            ("run_3", "snap-1", True, 1)]),
}


@pytest.mark.parametrize("history", sorted(HISTORIES))
def test_any_other_recorded_revision_puts_a_legacy_range_in_doubt(tmp_path: Path,
                                                                  history: str) -> None:
    current, runs = HISTORIES[history]
    old, new = boards(tmp_path)
    with immediate(old), immediate(new):
        conv = add_chat(old, "s-doubt", TEXTS, revision=current)
        for run, revision, pinned, segments in runs:
            froze(old, run, conv, revision, pin=pinned, segments=segments)
        block(old, conv, 4, 5)
        add_chat(new, "s-doubt", TEXTS, store=NEW_STORE)
    old.close()
    new.close()
    assert cs.read_source(tmp_path / "old").revised == {conv}
    assert carry(tmp_path, write=True)["target"]["conservative_blocks"] == 1
    assert rows(tmp_path) == [("s-doubt", -1, -1, cw.CONSERVATIVE_COHORT)]


def test_schema_008_board_is_read_like_0_1_0(tmp_path: Path) -> None:
    old, new = boards(tmp_path, upto=8)
    with immediate(old), immediate(new):
        shifted_chat(old)
        same = add_chat(old, "s-same", TEXTS, revision="snap-1")
        froze(old, "run_1", same, "snap-1")
        block(old, same, 2, 2)
        add_chat(new, "s-shift", [OPENING, *TEXTS], store=NEW_STORE)
        add_chat(new, "s-same", TEXTS, store=NEW_STORE)
    old.close()
    new.close()
    carry(tmp_path, write=True)
    assert rows(tmp_path) == [("s-same", 2, 2, cw.COHORT),
                              ("s-shift", -1, -1, cw.CONSERVATIVE_COHORT)]


# -- tombstones, whole blocks and unrelated chats --------------------------------------------
def test_tombstones_whole_blocks_and_unrelated_chats_on_a_legacy_board(tmp_path: Path) -> None:
    old, new = boards(tmp_path)
    with immediate(old), immediate(new):
        revised = add_chat(old, "s-revised", [OPENING, *TEXTS], revision="snap-2")
        froze(old, "run_1", revised, "snap-1")
        froze(old, "run_2", revised, "snap-2")
        tomb_decision(old, "dr_1", [ref(revised, 5)])
        whole = add_chat(old, "s-whole", TEXTS, revision="snap-2")
        froze(old, "run_1", whole, "snap-1")
        froze(old, "run_2", whole, "snap-2")
        block(old, whole)
        steady = add_chat(old, "s-steady", TEXTS, revision="snap-1")
        froze(old, "run_1", steady, "snap-1")
        tomb_artifact(old, "ar_mm_1", [ref(steady, 3)])
        unrelated = add_chat(old, "s-unrelated", TEXTS, revision="snap-2")
        froze(old, "run_1", unrelated, "snap-1")
        froze(old, "run_2", unrelated, "snap-2")
        for native, texts in (("s-revised", [OPENING, *TEXTS]), ("s-whole", TEXTS),
                              ("s-steady", TEXTS), ("s-unrelated", TEXTS)):
            add_chat(new, native, texts, store=NEW_STORE)
    old.close()
    new.close()
    source = cs.read_source(tmp_path / "old")
    assert source.revised == {revised}  # only chats with a withdrawn range are examined
    out = carry(tmp_path, write=True)
    assert out["source"]["tombstone_refs"] == 2 and out["matched"]["tombstones"] == 2
    assert out["matched"]["ranges_exact"] == 1 and out["matched"]["ranges_withheld"] == 1
    assert out["target"]["whole_blocks"] == 1 and out["target"]["conservative_blocks"] == 1
    assert rows(tmp_path) == [("s-revised", -1, -1, cw.CONSERVATIVE_COHORT),
                              ("s-steady", 3, 3, cw.COHORT), ("s-whole", -1, -1, cw.COHORT)]


# -- boards with the 0.2.0 tables -------------------------------------------------------------
def test_current_board_keeps_exact_ranges_after_an_ordinary_append(tmp_path: Path) -> None:
    old, new = boards(tmp_path, upto=None)
    appended = [*TEXTS, "an appended follow-up about the release notes"]
    with immediate(old), immediate(new):
        conv = add_chat(old, "s-append", appended, revision="snap-2")
        froze(old, "run_1", conv, "snap-1")
        froze(old, "run_2", conv, "snap-2")
        block(old, conv, 2, 2)
        tomb_decision(old, "dr_1", [ref(conv, 5)])
        add_chat(new, "s-append", appended, store=NEW_STORE)
    old.close()
    new.close()
    assert cs.read_source(tmp_path / "old").revised == set()
    out = carry(tmp_path, write=True)
    assert out["target"]["conservative_blocks"] == 0 and out["matched"]["ranges_exact"] == 2
    assert rows(tmp_path) == [("s-append", 2, 2, cw.COHORT), ("s-append", 5, 5, cw.COHORT)]


@pytest.mark.parametrize("table", CURRENT_TABLES)
@pytest.mark.parametrize("change", ["missing", "view"])
def test_a_board_without_every_current_table_is_read_as_legacy(tmp_path: Path, table: str,
                                                               change: str) -> None:
    old, new = boards(tmp_path, upto=None)
    with immediate(old), immediate(new):
        shifted_chat(old)
        add_chat(new, "s-shift", [OPENING, *TEXTS], store=NEW_STORE)
        old.execute(f'DROP TABLE "{table}"')
        if change == "view":  # never trusted in place of the table
            old.execute(f'CREATE VIEW "{table}" AS SELECT 1 AS run_id')
    old.close()
    new.close()
    carry(tmp_path, write=True)
    assert rows(tmp_path) == [("s-shift", -1, -1, cw.CONSERVATIVE_COHORT)]


# -- unreadable or failing revision history --------------------------------------------------
UNREADABLE = {
    "pins_view": "DROP TABLE run_evidence_pins; CREATE VIEW run_evidence_pins AS SELECT "
                 "conv_id, snapshot_id AS source_revision FROM conversations",
    "segments_view": "DROP TABLE segment_ledger; CREATE VIEW segment_ledger AS SELECT "
                     "conv_id, snapshot_id AS source_rev FROM conversations",
    "no_pins": "DROP TABLE run_evidence_pins",
    "no_source_rev": "DROP TABLE segment_ledger; CREATE TABLE segment_ledger (run_id, conv_id, "
                     "segment_idx, turn_start, turn_end, state, updated_at)",
    "no_snapshot_id": "CREATE TABLE conv_copy AS SELECT conv_id, store_id, native_id, title "
                      "FROM conversations; DROP TABLE conversations; ALTER TABLE conv_copy "
                      "RENAME TO conversations",
}


@pytest.mark.parametrize("case", sorted(UNREADABLE))
def test_unreadable_revision_history_withholds_ranged_chats(
    tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, new = boards(tmp_path)
    with immediate(old), immediate(new):
        steady = add_chat(old, "s-steady", TEXTS, revision="snap-1")
        froze(old, "run_1", steady, "snap-1")  # one revision: exact if it could be read
        block(old, steady, 2, 2)
        whole = add_chat(old, "s-whole", TEXTS, revision="snap-1")
        block(old, whole)
        add_chat(new, "s-steady", TEXTS, store=NEW_STORE)
        add_chat(new, "s-whole", TEXTS, store=NEW_STORE)
    old.executescript(UNREADABLE[case])
    old.close()
    new.close()
    seen = _trace(monkeypatch)
    source = cs.read_source(tmp_path / "old")
    assert source.revised == {steady}
    if case.endswith("_view"):  # a view is never read in place of the table
        table = case.removesuffix("_view").replace("pins", "run_evidence_pins").replace(
            "segments", "segment_ledger")
        assert not [s for s in seen if f"FROM {table}" in s], seen
    out = carry(tmp_path, write=True)
    assert out["target"]["whole_blocks"] == 1 and out["target"]["conservative_blocks"] == 1
    assert rows(tmp_path) == [("s-steady", -1, -1, cw.CONSERVATIVE_COHORT),
                              ("s-whole", -1, -1, cw.COHORT)]


@pytest.mark.parametrize("name", ["pin_revisions", "segment_revisions"])
def test_a_failing_revision_query_is_never_ignored(tmp_path: Path, name: str,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = boards(tmp_path)
    with immediate(old):
        shifted_chat(old)
    old.close()
    new.close()
    broken = cs.SOURCE_SQL[name].replace(" IS NOT c.snapshot_id", " IS NOT c.no_such_column")
    assert broken != cs.SOURCE_SQL[name]
    monkeypatch.setitem(cs.SOURCE_SQL, name, broken)
    with pytest.raises(cs.CarryError) as err:
        cs.read_source(tmp_path / "old")
    assert err.value.code == "carry_source_unreadable" and err.value.details == {}


def test_revision_reads_cover_every_json_batch(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "BATCH", 2)
    old, new = boards(tmp_path)
    expected = set()
    with immediate(old):
        for i in range(5):
            expected.add(shifted_chat(old, f"s-shift-{i}"))
        for i in range(3):
            same = add_chat(old, f"s-same-{i}", TEXTS, revision="snap-1")
            froze(old, "run_1", same, "snap-1")
            block(old, same, 1, 1)
    old.close()
    new.close()
    assert cs.read_source(tmp_path / "old").revised == expected


# -- the read contract ------------------------------------------------------------------------
def _trace(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real_connect = sqlite3.connect

    def traced(target: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(target, *args, **kwargs)
        if "/old/" in str(target).replace("\\", "/"):
            assert str(target).endswith("?" + cs.SOURCE_URI_FLAGS) and kwargs.get("uri")
            conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(cs.sqlite3, "connect", traced)
    return seen


@pytest.mark.parametrize("upto", [LEGACY, None])
def test_revision_reads_stay_on_the_allowlist_and_return_ids_only(
    tmp_path: Path, upto: int | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, new = boards(tmp_path, upto=upto)
    with immediate(old), immediate(new):
        shifted_chat(old)
        same = add_chat(old, "s-same", TEXTS, revision="snap-1")
        froze(old, "run_1", same, "snap-1")
        block(old, same, 2, 2)
        add_chat(new, "s-shift", [OPENING, *TEXTS], store=NEW_STORE)
        add_chat(new, "s-same", TEXTS, store=NEW_STORE)
    old.close()
    new.close()
    seen = _trace(monkeypatch)
    out = carry(tmp_path)
    assert seen
    allowed = [s.split("?")[0] for s in cs.SOURCE_SQL.values()] + list(cs.SOURCE_PRAGMAS)
    allowed.append("-- PRAGMA table_info=")  # the nested body of pragma_table_info()
    for statement in seen:
        flat = " ".join(statement.split())
        assert any(flat.startswith(" ".join(p.split())) for p in allowed), statement
        for column in ("pin_hash", "run_id", "project_key", "privacy_lane", "turn_count",
                       "pinned_project", "title", "metadata_json", "cohort", "suppressed_at",
                       "created_at", "updated_at", "root_path", "locator"):
            assert column not in flat.split(" FROM ")[0], statement
    revision_reads = [s for s in seen for name in ("pin_revisions", "segment_revisions")
                      if " ".join(s.split()).startswith(
                          " ".join(cs.SOURCE_SQL[name].split("?")[0].split()))]
    assert len(revision_reads) == (2 if upto == LEGACY else 0)
    text = json.dumps(out)
    for secret in (CANARY, "snap-", "s-shift", "s-same", "claude_code", "run_1"):
        assert secret not in text, secret
