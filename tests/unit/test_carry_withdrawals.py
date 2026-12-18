"""``carry-withdrawals`` engine: sealed older reads, strict identity links, exact anchors.

Every board here is synthetic. Older boards are built at real schema versions (009 is the
0.1.0 layout) and seeded with canary text in columns the command must never read.
"""

from __future__ import annotations

import hashlib
import json
import os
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

CANARY = "CANARY-carry-7d1f"
posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits and links")


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_board(path: Path, upto: int | None = None) -> sqlite3.Connection:
    conn = connect(path)
    migrations = load_migrations()
    migrate(conn, migrations[:upto] if upto else migrations)
    conn.execute("PRAGMA foreign_keys = OFF")  # synthetic rows skip unrelated parents
    return conn


def add_chat(conn: sqlite3.Connection, store: str, adapter: str, native: str,
             texts: list[str]) -> str:
    conv = conv_id_for(adapter, native, store)
    conn.execute(
        "INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, status, "
        "discovered_at) VALUES (?, ?, ?, 'jsonl_dir', 'READY', 'now')",
        (store, adapter, f"/{CANARY}/root"))
    conn.execute(
        "INSERT INTO conversations (conv_id, store_id, native_id, title, project_key, "
        "turn_count, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (conv, store, native, CANARY, CANARY, len(texts), json.dumps({"c": CANARY})))
    for i, text in enumerate(texts):
        conn.execute(
            "INSERT INTO events (event_id, conv_id, turn_index, author_kind, text_hash) "
            "VALUES (?, ?, ?, 'human_typed', ?)", (f"{conv}-{i}", conv, i, h(text)))
    return conv


def block(conn: sqlite3.Connection, conv: str, start: int = -1, end: int = -1,
          reason: str = "OPERATOR_RETRACT") -> None:
    conn.execute(
        "INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, cohort, reason, "
        "suppressed_at) VALUES (?, ?, ?, ?, ?, 'now')", (conv, start, end, CANARY, reason))


def tomb_decision(conn: sqlite3.Connection, decision: str, refs: list[Any] | str,
                  digest: str | None = None) -> None:
    raw = refs if isinstance(refs, str) else json.dumps(refs)
    conn.execute(
        "INSERT OR IGNORE INTO decision_records (decision_id, project_key, statement, "
        "span_refs_json, created_at) VALUES (?, ?, ?, ?, 'now')",
        (decision, CANARY, CANARY, raw))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, evidence_digest, suppressed_at) "
        "VALUES (?, 'decision', ?, ?, 'BIO_CORRECTION', 'ACTIVE', ?, 'now')",
        (CANARY, decision, CANARY, digest))


def tomb_artifact(conn: sqlite3.Connection, artifact: str, refs: list[str]) -> None:
    conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "created_at, updated_at) VALUES (?, 'knowledge_doc', ?, ?, 'local_only', "
        "'RETRACTED', 'now', 'now')", (artifact, CANARY, h(CANARY)))
    for ref in refs:
        conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, role, verified) "
                     "VALUES (?, ?, 'pullback', 1)", (artifact, ref))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, artifact_version, body_hash, evidence_hash, suppressed_at) "
        "VALUES (?, 'artifact', ?, ?, 'TIER0_COMPLIANCE', 'VERIFIED', 1, ?, ?, 'now')",
        (CANARY, artifact, CANARY, h(CANARY), h(artifact)))


def ref(conv: str, start: int, end: int | None = None) -> str:
    return f"{conv}:{start}-{start if end is None else end}#0-4@0a1b2c3d"


def fresh_target(path: Path) -> sqlite3.Connection:
    conn = make_board(path)
    ledger.create_run(conn, "run_fresh")
    with immediate(conn):
        conn.execute("UPDATE runs SET status = 'FROZEN'")
        conn.execute("INSERT INTO work_packs (pack_id, run_id, kind, units_json, created_at, "
                     "updated_at) VALUES ('p1', 'run_fresh', 'map', '[]', 'now', 'now')")
    return conn


TEXTS = [f"turn {i} of the synthetic chat about flag --opt-{i}" for i in range(8)]


def pair(tmp_path: Path, *, upto: int | None = 9) -> tuple[sqlite3.Connection,
                                                            sqlite3.Connection]:
    old = make_board(tmp_path / "old" / "blackboard.sqlite", upto)
    new = fresh_target(tmp_path / "new" / "blackboard.sqlite")
    return old, new


def carry(tmp_path: Path, *, write: bool = False) -> dict[str, Any]:
    source = cs.read_source(tmp_path / "old")
    board = tmp_path / "new" / "blackboard.sqlite"
    return cw.commit(source, board) if write else cw.preview(source, board)


def rows(tmp_path: Path) -> list[tuple[str, int, int, str]]:
    conn = sqlite3.connect(f"file:{tmp_path / 'new' / 'blackboard.sqlite'}?mode=ro&immutable=1",
                           uri=True)
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT c.native_id, e.turn_start, e.turn_end, e.cohort FROM evidence_suppressions e "
            "JOIN conversations c ON c.conv_id = e.conv_id ORDER BY 1, 2, 3, 4")]
    finally:
        conn.close()


# -- exact anchoring ------------------------------------------------------------------
def _anchor(old: list[str], new: list[str], start: int, end: int) -> Any:
    positions: dict[str, list[int]] = {}
    for i, digest in enumerate(new):
        positions.setdefault(digest, []).append(i)
    return cw.anchor(dict(enumerate(old)), new, positions, start, end)


def test_anchor_prefers_index_then_unique_text_then_context() -> None:
    old = ["a", "b", "w", "c", "d"]
    assert _anchor(old, old, 2, 2) == [(2, 2)]  # same position
    assert _anchor(old, ["x", *old], 2, 3) == [(3, 4)]  # moved exact text
    # Same words later in the same chat: the indexed copy is the withdrawn one.
    assert _anchor(old, [*old, "w"], 2, 2) == [(2, 2)]
    # Shifted and repeated: the unique exact context picks the right copy.
    assert _anchor(old, ["x", "a", "b", "w", "c", "d", "y", "w"], 2, 2) == [(3, 3)]
    # One-sided context still disambiguates when the other neighbour changed.
    assert _anchor(old, ["x", "b", "w", "c", "q", "w", "z"], 2, 2) == [(2, 2)]
    assert _anchor(old, ["x", "a", "q", "w", "c", "w", "e"], 2, 2) == [(3, 3)]
    # No unique context anywhere: every exact copy is blocked, never a guess.
    assert _anchor(["w"], ["x", "w", "y", "w"], 0, 0) == [(1, 1), (3, 3)]
    # Edited, split or resegmented turn: nothing exact -> the caller withholds the chat.
    assert _anchor(old, ["a", "b", "w2", "c", "d"], 2, 2) is None
    assert _anchor(old, ["a", "b", "w"], 2, 3) is None
    assert cw.anchor({0: "a", 2: "c"}, ["a", "b", "c"], {"a": [0], "b": [1], "c": [2]},
                     1, 1) is None  # an older turn without a hash cannot be anchored


@pytest.mark.parametrize(("adapter", "before", "after"), [
    ("codex", "", "thread:"), ("codex", "", "history:"), ("codex", "history:", ""),
    ("codex", "thread:", "history:"), ("claude_code", "history:", ""),
    ("claude_code", "", "history:"),
])
def test_native_session_withdrawal_survives_a_change_of_view(
    tmp_path: Path, adapter: str, before: str, after: str,
) -> None:
    uid = "8f861f5c-c9f3-46d4-b99b-59539fe10ecb"
    old, new = pair(tmp_path)
    with immediate(old), immediate(new):
        block(old, add_chat(old, "previous", adapter, before + uid, TEXTS))
        add_chat(new, "current", adapter, after + uid, TEXTS[1:])
        add_chat(new, "other", "chatgpt_export", after + uid, TEXTS)
        add_chat(new, "another", adapter, after + uid + "a", TEXTS)
        add_chat(new, "child", adapter, uid + "/child", TEXTS)
    old.close()
    new.close()
    assert carry(tmp_path)["matched"]["whole_blocks"] == 1
    assert carry(tmp_path, write=True)["target"]["added"] == 1
    assert rows(tmp_path) == [(after + uid, -1, -1, cw.COHORT)]
    assert carry(tmp_path)["target"]["additions"] == 0


def test_native_views_keep_only_exact_ranges_when_they_can_be_anchored(tmp_path: Path) -> None:
    uid = "47f5ef15-f4d7-4e8d-a06e-d95dce52e367"
    old, new = pair(tmp_path)
    with immediate(old), immediate(new):
        source = add_chat(old, "one", "codex", uid, TEXTS)
        block(old, source, 2, 2)
        add_chat(new, "two", "codex", "history:" + uid, TEXTS[1:])
        add_chat(new, "three", "codex", uid, TEXTS)
        add_chat(new, "four", "codex", "thread:" + uid, ["Title only"])
        block(old, add_chat(old, "five", "codex", "not-an-id", TEXTS))
        add_chat(new, "six", "codex", "history:not-an-id", TEXTS)
    old.close()
    new.close()
    output = carry(tmp_path, write=True)
    assert output["ambiguous"]["conversations"] == 1
    assert output["absent"]["conversations"] == 1
    assert set(rows(tmp_path)) == {
        (uid, 2, 2, cw.COHORT), ("history:" + uid, 1, 1, cw.COHORT),
        ("thread:" + uid, -1, -1, cw.CONSERVATIVE_COHORT),
    }


def test_full_plan_can_match_a_chat_joined_under_another_source(tmp_path: Path) -> None:
    old, new = pair(tmp_path)
    with immediate(old), immediate(new):
        source = add_chat(old, "one", "codex", "subsession", TEXTS)
        block(old, source)
        primary = add_chat(new, "two", "t3_code", "joined", TEXTS)
        new.execute("UPDATE conversations SET metadata_json=? WHERE conv_id=?",
                    (json.dumps({"source_conv_ids": [source, primary]}), primary))
        add_chat(new, "three", "t3_code", "unrelated", TEXTS)
    old.close()
    new.close()
    assert carry(tmp_path, write=True)["target"]["added"] == 1
    assert rows(tmp_path) == [("joined", -1, -1, cw.COHORT)]


def test_identity_keys_are_strict() -> None:
    keys = cs.identity_keys("sess-1~0123456789ab~fedcba987654", "claude_code", "f" * 64,
                            [("codex", "e" * 64)])
    assert keys == {"cid\x00sess-1~0123456789ab~fedcba987654", "sid\x00sess-1",
                    f"nat\x00claude_code\x00{'f' * 64}", f"nat\x00codex\x00{'e' * 64}"}
    assert cs.identity_keys("raw~branch") == {"cid\x00raw~branch", "sid\x00raw~branch"}
    assert cs.identity_keys("~0123456789ab") == {"cid\x00~0123456789ab",
                                                 "sid\x00~0123456789ab"}


# -- reads of the older board -----------------------------------------------------------
def _seed_pair(tmp_path: Path, *, upto: int | None = 9) -> dict[str, str]:
    old, new = pair(tmp_path, upto=upto)
    with immediate(old), immediate(new):
        whole_old = add_chat(old, "claude_code:aaaaaaaaaaaa", "claude_code", "s-whole", TEXTS)
        whole_new = add_chat(new, "claude_code:bbbbbbbbbbbb", "claude_code", "s-whole", TEXTS)
        moved_old = add_chat(old, "claude_code:aaaaaaaaaaaa", "claude_code", "s-moved", TEXTS)
        add_chat(new, "claude_code:bbbbbbbbbbbb", "claude_code", "s-moved", ["new", *TEXTS])
        dec_old = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-dec", TEXTS)
        add_chat(new, "codex:bbbbbbbbbbbb", "codex", "s-dec", TEXTS)
        gone = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-gone", TEXTS)
        add_chat(new, "codex:bbbbbbbbbbbb", "codex", "s-unrelated", TEXTS)  # same words
        block(old, whole_old)
        block(old, moved_old, 2, 3)
        block(old, gone)
        tomb_decision(old, "dr_1", [ref(dec_old, 5)])
        tomb_artifact(old, "ar_mm_1", [ref(moved_old, 6)])
    old.close()
    new.close()
    return {"whole_old": whole_old, "whole_new": whole_new}


def test_reader_runs_only_allowlisted_sql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                          ) -> None:
    _seed_pair(tmp_path)
    seen: list[str] = []
    real_connect = sqlite3.connect

    def traced(target: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(target, *args, **kwargs)
        if f"{tmp_path / 'old'}" in str(target) or "/old/" in str(target):
            assert str(target).endswith("?" + cs.SOURCE_URI_FLAGS) and kwargs.get("uri")
            conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(cs.sqlite3, "connect", traced)
    out = carry(tmp_path)
    assert seen, "the older board was not traced"
    allowed = [s.split("?")[0] for s in cs.SOURCE_SQL.values()] + list(cs.SOURCE_PRAGMAS)
    # SQLite traces the body of the pragma_table_info() function as a nested statement.
    # Any other nested statement (a view or trigger body) would fail below.
    allowed.append("-- PRAGMA table_info=")
    for statement in seen:
        assert any(" ".join(statement.split()).startswith(" ".join(p.split()))
                   for p in allowed), statement
        for column in ("statement", "title", "body", "payload", "cohort", "metadata_json",
                       "root_path", "project_key", "locator", "claim", "quote", "intent"):
            assert column not in statement.split(" FROM ")[0], statement
    text = json.dumps(out)
    for secret in (CANARY, "s-whole", "claude_code-", "codex-", "claude_code:", "dr_1",
                   "ar_mm_1", "OPERATOR_RETRACT", str(tmp_path)):
        assert secret not in text, secret


def test_reader_is_sealed_and_creates_nothing(tmp_path: Path) -> None:
    _seed_pair(tmp_path)
    before = sorted(p.name for p in (tmp_path / "old").iterdir())
    sealed = cs.SealedBoard.open(tmp_path / "old" / "blackboard.sqlite", role="source")
    try:
        assert sealed.conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.Error):
            sealed.conn.execute("CREATE TABLE intruder (x)")
        data = cs.read_withdrawals(sealed)
        assert sorted(p.name for p in (tmp_path / "old").iterdir()) == before
    finally:
        sealed.close()
    assert len(data.blocks) == 3 and len(data.tombstones) == 2 and len(data.refs) == 2
    assert sorted(p.name for p in (tmp_path / "old").iterdir()) == before


def test_preview_commit_and_noop_second_preview(tmp_path: Path) -> None:
    _seed_pair(tmp_path)
    old_bytes = (tmp_path / "old" / "blackboard.sqlite").read_bytes()
    new_bytes = (tmp_path / "new" / "blackboard.sqlite").read_bytes()
    first = carry(tmp_path)
    assert (tmp_path / "new" / "blackboard.sqlite").read_bytes() == new_bytes
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == ["blackboard.sqlite"]
    assert first["dry_run"] and not first["commit"] and first["target"]["added"] == 0
    assert first["source"] == {
        "evidence_blocks": 3, "whole_blocks": 2, "range_blocks": 1, "tombstones": 2,
        "decision_tombstones": 1, "artifact_tombstones": 1, "map_tombstones": 1,
        "tombstone_refs": 2, "conversations": 4}
    assert first["matched"] == {
        "conversations": 3, "whole_blocks": 1, "ranges": 3, "ranges_exact": 3,
        "ranges_moved": 2, "ranges_repeated": 0, "ranges_withheld": 0,
        "ranges_unanchored": 0, "tombstones": 2}
    assert first["absent"] == {"conversations": 1, "whole_blocks": 1, "ranges": 0,
                               "tombstones": 0}
    assert first["target"] == {"conversations": 3, "whole_blocks": 1, "range_blocks": 3,
                               "conservative_blocks": 0, "planned": 4, "existing": 0,
                               "additions": 4, "added": 0}
    assert first["review"] == 1 and first["next"] == cw.NEXT_PREVIEW
    done = carry(tmp_path, write=True)
    assert done["commit"] and done["target"]["added"] == 4 and done["next"] == cw.NEXT_COMMIT
    assert rows(tmp_path) == [("s-dec", 5, 5, cw.COHORT), ("s-moved", 3, 4, cw.COHORT),
                              ("s-moved", 7, 7, cw.COHORT), ("s-whole", -1, -1, cw.COHORT)]
    again = carry(tmp_path)
    assert again["target"]["additions"] == 0 and again["target"]["existing"] == 4
    assert again["next"] == cw.NEXT_NOOP
    assert carry(tmp_path, write=True)["target"]["added"] == 0  # idempotent
    assert (tmp_path / "old" / "blackboard.sqlite").read_bytes() == old_bytes


def test_schema_contract_matches_the_engine() -> None:
    root = Path(__file__).resolve().parents[2]
    defs = json.loads((root / "schemas" / "v1" / "cli.json").read_text("utf-8"))["$defs"]
    data = defs["carryWithdrawals"]
    assert data["properties"]["schema"]["const"] == cw.SCHEMA
    assert set(data["required"]) == {"schema", "dry_run", "commit", "review", "next",
                                     *cw.COUNTERS}
    for group, names in cw.COUNTERS.items():
        assert tuple(data["properties"][group]["required"]) == names, group
        assert set(data["properties"][group]["properties"]) == set(names), group
    assert tuple(data["properties"]["next"]["enum"]) == cw.NEXT_TEXTS
    assert tuple(defs["carryWithdrawalsError"]["enum"]) == cs.ERROR_CODES
    assert "carry-withdrawals" in defs["command"]["enum"]


# -- conservative and unresolved cases ---------------------------------------------------
def test_ambiguous_unanchored_and_digest_only_cases(tmp_path: Path) -> None:
    old, new = pair(tmp_path)
    with immediate(old), immediate(new):
        twin = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-twin", TEXTS)
        add_chat(new, "codex:111111111111", "codex", "s-twin", TEXTS)
        add_chat(new, "codex:222222222222", "codex", "s-twin", ["other", *TEXTS[1:]])
        edited = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-edit", TEXTS)
        add_chat(new, "codex:111111111111", "codex", "s-edit", [*TEXTS[:4], "edited", *TEXTS[5:]])
        short = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-short", TEXTS[:3])
        add_chat(new, "codex:111111111111", "codex", "s-short", TEXTS)
        block(old, twin)
        block(old, edited, 4, 4)
        block(old, short, 2, 6)  # older turns 3..6 never existed: not anchorable
        tomb_decision(old, "dr_digest", [], digest=h("gone"))
        tomb_decision(old, "dr_bad", "not json")
        tomb_decision(old, "dr_partial", [ref(edited, 1), "no-ref", ref("absent-conv", 2), 7])
    old.close()
    new.close()
    out = carry(tmp_path, write=True)
    assert out["ambiguous"] == {"conversations": 1}
    assert out["matched"]["ranges_withheld"] == 2 and out["matched"]["ranges_unanchored"] == 1
    assert out["unresolved"] == {"tombstones_without_refs": 2, "digest_only": 1,
                                 "tombstones_partial": 1, "unusable_refs": 3,
                                 "unusable_rows": 0}
    assert out["target"]["conservative_blocks"] == 4 and out["target"]["whole_blocks"] == 0
    # absent (the partial tombstone's unknown chat) + ambiguous + without refs + partial
    # + unusable refs
    assert out["review"] == 1 + 1 + 2 + 1 + 3
    cohorts = {(native, start): cohort for native, start, _end, cohort in rows(tmp_path)}
    assert cohorts == {("s-edit", -1): cw.CONSERVATIVE_COHORT,
                       ("s-short", -1): cw.CONSERVATIVE_COHORT,
                       ("s-twin", -1): cw.CONSERVATIVE_COHORT}
    assert len(rows(tmp_path)) == 4  # both copies of the ambiguous chat are withheld


def test_malformed_older_rows_are_counted_never_fatal(tmp_path: Path) -> None:
    old, new = pair(tmp_path)
    new.close()
    with immediate(old):
        conv = add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-1", TEXTS)
        old.execute("DROP TABLE evidence_suppressions")  # a compromised, unchecked copy
        old.execute("CREATE TABLE evidence_suppressions (conv_id, turn_start, turn_end, "
                    "cohort, reason, suppressed_at)")
        for values in ((conv, -5, 2, "OPERATOR_RETRACT"), (conv, 1, 1, "NOT_A_REASON"),
                       ("bad\nid", 1, 1, "OPERATOR_RETRACT"), (conv, "1", 2, "OPERATOR_RETRACT"),
                       (conv, 1.5, 2, "OPERATOR_RETRACT"), (conv, 3, 2, "OPERATOR_RETRACT"),
                       (conv, 1, 1, "OPERATOR_RETRACT")):
            old.execute("INSERT INTO evidence_suppressions VALUES (?, ?, ?, 'x', ?, 'now')",
                        values)
    old.close()
    out = carry(tmp_path)
    assert out["unresolved"]["unusable_rows"] == 6 and out["source"]["evidence_blocks"] == 1


# -- refusals ---------------------------------------------------------------------------
def test_target_with_a_stored_excerpt_restriction_is_not_fresh(tmp_path: Path) -> None:
    conn = fresh_target(tmp_path / "target.sqlite")
    try:
        cw.check_target(conn)
        with immediate(conn):
            conn.execute(
                "INSERT INTO evidence_restrictions (restriction_id, run_id, conv_id, "
                "segment_idx, project_key, span_ref, recommended_lane, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("r1", "run_fresh", "conv", 0, "alpha", ref("conv", 0), "private", "now"),
            )
        with pytest.raises(cs.CarryError) as err:
            cw.check_target(conn)
        assert err.value.code == "carry_target_not_fresh"
    finally:
        conn.close()


def _expect(tmp_path: Path, code: str, *, write: bool = False) -> None:
    with pytest.raises(cs.CarryError) as err:
        carry(tmp_path, write=write)
    assert err.value.code == code and err.value.details == {}
    assert str(tmp_path) not in err.value.message


@pytest.mark.parametrize("case", ["no_dir", "no_board", "dir_board", "garbage", "truncated",
                                  "pre_008", "view", "missing_column", "wal", "journal"])
def test_unsupported_or_unsafe_older_boards_are_refused(tmp_path: Path, case: str) -> None:
    if case == "pre_008":  # a 007 board has chats but no suppression tables at all
        old, new = pair(tmp_path, upto=7)
        with immediate(old):
            add_chat(old, "codex:aaaaaaaaaaaa", "codex", "s-1", TEXTS)
        old.close()
        new.close()
    else:
        _seed_pair(tmp_path)
    board = tmp_path / "old" / "blackboard.sqlite"
    code = {"no_dir": "carry_source_missing", "no_board": "carry_source_missing",
            "dir_board": "carry_source_unsafe", "garbage": "carry_source_unreadable",
            "truncated": "carry_source_unreadable", "pre_008": "carry_source_unsupported",
            "view": "carry_source_unsupported", "missing_column": "carry_source_unsupported",
            "wal": "carry_source_pending", "journal": "carry_source_pending"}[case]
    if case == "no_dir":
        for path in sorted((tmp_path / "old").iterdir()):
            path.unlink()
        (tmp_path / "old").rmdir()
    elif case == "no_board":
        board.unlink()
    elif case == "dir_board":
        board.unlink()
        board.mkdir()
    elif case == "garbage":
        board.write_bytes(b"not a database at all" * 400)
    elif case == "truncated":
        data = board.read_bytes()
        board.write_bytes(data[: len(data) // 2 // 4096 * 4096 or 4096])
    elif case in ("view", "missing_column"):
        conn = sqlite3.connect(board)
        conn.execute("DROP TABLE evidence_suppressions")
        conn.execute("CREATE VIEW evidence_suppressions AS SELECT conv_id, 0 AS turn_start, "
                     "0 AS turn_end, 'OPERATOR_RETRACT' AS reason FROM conversations"
                     if case == "view" else
                     "CREATE TABLE evidence_suppressions (conv_id, turn_start, reason)")
        conn.commit()
        conn.close()
    elif case == "wal":
        writer = sqlite3.connect(board, isolation_level=None)
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("INSERT INTO evidence_suppressions VALUES ('late', -1, -1, '', "
                       "'OPERATOR_RETRACT', 'now')")
        try:
            _expect(tmp_path, code)  # uncheckpointed frames are never silently ignored
        finally:
            writer.close()
        return
    elif case == "journal":
        Path(f"{board}-journal").write_bytes(bytes.fromhex("d9d505f920a163d7") + b"\0" * 504)
    _expect(tmp_path, code)


@posix_only
def test_sidecar_links_and_sealed_mounts(tmp_path: Path) -> None:
    _seed_pair(tmp_path)
    old = tmp_path / "old"
    board = old / "blackboard.sqlite"
    Path(f"{board}-wal").symlink_to(tmp_path / "new" / "blackboard.sqlite")
    _expect(tmp_path, "carry_source_unsafe")
    Path(f"{board}-wal").unlink()
    if os.geteuid() == 0:  # pragma: no cover - root ignores permission bits
        pytest.skip("permission bits do not bind root")
    board.chmod(0o400)
    old.chmod(0o500)
    try:
        out = carry(tmp_path)  # a sealed read-only mount still reads
        assert out["source"]["evidence_blocks"] == 3
        assert sorted(p.name for p in old.iterdir()) == ["blackboard.sqlite"]
    finally:
        old.chmod(0o700)
        board.chmod(0o600)


@posix_only
def test_aliases_of_the_older_profile_are_refused(tmp_path: Path) -> None:
    from aitopsy.commands.carry_cmd import refuse_aliases

    _seed_pair(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"

    def refused(state: Path) -> None:
        with pytest.raises(cs.CarryError) as err:
            refuse_aliases(old, state, state / "blackboard.sqlite")
        assert err.value.code == "carry_same_board" and err.value.details == {}

    refused(old)
    link = tmp_path / "link"
    link.symlink_to(old, target_is_directory=True)
    refused(link)
    refused(link / "nested")  # a target inside the older profile, spelled through a link
    hard = tmp_path / "hard"
    hard.mkdir()
    os.link(old / "blackboard.sqlite", hard / "blackboard.sqlite")
    refused(hard)
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "blackboard.sqlite").symlink_to(old / "blackboard.sqlite")
    refused(inner)
    refuse_aliases(old, new, new / "blackboard.sqlite")  # distinct profiles pass


# -- target gate ---------------------------------------------------------------------------
MUTATIONS = {
    "claimed": "UPDATE work_packs SET state = 'LEASED', lease_token = 't', lease_until = 1",
    "attempted": "UPDATE work_packs SET attempts = 1",
    "completed": "UPDATE runs SET status = 'COMPLETED'",
    "spent": "UPDATE runs SET tokens_spent = 5",
    "no_runs": "DELETE FROM work_packs; DELETE FROM runs",
    "mapped": "INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, "
              "updated_at) VALUES ('run_fresh', 'c', 'MAPPED_SIGNAL', 1, 1, 'now')",
    "decision": "INSERT INTO decision_records (decision_id, project_key, statement, "
                "created_at) VALUES ('d', 'p', 's', 'now')",
    "delivered": "INSERT INTO sink_outbox (idempotency_key, sink_id, artifact_id, op, "
                 "payload_hash, created_at, updated_at) VALUES "
                 f"('{'a' * 64}', 's', 'a', 'UPSERT', 'h', 'now', 'now')",
    "reported": "INSERT INTO utilization_proposals (proposal_id, detector_id, actuator_id, "
                "title, opportunity_predicate, target_metric, guardrail_metric, "
                "context_token_cost, created_at, updated_at) VALUES "
                "('p', 'D1', 'A1', 't', 'o', 'm', 'g', 0, 'now', 'now')",
    "curated": "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
               "reason, prior_status, suppressed_at) VALUES ('p', 'decision', 'd', "
               "'OPERATOR_RETRACT', 'ACTIVE', 'now')",
}


@pytest.mark.parametrize("case", [*MUTATIONS, "schema_009", "tampered"])
def test_only_a_fresh_target_of_this_build_is_accepted(tmp_path: Path, case: str) -> None:
    _seed_pair(tmp_path)
    board = tmp_path / "new" / "blackboard.sqlite"
    conn = sqlite3.connect(board, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = OFF")
    if case == "schema_009":
        conn.execute("DELETE FROM schema_migrations WHERE version > 9")
    elif case == "tampered":
        conn.execute("UPDATE schema_migrations SET checksum = 'x' WHERE version = 1")
    else:
        conn.executescript(MUTATIONS[case])
    conn.close()
    before = board.read_bytes()
    code = ("carry_target_unsupported" if case in ("schema_009", "tampered")
            else "carry_target_not_fresh")
    _expect(tmp_path, code)
    _expect(tmp_path, code, write=True)
    assert board.read_bytes() == before


@pytest.mark.parametrize("case", ["garbage", "truncated", "live_writer", "missing"])
def test_unreadable_busy_or_missing_targets_are_refused(tmp_path: Path, case: str) -> None:
    _seed_pair(tmp_path)
    board = tmp_path / "new" / "blackboard.sqlite"
    if case == "garbage":
        board.write_bytes(b"\0" * 8192)
    elif case == "truncated":
        board.write_bytes(board.read_bytes()[:4096])
    elif case == "missing":
        board.unlink()
        _expect(tmp_path, "carry_target_missing")
        _expect(tmp_path, "carry_target_missing", write=True)
        assert sorted(p.name for p in (tmp_path / "new").iterdir()) == []  # never created
        return
    if case != "live_writer":
        _expect(tmp_path, "carry_target_unreadable")
        _expect(tmp_path, "carry_target_unreadable", write=True)
        return
    writer = sqlite3.connect(board, isolation_level=None)
    try:  # another process holds uncheckpointed frames: never read around them
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                       "cohort, reason, suppressed_at) VALUES ('x', -1, -1, '', "
                       "'OPERATOR_RETRACT', 'now')")
        _expect(tmp_path, "carry_target_busy")
        _expect(tmp_path, "carry_target_busy", write=True)
    finally:
        writer.close()


def test_commit_is_all_or_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_pair(tmp_path)
    real = cw.sup.record_evidence
    calls: list[int] = []

    def failing(*args: Any, **kwargs: Any) -> bool:
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        return real(*args, **kwargs)

    monkeypatch.setattr(cw.sup, "record_evidence", failing)
    with pytest.raises(sqlite3.OperationalError):
        carry(tmp_path, write=True)
    assert rows(tmp_path) == []
    monkeypatch.setattr(cw.sup, "record_evidence", real)
    assert carry(tmp_path, write=True)["target"]["added"] == 4
