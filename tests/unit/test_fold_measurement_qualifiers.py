"""A qualified measurement value is not the object of a setting verb (synthetic, plan 42).

"Set count at 09:00 when idle is at most 4" names a measurement ("Set count") whose value
follows a condition. The value can carry a comparison ("at most 4", ">= 4"), an adverb
after the copula ("is still 4"), and the subject can be qualified by a time range ("from
09:00 to 10:00", "between 09:00 and 10:00") or a number inside the noun phrase ("shard 3
count"). None of these is a value the generic head word assigns, so "Set" is a subject
word and "Use count ... is at most 10" is another measurement: both stay current.

A later reading of the same measurement, and an imperative that assigns a value before a
condition (with "to", "=", a value right after the verb or a change "from 10 to 25" with
no measured value), still replace the earlier statement.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import fold_semantics as fs
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_semantics import Relation, relation, signature

PROJECT = "proj-qual-12345678"

# Two measurements that share every word but the generic head word and the value.
MEASUREMENTS = {
    "at_most": ("Set count at 09:00 when idle is at most 4 in src/c.py.",
                "Use count at 09:00 when idle is at most 10 in src/c.py."),
    "at_least_label": ("Keep budget for shard 3 when busy is at least 40 in src/c.py.",
                       "Set budget for shard 3 when busy is at least 60 in src/c.py."),
    "symbol_ge": ("Set count at 09:00 when idle is >= 4 in src/c.py.",
                  "Use count at 09:00 when idle is >= 10 in src/c.py."),
    "symbol_lt": ("Define quota for tier 2 if paused is <4 in src/c.py.",
                  "Apply quota for tier 2 if paused is <10 in src/c.py."),
    "unicode_le": ("Set count at 09:00 when idle is ≤ 4 in src/c.py.",
                   "Use count at 09:00 when idle is ≤ 10 in src/c.py."),
    "below": ("Set count for node 7 unless draining is below 4 in src/c.py.",
              "Use count for node 7 unless draining is below 10 in src/c.py."),
    "trailing_or_more": ("Set count at 09:00 when idle is 4 or more in src/c.py.",
                         "Use count at 09:00 when idle is 10 or more in src/c.py."),
    "adverb_still": ("Set count at 09:00 when idle is still 4 in src/c.py.",
                     "Use count at 09:00 when idle is still 10 in src/c.py."),
    "adverb_typically": ("Keep limit for tier 2 when batching is typically 4 in src/c.py.",
                         "Set limit for tier 2 when batching is typically 10 in src/c.py."),
    "adverb_and_comparison": ("Set count at 09:00 when idle is now at most 4 in src/c.py.",
                              "Use count at 09:00 when idle is now at most 10 in src/c.py."),
    "plural_copula": ("Set counts at 09:00 when idle are still 4 in src/c.py.",
                      "Use counts at 09:00 when idle are still 10 in src/c.py."),
    "range_to": ("Set count from 09:00 to 10:00 when idle is 4 in src/c.py.",
                 "Use count from 09:00 to 10:00 when idle is 10 in src/c.py."),
    "range_between": ("Set count between 09:00 and 10:00 when idle is 4 in src/c.py.",
                      "Use count between 09:00 and 10:00 when idle is 10 in src/c.py."),
    "range_and_comparison": ("Set count from 09:00 to 10:00 when idle is at most 4 in src/c.py.",
                             "Use count from 09:00 to 10:00 when idle is at most 10 in "
                             "src/c.py."),
    "range_of_dates": ("Set count from 2026-03-01 to 2026-03-08 if idle is 4 in src/c.py.",
                       "Use count from 2026-03-01 to 2026-03-08 if idle is 10 in src/c.py."),
    "pre_head_label": ("Set shard 3 count when idle is 4 in src/c.py.",
                       "Use shard 3 count when idle is 10 in src/c.py."),
    "two_pre_head_labels": ("Set region 2 shard 3 count when idle is 4 in src/c.py.",
                            "Use region 2 shard 3 count when idle is 10 in src/c.py."),
    "pre_head_label_comparison": ("Set shard 3 count when idle is still at most 4 in src/c.py.",
                                  "Use shard 3 count when idle is still at most 10 in "
                                  "src/c.py."),
    # Already distinct before plan 42; must stay distinct.
    "clock_control": ("Set count at 09:00 when idle is 4 in src/c.py.",
                      "Use count at 09:00 when idle is 10 in src/c.py."),
    "worded_label": ("Set count for shard three when idle is still 4 in src/c.py.",
                     "Use count for shard three when idle is still 10 in src/c.py."),
}
# Imperatives that assign a value before a condition, and later readings of one
# measurement: the later statement replaces the earlier one.
UPDATES = {
    "condition_value": ("Set max_workers for shard 3 to 4 if load is 80% in src/c.py.",
                        "Configure max_workers for shard 3 to 8 if load is 80% in src/c.py."),
    "condition_comparison": ("Set max_workers for shard 3 to 4 if load is at least 80% in "
                             "src/c.py.",
                             "Configure max_workers for shard 3 to 8 if load is at least 80% "
                             "in src/c.py."),
    "condition_adverb": ("Set max_workers for shard 3 to 4 if load is still 80% in src/c.py.",
                         "Configure max_workers for shard 3 to 8 if load is still 80% in "
                         "src/c.py."),
    "to_comparison": ("Set workers for shard 3 to at most 4 when load is 80%.",
                      "Configure workers for shard 3 to at most 8 when load is 80%."),
    "equals_comparison": ("Configure retry_backoff_ms = 10 in src/retry.py unless load is "
                          ">= 80%.",
                          "Set retry_backoff_ms = 25 in src/retry.py unless load is >= 80%."),
    "direct_value": ("Use 4 workers when load is at most 80%.",
                     "Set 8 workers when load is at most 80%."),
    "object_value": ("Set delay 10 when load is still 80%.",
                     "Configure delay 25 when load is still 80%."),
    "change_from_to": ("Set delay from 10 to 25 when batching is active.",
                       "Configure delay from 10 to 30 when batching is active."),
    "time_to": ("Keep the sync in src/sync.py from 09:00 to 10:00 when idle.",
                "Set the sync in src/sync.py from 09:00 to 11:00 when idle."),
    "label_then_to": ("Configure workers for shard 3 to 4 when batching is active.",
                      "Set workers for shard 3 to 8 when batching is active."),
    # One measurement, one head word, a corrected reading.
    "corrected_comparison": ("Set count at 09:00 when idle is at most 4 in src/c.py.",
                             "Set count at 09:00 when idle is at most 10 in src/c.py."),
    "corrected_range": ("Set count from 09:00 to 10:00 when idle is 4 in src/c.py.",
                        "Set count from 09:00 to 10:00 when idle is 5 in src/c.py."),
    "corrected_label": ("Use shard 3 count when idle is still 4 in src/c.py.",
                        "Use shard 3 count when idle is still 6 in src/c.py."),
}


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_a_qualified_measurement_is_not_a_setting_verb(case: str) -> None:
    first, second = MEASUREMENTS[case]
    a, b = signature(first), signature(second)
    assert a.verbs == b.verbs == frozenset(), (case, a.verbs, b.verbs)
    assert fs._swaps(a, b) == fs._swaps(b, a) == 0
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize("case", sorted(UPDATES))
def test_an_assignment_or_a_corrected_reading_still_updates(case: str) -> None:
    first, second = UPDATES[case]
    assert _both(first, second) == (Relation.UPDATE,) * 2, case


def test_a_genuine_imperative_still_reads_as_a_verb() -> None:
    for case, (first, second) in UPDATES.items():
        if first.split()[0] != second.split()[0]:
            a, b = signature(first), signature(second)
            assert a.verbs and b.verbs, case
            assert fs._swaps(a, b) == 1, case


def test_the_head_reading_is_bounded_by_the_clause() -> None:
    """A copula after the sentence ends does not turn an imperative into a measurement."""
    text = "Set delay 10 when batching is active. Load is at most 80% in src/c.py."
    assert signature(text).verbs == frozenset({fs.stem("set")})


# -- two runs through Fold ------------------------------------------------------------------

@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 4, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, run: str,
         ts: str) -> None:
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,?,?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only','general_dev')",
        (f"c{idx:05d}", run, conv, claim, claim, ref, json.dumps(["src/c.py"]), PROJECT, ts),
    )


def _two_runs(db: sqlite3.Connection, convs: list[str], first: str, second: str
              ) -> dict[str, int]:
    _add(db, 0, convs[0], first, run="r1", ts="2026-03-01T00:00:00Z")
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1}
    ledger.create_run(db, "r2")
    db.execute("BEGIN")
    db.execute("PRAGMA defer_foreign_keys = ON")
    for table in ("chat_ledger", "segment_ledger"):
        db.execute(f"UPDATE {table} SET run_id = 'r2' WHERE conv_id = ?", (convs[1],))
    _add(db, 1, convs[1], second, run="r2", ts="2026-03-05T00:00:00Z")
    db.commit()
    return fold_run(db, "r2")["ops"]


def _active(db: sqlite3.Connection) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE'"))


@pytest.mark.parametrize("case", ["at_most", "symbol_ge", "adverb_still", "range_to",
                                  "pre_head_label"])
def test_two_qualified_measurements_stay_current_across_two_runs(
    seeded: tuple[sqlite3.Connection, list[str]], case: str,
) -> None:
    db, convs = seeded
    first, second = MEASUREMENTS[case]
    assert _two_runs(db, convs, first, second) == {"ADD_DECISION": 1}
    assert _active(db) == sorted([first, second])


@pytest.mark.parametrize("case", ["condition_value", "condition_comparison",
                                  "corrected_comparison", "corrected_range"])
def test_an_assignment_or_correction_supersedes_across_two_runs(
    seeded: tuple[sqlite3.Connection, list[str]], case: str,
) -> None:
    db, convs = seeded
    first, second = UPDATES[case]
    assert _two_runs(db, convs, first, second) == {"SUPERSEDE": 1}
    assert _active(db) == [second]
