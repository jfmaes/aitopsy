"""A measurement with a labelled qualifier and a condition is not a setting verb (synthetic).

"Set count for shard 3 when idle is 4" names a measurement ("Set count") whose qualifier
carries a label value ("shard 3") and whose value follows a condition ("when idle is 4").
The label is not a value the generic word assigns, so the condition does not end the
clause before its copula: "Set" is a subject word, and "Use count for shard 3 when idle
is 10" is another measurement. Both stay current. The same measurement with another value
still updates it, and an imperative that assigns a value before a condition ("Configure
max_workers to 4 when batching is active" / "Set max_workers to 8 ...") still replaces
the earlier value.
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

PROJECT = "proj-cond-12345678"

# Two measurements that share every word but the generic head word and the value.
MEASUREMENTS = {
    "identifier": ("Set count for shard 3 when idle is 4 in src/shard.py.",
                   "Use count for shard 3 when idle is 10 in src/shard.py."),
    "condition_copula": ("Keep limit for tier 2 when batching is active is 4 in src/tier.py.",
                         "Set limit for tier 2 when batching is active is 10 in src/tier.py."),
    "number_word": ("Set count for shard three when idle is 4 in src/shard.py.",
                    "Use count for shard three when idle is 10 in src/shard.py."),
    "ordered": ("Set count for the 3rd shard when idle is 4 in src/shard.py.",
                "Use count for the 3rd shard when idle is 10 in src/shard.py."),
    "time": ("Set count for the 09:00 window when idle is 4 in src/shard.py.",
             "Use count for the 09:00 window when idle is 10 in src/shard.py."),
    "on": ("Set count on node 7 when idle is 4 in src/node.py.",
           "Use count on node 7 when idle is 10 in src/node.py."),
    "in_if": ("Set budget in region 2 if busy is 40 in src/region.py.",
              "Apply budget in region 2 if busy is 60 in src/region.py."),
    "of_unless": ("Define quota of tier 2 unless paused is 40 in src/tier.py.",
                  "Keep quota of tier 2 unless paused is 60 in src/tier.py."),
    "extra_words": ("Set retry count for shard 3 when idle is 4 in src/shard.py.",
                    "Use retry count for shard 3 when idle is 10 in src/shard.py."),
    "equal_value": ("Set count for shard 3 when idle is 4 in src/shard.py.",
                    "Use count for shard 3 when idle is 4 in src/shard.py."),
    "compound_or": ("Set count for shard 3 when idle or draining is 4 in src/shard.py.",
                    "Use count for shard 3 when idle or draining is 10 in src/shard.py."),
    "compound_and": ("Set count for shard 3 when batching is active and streaming is off is 4 "
                     "in src/shard.py.",
                     "Use count for shard 3 when batching is active and streaming is off is "
                     "10 in src/shard.py."),
}
# Imperatives that assign a value before a condition: the later value replaces the earlier.
UPDATES = {
    "to": ("Configure max_workers in src/shard.py to 4 when batching is active.",
           "Set max_workers in src/shard.py to 8 when batching is active."),
    "label_then_to": ("Configure workers for shard 3 to 4 when batching is active.",
                      "Set workers for shard 3 to 8 when batching is active."),
    "equals": ("Configure retry_backoff_ms = 10 in src/retry.py unless offline_mode is enabled.",
               "Set retry_backoff_ms = 25 in src/retry.py unless offline_mode is enabled."),
    "object_value": ("Set delay 10 when batching is active.",
                     "Configure delay 25 when batching is active."),
    "duration": ("Configure weekly imports in src/config.py for 10 minutes when batching is "
                 "active.",
                 "Set weekly imports in src/config.py for 25 minutes when batching is active."),
    "time": ("Keep the sync in src/sync.py at 09:00 when idle.",
             "Set the sync in src/sync.py at 10:00 when idle."),
    "condition_value": ("Set max_workers for shard 3 to 4 if load is 80% in src/shard.py.",
                        "Configure max_workers for shard 3 to 8 if load is 80% in src/shard.py."),
    "direct_value": ("Use 4 workers for shard 3 when idle.",
                     "Set 8 workers for shard 3 when idle."),
    # One measurement, one head word, another value.
    "same_measurement": ("Set count for shard 3 when idle is 4 in src/shard.py.",
                         "Set count for shard 3 when idle is 10 in src/shard.py."),
}


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_a_labelled_measurement_before_a_condition_is_not_a_setting_verb(case: str) -> None:
    first, second = MEASUREMENTS[case]
    a, b = signature(first), signature(second)
    assert a.verbs == b.verbs == frozenset(), case
    assert fs._swaps(a, b) == fs._swaps(b, a) == 0
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_the_condition_reads_like_the_unconditioned_measurement(case: str) -> None:
    """The head word reads the same with and without a condition before the copula."""
    first, _second = MEASUREMENTS[case]
    head, rest = first.split(" when " if " when " in first else
                             " if " if " if " in first else " unless ", 1)
    plain = f"{head} is {rest.split(' is ')[-1]}"
    assert signature(plain).verbs == signature(first).verbs == frozenset(), plain


@pytest.mark.parametrize("case", sorted(UPDATES))
def test_an_assignment_before_a_condition_still_updates(case: str) -> None:
    first, second = UPDATES[case]
    assert _both(first, second) == (Relation.UPDATE,) * 2, case


def test_a_genuine_imperative_still_reads_as_a_verb() -> None:
    for first, second in UPDATES.values():
        if first.split()[0] != second.split()[0]:
            a, b = signature(first), signature(second)
            assert a.verbs and b.verbs, first
            assert fs._swaps(a, b) == 1, first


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
        (f"c{idx:05d}", run, conv, claim, claim, ref, json.dumps(["src/shard.py"]), PROJECT,
         ts),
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


@pytest.mark.parametrize("case", ["identifier", "condition_copula", "time", "equal_value",
                                  "compound_and"])
def test_two_measurements_stay_current_across_two_runs(
    seeded: tuple[sqlite3.Connection, list[str]], case: str,
) -> None:
    db, convs = seeded
    first, second = MEASUREMENTS[case]
    assert _two_runs(db, convs, first, second) == {"ADD_DECISION": 1}
    assert _active(db) == sorted([first, second])


@pytest.mark.parametrize("case", ["to", "label_then_to", "equals", "same_measurement"])
def test_a_conditional_assignment_supersedes_across_two_runs(
    seeded: tuple[sqlite3.Connection, list[str]], case: str,
) -> None:
    db, convs = seeded
    first, second = UPDATES[case]
    assert _two_runs(db, convs, first, second) == {"SUPERSEDE": 1}
    assert _active(db) == [second]
