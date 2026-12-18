"""Fold relations over exact values: same-subject changes update, equivalent units merge.

Synthetic wording only. A later statement that changes a setting's value (seconds to hours,
days to hours, the chosen stage, a time zone, a bit rate into a byte rate, one byte more
than a binary size) about one subject must supersede the earlier one, in either order of
arrival; a restatement in another unit of the same exact value is the same fact; and
statements about different subjects (another file, another deploy, another stage's
timeout) stay separate records.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_semantics import (
    Relation,
    material_change,
    relation,
    signature,
    text_preserves,
)

PROJECT = "proj-demo-12345678"

UPDATES = [
    ("Set the drain grace period in src/drain.py to 45 s.",
     "Set the drain grace period in src/drain.py to 45 h."),
    ("Keep the audit trail in src/audit.py for 21 d.",
     "Keep the audit trail in src/audit.py for 21 h."),
    ("Use the first ring for canary builds in src/ring.py.",
     "Use the third ring for canary builds in src/ring.py."),
    ("Run the export job in src/export.py at 02:15 UTC.",
     "Run the export job in src/export.py at 02:15 PST."),
    ("Throttle uploads in src/upload.py to 4 Gbps.",
     "Throttle uploads in src/upload.py to 4 MB/s."),
    ("Retain the snapshots in src/snap.py for a month.",
     "Retain the snapshots in src/snap.py for a week."),
    ("Cap the snapshot buffer in src/store.py at 16 GiB.",
     "Cap the snapshot buffer in src/store.py at 17179869185 bytes."),
    ("Set the learning rate in src/train.py to 3e-4.",
     "Set the learning rate in src/train.py to 3e-5."),
    ("Set the probe deadline in src/probe.py to 0.2500000001 seconds.",
     "Set the probe deadline in src/probe.py to 250 ms."),
    ("Bump the schema version in src/schema.py to 1.20 for imports.",
     "Bump the schema version in src/schema.py to 1.2 for imports."),
]

EQUIVALENT = [
    ("Set the drain grace period in src/drain.py to 45 s.",
     "Set the drain grace period in src/drain.py to 45000 ms."),
    ("Keep the audit trail in src/audit.py for 21 d.",
     "Keep the audit trail in src/audit.py for 3 weeks."),
    ("Throttle uploads in src/upload.py to 4 Gbps.",
     "Throttle uploads in src/upload.py to 4000 Mbps."),
    ("Cap the snapshot buffer in src/store.py at 16 GiB.",
     "Cap the snapshot buffer in src/store.py at 17179869184 bytes."),
    ("Set the learning rate in src/train.py to 3e-4.",
     "Set the learning rate in src/train.py to 0.0003."),
    ("Retain the snapshots in src/snap.py for a year.",
     "Retain the snapshots in src/snap.py for 12 months."),
    ("Hold the deploy lock in src/lock.py for an hour.",
     "Hold the deploy lock in src/lock.py for 60 minutes."),
    ("Wait 1.50 seconds in src/poll.py between polls.",
     "Wait 1.5 s in src/poll.py between polls."),
    ("Rotate the signing key in src/keys.py once a week.",
     "Rotate the signing key in src/keys.py once per week."),
]

SEPARATE = [
    # A different deploy, module or stage is a different subject, not a changed value.
    ("The first deploy of src/app.py failed during the night.",
     "The second deploy of src/app.py failed during the night."),
    ("Set the first stage timeout in src/stage.py to 30 s.",
     "Set the second stage timeout in src/stage.py to 30 s."),
    ("Never enable the local cache in src/cache.py before loading the first module.",
     "Never enable the local cache in src/cache.py before loading the second module."),
    # Another setting or file with the changed value stays its own record.
    ("Set the drain grace period in src/drain.py to 45 s.",
     "Set the probe deadline in src/probe.py to 45 h."),
    ("Throttle uploads in src/upload.py to 4 Gbps.",
     "Throttle downloads in src/fetch.py to 4 MB/s."),
]


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize(("old", "new"), UPDATES)
def test_changed_values_of_one_subject_are_updates(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.UPDATE, Relation.UPDATE)


@pytest.mark.parametrize(("old", "new"), EQUIVALENT)
def test_equivalent_units_and_spellings_are_the_same_fact(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.SAME, Relation.SAME)
    assert not material_change(signature(old), signature(new))


@pytest.mark.parametrize(("old", "new"), SEPARATE)
def test_different_subjects_stay_separate(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.DISTINCT, Relation.DISTINCT)


def test_long_values_and_many_ordinals_stay_cheap_and_exact() -> None:
    digits = "9" * 6000
    long = f"Set the ledger cap in src/ledger.py to {digits} bytes."
    started = time.perf_counter()
    assert relation(signature(long), signature(long)) is Relation.SAME
    changed = long.replace(digits, digits[:-1] + "8")
    assert relation(signature(long), signature(changed)) is Relation.UPDATE
    huge = "Set the scale in src/scale.py to 1e9999 seconds."
    assert relation(signature(huge), signature(huge.replace("e9999", "e9998"))) is (
        Relation.UPDATE)
    crowded = "Use the first stage, " + ", ".join(["then the second stage"] * 2000) + "."
    assert signature(crowded).values == ("#1",)
    assert time.perf_counter() - started < 5.0


def test_isolated_letters_after_numbers_stay_words() -> None:
    assert signature("Keep 3 b-trees in src/index.py for lookups.").values == ("3",)
    assert signature("Keep 3 B in src/index.py for lookups.").values == ("3",)
    assert signature("Wait 3 s, then retry src/index.py.").values == ("3s",)


def test_stored_values_keep_their_spelling_and_compare_exactly() -> None:
    sig = signature("Set cache size in src/cache.py to 256 MB.")
    assert sig.values == ("256mb",) and sig.exact == ("256000000B",)
    other = signature("Set cache size in src/cache.py to 256000 kB.")
    assert other.values == ("256000kb",) and other.exact == sig.exact
    assert relation(sig, other) is Relation.SAME
    assert signature("Use the third ring for canary builds in src/ring.py.").values == ("#3",)
    assert "first" in signature("The first deploy of src/app.py failed.").frame
    # A model-written Fold text still has to keep the cited spelling.
    claim = "Set the drain grace period in src/drain.py to 45 s."
    assert text_preserves(claim, [claim], [])
    assert not text_preserves("Set the drain grace period in src/drain.py to 45 h.", [claim], [])


# -- the whole Fold path, both orders -------------------------------------------------------
@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 48, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str) -> None:
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,'r1',?,0,'knowledge_doc',?,?,?,'[]',?,?,'now','local_only','general_dev')",
        (f"k{idx:05d}", conv, claim, claim, ref, PROJECT, f"2026-03-01T00:00:{idx:02d}Z"),
    )


def _active(db: sqlite3.Connection) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE'"))


def _ops(db: sqlite3.Connection, statements: list[str],
         propose: Callable[..., Any] | None = None) -> dict[str, int]:
    convs = [r[0] for r in db.execute("SELECT conv_id FROM conversations ORDER BY conv_id")]
    for idx, text in enumerate(statements):
        _add(db, idx, convs[idx], text)
    db.commit()
    return fold_run(db, "r1", propose=propose)["ops"]


UNRELATED = "Write the nightly export summary to reports/summary.md after each run."


@pytest.mark.parametrize("propose", [None, lambda _request: None])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("old", "new"), UPDATES[:7])
def test_the_later_value_supersedes_in_either_order(
    seeded: tuple[sqlite3.Connection, list[str]], propose: Callable[..., Any] | None,
    reverse: bool, old: str, new: str,
) -> None:
    db, _convs = seeded
    first, last = (new, old) if reverse else (old, new)
    assert _ops(db, [first, UNRELATED, last], propose) == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert _active(db) == sorted([last, UNRELATED])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("old", "new"), EQUIVALENT[:6])
def test_an_equivalent_restatement_folds_into_the_existing_decision(
    seeded: tuple[sqlite3.Connection, list[str]], reverse: bool, old: str, new: str,
) -> None:
    db, _convs = seeded
    first, last = (new, old) if reverse else (old, new)
    assert _ops(db, [first, last]) == {"ADD_DECISION": 1, "NOOP": 1}
    assert _active(db) == [first]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("old", "new"), SEPARATE)
def test_separate_subjects_both_stay_current(
    seeded: tuple[sqlite3.Connection, list[str]], reverse: bool, old: str, new: str,
) -> None:
    db, _convs = seeded
    first, last = (new, old) if reverse else (old, new)
    assert _ops(db, [first, last]) == {"ADD_DECISION": 2}
    assert _active(db) == sorted([old, new])


def test_fold_log_payloads_record_the_supersession(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, _convs = seeded
    old, new = UPDATES[0]
    _ops(db, [old, new])
    rows = [(kind, json.loads(payload or "{}")) for kind, payload in db.execute(
        "SELECT op_kind, payload_json FROM project_folds ORDER BY seq")]
    assert [kind for kind, _payload in rows] == ["ADD_DECISION", "SUPERSEDE"]
