"""Fold keeps changed and distinct knowledge across every fold path (synthetic data only).

Covers the deterministic folder, the accelerated prefix, model proposals (full and
partial), compartments, stale restatements, legacy multi-fact records, malformed model
output, replay and the bounded comparison work of the active-decision index.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import fold_fastpath
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_semantics import Relation, relation, signature, text_preserves
from aitopsy.pipeline.replay import Report
from aitopsy.pipeline.replay_fold import verify_fold_logs

PROJECT = "proj-demo-12345678"
TIMEOUT = ("Set database connection pool timeout inside src/cache.py to {} seconds before "
           "retrying failed requests during automated staging deployments under load.")


@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 64, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, run: str = "r1",
         ts: str | None = None, kind: str = "knowledge_doc", bucket: str = "general_dev",
         lane: str = "local_only", project: str = PROJECT, anchors: list[str] | None = None,
         correction: str | None = None) -> str:
    cid = f"k{idx:05d}"
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket, "
        "correction) VALUES (?,?,?,0,?,?,?,?,?,?,?,'now',?,?,?)",
        (cid, run, conv, kind, claim, claim, ref, json.dumps(anchors or ["src/cache.py"]),
         project, ts or f"2026-03-01T00:{idx // 60:02d}:{idx % 60:02d}Z", lane, bucket,
         correction),
    )
    return cid


def _active(db: sqlite3.Connection) -> list[str]:
    return [r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE' ORDER BY statement")]


def _log(db: sqlite3.Connection) -> str:
    rows = [tuple(r) for r in db.execute(
        "SELECT seq, op_kind, target_id, new_id, payload_json FROM project_folds ORDER BY seq")]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _new_run(db: sqlite3.Connection, run: str, convs: list[str]) -> None:
    ledger.create_run(db, run)
    db.execute("BEGIN")
    db.execute("PRAGMA defer_foreign_keys = ON")
    for table in ("chat_ledger", "segment_ledger"):
        for conv in convs:
            db.execute(f"UPDATE {table} SET run_id = ? WHERE conv_id = ?", (run, conv))


# -- statement relations ---------------------------------------------------------------
@pytest.mark.parametrize(("old", "new", "want"), [
    (TIMEOUT.format(30), TIMEOUT.format(60), Relation.UPDATE),
    (TIMEOUT.format(30), TIMEOUT.format(-30), Relation.UPDATE),
    (TIMEOUT.format(30), TIMEOUT.format(30).replace("seconds", "minutes"), Relation.UPDATE),
    (TIMEOUT.format(30), "Never set" + TIMEOUT.format(30)[3:], Relation.UPDATE),
    ("In src/cache.py use 30 seconds for reads and 60 seconds for writes.",
     "In src/cache.py use 30 seconds for writes and 60 seconds for reads.", Relation.UPDATE),
    ("All cache tests in src/cache.py passed.", "All cache tests in src/cache.py failed.",
     Relation.UPDATE),
    (TIMEOUT.format(30), TIMEOUT.format(30).replace("pool", "read"), Relation.DISTINCT),
    (TIMEOUT.format(30), TIMEOUT.format(30).replace("src/cache.py", "src/db.py"),
     Relation.DISTINCT),
    ("Import keys under prefix BatchId in src/cache.py.",
     "Import keys under prefix batchId in src/cache.py.", Relation.DISTINCT),
    ("Set pool timeout in src/cache.py to 30 seconds.",
     "Set retry limit in src/cache.py to 5 attempts.", Relation.DISTINCT),
    (TIMEOUT.format(30), TIMEOUT.format(30), Relation.SAME),
    ("Run ruff check before commit.", "Always run ruff check before committing.", Relation.SAME),
])
def test_relation_separates_updates_from_distinct_facts(old: str, new: str,
                                                        want: Relation) -> None:
    assert relation(signature(new), signature(old)) is want


def test_model_text_must_keep_every_literal_and_invent_none() -> None:
    claim = "Set the cache timeout in src/cache.py to 30 seconds before retrying."
    assert text_preserves(claim, [claim], [claim])
    for wrong in (claim.replace("30", "60"), claim.replace("30 seconds", "30 minutes"),
                  claim.replace("Set", "Never set"), claim.replace("cache.py", "counter.py"),
                  claim + " This eliminated every production outage.",
                  claim.replace("30 seconds ", "")):
        assert not text_preserves(wrong, [claim], [claim]), wrong
    swap = "In src/cache.py use 30 seconds for reads and 60 seconds for writes."
    assert not text_preserves(swap.replace("reads and", "writes and").replace(
        "for writes.", "for reads."), [swap], [swap])


# -- deterministic and accelerated folding ---------------------------------------------
@pytest.mark.parametrize("propose", [None, lambda _request: None])
def test_twenty_sequential_updates_keep_only_the_latest(
    seeded: tuple[sqlite3.Connection, list[str]], propose: Callable[..., Any] | None,
) -> None:
    db, convs = seeded
    for i in range(20):
        _add(db, i, convs[i], TIMEOUT.format(30 + i))
    db.commit()
    ops = fold_run(db, "r1", propose=propose)["ops"]
    assert ops == {"ADD_DECISION": 1, "SUPERSEDE": 19}
    assert _active(db) == [TIMEOUT.format(49)]


def test_prefix_and_deterministic_paths_write_the_same_log(tmp_path: Path) -> None:
    logs = []
    for name, propose in (("det", None), ("fast", lambda _request: None)):
        with contextlib.ExitStack() as stack:
            db = stack.enter_context(contextlib.closing(open_board(tmp_path / f"{name}.sqlite")))
            proj = stack.enter_context(contextlib.closing(
                open_projection(tmp_path / f"{name}-p.sqlite")))
            db.execute("BEGIN")
            convs = _seed_board(db, proj, "2026-03-01", 40, state="MAPPED_SIGNAL",
                                project_key=PROJECT)
            for i in range(40):
                text = (TIMEOUT.format(30 + i) if i % 4 == 0 else
                        f"Keep module m{i}x in src/m{i}x.py behind feature flag f{i}x always.")
                _add(db, i, convs[i], text)
            db.commit()
            fold_run(db, "r1", propose=propose)
            logs.append(_log(db))
    assert logs[0] == logs[1]


def test_settings_in_one_file_coexist_and_update_independently(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    facts = ["Set pool timeout in src/cache.py to 30 seconds.",
             "Set retry limit in src/cache.py to 5 attempts.",
             "Set cache size in src/cache.py to 256 MB."]
    for i, text in enumerate(facts):
        _add(db, i, convs[0], text)  # one session, three independent settings
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 3}
    _new_run(db, "r2", [convs[1]])
    _add(db, 10, convs[1], "Set retry limit in src/cache.py to 7 attempts.", run="r2",
         ts="2026-03-02T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}
    assert _active(db) == sorted([facts[0], facts[2],
                                  "Set retry limit in src/cache.py to 7 attempts."])


def test_switch_back_and_stale_restatement(seeded: tuple[sqlite3.Connection, list[str]]) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], TIMEOUT.format(30), ts="2026-03-01T00:00:00Z")
    _add(db, 1, convs[1], TIMEOUT.format(60), ts="2026-03-02T00:00:00Z")
    _add(db, 2, convs[2], TIMEOUT.format(30), ts="2026-03-03T00:00:00Z")
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "SUPERSEDE": 2}
    assert _active(db) == [TIMEOUT.format(30)]
    # An older import of a different value never replaces the newer decision.
    _new_run(db, "r2", [convs[3]])
    _add(db, 3, convs[3], TIMEOUT.format(45), run="r2", ts="2026-02-01T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"NOOP": 1}
    noop = db.execute("SELECT target_id, payload_json FROM project_folds WHERE run_id = 'r2'"
                      ).fetchone()
    assert noop[0] is None and json.loads(noop[1])["reason"] == "stale_restatement"
    assert _active(db) == [TIMEOUT.format(30)]


def test_stricter_evidence_never_joins_a_permissive_record(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], TIMEOUT.format(30))
    _add(db, 1, convs[1], TIMEOUT.format(30), lane="private")
    _add(db, 2, convs[2], TIMEOUT.format(30))
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 2, "NOOP": 1}
    floors = sorted(json.loads(r[0])["floor_lane"] for r in db.execute(
        "SELECT payload_json FROM project_folds WHERE op_kind = 'ADD_DECISION'"))
    assert floors == ["local_only", "private"]


def test_unknown_provenance_relates_only_within_one_conversation(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    unknown = "__unknown__:st1"
    _add(db, 0, convs[0], TIMEOUT.format(30), project=unknown)
    _add(db, 1, convs[1], TIMEOUT.format(60), project=unknown)
    _add(db, 2, convs[0], TIMEOUT.format(45), project=unknown)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert _active(db) == sorted([TIMEOUT.format(45), TIMEOUT.format(60)])


def test_legacy_multi_fact_record_keeps_unrelated_facts(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    first = "Rotate event journals in src/buffer.py after successful export."
    third = "Publish the changelog using docs/template.md for each release."
    legacy = "\n".join(f"- {t}" for t in (first, TIMEOUT.format(30), third))
    refs = [SpanRef.from_text(convs[0], 0, 0, t, 0, len(t)).format()
            for t in (first, TIMEOUT.format(30), third)]
    db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
               "span_refs_json, created_at) VALUES ('dr_legacy', ?, ?, ?, 'then')",
               (PROJECT, legacy, json.dumps(refs)))
    db.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
               "payload_json, created_at) VALUES (?, 0, 'r1', 'ADD_DECISION', 'dr_legacy', ?, "
               "'then')", (PROJECT, json.dumps({"candidate_ids": ["old"], "span_refs": refs,
                                                "text": legacy, "floor_lane": "local_only",
                                                "buckets": ["general_dev"],
                                                "kind_group": "synthesis"})))
    _new_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], TIMEOUT.format(60), run="r2", ts="2026-03-05T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}
    (statement,) = _active(db)
    assert first in statement and third in statement and TIMEOUT.format(60) in statement
    assert TIMEOUT.format(30) not in statement


# -- model proposals --------------------------------------------------------------------
def _decision_named(request: dict[str, Any], needle: str) -> str | None:
    return next((d["decision_id"] for d in request["decisions"] if needle in d["statement"]),
                None)


@pytest.mark.parametrize("kind", ["NOOP", "unrelated", "targetless", "malformed"])
def test_model_cannot_drop_or_misplace_an_update(
    seeded: tuple[sqlite3.Connection, list[str]], kind: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], TIMEOUT.format(30))
    _add(db, 1, convs[1], "Rotate event journals in src/buffer.py after successful export.",
         anchors=["src/buffer.py"])
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[2]])
    cid = _add(db, 2, convs[2], TIMEOUT.format(60), run="r2", ts="2026-03-09T00:00:00Z")
    db.commit()

    def propose(request: dict[str, Any]) -> list[Any]:
        timeout = _decision_named(request, "30 seconds")
        other = _decision_named(request, "journals")
        if kind == "NOOP":
            return [{"kind": "NOOP", "candidate_ids": [cid], "target_id": timeout}]
        if kind == "unrelated":
            return [{"kind": "SUPERSEDE", "candidate_ids": [cid], "target_id": other,
                     "text": TIMEOUT.format(60)}]
        if kind == "targetless":
            return [{"kind": "NOOP", "candidate_ids": [cid]}]
        return [{"kind": ["NOOP"], "candidate_ids": [[cid]], "target_id": {"x": 1}}, "junk",
                {"kind": "ADD_DECISION", "candidate_ids": [cid], "text": {"a": 1}}]

    assert fold_run(db, "r2", propose=propose)["ops"] == {"SUPERSEDE": 1}
    assert TIMEOUT.format(60) in _active(db) and TIMEOUT.format(30) not in _active(db)
    assert any("journals" in s for s in _active(db))


def test_partial_proposal_keeps_valid_ops_and_rejects_conflicting_merge(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    a = _add(db, 0, convs[0], TIMEOUT.format(30))
    b = _add(db, 1, convs[1], TIMEOUT.format(60))
    c = _add(db, 2, convs[2], "Rotate event journals in src/buffer.py after successful export.",
             anchors=["src/buffer.py"])
    db.commit()

    def propose(request: dict[str, Any]) -> list[Any]:
        return [{"kind": "ADD_DECISION", "candidate_ids": [a, b], "text": TIMEOUT.format(30)},
                {"kind": "ADD_DECISION", "candidate_ids": [c],
                 "text": "Rotate event journals in src/buffer.py after successful export."}]

    assert fold_run(db, "r1", propose=propose)["ops"] == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert TIMEOUT.format(60) in _active(db) and TIMEOUT.format(30) not in _active(db)


def test_valid_proposal_survives_any_json_shape() -> None:
    cand = {"candidate_id": "k", "claim": TIMEOUT.format(30), "quote": TIMEOUT.format(30),
            "span_ref": "c:0-0#0-1@00000000", "kind": "knowledge_doc", "bucket": "general_dev",
            "src_lane": "local_only", "anchors_json": "[]", "project_key": PROJECT}
    for junk in (None, {}, [None], [1], [{"kind": []}], [{"kind": "NOOP", "candidate_ids": {}}],
                 [{"kind": "ADD_DECISION", "candidate_ids": ["k"], "span_refs": [[1]]}],
                 [{"kind": "ADD_DECISION", "candidate_ids": ["k"], "text": 7}]):
        assert valid_proposal(junk, [cand], [], []) is None
    ok = [{"kind": "ADD_DECISION", "candidate_ids": ["k"], "text": TIMEOUT.format(30)}]
    assert valid_proposal(ok, [cand], [], [])


# -- replay, resume and bounded work ------------------------------------------------------
def test_fold_is_idempotent_replayable_and_bounded(
    seeded: tuple[sqlite3.Connection, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, convs = seeded
    for i in range(60):
        _add(db, i, convs[i], f"Check subsystem s{i}q with src/p{i}q.py before publishing "
                              f"package{i}q after integration job{i}q completes.",
             anchors=[f"src/p{i}q.py"])
    db.commit()
    calls = {"n": 0}
    real = fold_fastpath.relation

    def counting(a: Any, b: Any) -> Relation:
        calls["n"] += 1
        return real(a, b)

    monkeypatch.setattr(fold_fastpath, "relation", counting)
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 60}
    assert calls["n"] < 60  # unrelated decisions are never compared one by one
    assert fold_run(db, "r1")["ops"] == {}  # resume: nothing is folded twice
    report = Report()
    verify_fold_logs(db, [PROJECT], report)
    assert report.failures == []


def test_multi_project_fold_is_deterministic_and_isolated(tmp_path: Path) -> None:
    digests = []
    for attempt in ("a", "b"):
        with contextlib.ExitStack() as stack:
            db = stack.enter_context(contextlib.closing(
                open_board(tmp_path / f"{attempt}.sqlite")))
            proj = stack.enter_context(contextlib.closing(
                open_projection(tmp_path / f"{attempt}-p.sqlite")))
            db.execute("BEGIN")
            convs = _seed_board(db, proj, "2026-03-01", 30, state="MAPPED_SIGNAL",
                                project_key=PROJECT)
            for i in range(30):  # two projects interleaved, the same updates in both
                _add(db, i, convs[i], TIMEOUT.format(30 + i // 2),
                     project=PROJECT if i % 2 else "proj-other-87654321")
            db.commit()
            assert fold_run(db, "r1")["projects"] == 2
            per_project = {r[0]: r[1] for r in db.execute(
                "SELECT project_key, statement FROM decision_records WHERE status = 'ACTIVE'")}
            assert per_project == {PROJECT: TIMEOUT.format(44),
                                   "proj-other-87654321": TIMEOUT.format(44)}
            for key in per_project:
                seqs = [r[0] for r in db.execute(
                    "SELECT seq FROM project_folds WHERE project_key = ? ORDER BY seq", (key,))]
                assert seqs == list(range(15))
            digests.append(_log(db))
    assert digests[0] == digests[1]


def test_assistant_only_update_never_replaces_a_typed_instruction(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (convs[1],))
    _add(db, 0, convs[0], TIMEOUT.format(30), ts="2026-03-01T00:00:00Z")
    _add(db, 1, convs[1], TIMEOUT.format(60), ts="2026-03-02T00:00:00Z")  # assistant says 60
    _add(db, 2, convs[2], TIMEOUT.format(90), ts="2026-03-03T00:00:00Z")  # the user changes it
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1, "SUPERSEDE": 1}
    reason = db.execute("SELECT payload_json FROM project_folds WHERE op_kind = 'NOOP'"
                        ).fetchone()[0]
    assert json.loads(reason)["reason"] == "unconfirmed_contradiction"
    assert _active(db) == [TIMEOUT.format(90)]  # one current answer, from the operator


def test_resolved_mystery_keeps_its_cause_and_fix(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    problem = "The cache rebuild in src/cache.py is flaky during concurrent initialization."
    fix = "The cache rebuild in src/cache.py was fixed by sorting rows before initialization."
    _add(db, 0, convs[0], problem)
    _add(db, 1, convs[1], fix)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"OPEN_MYSTERY": 1, "RESOLVE_MYSTERY": 1,
                                         "ADD_DECISION": 1}
    assert _active(db) == [fix]
    report = Report()
    verify_fold_logs(db, [PROJECT], report)
    assert report.failures == []
