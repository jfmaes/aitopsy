"""An undelivered map rebuilt with fewer citations must only send the replacement."""

from __future__ import annotations

import pytest
import test_support_pipeline as fixture

from aitopsy.board import outbox
from aitopsy.board.connection import immediate
from aitopsy.pipeline import delivery, gist_rollup
from aitopsy.pipeline.compile import _upsert_artifact

env = fixture.env
MAP = "ar_mm_amber"


def _prepare(env, aid=MAP, kind="memory_map"):
    refs = fixture._seed(env, {"g": [("human_typed", text) for text in (
        "Prepare the quarterly amber report.",
        "The amber export tests passed.",
        "The report of a separate restore test should remain available.",
    )]})
    keep, remove, extra = (refs["g", i] for i in range(3))
    meta = dict(title="Quarterly notes", kind=kind, project_key=fixture.PROJECT,
                bucket="general_dev", privacy_lane="local_only",
                body_hash=env.store.put_text("original", kind="artifact"))
    with immediate(env.conn):
        assert _upsert_artifact(env.conn, aid, meta, "r1", [keep, remove]) == (True, 1)
        env.conn.execute("INSERT INTO artifact_evidence VALUES (?, ?, 'counterexample', 1)",
                         (aid, remove))
    payload = env.store.put_text("original envelope", kind="artifact")
    pending = [outbox.enqueue(env.conn, sink, aid, payload)[0].outbox_id
               for sink in ("first", "second")]
    updated = dict(meta, body_hash=env.store.put_text("revised", kind="artifact"))
    return keep, remove, extra, meta, updated, pending


def _evidence(db, aid=MAP):
    return {tuple(row) for row in db.execute(
        "SELECT span_ref,role FROM artifact_evidence WHERE artifact_id=?", (aid,))}


def _queue(db):
    return [tuple(row) for row in db.execute(
        "SELECT outbox_id,state,attempts FROM sink_outbox ORDER BY outbox_id")]


def test_narrower_unsent_map_replaces_pullbacks_and_stops_old_deliveries(env):
    keep, remove, extra, meta, updated, pending = _prepare(env)
    db = env.conn
    with immediate(db):
        assert _upsert_artifact(db, MAP, meta, "r1", [keep, remove]) == (False, 1)
    assert _queue(db) == [(oid, "PENDING", 0) for oid in pending]
    with immediate(db):
        assert _upsert_artifact(db, MAP, updated, "r1", [keep, extra]) == (True, 2)
        assert _upsert_artifact(db, MAP, updated, "r1", [keep, extra]) == (False, 2)
    assert _evidence(db) == {(keep, "pullback"), (extra, "pullback"),
                             (remove, "counterexample")}
    assert _queue(db) == [(oid, "RETRACTED", 0) for oid in pending]
    assert db.execute("SELECT COUNT(*) FROM sink_receipts").fetchone()[0] == 0
    assert all(outbox.claim_item(db, oid) is None for oid in pending)
    assert env.store.get_text(meta["body_hash"]) == "original"


@pytest.mark.parametrize("role", ["counterexample", "support", "supersedes"])
def test_preview_checks_every_verified_role_that_the_retry_will_keep(env, role):
    keep, remove, extra, _, updated, pending = _prepare(env)
    db = env.conn
    with immediate(db):
        db.execute("UPDATE artifact_evidence SET role=? WHERE role='counterexample'", (role,))
        db.execute("INSERT INTO artifact_evidence VALUES (?, ?, 'support', 0)", (MAP, extra))
    earlier = gist_rollup._kept_evidence(db, env.proj, "r1", MAP, fixture.PROJECT)
    assert earlier is not None and set(earlier) == {remove}
    with immediate(db):
        assert _upsert_artifact(db, MAP, updated, "r1", [keep]) == (True, 2)
    actual = {ref for ref, in db.execute(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id=? AND verified=1", (MAP,))}
    assert set(earlier) | {keep} == actual
    assert _queue(db) == [(oid, "RETRACTED", 0) for oid in pending]


def test_delivery_claim_during_map_review_prevents_a_stale_approval(tmp_path, monkeypatch):
    """An old write may have left after drafting. Never stamp an outdated set of authors."""
    import test_memory_map_conflicts as maps

    with maps._board(tmp_path / "retry") as board:
        maps._project(board, maps.ALL_PASSED, maps.RESTORE_FAILED, author="assistant")
        with monkeypatch.context() as old:
            maps._before(old)
            fixture._rollup(board)
        initial = maps._map(board)
        sent = []
        review = delivery.held_private

        def claim_after_render(*args, **kwargs):
            if not sent:
                oid = board.conn.execute(
                    "SELECT outbox_id FROM sink_outbox WHERE artifact_id=?", (initial.aid,),
                ).fetchone()[0]
                sent.append(outbox.claim_item(board.conn, oid))
                assert sent[0] is not None
            return review(*args, **kwargs)

        with monkeypatch.context() as live:
            live.setattr(delivery, "held_private", claim_after_render)
            result = fixture._rollup(board)
        assert len(sent) == 1
        assert result["held_grounding"] == 1
        assert maps._map(board) == initial
        # The next attempt must retain all the citations the first version might have sent.
        assert fixture._rollup(board)["memory_maps_compiled"] == 1
        updated = maps._map(board)
        assert updated.refs == initial.refs
        assert updated.title.startswith("[assistant_uncorroborated ")
        assert not maps._verify(board)


@pytest.mark.parametrize("stage", ["in_flight", "committed", "retryable", "published"])
def test_any_potential_copy_keeps_its_previous_evidence(env, stage):
    keep, remove, extra, _, updated, pending = _prepare(env)
    db = env.conn
    oid = pending[0]
    if stage == "published":
        db.execute("UPDATE artifacts SET status='PUBLISHED' WHERE artifact_id=?", (MAP,))
    else:
        claimed = outbox.claim_item(db, oid)
        assert claimed
        if stage == "committed":
            outbox.mark_committed(db, oid, claim_token=claimed.claim_token)
        if stage == "retryable":
            outbox.mark_failed(db, oid, "uncertain", claim_token=claimed.claim_token)
    before = _queue(db)
    with immediate(db):
        assert _upsert_artifact(db, MAP, updated, "r1", [keep, extra]) == (True, 2)
    assert (remove, "pullback") in _evidence(db)
    assert _queue(db) == before


def test_recompile_transaction_rollback_keeps_the_old_map_and_deliveries(env):
    keep, remove, extra, meta, updated, _ = _prepare(env)
    db = env.conn
    old_refs, old_queue = _evidence(db), _queue(db)
    with pytest.raises(RuntimeError, match="interrupt"), immediate(db):
        assert _upsert_artifact(db, MAP, updated, "r1", [keep, extra]) == (True, 2)
        assert (remove, "pullback") not in _evidence(db)
        assert all(state == "RETRACTED" for _, state, _ in _queue(db))
        raise RuntimeError("interrupt")
    assert _queue(db) == old_queue and _evidence(db) == old_refs
    assert db.execute("SELECT body_hash FROM artifacts WHERE artifact_id=?", (MAP,)
                      ).fetchone()[0] == meta["body_hash"]


@pytest.mark.parametrize(("aid", "kind"), [
    ("ar_decision", "knowledge_doc"), ("ar_mm_decision", "knowledge_doc"),
    ("ar_decision_map", "memory_map"),
])
def test_other_artifacts_keep_their_evidence(env, aid, kind):
    keep, remove, extra, _, updated, _ = _prepare(env, aid=aid, kind=kind)
    before = _queue(env.conn)
    with immediate(env.conn):
        assert _upsert_artifact(env.conn, aid, updated, "r1", [keep, extra]) == (True, 2)
    assert (remove, "pullback") in _evidence(env.conn, aid)
    assert _queue(env.conn) == before
