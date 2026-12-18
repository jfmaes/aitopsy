"""Verify the document as read, even when a genuine self-report is still on file."""

from types import SimpleNamespace

import pytest
from test_support_pipeline import PROJECT, _artifact, _seed, _spans, _sub_ref, env  # noqa: F401

from aitopsy.board.suppressions import record_target
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.grounding import review_artifact
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.pipeline import provenance
from aitopsy.pipeline.compile import render_body
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY, check_claim_support


@pytest.mark.parametrize("change", ["title", "evidence", "lane"])
@pytest.mark.parametrize("held", [False, True])
def test_verification_checks_the_whole_self_report(env, change, held):  # noqa: F811
    statement = "I worked at Creekside Publishing as an editor for two years."
    altered = statement.replace("worked at", "co-founded")
    refs = _seed(env, {"report": [("human_typed", statement)]}, policy=CLAIM_SUPPORT_POLICY)
    ref = refs[("report", 0)]
    spans = _spans(env, [ref])
    date, harness = provenance.evidence_context(env.conn, [ref], spans=spans)
    prov = provenance.Provenance("human_verified", PROJECT, date, harness)
    title = provenance.statement_title(statement, prov)
    body = render_body(title, statement, [(ref, statement)], header=prov.header())
    _artifact(env, "ar_report", statement, [ref], tier="human_verified", title=title, body=body)
    env.conn.execute("UPDATE artifacts SET privacy_lane='private'")
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, run_id="r1", objects=env.store)
    assert check_claim_support(ctx) == []

    if held:
        # A legacy document cited only the organization. Withdrawing it must block
        # delivery of the full statement, yet I18 must still test the actual wording.
        phrase = "Creekside Publishing"
        _artifact(env, "ar_old", phrase, [_sub_ref(ref, statement, phrase)], tier="chat_extract")
        env.conn.execute("UPDATE events SET text_hash=?", (text_digest(statement),))
        env.conn.execute("UPDATE artifacts SET status='RETRACTED' WHERE artifact_id='ar_old'")
        digest, = env.conn.execute(
            "SELECT body_hash FROM artifacts WHERE artifact_id='ar_old'"
        ).fetchone()
        record_target(env.conn, project_key=PROJECT, target_kind="artifact", target_id="ar_old",
                      prior_status="VERIFIED", reason="BIO_CORRECTION", artifact_version=1,
                      body_hash=digest, evidence_hash=text_digest(phrase))
        with pytest.raises(PolicyBlockedError) as caught:
            review_artifact(env.conn, env.proj, "ar_report", title, body, PrivacyLane.PRIVATE)
        assert caught.value.details["rule"] == "grounding.suppressed"
        assert check_claim_support(ctx) == []

    if change == "lane":
        env.conn.execute("UPDATE artifacts SET privacy_lane='local_only'")
    else:
        if change == "title":
            title = provenance.statement_title(altered, prov)
        quote = altered if change == "evidence" else statement
        edited = render_body(title, statement, [(ref, quote)], header=prov.header())
        assert body != edited
        digest = env.store.put_text(edited, kind="artifact")
        env.conn.execute("UPDATE artifacts SET title=?, body_hash=?", (title, digest))
    problems = check_claim_support(ctx)
    assert len(problems) == 1 and "ar_report" in problems[0]
    assert "Creekside" not in problems[0]
