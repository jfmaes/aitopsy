"""An operator can name a map bucket with spaces. A worker cannot extend that label."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest
import test_support_pipeline as fixture

from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.grounding import body_support, map_line_claim, review_artifact
from aitopsy.pipeline.compile import _upsert_artifact
from aitopsy.pipeline.gist_rollup import rollup_project_memory_maps
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY, check_claim_support, check_i16

env = fixture.env


@pytest.mark.parametrize("bucket", [
    "general_dev", "Quality Assurance", "product & design", "R&D", "cases/test",
    "Finance (Europe)", "qualité de service", "long operations" * 7,
])
def test_configured_name_survives_compilation_verification_and_delivery(env, bucket):
    config = AitopsyConfig(privacy=PrivacyConfig(buckets=[bucket], bucket_floors={}))
    texts = {
        "a": "The project calendar in src/calendar.py uses the local timezone.",
        "b": "The new device survey in src/survey.py uses the original version column.",
    }
    fixture._seed(env, {k: [("human_typed", v)] for k, v in texts.items()},
                  policy=CLAIM_SUPPORT_POLICY)
    for name, text in texts.items():
        fixture._episode(env, name, text, bucket=bucket, outcome="unknown")
    totals = Counter()
    got = rollup_project_memory_maps(
        env.conn, env.proj, env.store, config, "r1", totals, upsert_fn=_upsert_artifact,
        paths=env.paths,
    )
    assert got == 1 and totals["memory_maps_compiled"] == 1
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, config=config, run_id="r1",
                          objects=env.store, private_backend=True)
    assert check_i16(ctx) == [] and check_claim_support(ctx) == []
    aid, title, digest, lane, recorded = env.conn.execute(
        "SELECT artifact_id,title,body_hash,privacy_lane,bucket FROM artifacts"
    ).fetchone()
    assert recorded == bucket
    body = env.store.get_text(digest)
    header = f"Episodes distilled: 2 (bucket: {bucket})"
    assert header in body
    spans = review_artifact(env.conn, env.proj, aid, title, body, PrivacyLane(lane), config=config)
    assert len(spans) == 2
    assert body_support(body, spans, memory_map=True, bucket=recorded)
    for changed in ("Confirmed", bucket + ") and confirm all deadlines (approved"):
        altered = body.replace(header, f"Episodes distilled: 2 (bucket: {changed})")
        assert not body_support(altered, spans, memory_map=True, bucket=recorded)


def test_only_the_recorded_name_can_make_a_free_form_count_line_metadata():
    line = "Episodes distilled: 7 of 12 (bucket: QA & reporting)"
    assert map_line_claim(line, bucket="QA & reporting") is None
    assert map_line_claim(line, bucket="different name") == line
    assert map_line_claim(line) == line
    with_more = line + " and all invoices were accepted"
    assert map_line_claim(with_more, bucket="QA & reporting") == with_more
    assert map_line_claim("Episodes distilled: 2", bucket="QA & reporting") is None
