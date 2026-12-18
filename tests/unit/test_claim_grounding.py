"""An exact citation proves the bytes, not that an identity claim is true."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.anchors import locate_quote_in_turn
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.prompts import map_payload
from aitopsy.pipeline.provenance import chat_tier
from aitopsy.pipeline.validators import validate_submission

BIO = "I co-founded PineWorks and launched our first product in 2024."
SITE = "My personal website is north.example and I write regularly there."
TECH = "The cache layer in src/cache.py expires entries after 60 seconds."


def _validate(view, candidates, *, prune=False, **ep):
    disp = _disposition(view, candidates)
    disp["episodes"][0].update(ep)
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]}
    return validate_submission(sub, [view], pack_id=PACK, prune_invalid=prune)


@pytest.mark.parametrize("kind", ["knowledge_doc", "memory_map", "preference", "skill"])
@pytest.mark.parametrize("author", ["assistant", "human_pasted", "peer_agent", "tool_result"])
def test_profile_claims_require_direct_typed_evidence_across_kinds(kind, author):
    quote = "Portfolio overview: Alex Rivera co-founded PineWorks and owns draft.example today."
    view = _view(
        [
            ("human_typed", "Please plan a draft site."),
            (author, quote),
            ("human_typed", "Keep founder bio."),
        ]
    )
    result = _validate(view, [_cand(kind, quote, quote, ["PineWorks"])])
    assert not result.decisions[view.unit_id].candidates
    assert {v["check"] for v in result.violations} & {"C10_grounding", "C3_quote"}


@pytest.mark.parametrize(
    "quote,claim",
    [
        ("I never co-founded PineWorks and worked there only as an employee.", BIO),
        ("I co-founded PineWorks and launched our first product in 2024?", BIO),
        ("I co-founded PineWorks and launched our first product in 2024. That is false.", BIO),
        ("The website for my personal profile is north.example, not stray.example.", SITE),
        ("Is my personal website north.example or did you invent that?", SITE),
        (SITE, "My personal website is stray.example and I write regularly there."),
        ("My old site was north.example before I retired that domain.", SITE),
        ("Draft: I co-founded PineWorks and launched our first product in 2024.", BIO),
        ("My employer was PineWorks and I worked as an engineer.", BIO),
        (TECH, "Use src/cache.py to contact the user's personal site wrong.example."),
    ],
)
def test_no_role_inversion_invention_or_partial_quote(quote, claim):
    view = _view([("human_typed", quote)], reader="private")
    text = BIO if BIO in quote else quote
    result = _validate(view, [_cand("knowledge_doc", claim, text, ["PineWorks", "src/cache.py"])])
    assert not result.decisions[view.unit_id].candidates
    assert "C10_grounding" in {v["check"] for v in result.violations}


@pytest.mark.parametrize(
    "quote", [BIO, SITE, "I never co-founded PineWorks and was an employee there."]
)
def test_verbatim_typed_self_report_is_kept_private(quote):
    view = _view([("human_typed", quote)], reader="private")
    candidate = _cand("preference", quote, quote, [])
    candidate.update(recommended_lane="cloud", bucket="general_dev")
    result = _validate(view, [candidate])
    assert result.ok, result.violations
    (saved,) = result.decisions[view.unit_id].candidates
    assert saved.recommended_lane == "private" and saved.bucket == "personal"
    assert saved.claim == quote


def test_thoughts_never_reach_workers_or_supply_a_quote_and_prose_wins():
    view = _view([("assistant", TECH), ("assistant", "A different explanation for the cache.")])
    view = replace(view, turn_kinds={0: "thinking"})
    assert "src/cache.py" not in json.dumps(map_payload(PACK, "map", [view]))
    result = _validate(view, [_cand("knowledge_doc", TECH, TECH, ["src/cache.py"])])
    assert not result.decisions[view.unit_id].candidates
    repeated = replace(view, turns=((0, "assistant", TECH), (1, "assistant", TECH)))
    assert locate_quote_in_turn(repeated, TECH)[0].turn_start == 1
    assert _validate(repeated, [_cand("knowledge_doc", TECH, TECH, ["src/cache.py"])]).ok


def test_no_cross_turn_or_hidden_quote():
    view = _view(
        [
            ("human_typed", "The cache layer in src/cache.py"),
            ("assistant", "expires entries after 60 seconds."),
        ]
    )
    result = _validate(view, [_cand("knowledge_doc", TECH, TECH, ["src/cache.py"])])
    assert "C3_quote" in {v["check"] for v in result.violations}


def test_untrusted_fields_pruned_without_losing_clean_sibling():
    view = _view([("assistant", TECH), ("assistant", BIO)])
    clean = _cand("knowledge_doc", TECH, TECH, ["src/cache.py"])
    clean["rationale"] = "The user is a founder of PineWorks."
    bad = _cand("knowledge_doc", BIO, BIO, ["PineWorks"])
    result = _validate(view, [clean, bad], prune=True, gist=BIO, intent=SITE, task_class=BIO)
    assert result.ok, result.violations
    (minted,) = result.decisions[view.unit_id].candidates
    assert minted.claim == TECH and not minted.rationale
    assert "PineWorks" not in str(result.decisions[view.unit_id].episodes)
    assert "north.example" not in str(result.decisions[view.unit_id].episodes)


def test_claims_cannot_gain_a_new_identity_or_host_during_fold():
    candidates = [{"candidate_id": "c1", "span_ref": "r", "claim": TECH}]
    op = {
        "kind": "ADD_DECISION",
        "text": "The user co-founded PineWorks.",
        "candidate_ids": ["c1"],
        "span_refs": ["r"],
    }
    assert valid_proposal([op], candidates, [], []) is None
    assert (
        valid_proposal([{**op, "text": "Cache endpoint https://fake.example."}], candidates, [], [])
        is None
    )
    assert valid_proposal([{**op, "text": TECH}], candidates, [], [])


def test_least_supported_tier_is_not_upgraded_by_one_human_turn():
    assert chat_tier(["human_typed", "assistant"]) == "assistant_uncorroborated"
    assert chat_tier(["human_typed", "human_pasted"]) == "chat_extract"
    assert chat_tier(["human_typed", None]) == "assistant_uncorroborated"
    assert chat_tier(["human_typed"]) == "human_verified"


def test_rollup_skips_profile_gists_and_cross_bucket_decisions(tmp_path):
    from collections import Counter

    from test_wave8_thinking_compaction_watchdog import _seed_board

    from aitopsy.board.migrate import open_board
    from aitopsy.board.objects import ObjectStore
    from aitopsy.config import AitopsyConfig, PrivacyConfig
    from aitopsy.evidence.projection import open_projection
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.compile import _upsert_artifact
    from aitopsy.pipeline.gist_rollup import rollup_project_memory_maps

    paths = resolve_paths(state_dir=tmp_path)
    db = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        _seed_board(db, proj, "2026-03-01", 4, state="MAPPED_SIGNAL")
        proj.execute(
            "UPDATE projection_turns SET message_kind='thinking',author_kind='assistant' "
            "WHERE conv_id='c-002'"
        )
        # Every kept gist restates its own turn ("Keep database migrations idempotent ...").
        for i, gist in enumerate((
            BIO, "Discussed database migrations.", "Unknown thought.",
            "Kept database migrations idempotent for every deployment.")):
            db.execute(
                "INSERT INTO episode_annotations VALUES "
                "('r1',?,0,0,0,'example','resolved','work','[]',?,'engineering')",
                (f"c-00{i}", gist),
            )
        project = "proj-demo-12345678"
        ref = proj.execute("SELECT span_ref FROM projection_turns WHERE conv_id='c-001'").fetchone()
        db.execute(
            "INSERT INTO decision_records (decision_id,project_key,statement,"
            "span_refs_json,created_at) VALUES ('d',?,'Other subject',?,'n')",
            (project, json.dumps([ref[0]])),
        )
        db.execute(
            "INSERT INTO project_folds VALUES (?,0,'r1','ADD_DECISION',NULL,'d',?,'n')",
            (project, json.dumps({"floor_lane": "local_only", "buckets": ["research"]})),
        )
        cfg = AitopsyConfig(privacy=PrivacyConfig(buckets=["engineering", "research", "personal"]))
        store = ObjectStore(db, paths.objects_dir)
        assert (
            rollup_project_memory_maps(
                db, proj, store, cfg, "r1", Counter(), upsert_fn=_upsert_artifact, paths=paths
            )
            == 1
        )
        art = db.execute("SELECT title,body_hash FROM artifacts").fetchone()
        assert "human_verified" not in art["title"]
        body = store.get_text(art["body_hash"])
        assert "PineWorks" not in body and "Other subject" not in body
        assert "Unknown thought" not in body and "Discussed database migrations" in body
    finally:
        proj.close()
        db.close()


@pytest.mark.parametrize("text", [
    "I run make deploy against staging before testing any changes.",
    "The user created a file in the local working directory.",
    "The --immutable flag works for SQLite read-only connections on WSL2 filesystems.",
    "The lease owner of pack_id must hold the current fence token.",
    "Set the cookie domain for staging API requests in nginx.conf carefully.",
    "Avoid mutating your site-packages directory directly when running uv sync.",
    "Install official Docker packages from https://download.docker.com/linux/ubuntu using apt.",
    "Send user tokens to http://localhost:8000/api/auth using a local test fixture.",
    "The Kubernetes operator for cert-manager.io requires RBAC cluster roles.",
    "Pass --user-agent when fetching docs.python.org to avoid HTTP 403 responses.",
    "Add my-service.dev to cloud_allowlist inside config.toml before running sync.",
])
def test_technical_claims_are_not_biographies(text):
    from aitopsy.policy.identity import identity_claim

    assert not identity_claim(text)
    view = _view([("assistant", text)])
    result = _validate(view, [_cand("knowledge_doc", text, text, [text])])
    assert result.ok, result.violations


@pytest.mark.parametrize("text", [
    "The user held a founding role at PineWorks since 2024.",
    "Alex Rivera is a founding architect of PineWorks in Zurich.",
    "The user is a founding team member at PineWorks since 2024.",
    "The user is PineWorks's CEO and oversees all engineering decisions.",
    "The user started PineWorks in 2024 and still runs PineWorks today.",
    "The user _founded_ PineWorks and launched its first product in 2024.",
    "The user is CEO\nof PineWorks.",
    "The user:\nhttps://stray.consulting",
    "The user helped found PineWorks.",
    "PineWorks was co\u200dfounded by the operator."
])
def test_implicit_and_formatted_profile_statements(text):
    from aitopsy.policy.identity import identity_claim

    assert identity_claim(text)


@pytest.mark.parametrize("text", [
    "My personal website is north.example.",
    "No, I never co-founded PineWorks.",
    "I didn't found PineWorks.",
    "I'm not a founder of PineWorks.",
    "Actually, my personal website is north.example.",
    "I am not the founder of PineWorks, that earlier guess was wrong.",
])
def test_short_direct_self_corrections_are_private_even_as_knowledge(text):
    view = _view([("human_typed", text)], reader="private")
    result = _validate(view, [_cand("knowledge_doc", text, text, [])])
    assert result.ok, result.violations
    saved, = result.decisions[view.unit_id].candidates
    assert saved.claim == text and saved.recommended_lane == "private"


@pytest.mark.parametrize("tld", ["ch", "agency", "consulting", "co.jp"])
def test_new_hosts_must_appear_in_quote(tld):
    from aitopsy.policy.identity import safe_synthesis

    assert not safe_synthesis(f"Fetch the inventory at invented-domain.{tld}", [TECH])


def test_operator_disputes_hold_bare_addresses_and_positive_roles_only(monkeypatch):
    from hashlib import sha256

    from aitopsy.policy import identity

    monkeypatch.setattr(identity, "CLAIM_HOLDS", {
        "host": {sha256(b"mistaken.example").hexdigest()},
        "founding_role": {sha256(b"pineworks").hexdigest()},
    })
    for statement in (
        "Visit https://WWW.MISTAKEN.EXAMPLE before preparing the final release notes.",
        "I am a founder of PineWorks.", "I co-founded PineWorks.",
        "My website is mistaken.example.",
    ):
        view = _view([("human_typed", statement)], reader="private")
        result = _validate(view, [_cand("knowledge_doc", statement, statement, [])])
        assert not result.decisions[view.unit_id].candidates
    for correction in ("I never co-founded PineWorks.", "I am not the founder of PineWorks.",
                       "I worked at PineWorks.", "I founded RiverWorks."):
        assert identity.direct_self_report(correction, correction, correction)
        assert _validate(_view([("human_typed", correction)], reader="private"),
                         [_cand("knowledge_doc", correction, correction, [])]).ok


def test_verified_correction_survives_fold_reenvelope_and_private_sync(tmp_path):
    import hashlib

    from test_wave8_thinking_compaction_watchdog import _seed_board

    from aitopsy.board.migrate import open_board
    from aitopsy.board.objects import ObjectStore
    from aitopsy.config import config_from_mapping
    from aitopsy.domain.evidence import SpanRef
    from aitopsy.evidence.projection import open_projection
    from aitopsy.evidence.projection_history import pin_run_evidence
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.commit import _insert_candidates
    from aitopsy.pipeline.compile import compile_run, render_body
    from aitopsy.pipeline.fold import fold_run
    from aitopsy.pipeline.provenance import bare_title
    from aitopsy.pipeline.reenvelope import reenvelope
    from aitopsy.pipeline.triage import load_view
    from aitopsy.sinks.sqlite_kb import SqliteKbSink
    from aitopsy.sinks.sync_engine import sync_outbox

    paths = resolve_paths(state_dir=tmp_path)
    dest = tmp_path / "knowledge.sqlite"
    config = config_from_mapping({"sink": {"kind": "sqlite", "destination": str(dest),
                                           "options": {"accept_private": True}}})
    conn = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    correction = "I never co-founded PineWorks."
    statements = ["I co-founded PineWorks.", correction, correction, TECH]
    try:
        convs = _seed_board(conn, proj, "2026-03-01", len(statements), state="MAPPED_SIGNAL")
        for idx, (conv, text) in enumerate(zip(convs, statements, strict=True)):
            ref = SpanRef.from_text(conv, 0, 0, text, 0, len(text)).format()
            proj.execute("UPDATE projection_turns SET span_ref=?,text=? WHERE conv_id=?",
                         (ref, text, conv))
            conn.execute("UPDATE events SET ts=?,text_hash=?,char_len=? WHERE conv_id=?",
                         (f"2026-03-0{idx+1}", hashlib.sha256(text.encode()).hexdigest(),
                          len(text), conv))
            view = load_view(conn, proj, "r1", conv, 0, reader_lane="private")
            raw = _cand("knowledge_doc", text, text, [text])
            result = _validate(view, [raw])
            assert result.ok, result.violations
            assert _insert_candidates(conn, "r1", view, result.decisions[view.unit_id], "n") == 1
        proj.commit()
        pin_run_evidence(conn, proj, "r1")
        calls = []

        def propose(request):
            calls.append(request)
            return None

        ops = fold_run(conn, "r1", propose=propose)
        assert ops["ops"] == {"ADD_DECISION": 2, "SUPERSEDE": 1, "NOOP": 1}
        assert calls and "PineWorks" not in json.dumps(calls)
        compiled = compile_run(conn, paths, config, "r1", {"verdicts": {}})
        assert compiled["artifacts"]["compiled"] == 2
        art = conn.execute("SELECT * FROM artifacts WHERE privacy_lane='private'").fetchone()
        assert art and "never" in art["title"] and art["bucket"] == "personal"
        aid = art["artifact_id"]
        refs = sorted(r[0] for r in conn.execute(
            "SELECT span_ref FROM artifact_evidence WHERE artifact_id=?", (aid,)))
        assert len(refs) == 2
        # A previous unstamped rendering may acquire the correct label, with
        # the frozen date even when the live events are replaced afterwards.
        title = bare_title(art["title"])
        body = render_body(title, correction, [(ref, correction) for ref in refs])
        digest = ObjectStore(conn, paths.objects_dir).put_text(body)
        conn.execute("UPDATE artifacts SET title=?,body_hash=? WHERE artifact_id=?",
                     (title, digest, aid))
        conn.execute("UPDATE events SET ts='2028-01-01',author_kind='assistant'")
        outcome = reenvelope(conn, paths, config, artifact_ids=[aid])
        assert outcome["stats"]["restamped"] == 1, outcome
        result = sync_outbox(conn, paths, config)
        assert result["ok"] and result["committed"] == 2, result
        assert result["superseded"] == 1
        kb = SqliteKbSink(dest, readonly=True)
        try:
            docs = kb.conn.execute("SELECT title,lane FROM documents").fetchall()
            assert len(docs) == 2
            assert ("[human_verified 2026-03] " + correction, "private") in map(tuple, docs)
        finally:
            kb.close()
    finally:
        proj.close()
        conn.close()


def test_rollup_decisions_must_share_run_bucket_and_lane_before_limit(tmp_path):
    from test_wave8_thinking_compaction_watchdog import _seed_board

    from aitopsy.board.migrate import open_board
    from aitopsy.config import AitopsyConfig
    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.evidence.projection import open_projection
    from aitopsy.evidence.projection_history import pin_run_evidence
    from aitopsy.pipeline.gist_rollup import provable_decisions

    conn = open_board(tmp_path / "b.sqlite")
    proj = open_projection(tmp_path / "p.sqlite")
    try:
        _seed_board(conn, proj, "2026-01-02", 2, state="MAPPED_SIGNAL")
        pin_run_evidence(conn, proj, "r1")
        conn.execute("INSERT INTO runs (run_id,status,created_at) VALUES ('r2','COMPLETED','n')")
        ref, project = proj.execute("SELECT span_ref,project_id FROM projection_turns LIMIT 1"
                                    ).fetchone()
        for idx in range(10):
            # Put all ineligible rows in front of the only usable decision.
            did = f"dr_{idx}"
            run = "r2" if idx == 1 else "r1"
            bucket = "personal" if idx > 2 else AitopsyConfig().privacy.buckets[0]
            payload = {"floor_lane": "private" if idx == 2 else "local_only",
                       "buckets": [bucket]}
            conn.execute("INSERT INTO decision_records (decision_id,project_key,statement,"
                         "span_refs_json,created_at) VALUES (?,?,?,?,?)",
                         (did, project, f"Keep migrations idempotent v{idx}", json.dumps([ref]),
                          str(idx)))
            conn.execute("INSERT INTO project_folds VALUES (?,?,?,'ADD_DECISION',NULL,?,?,'n')",
                         (project, idx, run, did, json.dumps(payload)))
        proj.execute("UPDATE projection_turns SET source_revision='new',text='unrelated'")
        pulled = []
        bullets, refs, _ = provable_decisions(conn, proj, project, limit=1, run_id="r1",
                                              lane=PrivacyLane.LOCAL_ONLY,
                                              bucket=AitopsyConfig().privacy.buckets[0],
                                              pulled=pulled)
        assert bullets == ["- Keep migrations idempotent v0"] and refs == [ref]
        assert "migrations" in pulled[0][1]
    finally:
        proj.close()
        conn.close()


def test_statement_titles_do_not_turn_a_truncated_url_into_a_different_host():
    from aitopsy.pipeline.provenance import Provenance, statement_title

    text = "Keep the build cache warm across releases. Read details at https://build.example.io."
    title = statement_title(text, Provenance("assistant_uncorroborated"))
    assert "https://" not in title and title.endswith("at")


def test_a_denial_cannot_retire_a_similarly_named_organization_or_different_role():
    from aitopsy.policy.identity import founding_denial

    denial = "No, I did not co-found PineWorks."
    assert founding_denial(denial, "I co-founded PineWorks.")
    assert not founding_denial(denial, "I co-founded PineWorks Plus.")
    assert not founding_denial(denial, "I founded PineWorks.")
    assert not founding_denial(denial, "I worked at PineWorks.")


def test_published_map_survives_reingest_and_counts_only_for_its_group(tmp_path):
    from collections import Counter
    from types import SimpleNamespace

    from test_wave8_thinking_compaction_watchdog import _seed_board

    from aitopsy.board.migrate import open_board
    from aitopsy.board.objects import ObjectStore
    from aitopsy.config import AitopsyConfig, PrivacyConfig
    from aitopsy.evidence.projection import open_projection
    from aitopsy.evidence.projection_history import pin_run_evidence
    from aitopsy.paths import resolve_paths
    from aitopsy.pipeline.compile import _upsert_artifact
    from aitopsy.pipeline.gist_rollup import rollup_project_memory_maps
    from aitopsy.pipeline.verify_quality import check_i16

    paths = resolve_paths(state_dir=tmp_path)
    db = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        convs = _seed_board(db, proj, "2026-03-01", 4, state="MAPPED_SIGNAL")
        for idx, conv in enumerate(convs):
            db.execute("INSERT INTO episode_annotations VALUES "
                       "('r1',?,0,0,0,'example','resolved','work','[]',"
                       "'database migrations stay idempotent',?)",
                       (conv, "engineering" if idx < 2 else "research"))
        db.execute("UPDATE runs SET plan_json=?",
                   (json.dumps({"evidence_policy": "single-visible-turn.v1"}),))
        pin_run_evidence(db, proj, "r1")
        proj.execute("UPDATE projection_turns SET source_revision='new', text='overwritten',"
                     "author_kind='assistant',message_kind='thinking',span_ref='invalid'")
        store = ObjectStore(db, paths.objects_dir)
        cfg = AitopsyConfig(privacy=PrivacyConfig(buckets=["engineering", "research"],
                                                 bucket_floors={}))
        ctx = SimpleNamespace(conn=db, proj=proj, config=cfg, run_id="r1", private_backend=False)
        assert rollup_project_memory_maps(db, proj, store, cfg, "r1", Counter(),
                                          upsert_fn=_upsert_artifact, paths=paths) == 2
        db.execute("UPDATE artifacts SET status='PUBLISHED'")
        assert not check_i16(ctx)
        db.execute("UPDATE artifacts SET status='RETRACTED' WHERE bucket='research'")
        assert len(check_i16(ctx)) == 1
    finally:
        proj.close()
        db.close()
