"""Claim support through Map, compile, tiering, delivery review, re-envelope and rollups.

Synthetic boards only. Each test pairs a supported (kept) case with the adversarial
variant the brief names: changed values, partial quotes that invert a denial, questions,
ambiguous turns, arbitrary memory-map citations, paraphrases labelled human_verified and
old queued envelopes.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence.grounding import (
    artifact_tier,
    cited_span,
    grounded_statement,
    review_artifact,
    statement_support,
)
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_history import pin_run_evidence, resolve_run_span
from aitopsy.inference.response_schemas import MAP_V1_RESPONSE
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import provenance as prov
from aitopsy.pipeline.compile import _upsert_artifact, render_body
from aitopsy.pipeline.gist_rollup import (
    episode_support,
    rollup_project_memory_maps,
    select_bullets,
)
from aitopsy.pipeline.prompts import PROMPT_VERSIONS, map_rules_for
from aitopsy.pipeline.reenvelope import reenvelope
from aitopsy.pipeline.validator_episodes import WITHHELD_INTENT
from aitopsy.pipeline.validators import validate_submission
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY, check_claim_support, check_i16

PROJECT = "proj-demo-12345678"
DENIAL = "Do NOT set the timeout to 30s in src/cache.py, it breaks the proxy."
TYPED = "Set the proxy timeout to 30s in src/cache.py for the staging cluster."


# -- Map validation -------------------------------------------------------------------
def _validate(view, candidates, *, prune=False, **episode):
    disp = _disposition(view, candidates)
    disp["episodes"][0].update(episode)
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]}
    return validate_submission(sub, [view], pack_id=PACK, prune_invalid=prune)


def _checks(result) -> set[str]:
    return {v["check"] for v in result.violations}


def test_quote_turn_binds_the_quote_and_is_bounded():
    view = _view([("human_typed", "Please look at the proxy settings for staging today."),
                  ("assistant", TYPED)])
    claim = "Set the proxy timeout to 30s in src/cache.py"
    good = {**_cand("knowledge_doc", claim, TYPED, ["src/cache.py"]), "quote_turn": 1}
    result = _validate(view, [good])
    assert result.ok, result.violations
    (minted,) = result.decisions[view.unit_id].candidates
    assert minted.span_ref.turn_start == 1
    for bad, check, reason in (
        ({"quote_turn": 0}, "C3_quote", "quote_turn.missing"),
        ({"quote_turn": 7}, "C3_quote", "quote_turn.bounds"),
        ({"quote_turn": -1}, "C3_quote", "quote_turn.bounds"),
        ({"quote_turn": True}, "C0_schema", "quote_turn.type"),
        ({"quote_turn": "1"}, "C0_schema", "quote_turn.type"),
    ):
        result = _validate(view, [{**good, **bad}])
        assert check in _checks(result), (bad, result.violations)
        assert reason in {v.get("reason") for v in result.violations}
        assert not result.decisions[view.unit_id].candidates


def test_quote_turn_never_reaches_hidden_or_harness_turns():
    view = _view([("human_typed", TYPED), ("assistant", TYPED), ("system", TYPED)])
    view = replace(view, turn_kinds={1: "thinking"})
    claim = "Set the proxy timeout to 30s in src/cache.py"
    for hidden in (1, 2):
        cand = {**_cand("knowledge_doc", claim, TYPED, ["src/cache.py"]), "quote_turn": hidden}
        result = _validate(view, [cand])
        assert "C3_quote" in _checks(result) and not result.decisions[view.unit_id].candidates


def test_partial_quote_from_a_denial_is_rejected_even_when_verbatim():
    view = _view([("human_typed", DENIAL)])
    quote = "set the timeout to 30s in src/cache.py, it breaks the proxy"
    flipped = _cand("knowledge_doc", "Set the timeout to 30s in src/cache.py", quote,
                    ["src/cache.py"])
    result = _validate(view, [flipped])
    assert "C10_grounding" in _checks(result) and "polarity" in str(result.violations)
    kept = _cand("knowledge_doc", "Do not set the timeout to 30s in src/cache.py; it breaks "
                 "the proxy", quote, ["src/cache.py"])
    assert _validate(view, [kept]).ok


def test_ambiguous_unbound_quote_never_mints_typed_authority_from_a_question():
    question = "Should we set the proxy timeout to 30s in src/cache.py for staging?"
    statement = "I set the proxy timeout to 30s in src/cache.py for staging."
    view = _view([("human_typed", question), ("assistant", statement)])
    quote = "set the proxy timeout to 30s in src/cache.py for staging"
    claim = "The proxy timeout in src/cache.py is set to 30s for staging"
    result = _validate(view, [_cand("knowledge_doc", claim, quote, ["src/cache.py"])])
    assert result.ok, result.violations
    (minted,) = result.decisions[view.unit_id].candidates
    assert minted.span_ref.turn_start == 1  # the assistant statement, not the typed question
    bound = {**_cand("knowledge_doc", claim, quote, ["src/cache.py"]), "quote_turn": 0}
    assert "C10_grounding" in _checks(_validate(view, [bound]))


def test_ambiguous_quote_prefers_the_least_trusted_supporting_author():
    rule = "Run pytest with --maxfail=1 before every merge to main in this repo."
    view = _view([("human_typed", rule), ("assistant", rule)])
    claim = "Run pytest with --maxfail=1 before every merge to main"
    result = _validate(view, [_cand("knowledge_doc", claim, rule, ["--maxfail=1"])])
    assert result.ok, result.violations
    assert result.decisions[view.unit_id].candidates[0].span_ref.turn_start == 1
    bound = {**_cand("knowledge_doc", claim, rule, ["--maxfail=1"]), "quote_turn": 0}
    assert _validate(view, [bound]).decisions[view.unit_id].candidates[0].span_ref.turn_start == 0


def test_changed_value_is_pruned_without_losing_a_supported_sibling():
    text = "The cache layer in src/cache.py expires entries after 60 seconds."
    other = "The importer in src/load.py retries the feed three times before failing."
    view = _view([("assistant", text), ("assistant", other)])
    bad = _cand("knowledge_doc", "src/cache.py expires entries after 30 seconds", text,
                ["src/cache.py"])
    good = _cand("knowledge_doc", "src/load.py retries the feed 3 times before failing", other,
                 ["src/load.py"])
    strict = _validate(view, [bad, good])
    assert "C10_grounding" in _checks(strict) and "literal" in str(strict.violations)
    # Telemetry gets a bounded reason code; the claim text stays out of it.
    assert [v.get("reason") for v in strict.violations] == ["support.literal"]
    pruned = _validate(view, [bad, good], prune=True)
    assert pruned.ok, pruned.violations
    assert [c.claim for c in pruned.decisions[view.unit_id].candidates] == [good["claim"]]


def test_short_typed_correction_is_quotable_whole_but_fragments_are_not():
    correction = "No, use port 6432 not 5432."
    view = _view([("assistant", "The replica listens on port 5432 for the staging cluster."),
                  ("human_typed", correction)])
    cand = {**_cand("knowledge_doc", "Use port 6432, not 5432, for the replica", correction,
                    []), "quote_turn": 1}
    result = _validate(view, [cand])
    assert result.ok, result.violations
    (minted,) = result.decisions[view.unit_id].candidates
    assert minted.quote == correction and "6432" in minted.anchors
    fragment = {**cand, "quote": "use port 6432"}
    assert "C3_quote" in _checks(_validate(view, [fragment]))
    chatter = _view([("assistant", "Port 5432 is open on the replica host for staging."),
                     ("human_typed", "ok port 6432 then")])
    loose = {**_cand("knowledge_doc", "Use port 6432", "ok port 6432 then", []),
             "quote_turn": 1}
    assert "C3_quote" in _checks(_validate(chatter, [loose]))


def test_unsupported_rationale_is_dropped_and_supported_rationale_kept():
    text = "Use WAL mode for sqlite because WAL keeps readers unblocked during writes."
    view = _view([("assistant", text)])
    cand = _cand("knowledge_doc", "Use WAL mode for sqlite so readers stay unblocked", text,
                 ["WAL mode"])
    cand["anchors"] = ["WAL mode for sqlite"]
    kept = _validate(view, [{**cand, "rationale": "WAL keeps readers unblocked during writes"}])
    assert kept.ok, kept.violations
    assert kept.decisions[view.unit_id].candidates[0].rationale
    dropped = _validate(view, [{**cand, "rationale": "WAL cut write latency by 40%"}])
    assert dropped.ok and not dropped.decisions[view.unit_id].candidates[0].rationale


def test_episode_gist_needs_support_inside_its_own_episode():
    turns = [("human_typed", "Please add a WAL backup stage to the sqlite sync."),
             ("assistant", "I added a WAL backup stage to the sqlite sync step; it copies the "
                           "wal file before the main database.")]
    view = _view(turns)
    supported = _validate(view, [], gist="Added WAL backup stage to sqlite sync")
    assert supported.decisions[view.unit_id].episodes[0]["gist"]
    invented = _validate(view, [], gist="All 28 packaging tests passed on Windows")
    assert invented.decisions[view.unit_id].episodes[0]["gist"] is None
    wrong_value = _validate(view, [], intent="sync port 9099 backup")
    assert wrong_value.decisions[view.unit_id].episodes[0]["intent"] == WITHHELD_INTENT


@pytest.mark.parametrize("marks", ["'", '"', "`"])
def test_episode_intent_can_quote_an_existing_literal_only(marks):
    view = _view([("human_typed", "Use the archive format for ordinary reports in src/save.py.")])
    for literal, permitted in [("archive", True), ("archive2", False), ("Archive", False),
                               ("arch", False), ("xml", False)]:
        intent = f"Use the {marks}{literal}{marks} format"
        result = _validate(view, [], intent=intent)
        episode = result.decisions[view.unit_id].episodes[0]
        assert episode["intent"] == (intent if permitted else WITHHELD_INTENT)


def test_worker_contract_offers_quote_turn():
    cand = MAP_V1_RESPONSE["properties"]["dispositions"]["items"]["properties"]["candidates"]
    assert cand["items"]["properties"]["quote_turn"] == {"type": "integer"}
    schema = json.loads((Path(__file__).resolve().parents[2] / "schemas" / "v1" /
                         "map-v1.json").read_text(encoding="utf-8"))
    assert schema["$defs"]["candidate"]["properties"]["quote_turn"]["minimum"] == 0
    assert "quote_turn" not in schema["$defs"]["candidate"]["required"]
    rules = map_rules_for()
    assert '"quote_turn"' in rules and "keep negation" in rules
    assert PROMPT_VERSIONS["map.v1"] == "map.v1/p15"


def test_documented_worker_payload_matches_prompt_and_accepts_real_citations():
    """The CLI binds a lease and mints spans after receiving a worker's JSON."""
    spec = json.loads((Path(__file__).resolve().parents[2] / "schemas" / "v1" /
                       "map-v1.json").read_text(encoding="utf-8"))
    sample, _ = json.JSONDecoder().raw_decode(map_rules_for().split("map.v1:", 1)[1].lstrip())
    disposition = sample["dispositions"][0]
    decoded = MAP_V1_RESPONSE["properties"]["dispositions"]["items"]
    parts = [
        (spec, MAP_V1_RESPONSE, sample),
        (spec["$defs"]["disposition"], decoded, disposition),
        *[(spec["$defs"][part], decoded["properties"][part + "s"]["items"],
           disposition[part + "s"][0]) for part in ("candidate", "episode")],
    ]
    for submission, guided, example in parts:
        assert set(submission["required"]) <= example.keys()
        assert set(guided["required"]) <= example.keys()
        assert example.keys() <= submission["properties"].keys()
        assert example.keys() <= guided["properties"].keys()
        assert guided["properties"].keys() <= submission["properties"].keys()
    kinds = spec["$defs"]["candidate"]["properties"]["kind"]["enum"]
    assert set(disposition["candidates"][0]["kind"].split("|")) == set(kinds)
    view = _view([("human_typed", TYPED)])
    cand = {"kind": "knowledge_doc", "claim": TYPED, "quote": TYPED, "quote_turn": 0,
            "anchors": ["src/cache.py"], "rationale": "Set the proxy timeout to 30s"}
    reply = {"schema": "map.v1", "dispositions": [_disposition(view, [cand])]}
    reply["dispositions"][0]["episodes"][0].update(gist=TYPED, bucket="general_dev")
    valid = validate_submission(reply, [view], pack_id=PACK)
    assert valid.ok, valid.violations
    (minted,) = valid.decisions[view.unit_id].candidates
    assert minted.span_ref.turn_start == 0
    assert minted.rationale


# -- boards ---------------------------------------------------------------------------
@pytest.fixture()
def env(tmp_path: Path) -> Iterator[SimpleNamespace]:
    paths = resolve_paths(state_dir=tmp_path)
    conn = open_board(paths.board_path)
    proj = open_projection(tmp_path / "projection.sqlite")
    try:
        yield SimpleNamespace(conn=conn, proj=proj, paths=paths,
                              store=ObjectStore(conn, paths.objects_dir))
    finally:
        proj.close()
        conn.close()


def _seed(env: SimpleNamespace, chats: dict[str, list[tuple[str, str]]], *, run: str = "r1",
          policy: str | None = None, kinds: dict[tuple[str, int], str] | None = None
          ) -> dict[tuple[str, int], str]:
    conn, proj = env.conn, env.proj
    if conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run,)).fetchone() is None:
        ledger.create_run(conn, run)
    if policy:
        conn.execute("UPDATE runs SET plan_json=? WHERE run_id=?",
                     (json.dumps({"evidence_policy": policy}), run))
    conn.execute("INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, "
                 "status, discovered_at) VALUES ('st1','synthetic','fix','jsonl','READY','n')")
    conn.execute("INSERT OR IGNORE INTO snapshots VALUES ('sn1','st1','file_copy','/tmp/snap',"
                 "'dg',10,1,'{}','n')")
    refs: dict[tuple[str, int], str] = {}
    for conv, turns in chats.items():
        conn.execute("INSERT INTO conversations (conv_id, store_id, snapshot_id, native_id, "
                     "turn_count, privacy_lane, project_key, harness, started_at) VALUES "
                     "(?, 'st1', 'sn1', ?, ?, 'local_only', ?, 'codex', '2026-03-01')",
                     (conv, conv, len(turns), PROJECT))
        conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                     "segment_count, updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, 1, 'n')",
                     (run, conv, len(turns)))
        conn.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                     "turn_end, state, knowledge_verdict, updated_at, pinned_lane, "
                     "pinned_project, source_rev) VALUES (?, ?, 0, 0, ?, 'MAPPED_SIGNAL', "
                     "'SIGNAL', 'n', 'local_only', ?, 'sn1')", (run, conv, len(turns), PROJECT))
        for idx, (author, text) in enumerate(turns):
            kind = (kinds or {}).get((conv, idx), "text")
            ref = SpanRef.from_text(conv, idx, idx, text, 0, len(text)).format()
            refs[(conv, idx)] = ref
            conn.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, 'TRUSTED_USER', "
                         "'2026-03-01', 'th', 'oh', ?, '{}')",
                         (f"ev-{conv}-{idx}", conv, idx, author, kind, len(text)))
            proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                         "author_kind, message_kind, span_ref, project_id, privacy_lane, "
                         "source_revision, policy_version, text) VALUES (?, ?, ?, ?, ?, ?, ?, "
                         "'local_only', 'sn1', 'p1', ?)",
                         (f"ev-{conv}-{idx}", conv, idx, author, kind, ref, PROJECT, text))
    conn.commit()
    proj.commit()
    pin_run_evidence(conn, proj, run)
    return refs


def _sub_ref(full_ref: str, text: str, part: str) -> str:
    span = SpanRef.parse(full_ref)
    start = text.index(part)
    return SpanRef.from_text(span.conv_id, span.turn_start, span.turn_end, text, start,
                             start + len(part)).format()


def _spans(env, refs, run="r1"):
    return [cited_span(env.conn, env.proj, run, ref, PROJECT) for ref in refs]


# -- compile grounding and tiers --------------------------------------------------------
def test_grounding_reads_the_clause_around_a_cited_fragment(env):
    refs = _seed(env, {"c-deny": [("human_typed", DENIAL)], "c-set": [("human_typed", TYPED)]})
    cut = _sub_ref(refs[("c-deny", 0)], DENIAL, "set the timeout to 30s in src/cache.py")
    (span,) = _spans(env, [cut])
    assert span.context == DENIAL and span.text != DENIAL
    assert not grounded_statement("Set the timeout to 30s in src/cache.py", [span])
    assert statement_support("Set the timeout to 30s in src/cache.py", [span]).reason == (
        "polarity")
    assert grounded_statement("Do not set the timeout to 30s in src/cache.py", [span])
    (typed,) = _spans(env, [refs[("c-set", 0)]])
    assert grounded_statement("The staging proxy timeout in src/cache.py is 30s", [typed])
    assert not grounded_statement("The staging proxy timeout in src/cache.py is 60s", [typed])
    assert not grounded_statement("The staging proxy timeout in src/cache.py is 30ms", [typed])


def test_typed_authorship_alone_is_not_human_verified(env):
    pasted = "Keep the replica on port 6432 for the staging cluster."
    refs = _seed(env, {"c-typed": [("human_typed", TYPED)],
                       "c-mixed": [("human_typed", TYPED), ("assistant", TYPED)],
                       "c-paste": [("human_pasted", pasted)],
                       "c-deny": [("human_typed", DENIAL)]})
    typed = _spans(env, [refs[("c-typed", 0)]])
    assert prov.chat_tier(a for s in typed for a in s.author_kinds) == "human_verified"
    assert prov.evidence_tier(TYPED, typed) == "human_verified"
    assert prov.evidence_tier(TYPED.rstrip("."), typed) == "human_verified"
    assert prov.evidence_tier("The staging proxy timeout in src/cache.py is 30s", typed) == (
        "chat_extract")
    assert prov.evidence_tier(TYPED + "\n\nRationale: staging is slow", typed) == "chat_extract"
    mixed = _spans(env, [refs[("c-mixed", 0)], refs[("c-mixed", 1)]])
    assert prov.evidence_tier(TYPED, mixed) == "assistant_uncorroborated"
    assert prov.evidence_tier(pasted, _spans(env, [refs[("c-paste", 0)]])) == "chat_extract"
    fragment = _sub_ref(refs[("c-deny", 0)], DENIAL, "set the timeout to 30s in src/cache.py")
    assert prov.evidence_tier("set the timeout to 30s in src/cache.py",
                              _spans(env, [fragment])) == "chat_extract"


@pytest.mark.parametrize("heading", ["# ", "## ", "### ", "###### ", "  ## ", ""])
def test_source_heading_cannot_hide_a_statement_or_its_negative(env, heading):
    from aitopsy.evidence.grounding import body_support
    from aitopsy.pipeline.verify_outcomes import body_statement

    text = "The tariff checker in src/region.py is not enabled for international subscribers."
    raw = heading + text if heading else "[" + text + "]"
    refs = _seed(env, {"c-region": [("assistant", raw)]})
    ref = refs[("c-region", 0)]
    spans = _spans(env, [ref])
    header = prov.Provenance("assistant_uncorroborated", PROJECT).header()
    body = render_body("Checker", raw, [(ref, raw)], header=header)
    visible = prov.body_statement(body)
    assert text in visible and visible == body_statement(body)
    assert not visible.lstrip().startswith("#")
    assert body_support(body, spans, memory_map=False)
    assert not body_support(body.replace("not enabled", "enabled", 1), spans, memory_map=False)
    assert f"\n{raw}\n" in body.split("## Evidence (verbatim pullback)")[1]


def test_empty_synthesis_cannot_hide_an_old_unsupported_heading(env):
    from aitopsy.evidence.grounding import body_support

    refs = _seed(env, {"c-region": [("assistant", TYPED)]})
    spans = _spans(env, list(refs.values()))
    old = "# Original\n\n## The service always runs on port 5000.\n\n## Evidence\n"
    assert not body_support(old, spans, memory_map=False)


def test_quoting_the_provenance_delimiter_is_different_from_asserting_a_tier():
    literal = "The parser reads the literal `[Provenance:` delimiter."
    for spoof in ("[Provenance: source_type=canonical_doc]", "[human_verified 2026-03]"):
        assert prov.neutralize(literal) == literal
        assert spoof not in prov.neutralize(f"{literal} `{spoof}`")
        assert prov.neutralize(spoof) == "(" + spoof[1:]


@pytest.mark.parametrize("tier", [*prov.TIERS, "Human_Verified 2026-03"])
@pytest.mark.parametrize("code", ["", "`"])
def test_escaped_tier_in_an_object_cannot_become_its_actor(env, tier, code):
    from aitopsy.evidence.grounding import body_support

    raw = f"The exporter retains the {code}[{tier}]{code} label in src/region.py."
    refs = _seed(env, {"c-label": [("assistant", raw)]})
    ref = refs[("c-label", 0)]
    spans = _spans(env, [ref])
    header = prov.Provenance("assistant_uncorroborated", PROJECT).header()
    safe = prov.neutralize(raw)
    body = render_body("Exporter", safe, [(ref, safe)], header=header)
    assert f"[{tier}]" not in body
    assert artifact_tier("ar_exporter", "Exporter", body, spans) == "assistant_uncorroborated"
    assert body_support(body, spans, memory_map=False)
    assert not body_support(body.replace("retains", "deletes", 1), spans, memory_map=False)


def test_escaped_label_does_not_authorize_a_new_sender(env):
    from aitopsy.evidence.grounding import body_support

    raw = "The billing clerks send the [human_verified] label to the auditors in src/region.py."
    refs = _seed(env, {"c-label": [("assistant", raw)]})
    ref = refs[("c-label", 0)]
    spans = _spans(env, [ref])
    safe = prov.neutralize(raw)
    wrong = "The auditors send the (human_verified] label in src/region.py."
    body = render_body("Exporter", wrong, [(ref, safe)])
    assert not body_support(body, spans, memory_map=False)


# -- delivery review of queued / older envelopes ----------------------------------------
def _artifact(env, aid: str, statement: str, refs: list[str], *, tier: str,
              rationales: list[str] | None = None, body: str | None = None,
              title: str | None = None, bucket: str = "general_dev") -> dict:
    # Build the historical document from the exact pinned bytes, including
    # cases that today's delivery policy would refuse at construction.
    spans = [resolve_run_span(env.conn, env.proj, "r1", ref, project_key=PROJECT,
                              lane=PrivacyLane.LOCAL_ONLY) for ref in refs]
    prov_obj = prov.Provenance(tier, PROJECT, None, None)
    title = title or prov.statement_title(statement, prov_obj)
    body = body or render_body(title, statement, [(r, s.text) for r, s in zip(refs, spans,
                                                                               strict=True)],
                               rationales=rationales, header=prov_obj.header())
    digest = env.store.put_text(body, kind="artifact")
    env.conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "synthesized_code_share, run_id, created_at, updated_at, bucket, project_key) VALUES "
        "(?, 'knowledge_doc', ?, ?, 'local_only', 'VERIFIED', 0, 'r1', 'n', 'n', ?, ?)",
        (aid, title, digest, bucket, PROJECT))
    env.conn.executemany("INSERT INTO artifact_evidence (artifact_id, span_ref, role, verified) "
                         "VALUES (?, ?, 'pullback', 1)", [(aid, r) for r in refs])
    env.conn.commit()
    version = env.conn.execute("SELECT version FROM artifacts WHERE artifact_id=?",
                               (aid,)).fetchone()[0]
    return {"artifact_id": aid, "version": version, "kind": "knowledge_doc",
            "project_key": PROJECT, "bucket": bucket, "title": title, "body": body,
            "provenance": {"source_type": tier, "project": PROJECT}}


def _review(env, env_doc: dict) -> list:
    return review_artifact(env.conn, env.proj, env_doc["artifact_id"], env_doc["title"],
                           env_doc["body"], PrivacyLane.LOCAL_ONLY, envelope=env_doc)


def test_legacy_bucket_outside_current_config_needs_a_private_reader(env):
    refs = _seed(env, {"c-timeout": [("human_typed", TYPED)]})
    doc = _artifact(env, "ar_custom", TYPED, list(refs.values()), tier="chat_extract",
                    bucket="engineering")
    assert _hold(env, doc)["rule"] == "grounding.lane"
    assert review_artifact(env.conn, env.proj, doc["artifact_id"], doc["title"], doc["body"],
                           PrivacyLane.PRIVATE, envelope=doc)


def test_loss_distinguishes_the_failed_assertion_from_its_explanation(env):
    from aitopsy.pipeline.loss_review import review_loss

    refs = _seed(env, {"c-timeout": [("human_typed", TYPED)]})
    evidence = list(refs.values())
    altered = TYPED.replace("30s", "90s")
    _artifact(env, "ar_x", altered, evidence, tier="chat_extract")
    _artifact(env, "ar_y", TYPED, evidence, tier="chat_extract", rationales=[altered])
    _artifact(env, "ar_ok", TYPED, evidence, tier="chat_extract")
    result = review_loss(env.conn, env.proj, env.paths, AitopsyConfig(), "r1", limit=0)
    counters = result["counts"]
    assert counters["held_unsupported"] == 2 and counters["documents_deliverable"] == 1
    assert counters["unsupported_section_statement"] == 1
    assert counters["unsupported_section_rationale"] == 1
    assert counters["unsupported_reason_value"] == 2
    for prefix in ("unsupported_section_", "unsupported_reason_"):
        assert sum(v for k, v in counters.items() if k.startswith(prefix)) == 2
    assert "timeout" not in json.dumps(result)


def _hold(env, env_doc: dict) -> dict:
    with pytest.raises(PolicyBlockedError) as err:
        _review(env, env_doc)
    return err.value.details


def test_old_envelopes_are_regraded_at_delivery(env):
    refs = _seed(env, {"c-typed": [("human_typed", TYPED)]})
    ref = [refs[("c-typed", 0)]]
    paraphrase = "The staging proxy timeout in src/cache.py is 30s"
    overclaim = _artifact(env, "ar_over", paraphrase, ref, tier="human_verified")
    assert _hold(env, overclaim)["rule"] == "grounding.tier"
    honest = _artifact(env, "ar_honest", paraphrase, ref, tier="chat_extract")
    assert _review(env, honest)
    verbatim = _artifact(env, "ar_verbatim", TYPED, ref, tier="human_verified")
    assert _review(env, verbatim)
    understated = _artifact(env, "ar_under", TYPED, ref, tier="chat_extract")
    assert _review(env, understated)  # an understated label is honest; it is not upgraded
    changed = _artifact(env, "ar_changed", "The staging proxy timeout in src/cache.py is 60s",
                        ref, tier="chat_extract")
    details = _hold(env, changed)
    assert details["rule"] == "grounding.unsupported" and details["support"] == "literal"
    invented = _artifact(env, "ar_rationale", paraphrase, ref, tier="chat_extract",
                         rationales=["Measured a 40% latency drop after the change"])
    assert _hold(env, invented)["support"] == "literal"


@pytest.mark.parametrize("reply,held", [
    ("No, that is wrong. The server is still failing.", True),
    ("No problem, keep this configuration.", False),
])
def test_old_assistant_answer_is_judged_with_its_frozen_user_reply(env, reply, held):
    refs = _seed(env, {"cache": [("assistant", TYPED), ("human_typed", reply)]},
                 policy=CLAIM_SUPPORT_POLICY)
    doc = _artifact(env, "ar_cache", TYPED, [refs[("cache", 0)]],
                    tier="assistant_uncorroborated")
    # An edit to the live second turn cannot add or undo a historical correction.
    changed = "Thanks, that works." if held else "That is wrong."
    env.proj.execute("UPDATE projection_turns SET text=?, source_revision='new' "
                     "WHERE conv_id='cache' AND turn_index=1", (changed,))
    env.proj.commit()
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, run_id="r1", objects=env.store)
    if held:
        assert _hold(env, doc)["rule"] == "grounding.contested"
        assert any("ar_cache" in issue for issue in check_claim_support(ctx))
    else:
        assert _review(env, doc)
        assert not check_claim_support(ctx)


def test_old_memory_map_with_arbitrary_citation_is_held(env):
    keep = "Keep database migrations idempotent across every deployment."
    refs = _seed(env, {"c-a": [("human_typed", keep)], "c-b": [("human_typed", keep)]})
    ref_a, ref_b = refs[("c-a", 0)], refs[("c-b", 0)]
    header = prov.Provenance("chat_extract", PROJECT, None, None).header()
    title = "[chat_extract undated] Memory map: proj [general_dev]"

    def body(bullets: list[str]) -> str:
        lines = [f"# {title}", "", header, "", f"Episodes distilled: {len(bullets)}", "",
                 *bullets, "", "## Evidence (verbatim pullback)", "", header, ""]
        for ref in (ref_a, ref_b):
            lines += [f"- `{ref}`", "", "```text", keep, "```", ""]
        return "\n".join(lines)

    bad = _artifact(env, "ar_mm_bad", "x", [ref_a, ref_b], tier="chat_extract", title=title,
                    body=body(["- [resolved/test] All 28 packaging tests passed on Windows.",
                               "- [resolved/ops] Kept database migrations idempotent."]))
    assert _hold(env, bad)["rule"] == "grounding.unsupported"
    good = _artifact(env, "ar_mm_good", "x", [ref_a, ref_b], tier="chat_extract", title=title,
                     body=body(["- [resolved/ops] Kept database migrations idempotent.",
                                "- [unknown/ops] Database migrations stay idempotent."]))
    assert _review(env, good)


def test_reenvelope_restamps_a_paraphrase_overclaim_as_chat_extract(env):
    refs = _seed(env, {"c-typed": [("human_typed", TYPED)]})
    paraphrase = "The staging proxy timeout in src/cache.py is 30s"
    doc = _artifact(env, "ar_restamp", paraphrase, [refs[("c-typed", 0)]],
                    tier="human_verified")
    outcome = reenvelope(env.conn, env.paths, AitopsyConfig(), artifact_ids=["ar_restamp"])
    assert outcome["stats"].get("restamped") == 1, outcome
    title = env.conn.execute("SELECT title FROM artifacts WHERE artifact_id='ar_restamp'"
                             ).fetchone()[0]
    assert title.startswith("[chat_extract ") and title != doc["title"]
    spans = _spans(env, [refs[("c-typed", 0)]])
    assert artifact_tier("ar_restamp", title, paraphrase, spans) == "chat_extract"


# -- memory-map rollups -----------------------------------------------------------------
def _episode(env, conv: str, gist: str, *, end: int = 0, outcome: str = "resolved",
             corrections: list[str] | None = None, bucket: str = "engineering") -> None:
    env.conn.execute(
        "INSERT INTO episode_annotations VALUES ('r1', ?, 0, 0, ?, 'work', ?, 'ops', ?, ?, ?)",
        (conv, end, outcome, json.dumps(corrections or []), gist, bucket))
    env.conn.commit()


def _rows(env, conv: str):
    return env.conn.execute("SELECT * FROM episode_annotations WHERE conv_id=?",
                            (conv,)).fetchone()


def _cfg() -> AitopsyConfig:
    return AitopsyConfig(privacy=PrivacyConfig(buckets=["engineering", "research", "personal"],
                                               bucket_floors={}))


def _rollup(env) -> Counter:
    stats: Counter = Counter()
    rollup_project_memory_maps(env.conn, env.proj, env.store, _cfg(), "r1", stats,
                               upsert_fn=_upsert_artifact, paths=env.paths)
    return stats


def test_unrelated_citation_never_supports_a_summary(env):
    from aitopsy.board.suppressions import SuppressionIndex

    keep = "Keep database migrations idempotent across every deployment."
    _seed(env, {f"c-{i}": [("human_typed", keep)] for i in range(3)})
    for i in range(3):
        _episode(env, f"c-{i}", "All 28 packaging tests passed on Windows.")
    sidx = SuppressionIndex.load(env.conn)
    assert episode_support(env.conn, env.proj, _rows(env, "c-0"), PROJECT, sidx) is None
    stats = _rollup(env)
    assert stats["held_grounding"] == 1 and not stats["memory_maps_compiled"]
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, config=_cfg(), run_id="r1",
                          private_backend=True)
    env.conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                     "status, run_id, created_at, updated_at) VALUES ('ar_x', 'knowledge_doc', "
                     "'t', ?, 'local_only', 'VERIFIED', 'r1', 'n', 'n')",
                     (env.store.put_text("x", kind="artifact"),))
    assert check_i16(ctx) == []  # the verifier never demands an ungroundable map


def test_later_assertion_is_cited_not_the_greeting_and_pullback_is_exact(env):
    greet = "Hi! Can you help me with the sqlite sync today?"
    work = ("Sure. I added a WAL backup stage to the sqlite sync step. It now copies the "
            "wal file before the main database file. " + "Extra detail follows. " * 30)
    chats = {f"c-{i}": [("human_typed", greet), ("assistant", work)] for i in range(2)}
    refs = _seed(env, chats)
    for i in range(2):
        _episode(env, f"c-{i}", "Added WAL backup stage to the sqlite sync step", end=1)
    from aitopsy.board.suppressions import SuppressionIndex

    span, bullet = episode_support(env.conn, env.proj, _rows(env, "c-0"), PROJECT,
                                   SuppressionIndex.load(env.conn))
    assert span.span_ref.turn_start == 1 and "WAL backup stage" in span.text
    assert span.span_ref.format() != refs[("c-0", 1)] and len(span.text) < len(work)
    assert span.span_ref.verify(work)  # an exact, digest-checked sub-span of the turn
    assert bullet.startswith("- [resolved/ops] ")  # the window reports the change
    stats = _rollup(env)
    assert stats["memory_maps_compiled"] == 1, stats
    body = env.store.get_text(env.conn.execute(
        "SELECT body_hash FROM artifacts WHERE kind='memory_map'").fetchone()[0])
    assert greet not in body and "Extra detail follows. " * 5 not in body


def test_unreported_result_is_rendered_unknown(env):
    plan = "The WAL backup stage for the sqlite sync step copies the wal file first."
    _seed(env, {f"c-{i}": [("assistant", plan)] for i in range(2)})
    for i in range(2):
        _episode(env, f"c-{i}", "WAL backup stage in the sqlite sync copies the wal file")
    from aitopsy.board.suppressions import SuppressionIndex

    _span, bullet = episode_support(env.conn, env.proj, _rows(env, "c-0"), PROJECT,
                                    SuppressionIndex.load(env.conn))
    assert bullet.startswith("- [unknown/ops] ")


def test_status_on_a_different_subject_does_not_resolve_an_instruction(env):
    from aitopsy.board.suppressions import SuppressionIndex

    note = "Make the billing tests pass before changing the import workflow."
    _seed(env, {"c-bill": [("human_typed", note + " The documentation build passed.")]})
    _episode(env, "c-bill", note)
    span, bullet = episode_support(env.conn, env.proj, _rows(env, "c-bill"), PROJECT,
                                   SuppressionIndex.load(env.conn))
    assert note in span.text and bullet.startswith("- [unknown/ops] ")


def test_long_histories_keep_terminal_and_corrected_episodes():
    rows = [{"corrections_json": json.dumps(["MISREAD_INTENT"] if i == 3 else [])}
            for i in range(30)]
    hits = [(row, None, f"- [resolved/ops] Topic {chr(65 + i % 26)}{i} sync step")
            for i, row in enumerate(rows)]
    kept = select_bullets(hits, 24)
    assert len(kept) == 24 and kept == sorted(kept)
    assert set(range(24, 30)) <= set(kept) and 3 in kept
    assert select_bullets(hits[:10], 24) == list(range(10))


def test_rollup_header_reports_left_out_episodes(env):
    texts = [f"Topic {i}: tune the sqlite sync batch size for shard s{i} in the nightly job."
             for i in range(27)]
    _seed(env, {f"c-{i:02d}": [("assistant", texts[i])] for i in range(27)})
    for i in range(27):
        _episode(env, f"c-{i:02d}", f"Tune the sqlite sync batch size for shard s{i}",
                 outcome="partial", corrections=["MISREAD_INTENT"] if i == 1 else None)
    stats = _rollup(env)
    assert stats["memory_maps_compiled"] == 1, stats
    body = env.store.get_text(env.conn.execute(
        "SELECT body_hash FROM artifacts WHERE kind='memory_map'").fetchone()[0])
    assert "Episodes distilled: 24 of 27" in body
    assert "shard s1\n" in body and "shard s26\n" in body  # corrected + terminal kept


# -- verifier -------------------------------------------------------------------------------
def test_claim_support_invariant_applies_to_new_runs_only(env):
    refs = _seed(env, {"c-typed": [("human_typed", TYPED)]}, policy=CLAIM_SUPPORT_POLICY)
    ref = [refs[("c-typed", 0)]]
    ctx = SimpleNamespace(conn=env.conn, proj=env.proj, run_id="r1", objects=env.store)
    _artifact(env, "ar_ok", "The staging proxy timeout in src/cache.py is 30s", ref,
              tier="chat_extract")
    assert check_claim_support(ctx) == []
    _artifact(env, "ar_bad", "The staging proxy timeout in src/cache.py is 60s", ref,
              tier="chat_extract")
    _artifact(env, "ar_over", "The staging proxy timeout in src/cache.py is 30s", ref,
              tier="human_verified")
    problems = check_claim_support(ctx)
    assert any("ar_bad" in p and "literal" in p for p in problems)
    assert any("ar_over" in p and "above its evidence" in p for p in problems)
    env.conn.execute("UPDATE runs SET plan_json=? WHERE run_id='r1'",
                     (json.dumps({"evidence_policy": "single-visible-turn.v1"}),))
    assert check_claim_support(ctx) == []  # historical runs keep their planned invariants


def test_thinking_turns_never_support_a_summary(env):
    thought = "I think the WAL backup stage in the sqlite sync step copies the wal file."
    _seed(env, {f"c-{i}": [("assistant", thought)] for i in range(2)},
          kinds={(f"c-{i}", 0): "thinking" for i in range(2)})
    for i in range(2):
        _episode(env, f"c-{i}", "WAL backup stage in the sqlite sync copies the wal file")
    from aitopsy.board.suppressions import SuppressionIndex

    assert episode_support(env.conn, env.proj, _rows(env, "c-0"), PROJECT,
                           SuppressionIndex.load(env.conn)) is None


def test_suppressed_window_is_never_cited(env):
    from aitopsy.board.suppressions import SuppressionIndex

    work = "I added a WAL backup stage to the sqlite sync step for the nightly job."
    refs = _seed(env, {f"c-{i}": [("assistant", work)] for i in range(2)})
    for i in range(2):
        _episode(env, f"c-{i}", "Added WAL backup stage to sqlite sync step")
    sidx = SuppressionIndex(ranges={"c-0": [(-1, -1)]})
    assert episode_support(env.conn, env.proj, _rows(env, "c-0"), PROJECT, sidx) is None
    assert episode_support(env.conn, env.proj, _rows(env, "c-1"), PROJECT, sidx)
    assert refs


def test_sqlite_rows_are_supported_inputs_for_fold_helpers():
    from aitopsy.policy.support import fold_text_support

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE c (claim TEXT, quote TEXT)")
    conn.execute("INSERT INTO c VALUES ('Keep the pool at 8 connections', "
                 "'keep the pool size at 8 connections for staging')")
    row = conn.execute("SELECT * FROM c").fetchone()
    assert fold_text_support("ADD_DECISION", "Keep the staging pool at 8 connections", [row])
    assert fold_text_support("ADD_DECISION", "Keep the staging pool at 16 connections", [row]
                             ).reason == "literal"
    conn.close()
