"""Profile-like turns reach only an explicitly private worker; technical siblings stay.

Synthetic names only. An ordinary reader (a ``local_only`` or ``cloud`` worker) never
receives a personal statement or a disputed one -- not in the map payload, the tail
challenge, an audit or precision prompt, or as a quotable excerpt at submit time -- while
an independent technical turn of the same unit stays visible and extractable. An
explicitly private reader still reviews a direct typed self-correction (positive control).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from test_pipeline_validators import PACK, _cand, _view

from aitopsy.config import config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.pipeline.map_view import render_map_turns, render_omissions, visible_slices
from aitopsy.pipeline.pack_builder import challenge_for, expected_receipt
from aitopsy.pipeline.prompts import (
    build_audit_request,
    build_map_request,
    build_precision_request,
    map_payload,
)
from aitopsy.pipeline.validators import validate_submission

FACT = "Keep the colour tokens in src/palette.py next to the weekly report generator."
ROLE = "I co-founded Northpine."
SITE = "My personal website is rumor.example."
DENIAL = "I never co-founded Northpine."
SETTING = "Set the export batch size in src/export.py to 250 rows for the nightly job."
SECRETS = ("Northpine", "rumor.example", "personal website")


def _unit(reader: str | None = None):
    return _view([("human_typed", FACT), ("assistant", ROLE), ("assistant", SITE),
                  ("human_typed", DENIAL), ("human_typed", SETTING)], reader=reader)


def _disp(view, candidates):
    ch = challenge_for(PACK, view)
    return {"unit": view.unit_id, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": ch.turn, "first_words": expected_receipt(view, ch.turn)},
            "episodes": [{"turn_start": 0, "turn_end": view.turn_end - 1,
                          "intent": "palette and export settings", "outcome": "unknown"}],
            "candidates": candidates}


@pytest.mark.parametrize("reader", [None, "local_only", "cloud", "unknown-lane"])
def test_ordinary_readers_never_receive_profile_turns(reader) -> None:
    view = _unit(reader)
    dump = json.dumps(map_payload(PACK, "map", [view]))
    assert not any(secret in dump for secret in SECRETS)
    assert FACT in dump and SETTING in dump  # independent technical siblings survive
    assert sorted(visible_slices(view)) == [0, 4]
    assert challenge_for(PACK, view).turn in (0, 4)
    seen = render_omissions(view)
    assert seen["reader"] == "ordinary" and seen["withheld_turns"] == 3
    assert [t for t, r, _c in seen["turns"] if r == "profile_withheld"] == [1, 2, 3]


def test_an_explicitly_private_reader_reviews_the_direct_self_correction() -> None:
    view = _unit("private")
    dump = json.dumps(render_map_turns(view))
    assert DENIAL in dump and ROLE in dump and FACT in dump
    assert render_omissions(view)["withheld_turns"] == 0
    denial = _cand("preference", DENIAL, DENIAL, [])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK,
                                  "dispositions": [_disp(view, [denial])]}, [view], pack_id=PACK)
    assert result.ok, result.violations
    (kept,) = result.decisions[view.unit_id].candidates
    assert kept.recommended_lane == "private" and kept.claim == DENIAL


@pytest.mark.parametrize("reader", ["local_only", "cloud"])
def test_ordinary_reader_negative_controls_keep_the_technical_claim(reader) -> None:
    view = _unit(reader)
    cands = [_cand("knowledge_doc", FACT, FACT, ["src/palette.py"]),
             _cand("preference", DENIAL, DENIAL, []),
             {**_cand("knowledge_doc", ROLE, ROLE, ["Northpine"]), "quote_turn": 1},
             _cand("knowledge_doc", "I co-founded Northpine and keep src/palette.py.", FACT,
                   ["src/palette.py"])]
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [_disp(view, cands)]}
    result = validate_submission(sub, [view], pack_id=PACK, prune_invalid=True)
    assert result.ok, result.violations
    assert [c.claim for c in result.decisions[view.unit_id].candidates] == [FACT]
    pruned = {o.index: (o.check, o.reason, o.evidence_ref) for o in result.omissions}
    assert pruned[1][:2] == ("C3_quote", "quote.not_found")
    assert pruned[2][:2] == ("C3_quote", "quote_turn.hidden")
    assert pruned[3] == ("C10_grounding", "profile.reader", None)  # no pointer to a profile


def test_audit_and_precision_prompts_follow_the_same_reader_rule() -> None:
    config = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    view = _unit()
    audit = build_audit_request(config, view, destination="audit:x",
                                lane=PrivacyLane.LOCAL_ONLY, model_id="m")
    assert not any(s in json.dumps(audit.messages) for s in SECRETS)
    profile_candidate = {"kind": "preference", "claim": DENIAL, "quote": DENIAL,
                         "recommended_lane": "private"}
    with pytest.raises(PolicyBlockedError):
        build_precision_request(config, view, profile_candidate, destination="audit:x",
                                lane=PrivacyLane.LOCAL_ONLY, model_id="m")
    ordinary = build_precision_request(
        config, view, {"kind": "knowledge_doc", "claim": FACT, "quote": FACT},
        destination="audit:x", lane=PrivacyLane.LOCAL_ONLY, model_id="m")
    assert FACT in json.dumps(ordinary.messages)
    assert not any(s in json.dumps(ordinary.messages) for s in SECRETS)


def test_map_request_cannot_widen_an_explicit_reader() -> None:
    config = config_from_mapping({})
    view = _unit("local_only")
    request, payload, _receipt = build_map_request(
        config, pack_id=PACK, kind="map", views=[view], destination="backend:x",
        lane=PrivacyLane.PRIVATE, model_id="m")
    dump = json.dumps(payload) + json.dumps(request.messages)
    assert not any(s in dump for s in SECRETS)
    widened = replace(view, reader_lane=None)  # an unset reader takes the destination lane
    _r, private_payload, _x = build_map_request(
        config, pack_id=PACK, kind="map", views=[widened], destination="backend:x",
        lane=PrivacyLane.PRIVATE, model_id="m")
    assert DENIAL in json.dumps(private_payload)


def test_a_technical_turn_mentioning_work_on_a_different_turn_stays_visible() -> None:
    view = _view([("human_typed", "I worked at Northpine for years."),
                  ("human_typed", SETTING)])
    assert sorted(visible_slices(view)) == [1]
    assert SETTING in json.dumps(render_map_turns(view))
