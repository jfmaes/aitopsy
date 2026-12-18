"""One self-report policy for single, compound and indirect role statements.

Synthetic organizations only. A deployment holds disputed founding roles as digests
(``CLAIM_HOLDS``); these tests install digests of invented names. A held organization is
disputed by any asserted founding, launching or ownership role in the same statement,
whichever clause carries it, while a plain employment statement and a clear denial stay
direct self-reports. Without holds (the public build) single and compound self-reports
behave exactly as before.
"""

from __future__ import annotations

from hashlib import sha256

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import identity

HELD = "Brightwell"
HELD_LONG = "Blue Heron Systems"
OTHER = "Riverstone"


@pytest.fixture
def holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(identity, "CLAIM_HOLDS", {
        "host": frozenset({sha256(b"held.example").hexdigest()}),
        "founding_role": frozenset({sha256(HELD.casefold().encode()).hexdigest(),
                                    sha256(HELD_LONG.casefold().encode()).hexdigest()}),
    })


def _kept(text: str, author: str = "human_typed"):
    # Profile extraction is reviewed by an explicitly private worker only; ordinary
    # readers never see these turns (negative controls: test_map_reader_privacy.py).
    view = _view([(author, text)], reader="private")
    disp = _disposition(view, [_cand("knowledge_doc", text, text, [])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    candidates = result.decisions[view.unit_id].candidates
    return candidates[0] if candidates else None


EMPLOYMENT_AND_DENIALS = [
    f"I worked at {HELD}.",
    f"I previously worked at {HELD} as an employee.",
    f"I used to work at {HELD}.",
    f"I formerly worked for {HELD}.",
    f"I was an employee of {HELD}.",
    f"I never co-founded {HELD}.",
    f"I was not a co-founder of {HELD}.",
    f"I did not co-found {HELD}.",
    f"I am not the founder of {HELD}.",
    f"I never cofounded {HELD_LONG}.",
    f"I was an employee of {HELD} and never its founder.",
    f"I worked at {HELD} and found the onboarding guide useful.",
]


@pytest.mark.parametrize("text", EMPLOYMENT_AND_DENIALS)
def test_employment_and_denials_of_a_held_organization_stay_private_self_reports(holds, text):
    assert identity.direct_self_report(text, text, text)
    kept = _kept(text)
    assert kept is not None and kept.claim == text
    assert kept.recommended_lane == "private" and kept.bucket == "personal"


HELD_ROLE_CLAIMS = [
    f"I co-founded {HELD}.",
    f"I founded {HELD}.",
    f"I am a founder of {HELD}.",
    f"I helped found {HELD}.",
    f"I co\u2013founded {HELD}.",
    f"I co-founded {HELD_LONG}.",
    f"I founded the company {HELD} in 2019.",
    f"I am a founder of the company {HELD}.",
    f"I worked at {HELD} as its co-founder before joining another firm.",
    f"I am an employee of {HELD} and a co-founder.",
    f"I worked at {HELD}, the company that I launched with a partner.",
    f"I was an employee of {HELD} before becoming its founder.",
    f"I worked at {HELD} and later owned it.",
    f"I worked at {HELD} before I founded {OTHER}.",
    f"I never co-founded {OTHER} but I founded {HELD}.",
    f"I worked at {HELD}, and no one doubts I founded it.",
]


@pytest.mark.parametrize("text", HELD_ROLE_CLAIMS)
def test_any_asserted_role_next_to_a_held_organization_is_held(holds, text):
    assert not identity.direct_self_report(text, text, text)
    assert _kept(text) is None


@pytest.mark.parametrize("author", ["assistant", "human_pasted", "tool_result", "peer_agent"])
@pytest.mark.parametrize("text", [f"I used to work at {HELD}.", f"I founded {OTHER}."])
def test_untyped_self_reports_never_become_profile_facts(holds, text, author):
    assert _kept(text, author) is None


@pytest.mark.parametrize("text", [
    f"Draft: I used to work at {HELD}.",
    f"I used to work at {HELD}? Maybe.",
    f"I used to work at {HELD}. That statement is false.",
    f"Someone said I used to work at {HELD}.",
])
def test_drafts_questions_denied_and_reported_statements_stay_rejected(holds, text):
    assert not identity.direct_self_report(text, text, text)
    assert _kept(text) is None


def test_unheld_organizations_keep_single_and_compound_self_reports():
    for text in (f"I founded {OTHER}.", f"I used to work at {OTHER}.",
                 f"I worked at {OTHER} as its co-founder before joining another firm."):
        assert identity.direct_self_report(text, text, text)
        kept = _kept(text)
        assert kept is not None and kept.recommended_lane == "private"


def test_role_reader_respects_clause_scoped_denials():
    assert identity.asserted_venture_role("i am an employee of x and a co-founder")
    assert identity.asserted_venture_role("i worked at x, the company that i launched")
    assert identity.asserted_venture_role("i worked at x before becoming its founder")
    assert not identity.asserted_venture_role("i was not a co-founder of x")
    assert not identity.asserted_venture_role("i was an employee of x and never its founder")
    assert not identity.asserted_venture_role("i found the docs for x useful")
    assert not identity.asserted_venture_role("i started working at x in 2019")
    assert identity.asserted_venture_role("i never worked at x, i founded it")
    assert identity.asserted_venture_role("i worked at x, and no one doubts i founded it")
    assert not identity.asserted_venture_role("i was never one of its founders")
