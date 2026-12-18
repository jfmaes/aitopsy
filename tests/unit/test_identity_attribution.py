"""Generic venture and personal-site attributions in the shared identity policy.

Synthetic organizations and reserved example hosts only. An attribution of a venture the
person owns, set up, launched or started (any person, active or passive voice), an
indirect founder reference, a professional website or an online portfolio is a profile
claim: only a verbatim typed self-report may carry it, never assistant, pasted, tool or
peer text. Routine technical objects ("the local renderer", "the company lookup", "the
staging website", "site-packages") are not. A deployment's held organization (digests
only) is guarded by any asserted venture role. Plain founding-role declarations are read
into :class:`~aitopsy.policy.identity.RoleClaim` for the Fold's role history.
"""

from __future__ import annotations

from hashlib import sha256

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import identity

ORG = "Larkspur"
HELD = "Quillon Labs"
SITE = "portfolio.example"

ATTRIBUTIONS = {
    "owners": f"You are one of the owners of {ORG} and lead its R&D division.",
    "co_owner": f"You're a co-owner of {ORG} since the merger.",
    "established": f"In 2019 you established the startup {ORG} with another engineer.",
    "set_up": f"You helped set up the firm {ORG} in 2017 with a colleague.",
    "passive": f"The company {ORG} was launched by you in 2016.",
    "passive_founded": f"{ORG} was co-founded by you and a partner.",
    "together": f"You started {ORG} together with two co-owners in 2015.",
    "business": f"Your business {ORG} has been running for over 6 years now.",
    "agency": "She runs a small design agency with her sister.",
    "founders": f"The founders of {ORG} include the user and a partner.",
    "website": f"Your professional website is https://{SITE}/ where you post updates.",
    "portfolio": f"Your online portfolio can be found at https://{SITE}/work today.",
}
CONTROLS = [
    "I created src/cache.py from scratch for the database migration yesterday.",
    "You launched the local renderer for src/cache.py after installing the fonts.",
    "You started the importer in src/cache.py at midnight on the staging runner.",
    "The owners of the cache files in src/cache.py are defined in the project manifest.",
    "Validate src/cache.py against https://api.example.test/v1 after the migration.",
    "The company lookup in src/cache.py needs an exact match on the name.",
    "Your local site-packages directory is defined by the active Python environment.",
    "The staging website is rendered using the templates in src/cache.py in this build.",
    "You created the company field in src/schema.py for the customer import.",
    "Your business logic lives in src/rules.py next to the pricing tables.",
    "You started the business report job in src/report.py after the export.",
    "The importer was started by you at midnight in src/cache.py.",
    "Run the launcher you built for the staging server before the deploy.",
]


def _kept(text: str, author: str = "human_typed"):
    # Ordinary readers never see profile turns at all (test_map_reader_privacy.py).
    view = _view([(author, text)], reader="private")
    disp = _disposition(view, [_cand("knowledge_doc", text, text, [])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    candidates = result.decisions[view.unit_id].candidates
    return candidates[0] if candidates else None


@pytest.mark.parametrize("key", sorted(ATTRIBUTIONS))
def test_generic_attributions_are_profile_claims(key: str) -> None:
    assert identity.identity_claim(ATTRIBUTIONS[key])


@pytest.mark.parametrize("text", CONTROLS)
def test_technical_controls_are_not_profile_claims(text: str) -> None:
    assert not identity.identity_claim(text)


@pytest.mark.parametrize("author", ["assistant", "human_pasted", "tool_result", "peer_agent"])
@pytest.mark.parametrize("key", sorted(ATTRIBUTIONS))
def test_untyped_attributions_never_become_knowledge(key: str, author: str) -> None:
    assert _kept(ATTRIBUTIONS[key], author) is None  # even for an explicitly private reader


@pytest.mark.parametrize("text", [
    f"I co-founded {ORG}.",
    f"I worked at {ORG}.",
    f"I never co-founded {ORG}.",
    f"I own a small consultancy called {ORG}.",
    "I run my own design studio.",
    f"I am one of the owners of {ORG}.",
    f"My personal website is {SITE}.",
])
def test_typed_verbatim_self_reports_stay_private_profile_facts(text: str) -> None:
    assert identity.identity_claim(text)
    assert identity.direct_self_report(text, text, text)
    kept = _kept(text)
    assert kept is not None and kept.claim == text and kept.recommended_lane == "private"


@pytest.fixture
def holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(identity, "CLAIM_HOLDS", {
        "founding_role": frozenset({sha256(HELD.casefold().encode()).hexdigest()})})


@pytest.mark.parametrize("text", [
    f"Back then {HELD} grew because you set it up with two friends.",
    f"{HELD} was built by the operator and a partner.",
    f"The user owned {HELD} for some time before selling it.",
])
def test_held_organizations_are_guarded_by_any_asserted_role(holds, text: str) -> None:
    assert identity.identity_claim(text)
    assert _kept(text, "assistant") is None
    assert _kept(text) is None  # not even a typed statement asserts a held role


def test_held_organization_without_a_role_is_not_a_profile_claim(holds) -> None:
    text = f"The {HELD} importer in src/cache.py reads the nightly export."
    assert not identity.identity_claim(text)


@pytest.mark.parametrize(("text", "expected"), [
    (f"I co-founded {ORG}.", (False, "co", "larkspur", ())),
    (f"I co-founded {ORG} in 2018.", (False, "co", "larkspur", ("year:2018",))),
    (f"I was the co-founder of {ORG}.", (False, "co", "larkspur", ())),
    (f"I\u2019m a cofounder of {ORG}.", (False, "co", "larkspur", ())),
    (f"I co\u2011founded {ORG} in March 2018.", (False, "co", "larkspur", ("year:2018",))),
    (f"I co-founded the analytics startup {ORG} back in 2018.",
     (False, "co", "larkspur", ("year:2018",))),
    (f"I co-founded {ORG}, Inc. in 2018.", (False, "co", "larkspur", ("year:2018",))),
    (f"I co-founded {ORG} (the logistics company) as CTO.",
     (False, "co", "larkspur", ("title:cto",))),
    (f"I founded {ORG}.", (False, "sole", "larkspur", ())),
    (f"I was one of the founders of {ORG}.", (False, "co", "larkspur", ())),
    (f"I never co-founded {ORG}.", (True, "co", "larkspur", ())),
    (f"I did not co-found {ORG} in 2018.", (True, "co", "larkspur", ("year:2018",))),
    (f"I was never a co-founder of {ORG}.", (True, "co", "larkspur", ())),
    (f"I am not the founder of {ORG}.", (True, "sole", "larkspur", ())),
    (f"I never founded {ORG}.", (True, "any", "larkspur", ())),
    (f"I co-founded {ORG} Health.", (False, "co", "larkspur health", ())),
])
def test_role_declarations_parse_names_and_clear_suffixes(text, expected) -> None:
    got = identity.role_declaration(text)
    assert got is not None
    assert (got.negative, got.scope, got.subject, got.qualifiers) == expected


@pytest.mark.parametrize("text", [
    f"I co-founded {ORG} and later sold it.",
    f"Maybe I co-founded {ORG}.",
    f"I co-founded {ORG[:4]}…",
    f"I worked at {ORG}.",
    f"Did I co-found {ORG}?",
    f"I co-founded {ORG}. That is wrong.",
])
def test_compound_hedged_or_clipped_statements_are_not_declarations(text: str) -> None:
    assert identity.role_declaration(text) is None


def test_role_relation_covers_only_clear_contradictions() -> None:
    decl = identity.role_declaration
    deny = decl(f"I never co-founded {ORG}.")
    assert identity.role_relation(deny, decl(f"I co-founded {ORG} in 2018.")) == "contradicts"
    assert identity.role_relation(deny, decl(f"I co-founded {ORG} Health.")) is None
    assert identity.role_relation(deny, decl(f"I founded {ORG}.")) == "contested"
    assert identity.role_relation(decl(f"I never founded {ORG}."),
                                  decl(f"I co-founded {ORG}.")) == "contradicts"
    dated = decl(f"I never co-founded {ORG} in 2018.")
    assert identity.role_relation(dated, decl(f"I co-founded {ORG} in 2018.")) == "contradicts"
    assert identity.role_relation(dated, decl(f"I co-founded {ORG}.")) == "contested"
    assert identity.role_relation(dated, decl(f"I co-founded {ORG} in 2019.")) is None
    assert identity.role_relation(decl(f"I co-founded {ORG}."),
                                  decl(f"I was the co-founder of {ORG}.")) == "same"
    assert identity.founding_denial(f"I never co-founded {ORG}.", f"I co-founded {ORG} in 2018.")
    assert not identity.founding_denial(f"I never co-founded {ORG}.", f"I co-founded {ORG} Health.")


def test_named_organizations_bind_whole_capitalized_names() -> None:
    text = f"I worked at {ORG} Health as its co-founder before joining {HELD} Inc."
    assert identity.named_organizations(text) == {"larkspur health", "quillon labs"}
    assert identity.named_organizations("i worked at larkspur as its co-founder") == set()
