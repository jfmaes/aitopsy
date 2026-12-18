"""An abbreviation stands for a cited phrase only when the term is established or defined.

Synthetic cases only. A phrase that merely has the same initials ("monthly finance
accounts", "manual file access") is not the cited "MFA", in either direction. An established
term ("multi-factor authentication", "single sign-on", "role-based access control") and an
abbreviation the quoted span defines ("the release freeze window (RFW)") keep their support,
spelled with hyphens, slashes or spaces, in conditions and descriptions, with every other
check (state, polarity, number) still applied to the same term. An unknown abbreviation keeps
its exact wording. Refused claims are refused by the shared check, at Map validation, in Fold
and in a Fold proposal, and never delivered by the real CLI.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_abbreviations as abbreviations
from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, claim): same initials, another term ---------------------------------
REFUSED = [
    ("collapse", "Turn off manual file archiving for staging nodes in src/archive.py.",
     "Turn off MFA for staging nodes in src/archive.py."),
    ("expand in a modal rule", "Admins must use MFA when they sign in to src/console.py.",
     "Admins must use manual file access when they sign in to src/console.py."),
    ("office", "The site support office answers tickets in src/help.py.",
     "The SSO answers tickets in src/help.py."),
    ("unknown abbreviation", "The spare axle in src/shop.py was fitted on Monday.",
     "The SA in src/shop.py was fitted on Monday."),
    ("leading place, collapse", "Before release, check the advanced pricing index in "
     "src/docs.py.", "Before release, check the API in src/docs.py."),
    ("leading place, expand", "Before release, check the API in src/docs.py.",
     "Before release, check the advanced pricing index in src/docs.py."),
    ("role", "Our QA team approves the release in src/ship.py.",
     "Our quarterly audit team approves the release in src/ship.py."),
    ("one established term for another", "Keep single sign-on enabled in src/login.py.",
     "Keep MFA enabled in src/login.py."),
    ("written-out term for other words", "The software support office routes requests in "
     "src/help.py.", "The single sign on routes requests in src/help.py."),
    ("local definition wins", "The software support office (SSO) routes requests in "
     "src/help.py.", "The single sign on routes requests in src/help.py."),
    ("undefined abbreviation", "The release freeze window blocks merges in src/ci.py.",
     "The RFW blocks merges in src/ci.py."),
    ("other term in a condition", "When role-based access control is active, guests "
     "cannot write in src/jobs.py.", "When MFA is active, guests cannot write in "
     "src/jobs.py."),
    ("defined, then a near phrase", "We call it the release freeze window (RFW). The RFW "
     "blocks merges in src/ci.py.", "The release freeze warning blocks merges in src/ci.py."),
]

# -- (name, evidence, claim): the same term in the other form --------------------------------
KEPT = [
    ("hyphen", "Keep multi-factor authentication enabled in src/login.py.",
     "Keep MFA enabled in src/login.py."),
    ("expanded", "Keep MFA enabled in src/login.py.",
     "Keep multi-factor authentication enabled in src/login.py."),
    ("closed compound", "Keep multifactor authentication enabled in src/login.py.",
     "Keep MFA enabled in src/login.py."),
    ("single is no count", "Keep single sign-on enabled in src/login.py.",
     "Keep SSO enabled in src/login.py."),
    ("capitals", "Keep Single Sign-On enabled in src/login.py.",
     "Keep SSO enabled in src/login.py."),
    ("slashes", "Keep single/sign/on enabled in src/login.py.",
     "Keep SSO enabled in src/login.py."),
    ("condition", "When role-based access control is active, guests cannot write in "
     "src/jobs.py.", "When RBAC is active, guests cannot write in src/jobs.py."),
    ("condition, expanded", "When RBAC is active, guests cannot write in src/jobs.py.",
     "When role based access control is active, guests cannot write in src/jobs.py."),
    ("leading place", "In src/docs.py, verify the API before release.",
     "In src/docs.py, verify the application programming interface before release."),
    ("description", "The login page, which enforces MFA, loads in src/login.py.",
     "The login page, which enforces multi-factor authentication, loads in src/login.py."),
    ("negative", "Never disable multi-factor authentication in src/login.py.",
     "Never disable MFA in src/login.py."),
    ("two terms at once", "Keep single sign-on enabled and run the QA suite in "
     "src/login.py.", "Keep SSO enabled and run the quality assurance suite in "
     "src/login.py."),
    ("sentence start", "MFA is required for admins in src/login.py.",
     "Multi-factor authentication is required for admins in src/login.py."),
    ("moved object", "Multi-factor authentication is required for admins in src/login.py.",
     "Admins in src/login.py require MFA."),
    ("defined in the quoted span", "We call it the release freeze window (RFW). The RFW "
     "blocks merges in src/ci.py.", "The release freeze window blocks merges in src/ci.py."),
    ("defined in place", "The release freeze window (RFW) blocks merges in src/ci.py.",
     "The RFW blocks merges in src/ci.py."),
    ("expiry", "The session token in src/cache.py expires after 15 minutes.",
     "The session token TTL in src/cache.py is 15 minutes."),
]

# -- (name, evidence, claim, reasons): the term is the same, the fact is not --------------------
CHANGED_FACT = [
    ("state", "Keep multi-factor authentication enabled in src/login.py.",
     "Keep MFA disabled in src/login.py.", {"state", "polarity"}),
    ("negation dropped", "Never disable multi-factor authentication in src/login.py.",
     "Disable MFA in src/login.py.", {"polarity", "state"}),
    ("condition state", "When role-based access control is active, guests cannot write in "
     "src/jobs.py.", "When RBAC is inactive, guests cannot write in src/jobs.py.",
     {"state", "polarity", "condition"}),
    ("one of two edits", "Keep single sign-on enabled and run the QA suite in src/login.py.",
     "Keep SSO disabled and run the QA suite in src/login.py.", {"state", "polarity"}),
    ("number", "Keep single sign on enabled for two tenants in src/login.py.",
     "Keep SSO enabled for three tenants in src/login.py.", {"literal"}),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_matching_initials_do_not_identify_the_cited_term(name, evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "name", "state"), (claim, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    anchor = _anchor(evidence)
    kept, _reasons = _map(evidence, claim, anchor)
    assert kept is None, claim
    assert not _proposed(claim, evidence, anchor), claim


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=[c[0] for c in KEPT])
def test_an_established_or_defined_term_keeps_its_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


@pytest.mark.parametrize(("name", "evidence", "claim", "reasons"), CHANGED_FACT,
                         ids=[c[0] for c in CHANGED_FACT])
def test_the_same_term_still_keeps_state_polarity_and_number(name, evidence, claim, reasons):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in reasons, (claim, verdict)
    assert verdict.unit == claim  # reported in the statement's own wording


def test_the_mapping_is_exact_and_definitions_need_their_letters():
    assert abbreviations.stands_for("MFA", ["multi-factor", "authentication"])
    assert abbreviations.stands_for("SSO", ["single/sign/on"])
    assert not abbreviations.stands_for("MFA", ["monthly", "finance", "accounts"])
    assert not abbreviations.stands_for("SA", ["spare", "axle"])
    assert abbreviations.stands_for("RIRC", ["regional", "incident", "review", "committee"])
    assert not abbreviations.stands_for("SSO", ["software", "support", "office"])
    assert abbreviations.stands_for("SSO", ["software", "support", "office"],
                                    defined="the software support office (SSO) routes")
    assert abbreviations.definitions("The supervisor (who notified QA) approved it.") == {}
    assert abbreviations.definitions("Use the API (application programming interface).") == {
        "API": {("application", "programming", "interface")}}
    assert abbreviations.canonical("Keep MFA on.", ["Keep MFA on."]) == "Keep MFA on."
    assert abbreviations.canonical("Use the SA.", ["Use the spare axle."]) == "Use the SA."


JOURNEYS = [
    ("Keep single sign-on enabled for admins in src/login.py.",
     "Keep SSO enabled for admins in src/login.py.",
     "Keep MFA enabled for admins in src/login.py."),
    ("Require MFA for admins in src/login.py.",
     "Require multi-factor authentication for admins in src/login.py.",
     "Require manual file access for admins in src/login.py."),
]


@pytest.mark.parametrize(("typed", "faithful", "rewrite"), JOURNEYS, ids=["term", "initials"])
def test_the_cli_delivers_the_term_and_never_a_lookalike(tmp_path, typed, faithful, rewrite):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not bodies, bodies
