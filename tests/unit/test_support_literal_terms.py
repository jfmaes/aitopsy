"""A spelling-sensitive label, name, key, identifier or exact text keeps its exact wording.

Synthetic cases only. An established abbreviation and its expansion are the same term in
prose ("Keep MFA enabled"), but not where the words are themselves the thing named: a UI
label, a key, an identifier or exact text. There the claim must spell it as cited, in either
direction (new acronym or new expansion), whether the context is unquoted, quoted, or set off
by a colon, an equals sign or whitespace, on either side of the edit. Ordinary prose
abbreviations, a colon in prose, local definitions and exact restatements keep their support.
Refused claims are refused by the shared check, at Map validation, in Fold and in a Fold
proposal, and never delivered by the real CLI.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, claim): the label's spelling changed -------------------------------
REFUSED = [
    ("label, shortened", "Set the exact label multi-factor authentication on the button in "
     "src/gate.py.", "Set the exact label MFA on the button in src/gate.py."),
    ("label after a colon, expanded", "Set the exact label: MFA on the badge in src/gate.py.",
     "Set the exact label: multi-factor authentication on the badge in src/gate.py."),
    ("label after a colon, shortened", "Set the exact label: multi-factor authentication on "
     "the badge in src/gate.py.", "Set the exact label: MFA on the badge in src/gate.py."),
    ("label after a bare colon", "Set the badge label:SSO in src/gate.py.",
     "Set the badge label:single sign-on in src/gate.py."),
    ("key after a spaced equals, expanded", "Set the key = MFA in src/gate.py.",
     "Set the key = multi-factor authentication in src/gate.py."),
    ("key after a spaced equals, shortened", "Set the key = multi-factor authentication in "
     "src/gate.py.", "Set the key = MFA in src/gate.py."),
    ("identifier", "Rename the identifier MFA in src/gate.py.",
     "Rename the identifier multi-factor authentication in src/gate.py."),
    ("exact text", "Print the exact text MFA in src/gate.py.",
     "Print the exact text multi-factor authentication in src/gate.py."),
    ("exact text after a colon", "Print the exact text: single sign-on in src/gate.py.",
     "Print the exact text: SSO in src/gate.py."),
    ("quoted, expanded", 'Show "MFA" on the button in src/gate.py.',
     'Show "multi-factor authentication" on the button in src/gate.py.'),
    ("quoted, shortened", 'Show "multi-factor authentication" on the button in src/gate.py.',
     'Show "MFA" on the button in src/gate.py.'),
]

# -- (name, evidence, claim): ordinary prose, the same term in the other form --------------
KEPT = [
    ("prose, shortened", "Keep multi-factor authentication enabled in src/login.py.",
     "Keep MFA enabled in src/login.py."),
    ("prose, expanded", "Keep MFA enabled in src/login.py.",
     "Keep multi-factor authentication enabled in src/login.py."),
    ("colon in prose", "Note: keep MFA enabled in src/login.py.",
     "Note: keep multi-factor authentication enabled in src/login.py."),
    ("colon after a role", "Owner: QA team approves the release in src/ship.py.",
     "Owner: quality assurance team approves the release in src/ship.py."),
    ("local definition", "The release freeze window (RFW) blocks merges in src/ci.py.",
     "The RFW blocks merges in src/ci.py."),
    ("label kept exactly", "Set the exact label: MFA on the badge in src/gate.py.",
     "Set the exact label: MFA on the badge in src/gate.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_a_literal_label_keeps_its_exact_spelling(name, evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict, (claim, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    anchor = _anchor(evidence)
    kept, _reasons = _map(evidence, claim, anchor)
    assert kept is None, claim
    assert not _proposed(claim, evidence, anchor), claim


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=[c[0] for c in KEPT])
def test_prose_terms_and_exact_labels_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


JOURNEYS = [
    # (typed, faithful alternative, literal rewrite)
    ("Set the exact label: MFA on the badge in src/gate.py.",
     "In src/gate.py, set the exact label: MFA on the badge.",
     "Set the exact label: multi-factor authentication on the badge in src/gate.py."),
    ("Set the key = multi-factor authentication in src/gate.py.",
     "In src/gate.py, set the key = multi-factor authentication.",
     "Set the key = MFA in src/gate.py."),
]


@pytest.mark.parametrize(("typed", "faithful", "rewrite"), JOURNEYS, ids=["expand", "shorten"])
def test_the_cli_delivers_the_label_and_never_a_respelling(tmp_path, typed, faithful, rewrite):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not bodies, bodies
