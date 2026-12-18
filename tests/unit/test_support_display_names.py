"""A displayed name keeps its exact spelling, however its owner or field is described.

Synthetic cases only. "Set the name of the tab to MFA" asks for the three letters on the tab,
so "multi-factor authentication" there is another string, and the reverse holds for "Use
multi-factor authentication as the label for the tab". The label may be qualified by its
owner ("of the login button", "for this new panel") or by a short description ("the literal
text"), stated before or after the value, or shown on a screen. One shared spelling check
(:func:`aitopsy.policy.support_abbreviations.literal`) decides this for every abbreviation
path. Ordinary prose that uses an established term beside a user interface word ("Enable
SSO for the admin panel", "Show the MFA prompt", "Set the label of the MFA tab to
Security") keeps its faithful alternative, and the real CLI delivers it.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_abbreviations as abbreviations
from aitopsy.policy.support import check_support, fold_text_support


def _at(text: str, value: str) -> tuple[str, int, int]:
    start = text.index(value)
    return text, start, start + len(value)


# -- (name, text, value): the value is the spelling of a described label --------------------
LITERAL = [
    ("owner before", "Set the name of the tab to MFA in src/ui.py.", "MFA"),
    ("caption of a badge", "Set the caption of the badge to SSO in src/page.py.", "SSO"),
    ("three-word owner", "Change the text of the login button to MFA in src/ui.py.", "MFA"),
    ("is", "The name of the menu is API in src/ui.py.", "API"),
    ("expanded, owner before", "Set the name of the tab to multi-factor authentication.",
     "multi-factor authentication"),
    ("label after", "Use multi-factor authentication as the label for the tab in "
     "src/settings.py.", "multi-factor authentication"),
    ("name after", "Set MFA as the name of the option in src/label.py.", "MFA"),
    ("owner with modifiers", "Keep the title for this new panel as MFA in src/menu.py.", "MFA"),
    ("screen shows", "The settings screen should show SSO in src/menu.py.", "SSO"),
    ("described text after", "Use API for the literal text in src/view.py.", "API"),
    ("should be", "The heading of the card should be QA in src/view.py.", "QA"),
    ("unknown label", "Set the placeholder of the search box to RFW in src/view.py.", "RFW"),
    ("possessive owner", "Set the tab's caption to SSO in src/ui.py.", "SSO"),
    ("colon", "Set the tooltip for the lock icon: MFA in src/ui.py.", "MFA"),
    ("curly quotes", "Set the name of the tab to “MFA” in src/ui.py.", "MFA"),
    ("single quotes", "Set the name of the tab to 'MFA' in src/ui.py.", "MFA"),
    ("existing one-word owner", "Set the source label for src/example.py to SSO.", "SSO"),
    ("existing adjacent label", "Set the label ARB.", "ARB"),
    ("dialog reads", "The confirm dialog must read SSO in src/ui.py.", "SSO"),
]

# -- (name, text, value): ordinary prose; the term is not a displayed string ----------------
PROSE = [
    ("requires", "The service requires MFA for every administrator in src/server.py.", "MFA"),
    ("for a panel", "Enable single sign-on for the admin panel in src/entry.py.",
     "single sign-on"),
    ("term inside the owner", "Set the label of the MFA tab to Security in src/ui.py.", "MFA"),
    ("term names the control", "Show the MFA prompt on the login page in src/ui.py.", "MFA"),
    ("screen requires", "The settings screen requires MFA in src/menu.py.", "MFA"),
    ("recipient, not a label", "Hand the text of the report to QA in src/ship.py.", "QA"),
    ("classification", "Treat the text of the alert as PII in src/log.py.", "PII"),
    ("compound noun", "Use SSO for the name lookup in src/dir.py.", "SSO"),
    ("text messages", "Use MFA for the text messages in src/sms.py.", "MFA"),
    ("label as subject", "The tab label uses MFA styling in src/ui.py.", "MFA"),
    ("not a link", "Change the name of the tab after MFA succeeds in src/ui.py.", "MFA"),
    ("code of conduct", "Update the code of conduct to require MFA in src/policy.py.", "MFA"),
]


@pytest.mark.parametrize(("name", "text", "value"), LITERAL, ids=[c[0] for c in LITERAL])
def test_a_described_label_is_spelling_sensitive(name, text, value):
    assert abbreviations.literal(*_at(text, value)), text


@pytest.mark.parametrize(("name", "text", "value"), PROSE, ids=[c[0] for c in PROSE])
def test_ordinary_prose_beside_a_control_is_not_a_spelling(name, text, value):
    assert not abbreviations.literal(*_at(text, value)), text


# -- (name, evidence, claim): the claim respells a displayed name --------------------------
RESPELLED = [
    ("collapse an owner's name", "Set the name of the tab to multi-factor authentication in "
     "src/ui.py.", "Set the name of the tab to MFA in src/ui.py."),
    ("expand an owner's name", "Set the name of the tab to MFA in src/ui.py.",
     "Set the name of the tab to multi-factor authentication in src/ui.py."),
    ("expand a caption", "Set the caption of the badge to SSO in src/page.py.",
     "Set the caption of the badge to single sign-on in src/page.py."),
    ("button text", "Change the text of the login button to MFA in src/ui.py.",
     "Change the text of the login button to multi-factor authentication in src/ui.py."),
    ("is", "The name of the menu is API in src/ui.py.",
     "The name of the menu is application programming interface in src/ui.py."),
    ("label after, collapse", "Use multi-factor authentication as the label for the tab in "
     "src/settings.py.", "Use MFA as the label for the tab in src/settings.py."),
    ("name after, expand", "Set MFA as the name of the option in src/label.py.",
     "Set multi factor authentication as the name of the option in src/label.py."),
    ("title with modifiers", "Keep the title for this new panel as MFA in src/menu.py.",
     "Keep the title for this new panel as multi factor authentication in src/menu.py."),
    ("screen", "The settings screen should show SSO in src/menu.py.",
     "The settings screen should show single sign-on in src/menu.py."),
    ("described text", "Use API for the literal text in src/view.py.",
     "Use application programming interface for the literal text in src/view.py."),
    ("quoted", "Set the name of the tab to “MFA” in src/ui.py.",
     "Set the name of the tab to “multi-factor authentication” in src/ui.py."),
    ("same letters", "Set the name of the tab to MFA in src/ui.py.",
     "Set the name of the tab to monthly finance accounts in src/ui.py."),
]

# -- (name, evidence, claim): the same term in ordinary prose keeps its support ------------
FAITHFUL = [
    ("requires", "The service requires MFA for every administrator in src/server.py.",
     "The service requires multi-factor authentication for every administrator in "
     "src/server.py."),
    ("for a panel", "Enable single sign-on for the admin panel in src/entry.py.",
     "Enable SSO for the admin panel in src/entry.py."),
    ("term inside the owner", "Set the label of the MFA tab to Security in src/ui.py.",
     "Set the label of the multi-factor authentication tab to Security in src/ui.py."),
    ("screen requires", "The settings screen requires MFA in src/menu.py.",
     "The settings screen requires multi-factor authentication in src/menu.py."),
    ("prompt", "Show the MFA prompt on the login page in src/ui.py.",
     "Show the multi-factor authentication prompt on the login page in src/ui.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), RESPELLED,
                         ids=[c[0] for c in RESPELLED])
def test_a_respelled_display_name_is_refused_everywhere(name, evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict, (claim, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    anchor = _anchor(evidence)
    kept, _reasons = _map(evidence, claim, anchor)
    assert kept is None, claim
    assert not _proposed(claim, evidence, anchor), claim


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_term_in_ordinary_prose_keeps_its_support(name, evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


def test_a_locally_defined_label_keeps_its_spelling_in_the_quote_map_and_fold():
    evidence = ("We call it the release freeze window (RFW). Set the name of the tab to RFW "
                "in src/ui.py.")
    claim = ("We call it the release freeze window (RFW). Set the name of the tab to release "
             "freeze window in src/ui.py.")
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "subject", verdict
    kept, _reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is None
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


@pytest.mark.parametrize("earlier", [True, False])
@pytest.mark.parametrize(("assignment", "other"), [
    ("Set the name of the tab to green", "release freeze window"),
    ("Use green as the name of the tab", "monthly review meeting"),
    ("The menu should display green", "night shift report"),
])
def test_another_sentence_cannot_supply_the_display_value(assignment, other, earlier):
    caption = f"{assignment} in src/ui.py."
    context = f"This is the {other}."
    quote = " ".join((context, caption) if earlier else (caption, context))
    for text, supported in ((caption, True), (caption.replace("green", other), False)):
        assert bool(check_support(text, [quote])) == supported
        rows = [{"claim": quote, "quote": quote}]
        assert bool(fold_text_support("ADD_DECISION", text, rows)) == supported
        assert (_map(quote, text, _anchor(quote))[0] is not None) == supported


def test_canonical_never_respells_a_described_label():
    assert abbreviations.canonical(
        "Set the name of the tab to MFA in src/ui.py.",
        ["Set the name of the tab to multi-factor authentication in src/ui.py."],
    ) == "Set the name of the tab to MFA in src/ui.py."
    assert abbreviations.canonical(
        "Use multi-factor authentication as the label for the tab.",
        ["Use MFA as the label for the tab."],
    ) == "Use multi-factor authentication as the label for the tab."
    assert abbreviations.canonical(
        "Enable SSO for the admin panel.", ["Enable single sign-on for the admin panel."],
    ) == "Enable single sign-on for the admin panel."


JOURNEYS = [
    ("Set the name of the tab to MFA in src/ui.py.",
     "Set the name of the tab to multi-factor authentication in src/ui.py.",
     "Set the label of the MFA tab to Security in src/ui.py.",
     "Set the label of the multi-factor authentication tab to Security in src/ui.py."),
    ("The settings screen should show SSO in src/menu.py.",
     "The settings screen should show single sign-on in src/menu.py.",
     "Enable single sign-on for the admin panel in src/entry.py.",
     "Enable SSO for the admin panel in src/entry.py."),
]


@pytest.mark.parametrize(("typed", "rewrite", "prose", "faithful"), JOURNEYS,
                         ids=["owner", "screen"])
def test_the_cli_delivers_the_label_exactly_and_the_prose_faithfully(
        tmp_path, typed, rewrite, prose, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not bodies, bodies
    accepted, bodies = _deliver(tmp_path / "faithful", prose, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
