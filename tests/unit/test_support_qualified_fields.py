"""A qualified field keeps its own responsibility in either word order (plan item 143).

"The lead for support is Ivy and the lead for payroll is Leo" never supports "Leo is
the lead for support": a title shared by several people is qualified by its activity
("for", "of", "on"), and the person named before the title keeps that qualifier just as
the person named after it does. Full and shortened statements, both orders, joined and
separate quotes and ``Label: value`` rows are read alike; true restatements, a bare
shared title, quoted names and literals are kept. Every session, state directory,
config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_support_field_pairs import _deliver

from aitopsy.policy import support_fields
from aitopsy.policy.support import check_support
from aitopsy.policy.support_lex import analyse

LEADS = "The lead for support is Ivy and the lead for payroll is Leo in src/orders.py."
LEADS_BACK = "Ivy is the lead for support and Leo is the lead for payroll in src/orders.py."
OWNERS = "The owner of billing is Lara. The owner of sales is Nils in src/orders.py."
MIXED = "The owner of billing is Lara. Nils is the owner of sales in src/orders.py."
EDITORS = "Neil is the editor for books and Jen is the editor for journals in src/orders.py."
FIXES = "The lead on fixes is Dana and the lead on upgrades is Max in src/orders.py."
ROW = "Owner of support: Anne | Owner of payroll: Chris in src/orders.py."
PILOTS = "The pilot for Madrid is Mia and the pilot for Paris is Saul in src/orders.py."

SWAPS = [
    (LEADS, "Leo is the lead for support in src/orders.py."),
    (LEADS, "Ivy is the lead for payroll in src/orders.py."),
    (LEADS_BACK, "The lead for payroll is Ivy in src/orders.py."),
    (LEADS_BACK, "Leo is the lead for support in src/orders.py."),
    (OWNERS, "Nils is the owner of billing in src/orders.py."),
    (MIXED, "The owner of sales is Lara in src/orders.py."),
    (MIXED, "Lara is the owner of sales in src/orders.py."),
    (EDITORS, "The editor for books is Jen in src/orders.py."),
    (EDITORS, "Neil is the editor for journals in src/orders.py."),
    (FIXES, "Max is the lead on fixes in src/orders.py."),
    (ROW, "Chris is the owner of support in src/orders.py."),
    (ROW, "Anne is the owner of payroll in src/orders.py."),
    (PILOTS, "Mia is the pilot for Paris in src/orders.py."),
]

KEPT = [
    (LEADS, "Ivy is the lead for support in src/orders.py."),
    (LEADS, "Leo is the lead for payroll in src/orders.py."),
    (LEADS, "The lead for payroll is Leo in src/orders.py."),
    (LEADS_BACK, "The lead for support is Ivy in src/orders.py."),
    (LEADS_BACK, "Leo is the lead for payroll in src/orders.py."),
    (OWNERS, "Nils is the owner of sales in src/orders.py."),
    (MIXED, "Nils is the owner of sales in src/orders.py."),
    (MIXED, "The owner of billing is Lara in src/orders.py."),
    (EDITORS, "The editor for journals is Jen in src/orders.py."),
    (FIXES, "Dana is the lead on fixes in src/orders.py."),
    (ROW, "Chris is the owner of payroll in src/orders.py."),
    (ROW, "Owner of payroll: Chris in src/orders.py."),
    (PILOTS, "Saul is the pilot for Paris in src/orders.py."),
    # The plain field forms of earlier items keep their short and reversed readings.
    ("The owner is Ana and the reviewer is Ravi in src/orders.py.",
     "Ana is the owner in src/orders.py."),
    ("Ana is the owner and Ravi is the reviewer in src/orders.py.",
     "The reviewer is Ravi in src/orders.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_a_qualified_responsibility_is_not_swapped(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_qualified_responsibility_keeps_its_person(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_separate_quotes_keep_each_responsibility() -> None:
    quotes = ["Ivy is the lead for support.", "Leo is the lead for payroll in src/orders.py."]
    assert not check_support("The lead for support is Leo in src/orders.py.", quotes)
    assert check_support("The lead for payroll is Leo in src/orders.py.", quotes)


def test_the_person_named_first_keeps_the_qualifier() -> None:
    (field,) = support_fields.fields(analyse("Leo is the lead for payroll in src/orders.py."))
    assert field.label_text == "lead for payroll"
    assert [a.word for a in field.value] == ["leo"]
    (specific,) = support_fields.fields(analyse("Ana is the owner of the repo."))
    assert specific.label_text == "owner of the repo"
    assert [a.word for a in specific.value] == ["ana"]


@pytest.mark.parametrize(("evidence", "role", "person", "wrong"), [
    ("Ada is the editor of the journal. Dean is the editor of the bulletin.",
     "editor of the journal", "Ada", "Dean"),
    ("The lead on the mobile app is Sol and the lead on the server is Fay.",
     "lead on the mobile app", "Sol", "Fay"),
    ("The contact for the venue is Lynn. Kay is the contact for the team.",
     "contact for the team", "Kay", "Lynn"),
    ("Reviewer of the invoice: Maya | Reviewer of the contract: Eric.",
     "reviewer of the invoice", "Maya", "Eric"),
    ("The head of the first unit is Max and the head of the second unit is Ann.",
     "head of the second unit", "Ann", "Max"),
])
def test_an_article_does_not_detach_a_responsibility(
        evidence: str, role: str, person: str, wrong: str) -> None:
    assert check_support(evidence, [evidence])
    for pattern in ("{} is the " + role, "The " + role + " is {}", role.capitalize() + ": {}"):
        assert not check_support(pattern.format(wrong) + ".", [evidence])
        assert check_support(pattern.format(person) + ".", [evidence])


def test_qualified_assignees_are_compared_across_complete_quotes() -> None:
    sources = ["Ria is the chair of the board.", "Tao is the chair of the panel."]
    assert not check_support("The chair of the panel is Ria.", sources)
    assert not check_support("Ria is the chair of the panel.", sources, summary=True)
    assert check_support("Ria is the chair of the board.", sources)
    assert check_support("Ria is the chair.", sources)


def test_an_optional_article_preserves_the_field_identity() -> None:
    variants = [
        "The lead for the warehouse is Mae.",
        "Mae is the lead for the warehouse.",
        "Lead for the warehouse: Mae.",
        "The lead for warehouse is Mae.",
    ]
    rows = [support_fields.fields(analyse(raw)) for raw in variants]
    assert all(len(row) == 1 for row in rows)
    assert len({row[0].label for row in rows}) == 1
    assert {row[0].value[0].word for row in rows} == {"mae"}


def test_a_table_role_keeps_the_same_key_with_and_without_an_article() -> None:
    (plain,) = support_fields.fields(analyse("| Lead of east team | Ana |"))
    (full,) = support_fields.fields(analyse("| Lead of the east team | Ana |"))
    assert plain.label == full.label
    assert full.label_text == "Lead of the east team"
    assert [a.word for a in full.value] == ["ana"]


def test_a_shared_title_alone_is_not_a_qualified_field() -> None:
    # "Leo is the lead" names the shared title only: no single activity is claimed.
    assert check_support("Leo is the lead in src/orders.py.", [LEADS]).supported


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
@pytest.mark.parametrize(("quote", "claim"), [
    (LEADS, "Leo is the lead for support in src/orders.py."),
    (ROW, "Chris is the owner of support in src/orders.py."),
    ("Ada is the editor of the journal. Dean is the editor of the bulletin in src/orders.py.",
     "Dean is the editor of the journal in src/orders.py."),
])
def test_cli_refuses_a_swapped_responsibility(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (LEADS, LEADS, "human_verified"),
    (LEADS, "Ivy is the lead for support in src/orders.py.", "chat_extract"),
    (ROW, "Chris is the owner of payroll in src/orders.py.", "chat_extract"),
])
def test_cli_delivers_a_faithful_responsibility(tmp_path: Path, quote: str, claim: str,
                                                authority: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]
