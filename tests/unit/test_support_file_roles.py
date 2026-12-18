"""A role keeps its own value when its label names a file or place (plan item 156).

"Owner: Hana Ito, reviewer: Leo Park, file: src/report.py" never supports "The owner of
src/report.py is Leo Park": a label qualified by a location ("owner of src/report.py",
"primary host in src/hosts.py") is the same role as the plain label the evidence gives,
and the location is kept beside it, never folded into the role. Two files with the same
label keep their own values, a role stated as its verb ("Leo Park owns src/report.py",
"Rita reviews src/report.py") is the role, and both directions of an assignment are read
alike. Faithful restatements, unrelated clauses and distinct qualified labels are kept.
Every session, state directory, config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_support_field_pairs import _deliver

from aitopsy.policy import support_fields
from aitopsy.policy.support import check_support
from aitopsy.policy.support_lex import analyse

LIST = "Owner: Hana Ito, reviewer: Leo Park, file: src/report.py."
JOINED = "The owner of src/report.py is Hana Ito and the reviewer is Leo Park."
HOSTS = "Primary host: alpha.example.com, backup host: beta.example.com, config: src/hosts.py."
ROUTE = "Driver: Ana, navigator: Ben, file: src/route.py for team travel."
TWO = "Owner of src/east.py: Liv. Owner of src/west.py: Mei."
TWO_LISTS = "Owner: Liv, file: src/east.py. Owner: Mei, file: src/west.py."
REVIEW = "Author: Rita, reviewer: Omar, file: src/report.py for team review."
TRAIL = "The owner of src/foo.py is Jo and the reviewer is Lina."
STORES = "Keeper: Ines, tester: Paul, file: src/store.py."

SWAPS = [
    (LIST, "Owner of src/report.py: Leo Park."),
    (LIST, "The owner of src/report.py is Leo Park."),
    (LIST, "Leo Park is the owner of src/report.py."),
    (LIST, "The reviewer for src/report.py is Hana Ito."),
    (LIST, "Hana Ito is the reviewer for src/report.py."),
    (LIST, "Leo Park owns src/report.py."),
    (LIST, "Hana Ito reviews src/report.py."),
    (JOINED, "The owner of src/report.py is Leo Park."),
    (JOINED, "Leo Park owns src/report.py."),
    (JOINED, "Hana Ito is the reviewer of src/report.py."),
    (HOSTS, "The primary host in src/hosts.py is beta.example.com."),
    (HOSTS, "Backup host for src/hosts.py: alpha.example.com."),
    (HOSTS, "alpha.example.com is the backup host in src/hosts.py."),
    (ROUTE, "Ben drives in src/route.py."),
    (ROUTE, "Ana navigates in src/route.py."),
    (TWO, "Owner of src/east.py: Mei."),
    (TWO, "Mei is the owner of src/east.py."),
    (TWO, "Liv owns src/west.py."),
    (TWO_LISTS, "The owner of src/east.py is Mei."),
    (REVIEW, "Rita reviews src/report.py."),
    (TRAIL, "The reviewer of src/foo.py is Jo."),
    (TRAIL, "Jo reviews src/foo.py."),
    (STORES, "Paul keeps src/store.py."),
    (STORES, "Ines tests src/store.py."),
]

KEPT = [
    (LIST, "Owner of src/report.py: Hana Ito."),
    (LIST, "The owner of src/report.py is Hana Ito."),
    (LIST, "Hana Ito is the owner of src/report.py."),
    (LIST, "The reviewer for src/report.py is Leo Park."),
    (LIST, "Hana Ito owns src/report.py."),
    (LIST, "Leo Park reviews src/report.py."),
    (JOINED, "The owner of src/report.py is Hana Ito."),
    (JOINED, "Hana Ito owns src/report.py."),
    (HOSTS, "The primary host in src/hosts.py is alpha.example.com."),
    (HOSTS, "Backup host for src/hosts.py: beta.example.com."),
    (ROUTE, "Ana drives in src/route.py."),
    (ROUTE, "Ben navigates in src/route.py."),
    (TWO, "Owner of src/east.py: Liv."),
    (TWO, "Mei owns src/west.py."),
    (TWO_LISTS, "The owner of src/west.py is Mei."),
    (REVIEW, "Omar reviews src/report.py."),
    (TRAIL, "The reviewer of src/foo.py is Lina."),
    (STORES, "Ines keeps src/store.py."),
    # A verb with no matching role, or an unrelated clause, is left to the other checks.
    ("Driver: Ana, navigator: Ben, file: src/route.py. Ben plans the stops.",
     "Ben plans the stops."),
    ("Rita reviews src/report.py and Omar edits the tests.",
     "Rita reviews src/report.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_a_located_role_is_not_swapped(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_located_role_keeps_its_value(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_the_location_is_kept_beside_the_role() -> None:
    (field,) = support_fields.fields(analyse("The owner of src/report.py is Leo Park."))
    assert field.label_text == "owner"
    assert field.label == frozenset({"owner"})
    assert field.place == "path:src/report.py"
    assert [a.word for a in field.value] == ["leo", "park"]
    (back,) = support_fields.fields(analyse("Leo Park is the owner of src/report.py."))
    assert (back.label, back.place) == (field.label, field.place)
    (row,) = support_fields.fields(analyse("Primary host in src/hosts.py: alpha.example.com."))
    assert row.label == frozenset({"primary", "host"})
    assert row.place == "path:src/hosts.py"


def test_unlocated_and_qualified_fields_keep_their_labels() -> None:
    plain = support_fields.fields(analyse(LIST))
    assert [f.label_text for f in plain] == ["Owner", "reviewer", "file"]
    assert all(f.place == "" for f in plain)
    (qual,) = support_fields.fields(analyse("The owner of billing is Lara."))
    assert qual.label_text == "owner of billing"
    assert qual.place == ""


def test_distinct_qualified_labels_are_not_equated() -> None:
    quote = "Primary host: alpha.example.com, backup host: beta.example.com in src/hosts.py."
    assert check_support("The host in src/hosts.py is beta.example.com.", [quote])
    quote = "The owner of billing is Lara and the owner of sales is Nils in src/orders.py."
    assert check_support("The owner of src/orders.py is Nils.", [quote])


def test_separate_quotes_keep_each_file() -> None:
    quotes = ["Owner: Liv, file: src/east.py.", "Owner: Mei, file: src/west.py."]
    assert not check_support("Owner of src/east.py: Mei.", quotes)
    assert check_support("Owner of src/west.py: Mei.", quotes)


def test_a_changed_location_does_not_erase_the_conflict() -> None:
    assert not check_support("The owner of src/other.py is Leo Park.", [LIST])


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
@pytest.mark.parametrize(("quote", "claim"), [
    (LIST, "The owner of src/report.py is Leo Park."),
    (JOINED, "Leo Park owns src/report.py."),
    (TWO, "Owner of src/east.py: Mei."),
    (REVIEW, "Rita reviews src/report.py."),
])
def test_cli_refuses_a_swapped_located_role(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (LIST, LIST, "human_verified"),
    (LIST, "The owner of src/report.py is Hana Ito.", "chat_extract"),
    (REVIEW, "Omar reviews src/report.py.", "chat_extract"),
])
def test_cli_delivers_a_faithful_located_role(tmp_path: Path, quote: str, claim: str,
                                              authority: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]
