"""A cited place belongs to the relation that gives it (plan item 168).

"Sol was born in Lisbon and works on src/maps.py." never supports "Sol works on
src/maps.py in Lisbon." nor "Sol works in Lisbon on src/maps.py.": a birthplace, a
former residence or a place of study never establishes where someone now works. The
place is bound to its own clause, whether it comes first or last, in a coordinated
report, a gerund, a clause between commas or a separate sentence. A place the report
assigns to several relations ("lives and works in Berlin"), a place the cited text
states directly for the same relation, the exact text and faithful shortenings keep
their support. Only genuine quotes bind a place; a Fold paraphrase never lends one.
Every session, state directory, config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from test_support_explanations import _deliver

from aitopsy.policy import support_explanations as explanations
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support, fold_text_support

BIRTH = "Sol was born in Lisbon and works on src/maps.py."
SHARED = "Rita lives and works in Berlin on src/ledger.py."
DUBLIN = "After living in Dublin, Rory took over src/parse.py."

ALTERED = [
    # a place from another coordinated relation, put last or inside the statement
    (BIRTH, "Sol works on src/maps.py in Lisbon."),
    (BIRTH, "Sol works in Lisbon on src/maps.py."),
    ("Mira lived in Oslo and maintains src/geo.py.", "Mira maintains src/geo.py in Oslo."),
    ("Taylor studied in Rome and works on src/chart.py.",
     "Taylor works in Rome on src/chart.py."),
    ("The team met in Paris and maintains src/store.py.",
     "The team maintains src/store.py in Paris."),
    ("Mara trained in Munich and leads research for src/app.py.",
     "Mara leads research in Munich for src/app.py."),
    ("The designer studied in Paris and now edits src/page.py.",
     "The designer edits src/page.py in Paris."),
    ("Ariel lives in Helsinki and writes code for src/types.py.",
     "Ariel writes code in Helsinki for src/types.py."),
    # the place of the other relation, when each relation has its own place
    ("Jaya was born in Delhi and works in Prague on src/edit.py.",
     "Jaya works in Delhi on src/edit.py."),
    ("Nico lives in Turin but works in Milan on src/build.py.",
     "Nico works in Turin on src/build.py."),
    # the place of the trailing relation moved to the leading one
    ("Sam studied medicine and works in Quito on src/data.py.",
     "Sam studied medicine in Quito in src/data.py."),
    ("Jules works on src/reports.py and studied in Porto.",
     "Jules works in Porto on src/reports.py."),
    # a separate sentence, a gerund, a clause between commas, a place that comes first
    ("Liu was born in Zurich. Liu maintains src/help.py.", "Liu maintains src/help.py in Zurich."),
    (DUBLIN, "Rory took over src/parse.py in Dublin."),
    ("Rory took over src/parse.py after living in Dublin.",
     "Rory took over src/parse.py in Dublin."),
    ("Sol, who was born in Lisbon, works on src/maps.py.", "Sol works in Lisbon on src/maps.py."),
    (BIRTH, "In Lisbon, Sol works on src/maps.py."),
]

KEPT = [
    # the exact text and the relation without a place
    (BIRTH, BIRTH),
    (BIRTH, "Sol works on src/maps.py."),
    (DUBLIN, DUBLIN),
    ("Rory took over src/parse.py after living in Dublin.",
     "Rory took over src/parse.py after living in Dublin."),
    ("Ariel lives in Helsinki and writes code for src/types.py.",
     "Ariel lives in Helsinki and writes code for src/types.py."),
    # each relation with its own direct place
    ("Jaya was born in Delhi and works in Prague on src/edit.py.",
     "Jaya works in Prague on src/edit.py."),
    ("Nico lives in Turin but works in Milan on src/build.py.",
     "Nico works in Milan on src/build.py."),
    ("Sam studied medicine and works in Quito on src/data.py.",
     "Sam works in Quito on src/data.py."),
    # a place the report assigns to several relations
    (SHARED, "Rita works in Berlin on src/ledger.py."),
    (SHARED, "Rita lives in Berlin and works on src/ledger.py."),
    (SHARED, SHARED),
    # independent direct evidence, the same place stated again for the relation
    ("Eli was born in Paris and still works in Paris on src/news.py.",
     "Eli still works in Paris on src/news.py."),
    ("Bea was born in Cork and works on src/events.py. Bea works in Cork on src/events.py.",
     "Bea works in Cork on src/events.py."),
    ("Liu was born in Zurich. Liu maintains src/help.py in Zurich.",
     "Liu maintains src/help.py in Zurich."),
    # a place that comes first, cited the same way or stated last
    ("In Lisbon, Sol works on src/maps.py.", "In Lisbon, Sol works on src/maps.py."),
    ("Sol works in Lisbon on src/maps.py.", "In Lisbon, Sol works on src/maps.py."),
    ("Sol works on src/maps.py in Lisbon.", "Sol works in Lisbon on src/maps.py."),
]


@pytest.mark.parametrize(("quote", "claim"), ALTERED)
def test_a_place_from_another_relation_is_refused(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": quote, "quote": quote}])


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_place_of_the_same_relation_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())
    assert fold_text_support("ADD_DECISION", claim, [{"claim": quote, "quote": quote}])


def test_a_fold_paraphrase_never_lends_a_place() -> None:
    claim = "Sol works on src/maps.py in Lisbon."
    rows = [{"claim": "Sol works in Lisbon on src/maps.py.", "quote": BIRTH}]
    assert not fold_text_support("ADD_DECISION", claim, rows)
    assert fold_text_support("ADD_DECISION", "Sol works on src/maps.py.", rows)


def test_the_hook_names_the_word_the_place_was_moved_to() -> None:
    cited = [lex.analyse(BIRTH, evidence=True)]
    assert explanations.unsupported(lex.analyse("Sol works in Lisbon on src/maps.py."),
                                    cited) == ("in", "works")
    assert explanations.unsupported(lex.analyse(BIRTH), cited) is None
    shared = [lex.analyse(SHARED, evidence=True)]
    assert explanations.unsupported(lex.analyse("Rita lives in Berlin."), shared) is None


def test_place_binding_is_bounded() -> None:
    quote = "Sol was born in Lisbon" + " and lived in Porto" * 400 + " and works on src/maps.py."
    claim = "Sol works" + " in Lisbon" * 400 + " on src/maps.py."
    start = time.perf_counter()
    assert not check_support(claim, [quote])
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize(("quote", "claim"), [
    (BIRTH, "Sol works on src/maps.py in Lisbon."),
    (BIRTH, "Sol works in Lisbon on src/maps.py."),
    ("Liu was born in Zurich. Liu maintains src/help.py.", "Liu maintains src/help.py in Zurich."),
    (DUBLIN, "Rory took over src/parse.py in Dublin."),
])
def test_cli_refuses_a_place_from_another_relation(tmp_path: Path, quote: str,
                                                   claim: str) -> None:
    assert _deliver(tmp_path / "changed", quote, claim) == {"rejected": True}
    got = _deliver(tmp_path / "faithful", quote, quote)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [quote in body for body in got["bodies"]] == [True]


@pytest.mark.parametrize(("quote", "claim"), [
    (SHARED, "Rita works in Berlin on src/ledger.py."),
    ("Jaya was born in Delhi and works in Prague on src/edit.py.",
     "Jaya works in Prague on src/edit.py."),
    (BIRTH, "Sol works on src/maps.py."),
])
def test_cli_delivers_a_place_of_the_same_relation(tmp_path: Path, quote: str,
                                                   claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
