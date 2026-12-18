"""Each relation of a coordinated statement needs its own evidence (plan item 160).

A cited role, file or place supports one clause; it never establishes a second
assertion joined to it about a person, a change or an outcome. "Sol works remotely from
Lisbon" never supports "Sol was born in Lisbon and works on ...", whichever position the
new relation takes: a leading or trailing coordinated clause, a relative clause with or
without commas, a participle between or after commas, a copular role ("is a surgeon")
or an attribution ("as required by the regulator"). Faithful restatements keep their
support: a dropped or reordered clause, word families of the cited verbs and nouns, and
coordinated clauses the cited text states. Every session, state directory, config and
sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from test_support_explanations import _deliver

from aitopsy.policy import support_explanations as explanations
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support, fold_text_support

REMOTE = "Sol works remotely from Lisbon on the project in src/team.py."
LONDON = "Rae lives in London and maintains src/charts.py for the team."
FORECAST = "Leo reviews the forecast in src/report.py for the team."
HOST = "The remote host listens on port 5432 in src/conn.py."
BILLING = "Priya manages the billing system in src/invoices.py for the team."

ALTERED = [
    # a new relation in the leading clause, the supported one after "and"
    (REMOTE, "Sol was born in Lisbon and works on src/team.py."),
    ("Sol works remotely from Lisbon. Sol works on src/team.py.",
     "Sol was born in Lisbon and works on src/team.py."),
    ("Ines works from Porto on the app in src/web.py.",
     "Ines grew up in Porto and works on the app in src/web.py."),
    (FORECAST, "Leo manages the team and reviews the forecast in src/report.py."),
    (HOST, "The remote host encrypts and signs data on port 5432 in src/conn.py."),
    # a new relation in the trailing clause
    ("Sol works remotely from Lisbon and works on src/team.py.",
     "Sol works on src/team.py and was born in Lisbon."),
    (LONDON, "Rae maintains src/charts.py for the team and studied in London."),
    (BILLING, "Priya manages the billing system in src/invoices.py and oversees payroll."),
    ("The preview runs each morning in src/jobs.py for this project.",
     "The preview runs each morning in src/jobs.py and emails business customers."),
    # a relative clause without commas, a participle between or after commas
    (REMOTE, "Sol who was born in Lisbon works on src/team.py."),
    ("Lee works remotely from Paris on the chart in src/town.py.",
     "Lee, born in Paris, works on the chart in src/town.py."),
    ("The server in src/server.py uses a daily cache flush.",
     "The server in src/server.py uses a daily cache flush, preventing data loss."),
    # a copular role and an attribution the cited text never states
    (REMOTE, "Sol is a surgeon working remotely from Lisbon in src/team.py."),
    ("Use SQLite in src/store.py for this application.",
     "Use SQLite in src/store.py as required by the regulator."),
]

KEPT = [
    # the supported clause alone, or the exact quote
    (REMOTE, "Sol works on src/team.py."),
    (REMOTE, REMOTE),
    (LONDON, LONDON),
    (LONDON, "Rae maintains src/charts.py for the team."),
    # coordinated clauses the cited text states, reordered or in another word form
    (LONDON, "Rae maintains src/charts.py for the team and lives in London."),
    ("Uma manages the queue in src/jobs.py and reviews the backlog.",
     "Uma reviews the backlog and manages the queue in src/jobs.py."),
    ("The team reviewed the patch and merged the branch in src/app.py.",
     "The team reviews the patch and merges the branch in src/app.py."),
    # a supported participle, relative clause, role or attribution
    ("The server in src/server.py uses a daily cache flush, preventing data loss.",
     "The server in src/server.py uses a daily cache flush, preventing data loss."),
    ("Lee, born in Paris, works on the chart in src/town.py.",
     "Lee, born in Paris, works on the chart in src/town.py."),
    ("Sol is a surgeon working remotely from Lisbon in src/team.py.",
     "Sol is a surgeon working remotely from Lisbon in src/team.py."),
    ("Use SQLite in src/store.py as required by the regulator.",
     "Use SQLite in src/store.py as required by the regulator."),
    # ordinary unrelated wording that adds no relation
    (BILLING, BILLING),
    ("Move the logs to the archive in src/x.py.", "Move the logs to the archive in src/x.py."),
]


@pytest.mark.parametrize(("quote", "claim"), ALTERED)
def test_an_unsupported_coordinated_relation_is_refused(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": quote, "quote": quote}])


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_supported_coordinated_statement_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())


def test_the_hook_names_the_unsupported_word_of_each_clause() -> None:
    cited = [lex.analyse(REMOTE, evidence=True)]
    lead = lex.analyse("Sol was born in Lisbon and works on src/team.py.")
    trail = lex.analyse("Sol works on src/team.py and was born in Lisbon.")
    assert explanations.unsupported(lead, cited) == ("and", "born")
    assert explanations.unsupported(trail, cited) == ("and", "born")
    assert explanations.unsupported(lex.analyse("Sol works on src/team.py."), cited) is None


def test_an_instruction_keeps_its_leading_command_to_the_shared_check() -> None:
    cited = [lex.analyse("Call the status API with curl -H and export the region before "
                         "make deploy.", evidence=True)]
    restated = lex.analyse("Send the status header and export the region before make deploy.")
    assert explanations.unsupported(restated, cited) is None
    appended = lex.analyse("Send the status header and rotate the keys before make deploy.")
    assert explanations.unsupported(appended, cited) == ("and", "rotate")


def test_coordinated_reading_is_bounded() -> None:
    long = "Sol works on src/team.py" + " and was born in Lisbon" * 400 + "."
    start = time.perf_counter()
    assert not check_support(long, [REMOTE])
    assert len(explanations._spans(lex.analyse(long))) <= explanations._MAX_SPANS
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize(("quote", "claim"), [
    (REMOTE, "Sol was born in Lisbon and works on src/team.py."),
    (LONDON, "Rae maintains src/charts.py for the team and studied in London."),
    ("Lee works remotely from Paris on the chart in src/town.py.",
     "Lee, born in Paris, works on the chart in src/town.py."),
    (REMOTE, "Sol is a surgeon working remotely from Lisbon in src/team.py."),
])
def test_cli_refuses_an_unsupported_coordinated_relation(tmp_path: Path, quote: str,
                                                         claim: str) -> None:
    assert _deliver(tmp_path / "changed", quote, claim) == {"rejected": True}
    got = _deliver(tmp_path / "faithful", quote, quote)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [quote in body for body in got["bodies"]] == [True]


@pytest.mark.parametrize(("quote", "claim"), [
    (LONDON, "Rae maintains src/charts.py for the team and lives in London."),
    (REMOTE, "Sol works on src/team.py."),
])
def test_cli_delivers_a_supported_coordinated_statement(tmp_path: Path, quote: str,
                                                        claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
