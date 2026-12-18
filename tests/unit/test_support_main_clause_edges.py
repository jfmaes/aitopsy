"""An incidental phrase can use commas, paired dashes or parentheses."""

from __future__ import annotations

import pytest

from aitopsy.policy.support import check_support


@pytest.mark.parametrize("opening", ["", "In production, ", "On Friday, "])
@pytest.mark.parametrize("left,right", [(", ", ", "), (" (", ") "), (" — ", " — "), (" - ", " - ")])
def test_side_clause_delimiters_preserve_the_main_verb_and_its_roles(
    opening: str, left: str, right: str,
) -> None:
    start = opening + ("the" if opening else "The")
    stmt = f"{start} clerk{left}who briefed the auditor{right}sent the file in src/app.py."
    assert check_support(stmt, [stmt])
    assert check_support(f"{start} clerk sent the file in src/app.py.", [stmt])
    assert not check_support(f"{start} auditor sent the file in src/app.py.", [stmt])

    stmt = f"{start} exporter{left}for compliance{right}retains the invoices in src/billing.py."
    assert check_support(stmt, [stmt])
    assert check_support(f"{start} exporter retains the invoices in src/billing.py.", [stmt])
    assert not check_support(f"{start} exporter purges the invoices in src/billing.py.", [stmt])


def test_main_action_survives_two_qualifiers() -> None:
    stmt = ("In production, the exporter, which logs every request, "
            "keeps the invoices in src/jobs.py.")
    assert check_support("In production, the exporter keeps the invoices in src/jobs.py.", [stmt])
    assert not check_support(
        "In production, the exporter deletes the invoices in src/jobs.py.", [stmt]
    )


def test_swapped_main_participants_after_removing_a_relative() -> None:
    stmt = "The clerk, who reviewed the report, sent it to the manager in src/lab.py."
    assert check_support("The clerk sent it to the manager in src/lab.py.", [stmt])
    assert not check_support("The manager sent it to the clerk in src/lab.py.", [stmt])


def test_keep_cited_secondary_action_and_its_actor() -> None:
    stmt = "The clerk (who reviewed the report in src/ledger.py) sent it to the manager."
    assert check_support("The clerk reviewed the report in src/ledger.py.", [stmt])


@pytest.mark.parametrize("lead", [
    "For the compliance auditor,", "For the regional office managers,",
    "For the monthly billing report,", "In the production account,",
    "During a network outage,", "With this policy enabled,", "After the service starts",
])
def test_moving_a_qualifier_preserves_a_passive(lead: str) -> None:
    first = f"{lead} the old files in src/jobs.py are kept."
    last = f"The old files in src/jobs.py are kept {lead.rstrip(',').lower()}."
    assert check_support(first, [last])
    assert check_support(last, [first])
    assert not check_support(first.replace("kept", "deleted"), [last])
    assert not check_support(last.replace("kept", "deleted"), [first])


@pytest.mark.parametrize("core", [
    "The worker deletes pending jobs in src/main.py",
    "The exporter retains customer_invoices",
])
def test_moving_the_condition_preserves_the_main_actor(core: str) -> None:
    first = f"After the service starts {core.lower()}."
    last = f"{core} after the service starts."
    assert check_support(last, [first])
    actor = core.split()[1]
    assert not check_support(last.replace(actor, "service"), [first])
