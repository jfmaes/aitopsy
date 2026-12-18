"""An abbreviated statement keeps the actor even when a nearby noun looks like a verb."""

from __future__ import annotations

import pytest

from aitopsy.policy.support import check_support


@pytest.mark.parametrize("relative", ["that", "which", "who"])
@pytest.mark.parametrize("thing", ["signed invoices", "nightly test results", "the report"])
@pytest.mark.parametrize("verb", ["deleted", "archived", "retained"])
def test_a_compound_object_does_not_end_the_relative_with_a_second_verb(
    relative: str, thing: str, verb: str,
) -> None:
    subject = "operator" if relative != "which" else "service"
    evidence = f"The clerk in src/file.py called the {subject} {relative} {verb} {thing}."
    assert check_support(evidence, [evidence])
    assert check_support(f"The {subject} in src/file.py {verb} {thing}.", [evidence])
    assert not check_support(f"The clerk in src/file.py {verb} {thing}.", [evidence])


@pytest.mark.parametrize(("evidence", "changed", "kept"), [
    (
        "The clerk in src/jobs.py requested an update from the auditor.",
        "The auditor in src/jobs.py requested an update.",
        "The clerk in src/jobs.py requested an update.",
    ),
    (
        "The clerk in src/jobs.py received the report from the auditor.",
        "The auditor in src/jobs.py received the report.",
        "The clerk in src/jobs.py received the report.",
    ),
    (
        "The clerk in src/jobs.py forwarded the message from the auditor to the manager.",
        "The auditor in src/jobs.py forwarded the message to the manager.",
        "The clerk in src/jobs.py forwarded the message to the manager.",
    ),
    (
        "The editor in src/jobs.py reported the outage to the manager on Monday.",
        "The manager in src/jobs.py reported the outage on Monday.",
        "The editor in src/jobs.py reported the outage on Monday.",
    ),
    (
        "The clerk in src/jobs.py approved the budget after the auditor checked the ledger.",
        "The auditor in src/jobs.py approved the budget.",
        "The clerk in src/jobs.py approved the budget.",
    ),
    (
        "The account officer emailed the warehouse manager about the checklist in src/jobs.py.",
        "The warehouse manager emailed about the checklist in src/jobs.py.",
        "The account officer emailed about the checklist in src/jobs.py.",
    ),
    (
        "The clerk in src/jobs.py checked the ledger before the auditor approved the budget.",
        "The auditor in src/jobs.py checked the ledger.",
        "The clerk in src/jobs.py checked the ledger.",
    ),
    (
        "The manager in src/jobs.py approved the budget before the auditor checked the ledger.",
        "The manager in src/jobs.py checked the ledger.",
        "The auditor in src/jobs.py checked the ledger.",
    ),
])
def test_one_mention_cannot_supply_a_new_actor(evidence: str, changed: str, kept: str) -> None:
    assert check_support(evidence, [evidence])
    assert check_support(kept, [evidence])
    assert not check_support(changed, [evidence])
