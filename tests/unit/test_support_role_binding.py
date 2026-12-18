"""A role that changes voice or framing is bound to its own cited role, not to the sentence.

Synthetic cases only. When a statement moves a recipient between a double object, a "to"
phrase and a benefactive "for" phrase, or turns an agentless passive into an active
clause, each role it names must come from the same role of the cited clause (or, for a
verb restated as a noun, from that verb). A person named in another clause of the cited
sentence ("After consulting the auditor, ..."), or a word of the same family inside another
role ("the audit report" -> "the auditor"), never becomes the recipient or the actor. A
duration after "for" is not a recipient. Faithful alternations keep their support.
"""

from __future__ import annotations

import pytest

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support


@pytest.mark.parametrize("purpose", ["validation", "review", "the auditor", "the finance team"])
def test_fronted_purpose_or_beneficiary_must_still_match(purpose):
    source = f"Always split LedgerA imports in src/mailer.py into chunks of 42 rows for {purpose}."
    fronted = (f"For {purpose}, always split LedgerA imports in src/mailer.py "
               "into chunks of 42 rows.")
    for evidence, claim in ((source, fronted), (fronted, source)):
        assert check_support(claim, [evidence])
        assert not check_support(claim.replace(purpose, "the payroll manager"), [evidence])
        assert not check_support(claim.replace("42", "61"), [evidence])
        assert not check_support(claim.replace("always", "never").replace("Always", "Never"),
                                 [evidence])


# -- a role borrowed from another clause, another role or nowhere: (name, evidence, claim) -----
REFUSED = [
    ("to phrase to double object, decoy in a leading clause",
     "After consulting the auditor, the clerk sends the monthly report to the controller in "
     "src/notify.py.", "The clerk sends the auditor the monthly report in src/notify.py."),
    ("double object to passive to phrase, decoy in a leading clause",
     "After consulting the auditor, the clerk sends the controller the tax ledger in "
     "src/ledger.py.", "The tax ledger is sent to the auditor by the clerk in src/ledger.py."),
    ("double object to passive double object, decoy in a leading clause",
     "After consulting the auditor, the clerk sends the controller the tax ledger in "
     "src/ledger.py.", "The auditor is sent the tax ledger by the clerk in src/ledger.py."),
    ("bare double object to to phrase, decoy in a leading clause",
     "After consulting the auditor, the src/clerk.py clerk sends the controller audit logs.",
     "The src/clerk.py clerk sends audit logs to the auditor."),
    ("agentless passive to active, decoy actor of another clause",
     "When the auditor visits, the monthly invoices are retained in src/invoices.py.",
     "The auditor retains the monthly invoices in src/invoices.py."),
    ("agentless passive gains a by actor of another clause",
     "When the auditor visits, the monthly invoices are retained in src/invoices.py.",
     "The monthly invoices are retained by the auditor in src/invoices.py."),
    ("double object to for phrase with an invented recipient",
     "The billing worker generates the auditor the compliance report in src/report.py.",
     "The billing worker generates the compliance report for the customer in src/report.py."),
    ("for phrase to double object with another recipient",
     "The billing worker generates the compliance report for the auditor in src/report.py.",
     "The billing worker generates the customer the compliance report in src/report.py."),
    ("decoy in a trailing clause",
     "The clerk sends the monthly report to the controller after the auditor calls.",
     "The clerk sends the auditor the monthly report after the auditor calls."),
    ("recipient taken from a related word of the object",
     "The clerk sends the audit report in src/notify.py.",
     "The clerk sends the report to the auditor in src/notify.py."),
    # everyday sentences, same shapes
    ("everyday dative decoy",
     "Before the plumber arrives, the landlord mails the keys to the tenant.",
     "The landlord mails the plumber the keys."),
    ("everyday double object decoy",
     "While the nurse waits, the doctor hands the patient the chart.",
     "The doctor hands the chart to the nurse."),
    ("everyday agentless passive decoy",
     "After the chef leaves, the dishes are washed in the kitchen.",
     "The chef washes the dishes in the kitchen."),
    ("everyday benefactive swap",
     "The baker bakes the bride a cake.", "The baker bakes a cake for the groom."),
    ("bare double object to for phrase with an invented recipient",
     "The cook makes the guests dinner.", "The cook makes dinner for the staff."),
    ("bare double object to for phrase through the passive",
     "The cook makes the guests dinner.", "Dinner is made for the staff by the cook."),
    ("everyday passive recipient swap",
     "Before the plumber arrives, the keys are mailed to the tenant by the landlord.",
     "The plumber is mailed the keys by the landlord."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_a_shifted_role_never_borrows_another_mention(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    assert not check_support(claim, [evidence]), name


# -- faithful alternations that keep speaker and roles: (name, evidence, claim) ------------------
FAITHFUL = [
    ("to phrase to double object beside another clause",
     "After consulting the auditor, the clerk sends the monthly report to the controller in "
     "src/notify.py.", "The clerk sends the controller the monthly report in src/notify.py."),
    ("to phrase to passive beside another clause",
     "After consulting the auditor, the clerk sends the monthly report to the controller in "
     "src/notify.py.", "The monthly report is sent to the controller by the clerk in "
     "src/notify.py."),
    ("double object to passive double object",
     "After consulting the auditor, the clerk sends the controller the tax ledger in "
     "src/ledger.py.", "The controller is sent the tax ledger by the clerk in src/ledger.py."),
    ("bare double object to to phrase",
     "The src/clerk.py clerk sends the controller audit logs.",
     "The src/clerk.py clerk sends audit logs to the controller."),
    ("double object to for phrase",
     "The billing worker generates the auditor the compliance report in src/report.py.",
     "The billing worker generates the compliance report for the auditor in src/report.py."),
    ("for phrase to double object",
     "The billing worker generates the compliance report for the auditor in src/report.py.",
     "The billing worker generates the auditor the compliance report in src/report.py."),
    ("everyday benefactive",
     "The baker bakes the bride a cake.", "The baker bakes a cake for the bride."),
    ("bare double object to for phrase",
     "The cook makes the guests dinner.", "The cook makes dinner for the guests."),
    ("benefactive through the passive",
     "The cook makes dinner for the guests.", "Dinner is made for the guests by the cook."),
    ("double object to passive to phrase",
     "The teacher gives the students the homework.",
     "The homework is given to the students by the teacher."),
    ("to phrase to passive double object",
     "The manager emails the schedule to the staff.",
     "The staff are emailed the schedule by the manager."),
    ("for phrase describing the actor",
     "The weekly report generator for the finance team archives export files.",
     "Export files are archived by the weekly report generator for the finance team."),
    ("relative clause beside the actor",
     "The courier, who works nights, delivers the parcels to the office.",
     "The parcels are delivered to the office by the courier."),
    ("everyday dative beside another clause",
     "Before the plumber arrives, the landlord mails the keys to the tenant.",
     "The landlord mails the tenant the keys."),
    ("everyday trailing clause kept",
     "The doctor hands the chart to the patient while the nurse waits.",
     "The doctor hands the patient the chart while the nurse waits."),
    ("duration after for through the passive",
     "The exporter retains the invoices for ninety days in src/cache.py.",
     "The invoices are retained for ninety days by the exporter in src/cache.py."),
    ("weeks after for through the active",
     "The invoices are kept for two weeks by the exporter in src/cache.py.",
     "The exporter keeps the invoices for two weeks in src/cache.py."),
    ("action named as a noun",
     "The vendor manager notifies the account officer in src/notify.py.",
     "The vendor manager sends a notification to the account officer in src/notify.py."),
    ("agentless passive restated with its own actor",
     "When the auditor visits, the monthly invoices are retained by the clerk in "
     "src/invoices.py.", "When the auditor visits, the clerk retains the monthly invoices in "
     "src/invoices.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_alternations_keep_their_roles(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


# -- prior terms stay as they were ---------------------------------------------------------------
@pytest.mark.parametrize(("source", "same"), [
    ("The help desk team in src/calendar.py sends status updates twice a week.",
     "The help desk team in src/calendar.py sends status updates twice every week."),
    ("The stock clerk in tasks/load.py must check the count after the truck arrives.",
     "The stock clerk in tasks/load.py must check the count once the truck arrives."),
])
def test_prior_time_phrases_still_hold(source, same):
    assert check_support(same, [source])
    assert check_support(source, [same])


# -- the predicate reading ------------------------------------------------------------------------
def _roles(text: str) -> list[tuple[str | None, str | None, str | None, str]]:
    sent = lex.analyse(text)

    def said(role):
        return None if role is None else preds.role_text(sent, role)

    return [(said(p.actor), said(p.patient), said(p.recipient), p.shape)
            for p in preds.predicates(sent)]


def test_a_benefactive_for_phrase_is_read_as_a_recipient():
    assert _roles("The billing worker generates the compliance report for the auditor.") == [
        ("The billing worker", "the compliance report", "the auditor", "for")]


@pytest.mark.parametrize("text", [
    "The exporter retains the invoices for ninety days.",
    "The exporter retains the invoices for two weeks.",
    "The exporter retains the invoices for 30 days.",
    "The exporter retains the invoices for now.",
    "The exporter retains the invoices for auditing purposes.",
])
def test_a_duration_or_manner_after_for_is_no_recipient(text):
    ((_, _, recipient, shape),) = _roles(text)
    assert recipient is None and shape == ""


def test_a_to_phrase_still_wins_over_for():
    ((_, _, recipient, shape),) = _roles(
        "The clerk sends the report to the controller for the auditor.")
    assert (recipient, shape) == ("the controller", "to")
