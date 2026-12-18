"""A summary never hands a cited action to one of its other participants.

"The billing clerks send invoices to the depot supervisors" does not support "The depot
supervisors send invoices": the recipient became the sender. The refusal holds whatever
the restatement changes around it (the verb or its form, a nominal "send messages" for
"message", an adverb, a time, a leading phrase, a shortened or joined topic, an actor
group, a kept or dropped object) and whatever the source puts around the action (a plural
subject that reads like a verb, recipients joined by "and" or a list, a "from" or "with"
participant, a second clause). A source clause in which the stated actor does perform the
stated action on the stated topic still supports it, and the receiving side ("receive
... from", a passive) stays allowed. Synthetic fixtures only.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from test_support_plural_roles import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support

SEND = "The billing clerks send invoices to the depot supervisors in src/billing.py."
MESSAGE = ("On Friday, the night auditors message the payroll analysts and the field "
           "engineers about the overtime report in src/payroll.py.")
REQUEST = "The regional buyers requested quotes from the parts vendors in src/quotes.py."
LIST = ("The release managers brief the site leads, the shift planners and the dock clerks "
        "on the cutover plan in src/cutover.py.")
CLAUSES = "Buyers email planners about src/stock.py, and planners email carriers about pallets."
SECOND = ("The billing clerks send invoices to the depot supervisors in src/billing.py, and "
          "the depot supervisors archive the manifests.")
WITH = "The site leads review retries with the dock clerks in src/retry.py."
DOUBLE = "The night auditors email the field engineers the overtime report in src/payroll.py."
EMAIL = "The night auditors email the payroll analysts about the overtime report in src/payroll.py."
NOTIFY = "The payroll clerks notify the site engineers about the outage plan in src/outage.py."
RELATIVE = ("The site engineers, who notify the payroll clerks about the outage plan in "
            "src/outage.py, review the logs.")
JOINED = ("The payroll clerks and the shift leads notify the site engineers about the outage "
          "plan in src/outage.py.")
FORWARD = ("During audits, the tax advisers forwarded the ledgers to the branch accountants in "
           "src/ledger.py.")
STATE = "Use the batch queue for imports because the queue keeps writers unblocked."
QUARANTINE = ("The billing clerks send invoices to the depot supervisors in src/billing.py, and "
              "the depot supervisors quarantine the manifests.")

# (name, evidence, claim): the claim gives a cited action to another participant.
REFUSED = [
    ("kept-object", SEND, "The depot supervisors send invoices in src/billing.py."),
    ("past", SEND, "The depot supervisors sent invoices in src/billing.py."),
    ("adverb", SEND, "The depot supervisors quietly send invoices in src/billing.py."),
    ("leading-place", SEND, "In src/billing.py, the depot supervisors send invoices."),
    ("other-verb", SEND, "The depot supervisors dispatch invoices in src/billing.py."),
    ("dropped-object", SEND, "The depot supervisors send to the billing team in src/billing.py."),
    ("joined-actors", SEND,
     "The depot supervisors and the billing clerks send invoices in src/billing.py."),
    ("joined-actors-last", SEND,
     "The billing clerks and the depot supervisors send invoices in src/billing.py."),
    ("time-changed", SEND, "Yesterday the depot supervisors sent invoices in src/billing.py."),
    ("first-recipient", MESSAGE,
     "On Friday, the payroll analysts write about the overtime report in src/payroll.py."),
    ("second-recipient-nominal", MESSAGE,
     "On Friday, the field engineers send messages about the overtime report in "
     "src/payroll.py."),
    ("short-topic-group", MESSAGE,
     "The field engineers and the night auditors message about the report in src/payroll.py."),
    ("leading-comma", MESSAGE,
     "In src/payroll.py, the payroll analysts message about the overtime report."),
    ("from", REQUEST, "The parts vendors requested quotes in src/quotes.py."),
    ("from-other-verb", REQUEST, "The parts vendors asked for quotes in src/quotes.py."),
    ("from-adverb", REQUEST, "The parts vendors recently requested quotes in src/quotes.py."),
    ("listed-middle", LIST, "The shift planners write about the cutover plan in src/cutover.py."),
    ("listed-last", LIST, "The dock clerks brief about the cutover plan in src/cutover.py."),
    ("other-clause-topic", CLAUSES, "Planners email about src/stock.py."),
    ("second-action", SECOND, "The depot supervisors send invoices in src/billing.py."),
    ("with", WITH, "The dock clerks review retries in src/retry.py."),
    ("double-object", DOUBLE, "The field engineers email about the overtime report in "
                              "src/payroll.py."),
    ("passive-wrong-by", SEND, "Invoices are sent by the depot supervisors in src/billing.py."),
    ("passive-wrong-by-email", EMAIL, "The overtime report is emailed by the payroll analysts "
                                      "in src/payroll.py."),
    ("unfamiliar-clause-topic", QUARANTINE,
     "The depot supervisors send invoices in src/billing.py."),
    ("email-nominal", EMAIL, "The payroll analysts send emails about the overtime report in "
                             "src/payroll.py."),
    ("email-other-verb", EMAIL, "The payroll analysts reply about the overtime report in "
                                "src/payroll.py."),
    ("from-swapped", REQUEST, "The parts vendors requested quotes from the regional buyers in "
                              "src/quotes.py."),
    ("both", NOTIFY, "Both the site engineers and the payroll clerks notify about the outage "
                     "plan in src/outage.py."),
    ("nominal-past", NOTIFY, "The site engineers sent notifications about the outage plan in "
                             "src/outage.py."),
    ("shortened-actor", NOTIFY, "The engineers notify about the outage plan in src/outage.py."),
    ("relative-recipient", RELATIVE, "The payroll clerks notify about the outage plan in "
                                     "src/outage.py."),
    ("joined-source-actors", JOINED, "The site engineers and the shift leads notify about the "
                                     "outage plan in src/outage.py."),
    ("leading-time", FORWARD, "During audits, the branch accountants forwarded ledgers in "
                              "src/ledger.py."),
]

# (name, evidence, claim): faithful restatements and the receiving side.
KEPT = [
    ("actor", SEND, "The billing clerks send invoices in src/billing.py."),
    ("actor-past", SEND, "The billing clerks sent invoices to the depot supervisors in "
                         "src/billing.py."),
    ("received", SEND,
     "The depot supervisors receive invoices from the billing clerks in src/billing.py."),
    # A passive of "send" is refused by the separate wording check for "sent", so the
    # passive control uses another verb.
    ("passive", EMAIL, "The payroll analysts are emailed about the overtime report in "
                       "src/payroll.py."),
    ("passive-by", EMAIL, "The payroll analysts are emailed by the night auditors about the "
                          "overtime report in src/payroll.py."),
    ("got", SEND, "The depot supervisors get invoices from the billing clerks in src/billing.py."),
    ("listed-actor", LIST, "The release managers brief the shift planners on the cutover plan "
                           "in src/cutover.py."),
    ("unfamiliar-second-clause", QUARANTINE, "The depot supervisors quarantine the manifests."),
    ("actor-email", EMAIL, "The night auditors email about the overtime report in "
                           "src/payroll.py."),
    ("heard-from", NOTIFY, "The site engineers hear from the payroll clerks about the outage "
                           "plan in src/outage.py."),
    ("notified", NOTIFY, "The site engineers were notified about the outage plan in "
                         "src/outage.py."),
    ("relative-own-action", RELATIVE, "The site engineers review the logs."),
    ("joined-actor-kept", JOINED, "The shift leads notify the site engineers about the outage "
                                  "plan in src/outage.py."),
    ("state", STATE, "Use the batch queue for imports so writers stay unblocked."),
    ("verbatim-message", MESSAGE, MESSAGE),
    ("actor-message", MESSAGE,
     "On Friday, the night auditors message about the overtime report in src/payroll.py."),
    ("actor-request", REQUEST, "The regional buyers requested quotes in src/quotes.py."),
    ("own-clause", CLAUSES, "Planners email about pallets."),
    ("first-clause", CLAUSES, "Buyers email about src/stock.py."),
    ("verbatim-list", LIST, LIST),
    ("verbatim-second", SECOND, SECOND),
    ("verbatim-with", WITH, WITH),
    ("actor-with", WITH, "The site leads review retries in src/retry.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_a_participant_never_takes_the_cited_action(name: str, evidence: str,
                                                   claim: str) -> None:
    assert not check_support(claim, [evidence]), name


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=[c[0] for c in KEPT])
def test_the_actor_and_the_receiving_side_stay_supported(name: str, evidence: str,
                                                         claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("evidence", "claim"), [
    (SEND, "The depot supervisors send invoices in src/billing.py."),
    (CLAUSES, "Planners email about src/stock.py."),
    (MESSAGE, "On Friday, the payroll analysts write about the overtime report in "
              "src/payroll.py."),
])
def test_the_direction_check_names_the_borrowed_role(evidence: str, claim: str) -> None:
    found = slots.exchange(lex.analyse(claim), lex.analyse(evidence, evidence=True))
    assert found is not None


@pytest.mark.parametrize(("evidence", "claim"), [
    (SECOND, "The depot supervisors archive the manifests."),
    (CLAUSES, "Planners email about pallets."),
    (SEND, "The billing clerks send invoices in src/billing.py."),
    (SEND, "The depot supervisors receive invoices from the billing clerks in src/billing.py."),
])
def test_a_clause_with_that_actor_and_topic_is_not_a_direction_change(evidence: str,
                                                                      claim: str) -> None:
    found = slots.exchange(lex.analyse(claim), lex.analyse(evidence, evidence=True))
    assert found is None, found


def test_reading_cost_stays_bounded() -> None:
    tail = ", ".join(f"the vendors{i} and the carriers{i} about the item{i} in src/m{i}.py"
                     for i in range(40))
    evidence = f"The account officers email the warehouse managers, {tail}."
    claim = "The warehouse managers email about the item1 in src/m1.py."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(evidence, [evidence])
        assert not check_support(claim, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the borrowed actor is never delivered, the faithful one is ------------------
DELIVERED = [
    (SEND, "The depot supervisors send invoices in src/billing.py.",
     "The billing clerks send invoices in src/billing.py."),
    (CLAUSES, "Planners email about src/stock.py.", "Buyers email about src/stock.py."),
    (MESSAGE,
     "The field engineers and the night auditors message about the report in src/payroll.py.",
     "On Friday, the night auditors message about the overtime report in src/payroll.py."),
]


@pytest.mark.parametrize(("evidence", "wrong", "right"), DELIVERED)
def test_the_cli_keeps_the_actor_of_each_action(tmp_path: Path, evidence: str, wrong: str,
                                                right: str) -> None:
    _accepted, bodies = _deliver(tmp_path / "wrong", evidence, wrong)
    assert not bodies, bodies
    accepted, bodies = _deliver(tmp_path / "right", evidence, right)
    assert accepted and len(bodies) == 1 and right in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "quote", evidence, evidence)
    assert accepted and len(bodies) == 1 and evidence in bodies[0], bodies
