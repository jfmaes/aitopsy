"""A role is grounded in the clause of its own cited verb, never in a sibling clause.

Synthetic cases only. A person named by another clause of the cited text (a coordinated
clause after "and", "but" or ";", a relative description after "who", an introductory or
trailing dependent clause, or another cited sentence) never becomes the actor, the
recipient, a "for" beneficiary or an extra word of a bare double object of a statement
that keeps the voice and the frame of the cited clause. Faithful paraphrases, an omitted
sibling clause, a dropped actor or recipient and the exact quote keep their support.
"""

from __future__ import annotations

import pytest

from aitopsy.policy.support import check_support

# (name, evidence, refused claim)
REFUSED = [
    ("actor from a coordinated clause",
     "The clerk notified the auditor, and the worker in src/logs.py deleted audit logs.",
     "The auditor in src/logs.py deleted audit logs."),
    ("recipient from a coordinated clause",
     "The manager approved the budget, and the clerk in src/budget.py sent the report to "
     "the controller.",
     "The clerk in src/budget.py sent the report to the manager."),
    ("recipient from a relative description",
     "The clerk who briefed the auditor sent the report to the controller in src/path.py.",
     "The clerk sent the report to the auditor in src/path.py."),
    ("recipient from another cited sentence",
     "The auditor requested a status update. The clerk sent the report to the controller "
     "in src/path.py.",
     "The clerk sent the report to the auditor in src/path.py."),
    ("for beneficiary from an introductory clause",
     "After consulting the controller, the clerk in src/report.py prepared the report.",
     "The clerk in src/report.py prepared the report for the controller."),
    ("bare double object from an introductory clause",
     "After consulting the controller, the clerk in src/audit.py sends audit logs.",
     "The clerk in src/audit.py sends the controller audit logs."),
    ("bare double object from a leading while clause",
     "While the auditor watches, the worker in src/export.py exports customer records.",
     "The worker in src/export.py exports the auditor customer records."),
    ("recipient after a semicolon",
     "The manager approved the budget; the clerk in src/budget.py sent the report to the "
     "controller.",
     "The clerk in src/budget.py sent the report to the manager."),
    ("actor across but",
     "The clerk reviewed the ledger, but the worker in src/logs.py deleted audit logs.",
     "The clerk in src/logs.py deleted audit logs."),
    ("two clauses sharing one verb",
     "The clerk sent the memo to the manager, and the worker in src/x.py sent the report "
     "to the controller.",
     "The worker in src/x.py sent the report to the manager."),
    ("actor of a trailing clause",
     "The worker in src/logs.py deleted audit logs after the clerk called.",
     "The clerk in src/logs.py deleted audit logs."),
    ("actor of another cited sentence",
     "The clerk filed a ticket. The worker in src/logs.py deleted audit logs.",
     "The clerk in src/logs.py deleted audit logs."),
    ("recipient from a comma relative description",
     "The clerk, who briefed the auditor, sent the report to the controller in src/path.py.",
     "The clerk sent the report to the auditor in src/path.py."),
    ("recipient from a relative description of a passive subject",
     "The report that the auditor requested was sent to the controller in src/path.py.",
     "The report was sent to the auditor in src/path.py."),
    ("recipient from the object of a relative clause in the object",
     "The clerk sent the report that the auditor requested to the controller in src/r.py.",
     "The clerk sent the report to the auditor in src/r.py."),
]

# (name, evidence, supported claim)
KEPT = [
    ("omits the coordinated sibling",
     "The clerk notified the auditor, and the worker in src/logs.py deleted audit logs.",
     "The worker in src/logs.py deleted audit logs."),
    ("keeps the coordinated sibling",
     "The clerk notified the auditor, and the worker in src/logs.py deleted audit logs.",
     "The clerk notified the auditor."),
    ("omits the coordinated recipient sibling",
     "The manager approved the budget, and the clerk in src/budget.py sent the report to "
     "the controller.",
     "The clerk in src/budget.py sent the report to the controller."),
    ("omits the relative description",
     "The clerk who briefed the auditor sent the report to the controller in src/path.py.",
     "The clerk sent the report to the controller in src/path.py."),
    ("other cited sentence omitted",
     "The auditor requested a status update. The clerk sent the report to the controller "
     "in src/path.py.",
     "The clerk sent the report to the controller in src/path.py."),
    ("introductory clause omitted",
     "After consulting the controller, the clerk in src/report.py prepared the report.",
     "The clerk in src/report.py prepared the report."),
    ("bare compound kept",
     "After consulting the controller, the clerk in src/audit.py sends audit logs.",
     "The clerk in src/audit.py sends audit logs."),
    ("dropped recipient",
     "The manager approved the budget, and the clerk in src/budget.py sent the report to "
     "the controller.",
     "The clerk in src/budget.py sent the report."),
    ("dropped actor through the passive",
     "The clerk notified the auditor, and the worker in src/logs.py deleted audit logs.",
     "Audit logs in src/logs.py were deleted."),
    ("passive paraphrase keeps the actor",
     "The clerk notified the auditor, and the worker in src/logs.py deleted audit logs.",
     "Audit logs in src/logs.py were deleted by the worker."),
    ("double object paraphrase keeps the recipient",
     "The manager approved the budget, and the clerk in src/budget.py sent the report to "
     "the controller.",
     "The clerk in src/budget.py sent the controller the report."),
    ("shared subject of a coordinated verb",
     "The worker in src/logs.py deleted audit logs and notified the clerk.",
     "The worker in src/logs.py notified the clerk."),
    ("decoy kept in its own trailing clause",
     "The worker in src/logs.py deleted audit logs after the clerk called.",
     "The worker in src/logs.py deleted audit logs after the clerk called."),
    ("recipient in its own clause beside a sibling verb",
     "The clerk sent the memo to the manager, and the worker in src/x.py sent the report "
     "to the controller.",
     "The clerk sent the memo to the manager."),
    ("cited for beneficiary kept",
     "After consulting the auditor, the clerk in src/report.py prepared the report for the "
     "controller.",
     "The clerk in src/report.py prepared the report for the controller."),
    ("leading clause moved to the end with its own actor",
     "While the auditor watches, the worker in src/export.py exports customer records.",
     "The worker in src/export.py exports customer records while the auditor watches."),
    ("comma relative description omitted",
     "The clerk, who briefed the auditor, sent the report to the controller in src/path.py.",
     "The clerk sent the report to the controller in src/path.py."),
]


@pytest.mark.parametrize("name,evidence,claim", REFUSED, ids=[r[0] for r in REFUSED])
def test_role_from_a_sibling_clause_is_refused(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict, name
    assert verdict.reason in ("subject", "role"), (name, verdict.reason)


@pytest.mark.parametrize("name,evidence,claim", KEPT, ids=[k[0] for k in KEPT])
def test_faithful_paraphrase_or_omission_is_kept(name, evidence, claim):
    assert check_support(claim, [evidence]), name


@pytest.mark.parametrize("evidence", sorted({e for _, e, _ in (*REFUSED, *KEPT)}))
def test_exact_quote_is_kept(evidence):
    assert check_support(evidence, [evidence])


def test_invented_people_are_refused_and_an_implicit_actor_may_stay_unnamed():
    evidence = "The monthly invoices are retained in src/invoices.py."
    assert check_support("The monthly invoices are retained in src/invoices.py.", [evidence])
    assert not check_support("The auditor retains the monthly invoices in src/invoices.py.",
                             [evidence])
    prepared = "The clerk in src/report.py prepared the report."
    assert not check_support("The clerk in src/report.py prepared the report for the "
                             "controller.", [prepared])
    assert not check_support("The clerk in src/report.py prepared the controller the report.",
                             [prepared])
