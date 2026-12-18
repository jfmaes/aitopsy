"""An aside can move or disappear without giving the speaker a different action."""

import pytest
from test_support_verb_forms import _anchor, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize(("evidence", "incorrect", "faithful"), [
    ("For the reviewer, retain the records in src/inbox.py.",
     "Delete the records in src/inbox.py.",
     "Retain the records in src/inbox.py."),
    ("For the reviewer retain the records in src/inbox.py.",
     "Delete the records in src/inbox.py.",
     "Retain the records in src/inbox.py."),
    ("For validation, split src/path.py into groups.",
     "Merge src/path.py into groups.",
     "Split src/path.py into groups."),
    ("For validation split src/path.py into groups.",
     "Merge src/path.py into groups.",
     "Split src/path.py into groups."),
    ("At startup, load records from src/batch.py.",
     "Clear records from src/batch.py.",
     "Load records from src/batch.py."),
    ("At startup load records from src/batch.py.",
     "Clear records from src/batch.py.",
     "Load records from src/batch.py."),
    ("The scheduler retains logs in src/job.py for the auditor.",
     "The scheduler, for the auditor, deletes logs in src/job.py.",
     "The scheduler, for the auditor, retains logs in src/job.py."),
    ("The scheduler, for the auditor, retains logs in src/job.py.",
     "The scheduler deletes logs in src/job.py for the auditor.",
     "The scheduler retains logs in src/job.py for the auditor."),
    ("The editor stores the invoices in src/pay.py for the auditor.",
     "The editor, for the auditor, purges the invoices in src/pay.py.",
     "The editor, for the auditor, stores the invoices in src/pay.py."),
    ("The editor, for the auditor, stores the invoices in src/pay.py.",
     "The editor purges the invoices in src/pay.py for the auditor.",
     "The editor stores the invoices in src/pay.py for the auditor."),
    ("The worker must preserve the file in src/app.py for the auditor.",
     "The worker, for the auditor, must remove the file in src/app.py.",
     "The worker, for the auditor, must preserve the file in src/app.py."),
    ("The worker, for the auditor, must preserve the file in src/app.py.",
     "The worker must remove the file in src/app.py for the auditor.",
     "The worker must preserve the file in src/app.py for the auditor."),
    ("For validation, split the records in src/jobs.py into groups.",
     "Merge the records in src/jobs.py into groups.",
     "Split the records in src/jobs.py into groups."),
    ("For validation in production, split the report in src/jobs.py.",
     "In production, merge the report in src/jobs.py for validation.",
     "In production, split the report in src/jobs.py for validation."),
    ("The scheduler must retain logs in src/ship.py for the audit team.",
     "The scheduler, for the audit team, must delete logs in src/ship.py.",
     "The scheduler, for the audit team, must retain logs in src/ship.py."),
    ("The accountant, for the director, stores invoices in src/jobs.py.",
     "The accountant discards invoices in src/jobs.py for the director.",
     "The accountant stores invoices in src/jobs.py for the director."),
    ("Before the review, the assistant archives the file in src/jobs.py.",
     "The assistant destroys the file in src/jobs.py.",
     "The assistant archives the file in src/jobs.py before the review."),
])
def test_moved_or_omitted_phrase_keeps_the_action(evidence, incorrect, faithful):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence])
    assert not check_support(incorrect, [evidence])
    assert _map(evidence, incorrect, anchor)[0] is None
    assert not fold_text_support("ADD_DECISION", incorrect,
                                 [{"claim": evidence, "quote": evidence}])
    assert not _proposed(incorrect, evidence, anchor)
    assert check_support(faithful, [evidence])
    assert _map(evidence, faithful, anchor)[0] is not None


def test_realigning_keeps_the_condition():
    source = "In staging, enable the cache in src/app.py."
    assert not check_support("Enable the cache in src/app.py.", [source])
    assert check_support("Enable the cache in src/app.py in staging.", [source])


@pytest.mark.parametrize("role", ["The director", "The reviewer"])
def test_moving_a_phrase_cannot_change_the_subject(role):
    source = "The clerk, for the director, must retain the records in src/inbox.py."
    claim = f"{role} must retain the records in src/inbox.py for the clerk."
    assert not check_support(claim, [source])
