"""An action and its own object are supported together, in one cited clause.

Synthetic cases only. A cited sentence that joins two actions, each with its own object
("Archive the old invoices and delete the draft reports"), once supported a statement that
paired the verb of one clause with the object of the other ("Delete the old invoices"):
every word was cited, the positional alignment saw only a deletion, and the predicate
pairing matched the statement with the clause of its object, whose verb it never compared.
Each crossed statement here is refused by the shared check, at Map validation, in Fold,
in a Fold proposal and through the real CLI; each faithful restatement of one clause, a
shared list, a shared object of adjacent verbs, a phrasal verb, a negation, a synonym and
a place written once after coordinated instructions keeps its support.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support, fold_text_support

# -- the verb of one clause with the object of another: (evidence, claim) -----------------------
CROSSED = [
    # coordinated imperatives, both directions
    ("Archive the old invoices and delete the draft reports.", "Delete the old invoices."),
    ("Archive the old invoices and delete the draft reports.", "Archive the draft reports."),
    ("Enable the audit log and disable the debug console.", "Disable the audit log."),
    ("Enable the audit log and disable the debug console.", "Enable the debug console."),
    ("Start the backup job and stop the cleanup job.", "Stop the backup job."),
    ("Keep the receipts but shred the statements.", "Shred the receipts."),
    ("Please keep the receipts but shred the statements.", "Please shred the receipts."),
    # unmodified nouns without an article
    ("Encrypt backups and compress logs.", "Compress backups."),
    # clauses separated by a comma or a semicolon
    ("Approve the budget, reject the proposal.", "Reject the budget."),
    ("We archived the invoices; we deleted the drafts.", "We deleted the invoices."),
    ("We archived the invoices; we deleted the drafts.", "We archived the drafts."),
    # finite predicates with a shared or a repeated subject
    ("The team renewed the contract and cancelled the subscription.",
     "The team cancelled the contract."),
    ("The worker compresses the logs and deletes the backups.",
     "The worker deletes the logs."),
    ("The worker compresses the logs and the worker deletes the backups.",
     "The worker compresses the backups."),
    ("The clerk approved the budget, and the clerk rejected the proposal.",
     "The clerk rejected the budget."),
    # a prepositional complement in the other clause
    ("Move the reports to the archive and delete the drafts.", "Move the drafts."),
    ("Move the reports to the archive and delete the drafts.", "Delete the reports."),
    # a place written once after the coordinated instructions
    ("Enable the audit log and disable the debug console in src/settings.py.",
     "Disable the audit log in src/settings.py."),
    # phrasal particles, an infinitive after a lead verb, prepositional complements and a
    # recipient that belongs to the other action
    ("Back up the photos and clean up the database.", "Clean up the photos."),
    ("Back up the photos and clean up the database.", "Back up the database."),
    ("Remember to book the flights and cancel the cruise.", "Remember to cancel the flights."),
    ("Remember to book the flights and cancel the cruise.", "Remember to book the cruise."),
    ("Pay for the van and apply for the apartment.", "Apply for the van."),
    ("Ask for the invoice and wait for the refund.", "Wait for the invoice."),
    ("Send a note to the manager and deliver flowers to the delegate.",
     "Send a note to the delegate."),
    ("Hand the keys to the tenant and give the receipt to the landlord.",
     "Hand the keys to the landlord."),
    ("Log in to the server and log out of the portal.", "Log out of the server."),
    ("Log in to the server and log out of the portal.", "Log in to the portal."),
    # a verb shared by two objects, each with its own infinitive
    ("Please ask the lab to update its schedule and the clinic to sign the lease.",
     "Please ask the clinic to update its schedule."),
    ("Please ask the lab to update its schedule and the clinic to sign the lease.",
     "Please ask the lab to sign the lease."),
    ("Tell the tenant to pay the rent and the agent to fix the boiler.",
     "Tell the agent to pay the rent."),
    # objects counted by values
    ("Keep 4 entries per user and delete 9 comments per thread in src/doc.py.",
     "Delete 4 entries per user in src/doc.py."),
    # bare objects in both clauses: instructions, phrasal verbs and joined past verbs
    ("Plug in monitors and unplug printers in src/setup.py.",
     "Unplug monitors in src/setup.py."),
    ("Please print forms and shred copies in src/print.py.",
     "Please shred forms in src/print.py."),
    ("Archive invoices and delete drafts.", "Delete invoices."),
    ("Archive invoices and delete drafts.", "Archive drafts."),
    ("I booked flights but cancelled hotels in src/travel.py.",
     "I booked hotels in src/travel.py."),
    ("They rescheduled visits and cancelled appointments in src/visits.py.",
     "They rescheduled appointments in src/visits.py."),
    ("I refunded tickets but kept deposits in src/payments.py.",
     "I refunded deposits in src/payments.py."),
    ("We renewed licenses and revoked tokens.", "We revoked licenses."),
    ("We renewed licenses and revoked tokens.", "We renewed tokens."),
]


@pytest.mark.parametrize(("evidence", "claim"), CROSSED, ids=[c[1] for c in CROSSED])
def test_an_action_with_the_object_of_another_clause_is_refused(evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict, verdict
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- an action with its own object: (evidence, claim) -------------------------------------------
FAITHFUL = [
    ("Archive the old invoices and delete the draft reports.", "Archive the old invoices."),
    ("Archive the old invoices and delete the draft reports.", "Delete the draft reports."),
    ("Enable the audit log and disable the debug console.", "Enable the audit log."),
    ("Start the backup job and stop the cleanup job.", "Stop the cleanup job."),
    ("Please keep the receipts but shred the statements.", "Please keep the receipts."),
    ("Encrypt backups and compress logs.", "Compress logs."),
    ("Approve the budget, reject the proposal.", "Approve the budget."),
    ("We archived the invoices; we deleted the drafts.", "We deleted the drafts."),
    ("The team renewed the contract and cancelled the subscription.",
     "The team renewed the contract."),
    ("The worker compresses the logs and deletes the backups.",
     "The worker deletes the backups."),
    ("Move the reports to the archive and delete the drafts.", "Move the reports."),
    ("Move the reports to the archive and delete the drafts.",
     "Move the reports to the archive."),
    # a shared list and different objects of the same verb
    ("Archive the invoices and the receipts.", "Archive the receipts."),
    ("Archive the invoices and archive the receipts.", "Archive the receipts."),
    # adjacent verbs sharing one object
    ("Review and approve the budget.", "Approve the budget."),
    ("Review and approve the budget.", "Review the budget."),
    # phrasal verbs
    ("Back up the database and clean up the cache.", "Back up the database."),
    ("Back up the database and clean up the cache.", "Clean up the cache."),
    # a negation kept with its own clause
    ("Keep the receipts but do not shred the statements.", "Do not shred the statements."),
    # a synonym of the cited verb
    ("Archive the old invoices and delete the draft reports.", "Remove the draft reports."),
    # a place written once after coordinated instructions
    ("Enable the audit log and disable the debug console in src/settings.py.",
     "Enable the audit log in src/settings.py."),
    ("Enable the audit log and disable the debug console in src/settings.py.",
     "Disable the debug console in src/settings.py."),
    # particles, infinitives, prepositional complements and recipients kept or omitted
    ("Back up the photos and clean up the database.", "Back up the photos."),
    ("Back up the photos and clean up the database.", "Clean up the database."),
    ("Remember to book the flights and cancel the cruise.", "Remember to book the flights."),
    ("Remember to book the flights and cancel the cruise.", "Remember to cancel the cruise."),
    ("Pay for the van and apply for the apartment.", "Apply for the apartment."),
    ("Pay for the van and apply for the apartment.", "Pay for the van."),
    ("Send a note to the manager and deliver flowers to the delegate.",
     "Send a note to the manager."),
    ("Send a note to the manager and deliver flowers to the delegate.",
     "Deliver flowers to the delegate."),
    ("Send a note to the manager and deliver flowers to the delegate.", "Send a note."),
    ("Log in to the server and log out of the portal.", "Log in to the server."),
    ("Log in to the server and log out of the portal.", "Log out of the portal."),
    # a shared passive subject and a pronoun for the same object
    ("The parcel was packed on Monday and shipped on Friday.",
     "The parcel was shipped on Friday."),
    ("The editor drafted the memo on Thursday and released it on Saturday.",
     "The editor released the memo on Saturday."),
    # joined bare nouns and counted nouns continue one list of objects
    ("Run lint and tests in ci/check.py before merging.",
     "Run tests and lint in ci/check.py before merging."),
    ("Keep 4 entries per user and 9 comments per thread in src/doc.py.",
     "Keep 9 comments per thread in src/doc.py."),
    ("Encrypt backups and audit logs.", "Encrypt audit logs."),
    ("The officers email the managers and shift supervisors about the checklist.",
     "The officers email the shift supervisors about the checklist."),
    # a verb shared by two objects, each with its own infinitive
    ("Please ask the lab to update its schedule and the clinic to sign the lease.",
     "Please ask the clinic to sign the lease."),
    ("Please ask the lab to update its schedule and the clinic to sign the lease.",
     "Please ask the lab to update its schedule."),
    ("Tell the tenant to pay the rent and the agent to fix the boiler.",
     "Tell the agent to fix the boiler."),
    # bare objects kept with their own action
    ("Plug in monitors and unplug printers in src/setup.py.",
     "Plug in monitors in src/setup.py."),
    ("Plug in monitors and unplug printers in src/setup.py.",
     "Unplug printers in src/setup.py."),
    ("Please print forms and shred copies in src/print.py.",
     "Please shred copies in src/print.py."),
    ("Archive invoices and delete drafts.", "Delete drafts."),
    ("I booked flights but cancelled hotels in src/travel.py.",
     "I booked flights in src/travel.py."),
    ("I booked flights but cancelled hotels in src/travel.py.",
     "I cancelled hotels in src/travel.py."),
    ("They rescheduled visits and cancelled appointments in src/visits.py.",
     "They cancelled appointments in src/visits.py."),
    ("I refunded tickets but kept deposits in src/payments.py.",
     "I refunded tickets in src/payments.py."),
    ("We renewed licenses and revoked tokens.", "We revoked tokens."),
    ("The worker keeps cached pages and purges stale entries.",
     "The worker purges stale entries."),
]


@pytest.mark.parametrize(("evidence", "claim"), FAITHFUL, ids=[c[1] for c in FAITHFUL])
def test_an_action_with_its_own_object_keeps_its_support(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, verdict
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


PLACES = [
    # one place closing joined instructions with contrasting verbs belongs to each
    ("Start the backup job and stop the cleanup job in src/jobs.py.",
     "Start the backup job in src/jobs.py.", True),
    ("Start the backup job and stop the cleanup job in src/jobs.py.",
     "Stop the cleanup job in src/jobs.py.", True),
    ("Start the backup job and stop the cleanup job in src/jobs.py.",
     "Stop the backup job in src/jobs.py.", False),
    ("Start the backup job and stop the cleanup job in src/jobs.py.",
     "Start the cleanup job in src/jobs.py.", False),
    # a place of its own stays with its own action
    ("Start the backup job in src/a.py and stop the cleanup job in src/b.py.",
     "Start the backup job in src/b.py.", False),
    ("Start the backup job in src/a.py and stop the cleanup job in src/b.py.",
     "Start the backup job in src/a.py.", True),
    ("Start the backup job in src/a.py and stop the cleanup job in src/b.py.",
     "Stop the cleanup job in src/a.py.", False),
    # values of one setting each keep their own
    ("Set the read timeout to 30s and the write timeout to 5s.",
     "Set the read timeout to 5s.", False),
    ("Set the read timeout to 30s and the write timeout to 5s.",
     "Set the write timeout to 5s.", True),
]


@pytest.mark.parametrize(("evidence", "claim", "kept"), PLACES, ids=[c[1] for c in PLACES])
def test_a_place_closing_joined_actions_binds_to_each(evidence, claim, kept):
    assert bool(check_support(claim, [evidence])) is kept


def test_a_substituted_subject_is_still_refused():
    evidence = "The clerk approved the budget, and the manager rejected the proposal."
    for claim in ("The manager approved the budget.", "The clerk rejected the proposal.",
                  "The manager rejected the budget."):
        assert not check_support(claim, [evidence]), claim


def test_the_crossed_pair_names_both_verbs():
    unit = lex.analyse("Delete the old invoices.")
    sent = lex.analyse("Archive the old invoices and delete the draft reports.", evidence=True)
    assert preds.crossed(unit, sent) == ("Delete", "Archive")
    assert preds.crossed(lex.analyse("Archive the old invoices."), sent) is None


def test_the_subject_of_a_later_clause_is_no_object_of_another_verb():
    # "jobs" is what fails, not what "stopped" acts on: the pair check leaves this to the
    # other checks
    sent = lex.analyse("Please restart the worker in src/app.py, the scheduler stopped "
                       "and jobs fail.", evidence=True)
    assert preds.crossed(lex.analyse("Restart jobs in src/app.py."), sent) is None
    # a joined bare noun the statement keeps in its object is no action of its own
    sent = lex.analyse("Encrypt backups and audit logs.", evidence=True)
    assert preds.crossed(lex.analyse("Encrypt audit logs."), sent) is None


def test_the_crossed_pair_check_is_bounded():
    clause = "archive the invoices and delete the reports"
    sent = lex.analyse(", ".join([clause] * 60) + ".", evidence=True)
    unit = lex.analyse("Delete the invoices.")
    start = time.perf_counter()
    for _ in range(20):
        preds.crossed(unit, sent)
    assert time.perf_counter() - start < 2.0


# -- anchored evidence through Map validation and a Fold proposal -------------------------------
ANCHORED = [
    ("Archive the old invoices and delete the draft reports in src/billing.py.",
     "Delete the old invoices in src/billing.py.",
     "Archive the old invoices in src/billing.py."),
    ("Enable the audit log and disable the debug console in src/settings.py.",
     "Disable the audit log in src/settings.py.",
     "Enable the audit log in src/settings.py."),
    ("We archived the invoices in src/billing.py; we deleted the drafts.",
     "We deleted the invoices in src/billing.py.",
     "We archived the invoices in src/billing.py."),
]


@pytest.mark.parametrize(("evidence", "altered", "faithful"), ANCHORED,
                         ids=[c[1] for c in ANCHORED])
def test_map_and_proposals_check_the_pair(evidence, altered, faithful):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, altered, anchor)
    assert kept is None, reasons
    assert not _proposed(altered, evidence, anchor)
    kept, reasons = _map(evidence, faithful, anchor)
    assert kept is not None and kept.claim == faithful, reasons


# -- the real CLI -------------------------------------------------------------------------------
DELIVERED = [
    ("Enable the audit log and disable the debug console in src/settings.py.",
     "Disable the audit log in src/settings.py.",
     "Enable the audit log in src/settings.py."),
    ("Archive the old invoices and delete the draft reports in src/billing.py.",
     "Archive the draft reports in src/billing.py.",
     "Delete the draft reports in src/billing.py."),
]


@pytest.mark.parametrize(("typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[1] for c in DELIVERED])
def test_the_cli_delivers_the_faithful_claim_and_never_the_crossed_one(tmp_path, typed,
                                                                      rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "control", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not bodies, bodies
    assert not any(rewrite in body for body in bodies), bodies


def test_the_cli_refuses_a_malformed_submission(tmp_path):
    typed = "Archive the old invoices and delete the draft reports in src/billing.py."
    accepted, bodies = _deliver(tmp_path / "malformed", typed, "")
    assert not accepted and not bodies
