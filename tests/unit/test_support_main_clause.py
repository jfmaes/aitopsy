"""The main clause keeps its actor, action and object when a side phrase moves or goes.

Synthetic cases only. A relative description ("The clerk, who briefed the auditor, sent
..."), a parenthetical after the subject ("The scheduler, when batching is active,
retains ..."), or an introductory purpose, place or time before a trailing path ("In the
staging environment, keep ...") stands between the subject and its verb or before the
whole clause. A statement that omits that phrase, or moves it next to the trailing path,
leaves the word-by-word alignment with one long rewritten stretch, so a replaced verb or
an actor taken from the side phrase went unseen. Each refused statement here is refused
by the shared check, at Map validation, in Fold, in a Fold proposal, and never delivered
by the real CLI. The faithful paraphrases (the phrase omitted or moved with the same
action, a verb of the same action, another tense, the side clause restated on its own,
an appositive naming the same person) and every exact quote keep their support.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, refused claim) -------------------------------------------------------------
REFUSED = [
    # an actor taken from a relative description
    ("relative actor", "The clerk, who briefed the auditor on Monday, sent the report in "
     "src/report.py.", "The auditor sent the report in src/report.py."),
    ("relative actor of two words", "The release manager, who consults the security officer, "
     "approves the deployment in src/deploy.py.",
     "The security officer approves the deployment in src/deploy.py."),
    ("plural relative actor", "The workers, who notified the auditor, retain customer invoices "
     "in src/billing.py.", "The auditor retains customer invoices in src/billing.py."),
    ("which relative actor", "The nightly reconciliation worker, which watches the billing "
     "queue, compresses the archives in src/archive.py.",
     "The billing queue compresses the archives in src/archive.py."),
    ("supervisor actor", "The manager, who supervises the operator, archives the backups in "
     "src/backup.py.", "The operator archives the backups in src/backup.py."),
    # another action across an omitted or moved side phrase
    ("long subject", "The primary billing and settlement reconciliation scheduler, for the "
     "auditor, retains customer invoices in src/billing.py.",
     "The primary billing and settlement reconciliation scheduler purges customer invoices in "
     "src/billing.py for the auditor."),
    ("condition", "The scheduler, when batching is active, retains customer invoices in "
     "src/billing.py.", "The scheduler purges customer invoices in src/billing.py when "
     "batching is active."),
    ("phrase before the path", "The scheduler, for validation in staging, retains customer "
     "invoices in src/billing.py.", "The scheduler purges customer invoices for validation in "
     "staging in src/billing.py."),
    ("during", "The exporter, during the nightly window, retains the backups in "
     "src/backup.py.", "The exporter purges the backups during the nightly window in "
     "src/backup.py."),
    ("place before the subject", "In the staging environment, the exporter retains the "
     "customer invoices in src/billing.py.", "The exporter purges the customer invoices in "
     "the staging environment in src/billing.py."),
    ("purpose command", "For schema validation, keep customer invoices in src/billing.py.",
     "Purge customer invoices for schema validation in src/billing.py."),
    ("place command", "In the staging environment, keep the customer invoices in "
     "src/billing.py.", "Purge the customer invoices in the staging environment in "
     "src/billing.py."),
    ("time clause command", "Before nightly compaction runs, keep customer invoices in "
     "src/billing.py.", "Purge customer invoices before nightly compaction runs in "
     "src/billing.py."),
    ("after clause command", "After the import finishes, archive the logs in src/logs.py.",
     "Delete the logs after the import finishes in src/logs.py."),
    ("auxiliary command", "For schema validation, do keep customer invoices in "
     "src/billing.py.", "Purge customer invoices in src/billing.py."),
    ("restrictive relative", "The clerk who briefed the auditor retained the customer "
     "invoices in src/billing.py.", "The clerk purged the customer invoices in "
     "src/billing.py."),
    ("perfect tense", "The clerk, who briefed the auditor, has retained customer invoices in "
     "src/billing.py.", "The clerk purges customer invoices in src/billing.py."),
    ("verb of the side clause", "The clerk, who purged the cache, retains customer invoices "
     "in src/billing.py.", "The clerk purges customer invoices in src/billing.py."),
]

# -- (name, evidence, supported claim) -----------------------------------------------------------
FAITHFUL = [
    ("relative omitted", "The clerk, who briefed the auditor on Monday, sent the report in "
     "src/report.py.", "The clerk sent the report in src/report.py."),
    ("relative restated", "The clerk, who briefed the auditor on Monday, sent the report in "
     "src/report.py.", "The clerk briefed the auditor on Monday."),
    ("two-word actor kept", "The release manager, who consults the security officer, "
     "approves the deployment in src/deploy.py.",
     "The release manager approves the deployment in src/deploy.py."),
    ("plural actor kept", "The workers, who notified the auditor, retain customer invoices "
     "in src/billing.py.", "The workers retain customer invoices in src/billing.py."),
    ("supervisor kept", "The manager, who supervises the operator, archives the backups in "
     "src/backup.py.", "The manager archives the backups in src/backup.py."),
    ("long subject", "The primary billing and settlement reconciliation scheduler, for the "
     "auditor, retains customer invoices in src/billing.py.",
     "The primary billing and settlement reconciliation scheduler retains customer invoices "
     "in src/billing.py for the auditor."),
    ("condition", "The scheduler, when batching is active, retains customer invoices in "
     "src/billing.py.", "The scheduler retains customer invoices in src/billing.py when "
     "batching is active."),
    ("phrase before the path", "The scheduler, for validation in staging, retains customer "
     "invoices in src/billing.py.", "The scheduler retains customer invoices for validation "
     "in staging in src/billing.py."),
    ("place before the subject", "In the staging environment, the exporter retains the "
     "customer invoices in src/billing.py.", "The exporter retains the customer invoices in "
     "the staging environment in src/billing.py."),
    ("purpose command", "For schema validation, keep customer invoices in src/billing.py.",
     "Keep customer invoices for schema validation in src/billing.py."),
    ("purpose command synonym", "For schema validation, keep customer invoices in "
     "src/billing.py.", "Retain customer invoices for schema validation in src/billing.py."),
    ("time clause kept", "Before nightly compaction runs, keep customer invoices in "
     "src/billing.py.", "Keep customer invoices before nightly compaction runs in "
     "src/billing.py."),
    ("auxiliary dropped", "For schema validation, do keep customer invoices in "
     "src/billing.py.", "Keep customer invoices in src/billing.py."),
    ("restrictive relative omitted", "The clerk who briefed the auditor retained the "
     "customer invoices in src/billing.py.", "The clerk retained the customer invoices in "
     "src/billing.py."),
    ("another tense", "The clerk, who briefed the auditor, has retained customer invoices in "
     "src/billing.py.", "The clerk retains customer invoices in src/billing.py."),
    ("appositive", "The clerk, who is the auditor, sent the report in src/report.py.",
     "The auditor sent the report in src/report.py."),
    ("introduction kept in place", "In the staging environment, keep the customer invoices "
     "in src/billing.py.", "In the staging environment, keep the customer invoices in "
     "src/billing.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_another_main_clause_across_a_side_phrase_is_refused_everywhere(name, evidence,
                                                                        claim):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "role"), (name, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and reasons & {"support.subject", "support.role"}, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_same_main_clause_keeps_its_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (name, reasons)


def test_an_older_answer_is_held_to_the_same_main_clause():
    """Fold compares a fresh statement with the validated claim of an older answer as well as
    with its quote: a faithful older claim does not ground a replaced verb."""
    quote = "The scheduler, when batching is active, retains customer invoices in src/billing.py."
    older = "The scheduler retains customer invoices in src/billing.py when batching is active."
    fresh = "The scheduler purges customer invoices in src/billing.py when batching is active."
    assert fold_text_support("ADD_DECISION", older, [{"claim": older, "quote": quote}])
    assert not fold_text_support("ADD_DECISION", fresh, [{"claim": older, "quote": quote}])


@pytest.mark.parametrize(("evidence", "claim", "reason"), [
    # the other checks keep their reasons through a side phrase
    ("The clerk, who briefed the auditor, sent the report in src/report.py.",
     "The clerk did not send the report in src/report.py.", "polarity"),
    ("For schema validation, keep customer invoices in src/billing.py.",
     "Do not keep customer invoices in src/billing.py.", "polarity"),
    # a moved phrase read by the earlier helpers stays refused
    ("The scheduler, for the auditor, retains logs in src/logs.py.",
     "The scheduler purges logs in src/logs.py for the auditor.", "subject"),
    ("For validation, keep the imports in src/imp.py.",
     "Purge the imports in src/imp.py for validation.", "subject"),
])
def test_other_checks_and_earlier_moves_keep_their_reasons(evidence, claim, reason):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, verdict


def test_a_statement_with_commas_is_not_refused_for_its_commas():
    """A comma alone is no side phrase: a list, a trailing clause and a parenthetical the
    statement keeps in place are compared as before."""
    for evidence, claim in (
            ("The clerk, the auditor and the officer sign the report in src/report.py.",
             "The clerk, the auditor and the officer sign the report in src/report.py."),
            ("The clerk sends the report in src/report.py, and the auditor signs it.",
             "The clerk sends the report in src/report.py."),
            ("The clerk, who briefed the auditor, sent the report in src/report.py.",
             "The clerk, who briefed the auditor, sent the report in src/report.py."),
            ("In staging, the exporter retains invoices in src/exp.py.",
             "The exporter retains invoices in src/exp.py in staging.")):
        assert check_support(claim, [evidence]), claim


def test_main_clause_reading_cost_stays_bounded():
    side = " ".join(f"for the auditor{n} team" for n in range(10))
    evidence = f"The scheduler, {side}, retains customer invoices in src/billing.py."
    claim = f"The scheduler purges customer invoices {side} in src/billing.py."
    many = ", ".join(f"the clerk{n}" for n in range(40))
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(evidence, [evidence])
        check_support(claim, [evidence])
        check_support(f"{many} sent the report in src/report.py.",
                      [f"{many}, who briefed the auditor, sent the report in src/report.py."])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a rewritten submission is never delivered ------------------------------------
DELIVERED = [
    ("relative actor", "The clerk, who briefed the auditor on Monday, sent the report in "
     "src/report.py.", "The auditor sent the report in src/report.py.",
     "The clerk sent the report in src/report.py."),
    ("condition", "The scheduler, when batching is active, retains customer invoices in "
     "src/billing.py.", "The scheduler purges customer invoices in src/billing.py when "
     "batching is active.", "The scheduler retains customer invoices in src/billing.py when "
     "batching is active."),
    ("place command", "In the staging environment, keep the customer invoices in "
     "src/billing.py.", "Purge the customer invoices in the staging environment in "
     "src/billing.py.", "Keep the customer invoices in the staging environment in "
     "src/billing.py."),
    ("restrictive relative", "The clerk who briefed the auditor retained the customer "
     "invoices in src/billing.py.", "The clerk purged the customer invoices in "
     "src/billing.py.", "The clerk retained the customer invoices in src/billing.py."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_main_clause_and_never_the_rewrite(tmp_path, name, typed,
                                                                rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
