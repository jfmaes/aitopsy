"""Actions with bare, modified or compound objects keep their checks.

Synthetic cases only. An object without an article whose first word can also be read as a
verb ("audit logs", "test results", "release notes") or as a participle ("signed invoices",
"malformed packets") once hid the main verb of its clause: the clause lost its predicate,
so an auxiliary rewrite ("is retaining" -> "purges") or a change of voice ("retains audit
logs" -> "Audit logs are purged by") went unchecked, while a faithful passive-to-active
synonym ("Audit logs are retained by the exporter" -> "The exporter keeps audit logs") was
refused. Each altered statement here names another action and is refused by the shared
check with and without an anchor, at Map validation, in Fold, in a Fold proposal and
through the real CLI; each faithful one keeps its support.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support, fold_text_support

# -- another action: (evidence, claim) ----------------------------------------------------------
REFUSED = [
    # an auxiliary, a modal or an adverb on one side and a bare compound object
    ("The src/export.py exporter is retaining audit logs.",
     "The src/export.py exporter purges audit logs."),
    ("The runner is keeping test results.", "The runner deletes test results."),
    ("The publisher has archived release notes.", "The publisher deleted release notes."),
    ("The daemon will retain log files.", "The daemon deletes log files."),
    ("The importer already retains cache entries.", "The importer purges cache entries."),
    ("The nightly job deletes build artifacts.", "The nightly job is keeping build artifacts."),
    ("The billing clerk keeps signed invoices.", "The billing clerk has discarded signed "
     "invoices."),
    # active to passive, with and without an actor
    ("The src/backup.py exporter retains audit logs.",
     "Audit logs are purged by the src/backup.py exporter."),
    ("The exporter retains audit logs.", "Audit logs are discarded."),
    ("The exporter retains signed invoices.", "Signed invoices are purged by the exporter."),
    ("The firewall worker quarantines malformed packets in src/fw.py.",
     "Malformed packets are broadcast by the firewall worker in src/fw.py."),
    ("The storage service preserves encrypted backups.",
     "Encrypted backups are deleted by the storage service."),
    ("The weekly report generator of the finance team archives export files.",
     "Export files are deleted by the weekly report generator of the finance team."),
    # passive to active
    ("Audit logs are retained by the exporter.", "The exporter purges audit logs."),
    ("Release notes are archived by the publisher.", "The publisher deletes release notes."),
    ("Signed invoices are kept by the billing clerk.", "The billing clerk discards signed "
     "invoices."),
    ("Test results must be kept by the runner.", "The runner must delete test results."),
    # a later verb of the same subject, with its own bare object
    ("The worker keeps cached pages and purges stale entries.",
     "Cached pages are purged by the worker."),
    ("The worker keeps cached pages and purges stale entries.",
     "Stale entries are kept by the worker."),
    # an adverb or a negation beside the verb
    ("The importer quietly retains audit logs.", "Audit logs are deleted by the importer."),
    ("The runner does not keep test results.", "The runner never deletes test results."),
]


@pytest.mark.parametrize(("evidence", "claim"), REFUSED, ids=[c[1] for c in REFUSED])
def test_another_action_on_a_compound_object_is_refused(evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict, verdict
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- the same action: (evidence, claim) ---------------------------------------------------------
FAITHFUL = [
    ("Audit logs are retained by the exporter.", "The exporter keeps audit logs."),
    ("Audit logs are retained by the exporter.", "The exporter retains audit logs."),
    ("The exporter retains audit logs.", "Audit logs are kept by the exporter."),
    ("The exporter retains audit logs.", "Audit logs are retained."),
    ("The exporter retains signed invoices.", "Signed invoices are kept by the exporter."),
    ("Signed invoices are kept by the exporter.", "The exporter retains signed invoices."),
    ("The src/export.py exporter is retaining audit logs.",
     "The src/export.py exporter keeps audit logs."),
    ("The runner is keeping test results.", "The runner retains test results."),
    ("The publisher has archived release notes.", "The publisher archived release notes."),
    ("The firewall worker quarantines malformed packets in src/fw.py.",
     "Malformed packets are quarantined by the firewall worker in src/fw.py."),
    ("The storage service preserves encrypted backups.",
     "Encrypted backups are kept by the storage service."),
    ("The weekly report generator of the finance team archives export files.",
     "Export files are archived by the weekly report generator of the finance team."),
    ("The nightly job deletes build artifacts.", "Build artifacts are removed by the nightly "
     "job."),
    ("Test results must be kept by the runner.", "The runner must retain test results."),
    # the article comes and goes
    ("The exporter retains the audit logs.", "Audit logs are kept by the exporter."),
    ("Audit logs are retained by the exporter.", "The exporter keeps the audit logs."),
    # later verbs, adverbs and values after the object
    ("The worker keeps cached pages and purges stale entries.",
     "Stale entries are purged by the worker."),
    ("The importer quietly retains audit logs.", "Audit logs are kept by the importer."),
    ("The exporter keeps audit logs for 30 days.",
     "Audit logs are kept by the exporter for 30 days."),
    # a subject whose noun is written like a verb
    ("The test retains audit logs.", "Audit logs are kept by the test."),
]


@pytest.mark.parametrize(("evidence", "claim"), FAITHFUL, ids=[c[1] for c in FAITHFUL])
def test_the_same_action_on_a_compound_object_keeps_its_support(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, verdict
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- anchored evidence through Map validation and a Fold proposal -------------------------------
ANCHORED = [
    ("The exporter in src/export.py is retaining audit logs.",
     "The exporter in src/export.py purges audit logs.",
     "The exporter in src/export.py keeps audit logs."),
    ("The exporter in src/export.py retains signed invoices.",
     "Signed invoices are purged by the exporter in src/export.py.",
     "Signed invoices are kept by the exporter in src/export.py."),
    ("Audit logs are retained by the exporter in src/export.py.",
     "The exporter in src/export.py discards audit logs.",
     "The exporter in src/export.py keeps audit logs."),
]


@pytest.mark.parametrize(("evidence", "altered", "faithful"), ANCHORED,
                         ids=[c[1] for c in ANCHORED])
def test_map_and_proposals_check_compound_objects(evidence, altered, faithful):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, altered, anchor)
    assert kept is None, reasons
    assert not _proposed(altered, evidence, anchor)
    kept, reasons = _map(evidence, faithful, anchor)
    assert kept is not None and kept.claim == faithful, reasons


# -- the predicate reading ----------------------------------------------------------------------
def _read(text: str) -> list[tuple[str, bool, str | None, str | None]]:
    sent = lex.analyse(text)
    return [(sent.tokens[p.verb.index].text, p.passive,
             None if p.actor is None else preds.role_text(sent, p.actor),
             None if p.patient is None else preds.role_text(sent, p.patient))
            for p in preds.predicates(sent)]


@pytest.mark.parametrize(("text", "verb", "actor", "patient"), [
    ("The exporter retains audit logs.", "retains", "The exporter", "audit logs"),
    ("The runner deletes test results.", "deletes", "The runner", "test results"),
    ("The publisher deleted release notes.", "deleted", "The publisher", "release notes"),
    ("The exporter retains signed invoices.", "retains", "The exporter", "signed invoices"),
    ("The firewall worker quarantines malformed packets in src/fw.py.", "quarantines",
     "The firewall worker", "malformed packets"),
    ("The storage service preserves encrypted backups.", "preserves", "The storage service",
     "encrypted backups"),
    ("Exporters keep audit logs.", "keep", "Exporters", "audit logs"),
    ("The test retains audit logs.", "retains", "The test", "audit logs"),
    # a plural noun that is no known verb stays in the subject
    ("The export jobs write reports nightly.", "write", "The export jobs", "reports"),
    ("The logs and test results show changes.", "show", "test results", "changes"),
    # the noun use of a verb inside the subject still leaves the verb after it
    ("The audit logs record every change.", "record", "The audit logs", "every change"),
    ("The test results show regressions.", "show", "The test results", "regressions"),
])
def test_bare_compound_objects_keep_the_main_verb(text, verb, actor, patient):
    assert _read(text) == [(verb, False, actor, patient)]


def test_a_later_verb_keeps_its_own_bare_object():
    assert _read("The worker keeps cached pages and purges stale entries.") == [
        ("keeps", False, "The worker", "cached pages"),
        ("purges", False, "The worker", "stale entries")]


def test_an_ambiguous_subject_is_read_conservatively():
    # "logs" may be the verb or a noun of the subject: the earlier verb is kept, so a
    # change of voice is refused rather than passed unchecked.
    assert _read("The job logs record changes.") == [
        ("logs", False, "The job", "record changes")]
    assert not check_support("Changes are deleted by the job logs.",
                             ["The job logs record changes."])


def test_passive_subjects_with_modifiers_are_patients():
    assert _read("Signed invoices are purged by the exporter.") == [
        ("purged", True, "the exporter", "Signed invoices")]
    assert _read("Audit logs are retained.") == [("retained", True, None, "Audit logs")]


def test_prior_time_controls_stay_outside_the_object():
    for text in ("The help desk team in src/calendar.py sends status updates twice every week.",
                 "The stock clerk in tasks/load.py must check the count once the truck "
                 "arrives."):
        (pred,) = preds.predicates(lex.analyse(text))
        assert pred.recipient is None


# -- the real CLI -------------------------------------------------------------------------------
NEUTRAL = " The settings for this live in src/settings.py."
DELIVERED = [
    ("The runner is keeping test results." + NEUTRAL, "The runner deletes test results.",
     "The runner keeps test results."),
    ("The exporter retains signed invoices." + NEUTRAL,
     "Signed invoices are purged by the exporter.",
     "Signed invoices are kept by the exporter."),
    ("Audit logs are retained by the exporter." + NEUTRAL, "The exporter purges audit logs.",
     "The exporter keeps audit logs."),
]


@pytest.mark.parametrize(("typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[1] for c in DELIVERED])
def test_the_cli_delivers_the_faithful_claim_and_never_the_rewrite(tmp_path, typed, rewrite,
                                                                   faithful):
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), bodies
