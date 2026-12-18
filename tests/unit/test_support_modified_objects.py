"""A finite verb before an object modified by a word in -ly keeps its checks.

Synthetic cases only. A word in -ly between a finite verb and a bare compound object
("retains nightly test results", "keeps weekly audit logs") was read as an adverb of a
second verb group: the noun use of a verb inside the object ("test", "audit") became a
predicate whose subject ended in the real verb ("The exporter retains" read as a plural
noun phrase), the clause kept two main verbs and lost its predicate, and a change of
voice to another action went unchecked. Each altered statement names another action and
is refused; each faithful one keeps its support; real adverbs and frequencies keep their
own readings and checks.
"""

from __future__ import annotations

import pytest

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support, fold_text_support

# -- another action: (evidence, claim) ----------------------------------------------------------
REFUSED = [
    # active to passive, with an actor and without one
    ("The exporter retains nightly test results in src/a.py.",
     "Nightly test results are purged by the exporter in src/a.py."),
    ("The exporter retains nightly test results in src/a.py.",
     "Nightly test results are purged."),
    ("The exporter retains weekly audit logs in src/a.py.",
     "Weekly audit logs are deleted by the exporter in src/a.py."),
    ("The exporter retains monthly release notes in src/a.py.",
     "Monthly release notes are discarded by the exporter in src/a.py."),
    ("The archiver keeps hourly build artifacts.", "Hourly build artifacts are deleted."),
    ("The publisher archives quarterly release notes.",
     "Quarterly release notes are purged by the publisher."),
    ("The ledger service preserves yearly audit records.",
     "Yearly audit records are erased by the ledger service."),
    ("The archiver keeps costly build artifacts.",
     "Costly build artifacts are removed by the archiver."),
    # a participle or an article in the object, an adverb before the modifier
    ("The billing clerk keeps monthly signed invoices.",
     "Monthly signed invoices are discarded by the billing clerk."),
    ("The exporter retains the nightly test results.",
     "The nightly test results are purged by the exporter."),
    ("The exporter retains only nightly test results.",
     "Nightly test results are purged by the exporter."),
    # a plural subject, a past form and a verb outside the action classes
    ("Exporters keep nightly test results.", "Nightly test results are purged by exporters."),
    ("The exporter retained weekly audit logs.",
     "Weekly audit logs were deleted by the exporter."),
    ("The firewall worker quarantines nightly malformed packets in src/fw.py.",
     "Nightly malformed packets are broadcast by the firewall worker in src/fw.py."),
    # passive to active, and active to active
    ("Nightly test results are retained by the exporter.",
     "The exporter purges nightly test results."),
    ("Weekly audit logs are kept.", "The exporter deletes weekly audit logs."),
    ("The exporter retains nightly test results.", "The exporter purges nightly test results."),
    # a later verb of the same subject
    ("The worker keeps cached pages and purges nightly test results.",
     "Nightly test results are kept by the worker."),
    # the frequency itself changes
    ("The exporter retains nightly test results.", "The exporter retains weekly test results."),
    ("The exporter purges test results nightly.", "The exporter purges test results weekly."),
]


@pytest.mark.parametrize(("evidence", "claim"), REFUSED, ids=[c[1] for c in REFUSED])
def test_another_action_on_a_modified_object_is_refused(evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict, verdict
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- the same action: (evidence, claim) ---------------------------------------------------------
FAITHFUL = [
    ("The exporter retains nightly test results in src/a.py.",
     "Nightly test results are retained by the exporter in src/a.py."),
    ("The exporter retains weekly audit logs in src/a.py.",
     "Weekly audit logs are retained by the exporter in src/a.py."),
    ("The exporter retains monthly release notes in src/a.py.",
     "Monthly release notes are retained by the exporter in src/a.py."),
    ("The exporter retains nightly test results.", "Nightly test results are kept by the "
     "exporter."),
    ("The exporter retains nightly test results.", "Nightly test results are retained."),
    ("The archiver keeps hourly build artifacts.", "Hourly build artifacts are retained by "
     "the archiver."),
    ("Nightly test results are retained by the exporter.",
     "The exporter keeps nightly test results."),
    ("Exporters keep nightly test results.", "Nightly test results are retained by exporters."),
    ("The billing clerk keeps monthly signed invoices.",
     "Monthly signed invoices are retained by the billing clerk."),
    # a subject noun written like a verb, a real adverb, a frequency after the object
    ("The test retains nightly audit logs.", "Nightly audit logs are kept by the test."),
    ("The importer quietly retains audit logs.", "Audit logs are kept by the importer."),
    ("The exporter purges test results nightly.",
     "Test results are purged by the exporter nightly."),
]


@pytest.mark.parametrize(("evidence", "claim"), FAITHFUL, ids=[c[1] for c in FAITHFUL])
def test_the_same_action_on_a_modified_object_keeps_its_support(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, verdict
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- the predicate reading ----------------------------------------------------------------------
def _read(text: str) -> list[tuple[str, bool, str | None, str | None]]:
    sent = lex.analyse(text)
    return [(sent.tokens[p.verb.index].text, p.passive,
             None if p.actor is None else preds.role_text(sent, p.actor),
             None if p.patient is None else preds.role_text(sent, p.patient))
            for p in preds.predicates(sent)]


@pytest.mark.parametrize(("text", "verb", "actor", "patient"), [
    ("The exporter retains nightly test results in src/a.py.", "retains", "The exporter",
     "nightly test results"),
    ("The exporter retains weekly audit logs.", "retains", "The exporter",
     "weekly audit logs"),
    ("The archiver keeps the hourly build artifacts.", "keeps", "The archiver",
     "the hourly build artifacts"),
    ("The exporter retains only nightly test results.", "retains", "The exporter",
     "nightly test results"),
    # a real adverb before the verb, a subject whose nouns look like verbs
    ("The importer quietly retains audit logs.", "retains", "The importer", "audit logs"),
    ("The nightly test results show regressions.", "show", "The nightly test results",
     "regressions"),
])
def test_the_finite_verb_heads_the_clause(text, verb, actor, patient):
    assert _read(text) == [(verb, False, actor, patient)]
