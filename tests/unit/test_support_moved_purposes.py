"""A purpose, beneficiary or circumstance that moves keeps the action and its roles.

Synthetic cases only. Moving a phrase between the front and the end of a sentence ("For
the compliance auditor, the exporter retains ..." <-> "The exporter ... for the
compliance auditor", "For validation, split ..." <-> "Split ... for validation") shifts
the verb against the word-by-word alignment, so a replaced action showed up only as a
deletion and an insertion. Each altered statement here moves the phrase in one direction
or the other while it puts another action in place of the cited one: affirmative and
negative, commands and statements, active and passive, short and long noun phrases,
purposes, beneficiaries, times, places and conditions, with and without the comma after
the fronted phrase. Each is refused by the shared check, at Map validation, in Fold and
in a Fold proposal, and a submitted rewrite is never delivered through the real CLI. The
same moves with the same action, a verb of the same action, an adverb or a negation kept
on both sides stay supported, and so does every exact quote.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support, fold_text_support

# -- another action across a moved phrase: (name, evidence, claim) ------------------------------
REFUSED = [
    # a beneficiary, statements, both directions, short and long noun phrases
    ("beneficiary to the end", "For the compliance auditor, the exporter retains customer "
     "invoices in src/exp.py.", "The exporter purges customer invoices in src/exp.py for the "
     "compliance auditor."),
    ("beneficiary to the front", "The exporter retains customer invoices in src/exp.py for "
     "the compliance auditor.", "For the compliance auditor, the exporter purges customer "
     "invoices in src/exp.py."),
    ("short beneficiary", "For the auditor, the exporter retains invoices in src/exp.py.",
     "The exporter purges invoices in src/exp.py for the auditor."),
    ("long beneficiary", "For the senior compliance audit team lead, the exporter retains "
     "invoices in src/exp.py.", "The exporter purges invoices in src/exp.py for the senior "
     "compliance audit team lead."),
    ("identifier object", "For the compliance auditor, the exporter retains "
     "customer_invoices in src/exp.py.", "The exporter purges customer_invoices in src/exp.py "
     "for the compliance auditor."),
    # a purpose, commands, both directions
    ("command purpose to the end", "For validation, split src/shard.py into groups.",
     "Merge src/shard.py into groups for validation."),
    ("command purpose to the front", "Split src/shard.py into groups for validation.",
     "For validation, merge src/shard.py into groups."),
    ("command keep to purge", "For validation, keep the imports in src/imp.py.",
     "Purge the imports in src/imp.py for validation."),
    ("command purge to keep", "Purge the imports in src/imp.py for validation.",
     "For validation, keep the imports in src/imp.py."),
    ("command another action", "For validation, keep the imports in src/imp.py.",
     "Upload the imports in src/imp.py for validation."),
    ("command with an adverb", "For validation, always keep the imports in src/imp.py.",
     "Always purge the imports in src/imp.py for validation."),
    ("negated command", "For validation, do not keep the imports in src/imp.py.",
     "Do not purge the imports in src/imp.py for validation."),
    # passive, modal and negative statements
    ("passive", "For the auditor, customer invoices are retained by the exporter in "
     "src/exp.py.", "Customer invoices are purged by the exporter in src/exp.py for the "
     "auditor."),
    ("modal", "For the regional office managers, the service must retain the records in "
     "src/mail.py.", "The service must delete the records in src/mail.py for the regional "
     "office managers."),
    ("negative statement", "The system does not store passwords in src/db.py for the "
     "monthly billing report.", "For the monthly billing report, the system does not "
     "delete passwords in src/db.py."),
    # no comma after the fronted phrase
    ("bare beneficiary", "For the auditor the exporter retains invoices in src/exp.py.",
     "The exporter purges invoices in src/exp.py for the auditor."),
    ("bare purpose", "For validation split src/shard.py into groups.",
     "Merge src/shard.py into groups for validation."),
    # other adjuncts that move the same way
    ("place", "In staging, split the imports in src/imp.py into groups.",
     "Merge the imports in src/imp.py into groups in staging."),
    ("time", "During the audit, the exporter retains invoices in src/exp.py.",
     "The exporter purges invoices in src/exp.py during the audit."),
    ("condition clause", "After the service starts, the worker deletes pending jobs in "
     "src/main.py.", "The worker preserves pending jobs in src/main.py after the service "
     "starts."),
    ("by default", "The exporter retains customer invoices in src/exp.py by default.",
     "By default, the exporter purges customer invoices in src/exp.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_another_action_across_a_moved_phrase_is_refused_everywhere(name, evidence, claim):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name  # the exact quote supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "subject", (name, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and "support.subject" in reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


# -- the same action across a moved phrase: (name, evidence, statement) -------------------------
FAITHFUL = [
    ("beneficiary to the end", "For the compliance auditor, the exporter retains customer "
     "invoices in src/exp.py.", "The exporter retains customer invoices in src/exp.py for "
     "the compliance auditor."),
    ("beneficiary to the front", "The exporter retains customer invoices in src/exp.py for "
     "the compliance auditor.", "For the compliance auditor, the exporter retains customer "
     "invoices in src/exp.py."),
    # a declarative "retains" -> "keeps" is refused even in place; the passive is not
    ("verb of the same action", "For the compliance auditor, the exporter retains customer "
     "invoices in src/exp.py.", "Customer invoices are kept by the exporter in src/exp.py for "
     "the compliance auditor."),
    ("long beneficiary", "For the senior compliance audit team lead, the exporter retains "
     "invoices in src/exp.py.", "The exporter retains invoices in src/exp.py for the senior "
     "compliance audit team lead."),
    ("command purpose to the end", "For validation, split src/shard.py into groups.",
     "Split src/shard.py into groups for validation."),
    ("command purpose to the front", "Split src/shard.py into groups for validation.",
     "For validation, split src/shard.py into groups."),
    ("command synonym", "For validation, keep the imports in src/imp.py.",
     "Retain the imports in src/imp.py for validation."),
    ("adverb kept", "For validation, always keep the imports in src/imp.py.",
     "Always keep the imports in src/imp.py for validation."),
    ("negation kept", "For validation, do not keep the imports in src/imp.py.",
     "Do not keep the imports in src/imp.py for validation."),
    ("passive kept", "For the auditor, customer invoices are retained by the exporter in "
     "src/exp.py.", "Customer invoices are retained by the exporter in src/exp.py for the "
     "auditor."),
    ("active to passive", "For the auditor, the exporter retains invoices in src/exp.py.",
     "Invoices are retained by the exporter in src/exp.py for the auditor."),
    ("modal", "For the regional office managers, the service must retain the records in "
     "src/mail.py.", "The service must retain the records in src/mail.py for the regional "
     "office managers."),
    ("negative statement", "The system does not store passwords in src/db.py for the "
     "monthly billing report.", "For the monthly billing report, the system does not store "
     "passwords in src/db.py."),
    ("bare purpose", "For validation split src/shard.py into groups.",
     "Split src/shard.py into groups for validation."),
    ("place", "In staging, split the imports in src/imp.py into groups.",
     "Split the imports in src/imp.py into groups in staging."),
    ("time", "During the audit, the exporter retains invoices in src/exp.py.",
     "The exporter retains invoices in src/exp.py during the audit."),
    ("by default", "The exporter retains customer invoices in src/exp.py by default.",
     "By default, the exporter retains customer invoices in src/exp.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_same_action_across_a_moved_phrase_keeps_its_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    if name not in FOLD_STRICTER:
        assert fold_text_support("ADD_DECISION", claim,
                                 [{"claim": evidence, "quote": evidence}]), name
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (name, reasons)


# Fold's own polarity reading already refused this move before the change to roles; it
# stays stricter there (a refusal, never a wrong answer) and is not loosened here.
FOLD_STRICTER = frozenset({"negative statement"})


# -- the other checks keep their reasons across a moved phrase ----------------------------------
@pytest.mark.parametrize(("evidence", "claim", "reason"), [
    ("For validation, keep the imports in src/imp.py.",
     "Do not keep the imports in src/imp.py for validation.", "polarity"),
    ("For validation, do not keep the imports in src/imp.py.",
     "Keep the imports in src/imp.py for validation.", "polarity"),
    ("For the auditor, the exporter retains invoices in src/exp.py.",
     "The exporter retains invoices in src/exp.py for the customer.", "subject"),
    ("For the auditor, the exporter retains invoices in src/exp.py.",
     "The customer retains invoices in src/exp.py for the auditor.", "subject"),
    ("For the auditor, the exporter retains invoices in src/exp.py.",
     "For the auditor, the exporter purges invoices in src/exp.py.", "subject"),
])
def test_negations_and_other_participants_keep_their_reasons(evidence, claim, reason):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, verdict


def test_a_moved_for_phrase_compares_the_verbs_of_the_predicates():
    """The role reading itself: with the "for" phrase on the other side of the verb, the
    same voice and framing no longer mean the verb kept its place."""
    evidence = lex.analyse("For the auditor, the exporter retains invoices in src/exp.py.",
                           evidence=True)
    for claim, found in (("The exporter purges invoices in src/exp.py for the auditor.", True),
                         ("The exporter keeps invoices in src/exp.py for the auditor.", False)):
        unit = lex.analyse(claim)
        (mine,), (theirs,) = preds.predicates(unit), preds.predicates(evidence)
        assert mine.shape == theirs.shape == "for" and preds._shifted(mine, theirs)
        assert (preds._compare(unit, evidence, mine, theirs,
                               preds.slots.Vocabulary.of((evidence,))) is not None) is found


def test_moved_phrase_reading_cost_stays_bounded():
    lead = " ".join(f"for the auditor{n} team" for n in range(12))
    evidence = f"{lead[:1].upper()}{lead[1:]}, the exporter retains invoices in src/exp.py."
    claim = f"The exporter purges invoices in src/exp.py {lead}."
    start = time.perf_counter()
    for _ in range(3):
        preds.predicates.cache_clear()
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a rewritten submission is never delivered ------------------------------------
DELIVERED = [
    ("beneficiary", "For the compliance auditor, the exporter retains customer invoices in "
     "src/exp.py.", "The exporter purges customer invoices in src/exp.py for the compliance "
     "auditor.", "The exporter retains customer invoices in src/exp.py for the compliance "
     "auditor."),
    ("purpose to the front", "Keep the imports in src/imp.py for validation.",
     "For validation, purge the imports in src/imp.py.",
     "For validation, keep the imports in src/imp.py."),
    ("bare command", "For validation split src/shard.py into groups.",
     "Merge src/shard.py into groups for validation.",
     "Split src/shard.py into groups for validation."),
    ("place", "In staging, split the imports in src/imp.py into groups.",
     "Merge the imports in src/imp.py into groups in staging.",
     "Split the imports in src/imp.py into groups in staging."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_moved_phrase_and_never_the_rewrite(tmp_path, name, typed,
                                                                 rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
