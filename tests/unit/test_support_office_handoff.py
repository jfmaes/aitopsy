"""How often, in which order, by when and who tells whom survive a restatement (synthetic).

An office handoff note says how often something happens ("twice a week"), what may only
happen once something else is done ("once payroll has closed"), by when ("within 10 days
of the monthly close") and who tells whom ("the vendor manager notifies the account
officer"). Each altered statement below keeps every other word of its evidence and changes
only one of those: the count of a recurrence, the direction of a dependency, the comparison
of a time window or the places of two multi-word roles. The shared support check, Map
validation, a proposed Fold text and deterministic Fold must all see the change. Faithful
restatements (another spelling of the same count, a moved clause, the passive voice, a
reordered list, a predicate turned into a noun) keep their support, and a temporal "once"
or an article "a" never becomes a count of its own.
"""

from __future__ import annotations

import json
import time

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_semantics import Relation, relation, signature
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support, fold_text_support

# (name, evidence, cited words, replacement, reason)
CHANGED = [
    # the count of a recurrence
    ("twice to once a week", "The payroll staff in src/pay.py reconcile the ledger twice a "
     "week.", "twice", "once", "literal"),
    ("once to twice per month", "The archive job in ops/archive.py runs once per month.",
     "once", "twice", "literal"),
    ("once to twice each year", "The auditor in src/audit.py reviews the vendor list once "
     "each year.", "once", "twice", "literal"),
    ("every 24 hours", "The sync in jobs/sync.py refreshes the price list once every 24 "
     "hours.", "once", "twice", "literal"),
    ("twice to once daily", "The clerk in src/desk.py checks the shared inbox twice daily.",
     "twice", "once", "literal"),
    ("twice to once weekly", "The planner in src/plan.py exports the rota twice weekly.",
     "twice", "once", "literal"),
    ("digits to once", "The backup in ops/backup.py runs 2 times a day.", "2 times", "once",
     "literal"),
    ("words to twice", "The backup in ops/backup.py runs three times a day.", "three times",
     "twice", "literal"),
    ("once to twice an hour", "The poller in src/poll.py checks the queue once an hour.",
     "once", "twice", "literal"),
    ("at least once to twice", "The team in src/team.py meets the landlord at least once a "
     "month.", "once", "twice", "literal"),
    # the direction of a dependency
    ("once to before", "Submit the tax form in ops/tax.py once the director approves it.",
     "once", "before", "direction"),
    ("before to once", "Submit the tax form in ops/tax.py before the director approves it.",
     "before", "once", "direction"),
    ("fronted once to before", "Once the director approves it, submit the tax form in "
     "ops/tax.py.", "Once", "Before", "direction"),
    ("once a person to before", "Publish the summary in src/pub.py once a reviewer signs "
     "it.", "once", "before", "direction"),
    # the comparison of a time window
    ("within to after", "Reply to the client from src/mail.py within 2 days of the request.",
     "within", "after", "operator"),
    ("after to within", "Close the ticket in src/desk.py after 2 days of silence.", "after",
     "within", "operator"),
    ("deadline to duration", "Archive the signed forms in ops/forms.py within 30 days.",
     "within", "for", "operator"),
    ("deadline to period", "Rotate the visitor badges in src/badge.py within 90 days.",
     "within", "every", "operator"),
    ("fronted window to delay", "Within 10 days of the monthly close, notify every vendor "
     "in src/vendor.py.", "Within", "After", "operator"),
    ("business days to delay", "Answer supplier queries in src/supply.py within 2 business "
     "days.", "within", "after", "operator"),
    ("window to a point after it", "Pay the courier in src/courier.py at most 5 days after "
     "delivery.", "at most 5 days", "5 days", "operator"),
    # two multi-word roles trade places
    ("two-word roles", "The vendor manager notifies the account officer about changes in "
     "src/codes.py.", "vendor manager notifies the account officer",
     "account officer notifies the vendor manager", "role"),
    ("one and two words", "The auditor emails the finance committee about overdue invoices "
     "in src/due.py.", "auditor emails the finance committee",
     "finance committee emails the auditor", "role"),
    ("three and two words", "The senior vendor manager consults the account officer before "
     "renewals in src/renew.py.", "senior vendor manager consults the account officer",
     "account officer consults the senior vendor manager", "role"),
    ("after a modal", "The shift lead must brief the night porter about deliveries in "
     "src/door.py.", "shift lead must brief the night porter",
     "night porter must brief the shift lead", "role"),
    ("named roles", "Maria Lopez reminds the office assistant about late badges in "
     "src/badge.py.", "Maria Lopez reminds the office assistant",
     "office assistant reminds Maria Lopez", "role"),
]

# (name, evidence, restatement)
FAITHFUL = [
    # the same count in other words
    ("count in digits", "The payroll staff in src/pay.py reconcile the ledger twice a week.",
     "The payroll staff in src/pay.py reconcile the ledger 2 times a week."),
    ("count in words", "The payroll staff in src/pay.py reconcile the ledger twice a week.",
     "The payroll staff in src/pay.py reconcile the ledger two times a week."),
    ("rate with per", "The payroll staff in src/pay.py reconcile the ledger twice a week.",
     "The payroll staff in src/pay.py reconcile the ledger twice per week."),
    ("word count as digits", "The backup in ops/backup.py runs three times a day.",
     "The backup in ops/backup.py runs 3 times a day."),
    ("residual quantity", "The sync in jobs/sync.py refreshes the price list once every 24 "
     "hours.", "Once every 24 hours the sync in jobs/sync.py refreshes the price list."),
    ("count kept with its adverb", "The clerk in src/desk.py checks the shared inbox twice "
     "daily.", "Twice daily the clerk in src/desk.py checks the shared inbox."),
    # a dependency in other words or another position
    ("once as after", "Submit the tax form in ops/tax.py once the director approves it.",
     "Submit the tax form in ops/tax.py after the director approves it."),
    ("fronted dependency", "Submit the tax form in ops/tax.py once the director approves it.",
     "Once the director approves it, submit the tax form in ops/tax.py."),
    ("fronted precedence", "Submit the tax form in ops/tax.py before the director approves "
     "it.", "Before the director approves it, submit the tax form in ops/tax.py."),
    ("temporal once with an article", "Publish the summary in src/pub.py once a reviewer "
     "signs it.", "Publish the summary in src/pub.py after a reviewer signs it."),
    # a window, a duration and a delay kept
    ("fronted window", "In src/vendor.py, notify every vendor within 10 days of the monthly "
     "close.", "Within 10 days of the monthly close, notify every vendor in src/vendor.py."),
    ("window as at most", "In src/vendor.py, notify every vendor within 10 days of the "
     "monthly close.", "In src/vendor.py, notify every vendor at most 10 days after the "
     "monthly close."),
    ("business days kept", "Answer supplier queries in src/supply.py within 2 business "
     "days.", "Within 2 business days, answer supplier queries in src/supply.py."),
    ("duration kept", "Keep the visitor log in src/log.py for 30 days.",
     "For 30 days, keep the visitor log in src/log.py."),
    ("delay kept", "Close the ticket in src/desk.py after 2 days of silence.",
     "After 2 days of silence, close the ticket in src/desk.py."),
    ("article is no count", "Keep the draft budget in src/draft.py for a week.",
     "Keep the draft budget in src/draft.py for one week."),
    # roles kept
    ("passive voice", "The vendor manager notifies the account officer about changes in "
     "src/codes.py.", "The account officer is notified by the vendor manager about changes "
     "in src/codes.py."),
    ("predicate as noun", "The vendor manager notifies the account officer about changes in "
     "src/codes.py.", "The vendor manager sends a notification to the account officer about "
     "changes in src/codes.py."),
    ("recipients reordered", "Notify the vendor manager and the account officer about "
     "changes in src/codes.py.", "Notify the account officer and the vendor manager about "
     "changes in src/codes.py."),
    ("actors reordered", "The vendor manager and the account officer review changes in "
     "src/codes.py.", "The account officer and the vendor manager review changes in "
     "src/codes.py."),
    ("clauses reordered", "The shift lead locks the front door and the night porter checks "
     "the alarm in src/door.py.", "The night porter checks the alarm and the shift lead "
     "locks the front door in src/door.py."),
]


def _altered(evidence: str, old: str, new: str) -> str:
    assert evidence.count(old) == 1, (evidence, old)
    return evidence.replace(old, new)


@pytest.mark.parametrize(("name", "evidence", "old", "new", "reason"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_a_changed_count_dependency_window_or_role_is_refused(name, evidence, old, new,
                                                              reason):
    claim = _altered(evidence, old, new)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- reading a count ----------------------------------------------------------------------
def _keys(text: str, *, evidence: bool = False) -> list[str]:
    return [lit.key for lit in lex.hard_literals(text, evidence=evidence)]


def test_a_count_is_read_only_before_a_rate_in_a_statement():
    assert "num:2" in _keys("Reconcile the ledger twice a week.")
    assert "num:1" in _keys("Reconcile the ledger once per week.")
    assert "num:2" in _keys("Check the inbox twice daily.")
    assert "num:1" in _keys("Refresh the list once every 24 hours.")
    assert "num:3" in _keys("Rotate the logs thrice each day.")
    # A temporal conjunction, a plain repetition and an article are no counts.
    assert _keys("Stop the reminders once payroll has closed.") == []
    assert _keys("Publish it once a reviewer signs it.") == []
    assert "num:1" not in _keys("Publish it once a second reviewer signs it.")
    assert "num:1" not in _keys("Publish it once a second reviewer signs it.", evidence=True)
    assert "num:1" in _keys("Poll the queue once a second.")
    assert _keys("Retry the upload once.") == []
    assert "num:1" not in _keys("Keep the draft for a week.")


def test_evidence_reads_a_temporal_once_as_a_conjunction():
    assert "num:1" not in _keys("Stop the reminders once payroll has closed.", evidence=True)
    assert "num:1" not in _keys("Once approved, publish the report.", evidence=True)
    # A repetition stays a count that a digit may restate.
    assert "num:1" in _keys("Retry the upload once.", evidence=True)
    assert "num:1" in _keys("Retry the upload once during the import.", evidence=True)
    assert "num:1" in _keys("Rotate the keys once a week.", evidence=True)
    assert "num:2" in _keys("The job failed twice.", evidence=True)


def test_a_repeated_action_keeps_its_count_and_its_digit_restatement():
    evidence = "The archive job in ops/archive.py ran once during the migration."
    assert check_support("The archive job in ops/archive.py ran 1 time during the migration.",
                         [evidence])


# -- the slot alignment API ----------------------------------------------------------------
def _pair(claim: str, evidence: str) -> tuple[lex.Sentence, lex.Sentence]:
    return lex.analyse(claim), lex.analyse(evidence, evidence=True)


def test_an_exchange_of_multi_word_roles_names_both_roles():
    evidence = "The vendor manager notifies the account officer about changes in src/codes.py."
    claim = "The account officer notifies the vendor manager about changes in src/codes.py."
    assert slots.exchange(*_pair(claim, evidence)) == ("vendor manager", "account officer")
    # Single words keep their existing reading; lists, voice and clauses are no exchange.
    assert slots.exchange(*_pair("The exporter in src/x.py notifies the importer.",
                                 "The importer in src/x.py notifies the exporter.")) == (
        "importer", "exporter")
    for claim, evidence in [
        ("Notify the account officer and the vendor manager in src/x.py.",
         "Notify the vendor manager and the account officer in src/x.py."),
        ("The account officer is notified by the vendor manager in src/x.py.",
         "The vendor manager notifies the account officer in src/x.py."),
        ("The night porter checks the alarm and the shift lead locks the door in src/x.py.",
         "The shift lead locks the door and the night porter checks the alarm in src/x.py."),
    ]:
        assert slots.exchange(*_pair(claim, evidence)) is None, claim


# -- Map, proposed Fold and deterministic Fold ---------------------------------------------
def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, quote: str, anchor: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=quote, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


MAP_CASES = [
    ("The reconciliation process in ops/export.py must run twice a week.", "twice", "once",
     "ops/export.py", "support.literal"),
    ("The scheduler in jobs/monthly.py stops sending reminders once payroll has closed.",
     "once", "before", "jobs/monthly.py", "support.direction"),
    ("In src/invoices.py, notify every vendor within 10 days of the monthly close.",
     "within", "after", "src/invoices.py", "support.operator"),
    ("The vendor manager notifies the account officer about changes in src/codes.py.",
     "vendor manager notifies the account officer",
     "account officer notifies the vendor manager", "src/codes.py", "support.role"),
]


@pytest.mark.parametrize(("text", "old", "new", "anchor", "reason"), MAP_CASES,
                         ids=[c[4] for c in MAP_CASES])
def test_map_refuses_the_change_and_keeps_the_exact_control(text, old, new, anchor, reason):
    claim = _altered(text, old, new)
    exact, _ = _map(text, text, anchor)
    assert exact is not None and exact.claim == text
    changed, reasons = _map(text, claim, anchor)
    assert changed is None and reason in reasons, reasons
    assert _proposed(text, text, anchor)
    assert not _proposed(claim, text, anchor)


ROLE_PAIRS = [(a, b) for a, b in (("payroll officer", "sales manager"),
                                  ("tax clerk", "county auditor"),
                                  ("business analyst", "finance committee"))]


@pytest.mark.parametrize("verb", ["notifies", "consults", "informs"])
@pytest.mark.parametrize(("actor", "recipient"), ROLE_PAIRS)
def test_fold_never_collapses_traded_multi_word_roles(actor, recipient, verb):
    first = f"The {actor} {verb} the {recipient} about changes in src/roster.py every Friday."
    later = f"The {recipient} {verb} the {actor} about changes in src/roster.py every Friday."
    assert relation(signature(first), signature(later)) is Relation.UPDATE
    assert relation(signature(later), signature(first)) is Relation.UPDATE
    assert relation(signature(first), signature(first)) is Relation.SAME


@pytest.mark.parametrize(("first", "later"), [
    ("The vendor manager notifies the account officer about changes in src/codes.py.",
     "The account officer is notified by the vendor manager about changes in src/codes.py."),
    ("Notify the vendor manager and the account officer about changes in src/codes.py.",
     "Notify the account officer and the vendor manager about changes in src/codes.py."),
    ("The vendor manager and the account officer review changes in src/codes.py.",
     "The account officer and the vendor manager review changes in src/codes.py."),
    ("The importer in src/x.py notifies the exporter about each batch.",
     "The importer in src/x.py notifies the exporter about each batch."),
])
def test_fold_keeps_a_paraphrase_of_the_same_roles(first, later):
    assert relation(signature(first), signature(later)) is Relation.SAME
    assert relation(signature(later), signature(first)) is Relation.SAME


def test_fold_reads_traded_single_word_roles_as_an_update():
    first = "The importer in src/x.py notifies the exporter about each batch."
    later = "The exporter in src/x.py notifies the importer about each batch."
    assert relation(signature(first), signature(later)) is Relation.UPDATE


def test_role_exchange_cost_stays_bounded():
    words = " ".join(f"item{i} value{i}" for i in range(120))
    evidence = (f"The vendor manager notifies the account officer about {words} in "
                "src/codes.py.")
    claim = (f"The account officer notifies the vendor manager about {words} in "
             "src/codes.py.")
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        assert relation(signature(claim), signature(evidence)) is Relation.UPDATE
    assert time.perf_counter() - start < 5.0
