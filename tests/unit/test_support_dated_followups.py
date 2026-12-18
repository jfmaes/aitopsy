"""A later dated instruction stays current; an invented time never passes (synthetic).

"Send the weekly report to the managers" and "Send the weekly report to the managers on
Friday" share every word but the time. Fold must not merge the later dated instruction into
the earlier one as the same statement: adding or dropping a named point ("on Friday", "at
noon", "tomorrow", "this weekend") or a relative period ("this week", "next month") makes a
new version of the instruction, while a statement naming another time instead ("on Tuesday",
"next week") may be an independent occasion and retires nothing. The same times written
elsewhere or otherwise stay one statement, and a day that names a thing ("the Friday
courier") or a path is no time at all.

Within one run the support check holds a rewrite to its citation: a relative period is a
time limit like a named day, so a rewrite may neither invent one, drop one, nor edit the
period word ("this week" -> "next week"), while rates ("every month"), durations ("a month
later"), positions ("the last week of March") and a past account's date keep their
earlier treatment. A limit after a coordinated object ("Send the report and the invoice by
Friday") binds both objects; a sibling clause keeps its own.
"""

from __future__ import annotations

import json
import time

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_semantics import Relation, relation, signature
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_time import dropped_or_added, orders, time_change

BASE = "Send the approved weekly activity report from src/sales.py to the regional managers"
FRONT = "send the approved weekly activity report from src/sales.py to the regional managers"


def _with(suffix: str) -> str:
    return f"{BASE}{suffix}."


def _read(text: str) -> list[tuple[str, set[str], bool]]:
    return [(o.order, set(o.keys), o.thing) for o in orders(text)]


# -- reading relative periods ---------------------------------------------------------------
@pytest.mark.parametrize(("text", "expected"), [
    ("Send it this week.", [("at", {"period:week"}, False)]),
    ("Send it next month.", [("at", {"period:month:next"}, False)]),
    ("Send it in the current quarter.", [("at", {"period:quarter"}, False)]),
    ("Send it the following week.", [("at", {"period:week:next"}, False)]),
    ("Send it in the coming month.", [("at", {"period:month:next"}, False)]),
    ("Send it this fiscal year.", [("at", {"period:fiscal-year"}, False)]),
    ("Ship it in the next sprint.", [("at", {"period:sprint:next"}, False)]),
    ("Send it by next month.", [("by", {"period:month:next"}, False)]),
    ("Send it after this week.", [("after", {"period:week"}, False)]),
    ("Keep the badges until next week.", [("until", {"period:week:next"}, False)]),
    ("Starting next month, send it.", [("from", {"period:month:next"}, False)]),
    ("Send it on Friday next week.", [("at", {"day:friday", "period:week:next"}, False)]),
    # "this" is the period a bare edge or weekend already names
    ("Send it this weekend.", [("at", {"weekend"}, False)]),
    ("Send it by the weekend.", [("by", {"weekend"}, False)]),
    ("Send it next weekend.", [("at", {"weekend:next"}, False)]),
    ("Send it by the end of the month.", [("by", {"edge:end:month"}, False)]),
    ("Send it by the end of this month.", [("by", {"edge:end:month"}, False)]),
    ("Send it by the end of next month.", [("by", {"edge:end:month:next"}, False)]),
    ("Last month we moved the cache to src/cache.py.", [("at", {"period:month:last"}, False)]),
    # a period that names a thing
    ("Pay next month's invoice.", [("at", {"period:month:next"}, True)]),
    ("Review the next sprint backlog.", [("at", {"period:sprint:next"}, True)]),
])
def test_a_relative_period_is_a_named_time(text, expected):
    assert _read(text) == expected


@pytest.mark.parametrize("text", [
    "Rotate the keys every month.",
    "Rotate the keys each week.",
    "Rotate the keys monthly.",
    "The audit closed a month later.",
    "Keep the logs for a month.",
    "Plan the next two weeks.",
    "Close the books in the last week of the quarter.",
    "File this weekly report.",
    "Fix the week-long outage.",
    "Run src/next_month.py on the archive.",
    "Pass --next-week to tools/cron.py.",
    "Bill the support hours by the month.",
])
def test_rates_durations_positions_and_identifiers_are_no_period(text):
    assert orders(text) == ()


# -- the support check within one run ------------------------------------------------------
# (name, evidence, statement): the statement invents, drops or edits a relative period.
CHANGED = [
    ("this week added", _with(""), _with(" this week")),
    ("next month added", _with(""), _with(" next month")),
    ("the following week added", _with(""), _with(" the following week")),
    ("this quarter added", _with(""), _with(" this quarter")),
    ("next weekend added", _with(""), _with(" next weekend")),
    ("the end of next month added", _with(""), _with(" by the end of next month")),
    ("this week opening the sentence added", _with(""), f"This week, {FRONT}."),
    ("this week dropped", _with(" this week"), _with("")),
    ("next month dropped", _with(" next month"), _with("")),
    ("this week to next week", _with(" this week"), _with(" next week")),
    ("this week to this month", _with(" this week"), _with(" this month")),
    ("next month to last month", _with(" next month"), _with(" last month")),
    ("this weekend to next weekend", _with(" this weekend"), _with(" next weekend")),
    ("the end of the month to the end of next month", _with(" by the end of the month"),
     _with(" by the end of next month")),
    ("a fiscal year for the calendar year", _with(" this year"), _with(" this fiscal year")),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), CHANGED, ids=[c[0] for c in CHANGED])
def test_an_invented_dropped_or_edited_period_is_refused(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("condition", "subject"), (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


def test_the_pure_reader_names_the_invented_or_dropped_period():
    assert dropped_or_added(_with(" this week"), [_with("")]) == ("added", "this week")
    assert dropped_or_added(_with(""), [_with(" next month")]) == ("dropped", "next month")
    assert dropped_or_added(_with(" next week"), [_with(" this week")]) == (
        "dropped", "this week")


@pytest.mark.parametrize(("evidence", "claim"), [
    (_with(" by next month"), _with(" after next month")),
    (_with(" until next week"), _with(" by next week")),
    (_with(" this week"), _with(" by this week")),
], ids=["by_to_after", "until_to_by", "point_to_deadline"])
def test_a_changed_order_on_a_period_is_refused(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "direction", verdict


# (name, evidence, statement): faithful restatements and other uses keep their support.
FAITHFUL = [
    ("period moved to the front", _with(" this week"), f"This week, {FRONT}."),
    ("period moved to the end", f"Next month, {FRONT}.", _with(" next month")),
    ("the current month", _with(" this month"), _with(" in the current month")),
    ("this weekend for the weekend", _with(" by the weekend"), _with(" by this weekend")),
    ("the end of this month", _with(" by the end of the month"),
     _with(" by the end of this month")),
    ("a day with its period", _with(" on Friday next week"), f"On Friday next week, {FRONT}."),
    ("the date of a past event", "Last month we moved the cache to src/cache.py.",
     "We moved the cache to src/cache.py."),
    ("a period inside a thing", "Pay next month's invoice from src/bills.py.",
     "Pay next month's invoice from src/bills.py."),
    ("a rate kept", "Rotate the keys in src/keys.py every month.",
     "Every month, rotate the keys in src/keys.py."),
    ("a sibling clause without its period", "Send the weekly report from src/sales.py to the "
     "managers this week, and archive the paper receipts in src/box.py.",
     "Archive the paper receipts in src/box.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_restatements_of_a_period_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- a limit after a coordinated object ------------------------------------------------------
LIST = "Send the weekly report from src/sales.py and the invoice by Friday."


@pytest.mark.parametrize(("evidence", "claim"), [
    (LIST, "Send the weekly report from src/sales.py."),
    (LIST, "Send the invoice."),
    ("Send the weekly report from src/sales.py or the invoice by Friday.",
     "Send the weekly report from src/sales.py."),
    ("Send the weekly report from src/sales.py and the invoice by Friday at the latest.",
     "Send the weekly report from src/sales.py."),
    ("Send the weekly report from src/sales.py and the invoice this week, and archive the "
     "receipts in src/box.py.", "Send the weekly report from src/sales.py."),
], ids=["first_object", "second_object", "alternative", "at_the_latest", "before_a_clause"])
def test_a_limit_after_a_coordinated_object_binds_both_objects(evidence, claim):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", verdict


@pytest.mark.parametrize(("evidence", "claim"), [
    (LIST, "Send the weekly report from src/sales.py by Friday."),
    (LIST, "Send the invoice by Friday."),
    # a verb of its own: a sibling clause keeps its deadline
    ("Send the weekly report from src/sales.py and archive the receipts by Friday.",
     "Send the weekly report from src/sales.py."),
    # a longer conjunct may be a clause of its own ("the clerk files"): left as it was
    ("Send the weekly report from src/sales.py and the clerk files by Friday.",
     "Send the weekly report from src/sales.py."),
    ("Send the weekly report from src/sales.py and the invoice this week, and archive the "
     "receipts in src/box.py.", "Archive the receipts in src/box.py."),
    # each object with its own time: the second conjunct is a clause of its own
    ("Send the weekly report from src/sales.py today and the invoice tomorrow.",
     "Send the weekly report from src/sales.py today."),
    ("Send the weekly report from src/sales.py by Friday and the invoice by Monday.",
     "Send the weekly report from src/sales.py by Friday."),
], ids=["first_with_limit", "second_with_limit", "verb_clause", "longer_conjunct",
        "unrelated_sibling", "own_point", "own_deadline"])
def test_coordinated_objects_and_sibling_clauses_keep_faithful_shortenings(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, verdict


def test_a_gapped_conjunct_keeps_the_first_objects_own_time():
    evidence = "Send the weekly report from src/sales.py today and the invoice tomorrow."
    verdict = check_support("Send the weekly report from src/sales.py.", [evidence])
    assert not verdict and verdict.reason == "condition", verdict
    verdict = check_support("Send the weekly report from src/sales.py tomorrow.", [evidence])
    assert not verdict, verdict


# -- Map validation and a proposed Fold text -------------------------------------------------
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


@pytest.mark.parametrize(("text", "claim"), [
    (_with(""), _with(" this week")),
    (_with(""), _with(" next month")),
    (_with(" this week"), _with(" next week")),
    (LIST, "Send the weekly report from src/sales.py."),
], ids=["this_week", "next_month", "edited_period", "coordinated_object"])
def test_map_prunes_an_invented_or_dropped_period_and_keeps_the_exact_control(text, claim):
    exact, _ = _map(text, text, "src/sales.py")
    assert exact is not None and exact.claim == text
    changed, reasons = _map(text, claim, "src/sales.py")
    assert changed is None and "support.condition" in reasons, reasons
    assert _proposed(text, text, "src/sales.py")
    assert not _proposed(claim, text, "src/sales.py")


# -- the deterministic Fold across runs ------------------------------------------------------
@pytest.mark.parametrize("suffix", [
    " on Friday", " at noon", " tomorrow", " this weekend", " this week", " next month",
    " on Saturday", " every Friday",
])
def test_fold_keeps_a_later_dated_instruction_as_a_new_version(suffix):
    plain, dated = signature(_with("")), signature(_with(suffix))
    assert relation(plain, dated) is Relation.UPDATE
    assert relation(dated, plain) is Relation.UPDATE


@pytest.mark.parametrize("suffix", [
    " by the end of next month", " at the end of the quarter", " on Friday next week",
])
def test_fold_never_merges_a_longer_added_time_as_the_same_statement(suffix):
    # a longer phrase also changes the subject words: both statements stay (DISTINCT)
    plain, dated = signature(_with("")), signature(_with(suffix))
    assert relation(plain, dated) is not Relation.SAME
    assert relation(dated, plain) is not Relation.SAME


def test_fold_keeps_a_more_precise_time_as_a_new_version():
    day, hour = signature(_with(" on Friday")), signature(_with(" on Friday at noon"))
    assert relation(day, hour) is Relation.UPDATE
    assert relation(hour, day) is Relation.UPDATE


@pytest.mark.parametrize(("first", "second"), [
    (" on Friday", " on Tuesday"),
    (" this week", " next week"),
    (" this week", " this month"),
    (" this weekend", " next weekend"),
    (" today", " tomorrow"),
    (" by the end of the month", " by the end of next month"),
])
def test_fold_keeps_independent_occasions_apart(first, second):
    a, b = signature(_with(first)), signature(_with(second))
    assert relation(a, b) is Relation.DISTINCT
    assert relation(b, a) is Relation.DISTINCT


@pytest.mark.parametrize(("first", "second"), [
    (_with(" on Friday"), f"On Friday, {FRONT}."),
    (_with(" this week"), f"This week, {FRONT}."),
    (_with(" by noon on Friday"), _with(" by Friday at noon")),
    (_with(" by Friday"), _with(" by this Friday")),
    (_with(" this month"), _with(" in the current month")),
    (_with(" by the end of the month"), _with(" by the end of this month")),
    (_with(" on Fridays"), _with(" every Friday")),
    (_with(" this week"), _with(" this week")),
], ids=["point_moved", "period_moved", "joined_with_at", "this_day", "current_month",
        "this_month_edge", "recurring_day", "identical"])
def test_fold_keeps_restatements_of_the_same_time_together(first, second):
    a, b = signature(first), signature(second)
    assert relation(a, b) is Relation.SAME
    assert relation(b, a) is Relation.SAME


@pytest.mark.parametrize(("first", "second"), [
    ("Send the expense forms from src/forms.py by courier.",
     "Send the expense forms from src/forms.py by the Friday courier."),
    ("Restore the backup in src/backup.py from Friday.",
     "Restore Friday's backup in src/backup.py."),
    ("Run the checks in src/friday.py.", "Run the checks in src/friday.py."),
    ("Run the nightly checks.", "Run the nightly checks in src/friday.py."),
])
def test_a_named_thing_or_a_path_is_no_time_to_fold(first, second):
    assert time_change(first, second) is None
    assert time_change(second, first) is None


def _model_op(claim: str, kind: str) -> bool:
    """A model proposes ``kind`` for a later ``claim`` against the undated decision."""
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=claim, quote=claim, span_ref=ref, candidate_id="k",
                anchors_json=json.dumps(["src/sales.py"]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha",
                ts="2026-07-02T09:00:00Z", conv_id="c2")
    decision = dict(decision_id="d1", statement=_with(""), project_key="alpha")
    op = dict(kind=kind, candidate_ids=["k"], target_id="d1", span_refs=[ref])
    if kind == "SUPERSEDE":
        op.update(text=claim, new_id="x")
    return valid_proposal([op], [cand], [decision], []) is not None


@pytest.mark.parametrize("suffix", [" on Friday", " this week", " next month"])
def test_a_model_cannot_merge_a_dated_follow_up_into_the_undated_decision(suffix):
    assert not _model_op(_with(suffix), "NOOP")
    assert _model_op(_with(suffix), "SUPERSEDE")
    assert _model_op(_with(""), "NOOP")
    assert not _model_op(_with(""), "SUPERSEDE")


def test_a_time_change_reads_both_directions_alike():
    pairs = [(_with(""), _with(" on Friday")), (_with(" on Friday"), _with(" on Tuesday")),
             (_with(" this week"), _with(" this week"))]
    for first, second in pairs:
        assert time_change(first, second) == time_change(second, first)
    assert [time_change(*p) for p in pairs] == ["added", "replaced", None]


def test_reading_periods_and_coordinated_objects_stays_bounded():
    items = " ".join(f"item{i} in src/x{i}.py next week and" for i in range(120))
    evidence = (f"Send the report from src/sales.py this week and file {items} the invoice "
                "by Friday.")
    claim = evidence.replace(" this week", " next week")
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        assert relation(signature(claim), signature(evidence)) is not Relation.SAME
    assert time.perf_counter() - start < 5.0
