"""A named deadline keeps its order through support, Map, Fold and comparison (synthetic).

"Send the weekly report by Friday" names a deadline. A statement that keeps every other
word but writes "after Friday", "before Friday", "starting Friday", "on Friday" or only
"Friday" says something else, and so does the reverse. The day, time, date or calendar
boundary may close the sentence or open it. The shared support check, Map validation, a
proposed Fold text and the deterministic Fold comparison must all see such a change, and a
later correction of the order is never merged as the same statement. Faithful restatements
keep their support: a moved phrase, the same time written another way ("by Friday noon" for
"by noon on Friday"), "on or before", "at the latest" or "this Friday". Other uses of "by"
(an agent, a means, an author, an amount, a place) and a day that only names a thing ("the
Friday courier") are not deadlines.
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
from aitopsy.policy.support_time import changed_order, order_classes, orders, same_orders

# (name, evidence, cited words, replacement)
CHANGED = [
    # a named day closing or opening the sentence, in both directions
    ("by to after", "Send the weekly activity report from src/sales.py by Friday.",
     "by Friday", "after Friday"),
    ("after to by", "The office sends the payroll export in src/payroll.py after Friday.",
     "after Friday", "by Friday"),
    ("fronted by to after", "By Friday, the clerk files the expense claims in src/claims.py.",
     "By Friday", "After Friday"),
    ("fronted after to by", "After Friday, the clerk files the expense claims in "
     "src/claims.py.", "After Friday", "By Friday"),
    # another order, an order removed and an order added
    ("by to before", "Return the signed lease from src/lease.py by Monday.", "by Monday",
     "before Monday"),
    ("by to a start", "Return the signed lease from src/lease.py by Monday.", "by Monday",
     "starting Monday"),
    ("by to on", "Return the signed lease from src/lease.py by Monday.", "by Monday",
     "on Monday"),
    ("by to the bare day", "Return the signed lease from src/lease.py by Monday.",
     "by Monday", "Monday"),
    ("on to by", "Return the signed lease from src/lease.py on Monday.", "on Monday",
     "by Monday"),
    ("on to after", "Return the signed lease from src/lease.py on Monday.", "on Monday",
     "after Monday"),
    # times, dates and calendar boundaries
    ("noon on a day", "Send the weekly activity report from src/sales.py by noon on Friday.",
     "by noon", "after noon"),
    ("iso date", "Pay the courier invoice from src/courier.py by 2026-03-19.", "by 2026",
     "after 2026"),
    ("clock with a zone", "Upload the payroll file from src/payroll.py by 16:00 UTC.",
     "by 16", "after 16"),
    ("12-hour clock", "Lock the records room in src/rooms.py after 6 pm.", "after 6",
     "by 6"),
    ("midnight", "Close the ticket queue in src/desk.py after midnight.", "after", "by"),
    ("tomorrow", "Publish the price list from src/prices.py by tomorrow.", "by", "after"),
    ("month and day", "Renew the parking permits in src/permits.py by March 19.", "by March",
     "after March"),
    ("end of the month", "Reconcile the petty cash in src/cash.py by the end of the month.",
     "by the end", "after the end"),
    ("close of business", "Send the signed forms from src/forms.py by close of business.",
     "by close", "after close"),
    ("month-end", "Approve the expense claims in src/claims.py before month-end.",
     "before month-end", "by month-end"),
    ("a due day", "The quarterly tax form in src/tax.py is due Friday.", "due Friday",
     "due after Friday"),
    ("a point with another deadline", "Send the weekly activity report from src/sales.py by "
     "Friday.", "by Friday", "on Friday by noon"),
    ("a bare start to a deadline", "From Monday, the porter locks the side door in "
     "src/door.py at 18:00.", "From Monday", "By Monday"),
]

# (name, evidence, restatement)
FAITHFUL = [
    ("phrase moved to the front", "Send the weekly activity report from src/sales.py by "
     "Friday.", "By Friday, send the weekly activity report from src/sales.py."),
    ("phrase moved to the end", "By Friday, the clerk files the expense claims in "
     "src/claims.py.", "The clerk files the expense claims in src/claims.py by Friday."),
    ("day and time reordered", "Send the weekly activity report from src/sales.py by noon on "
     "Friday.", "Send the weekly activity report from src/sales.py by Friday noon."),
    ("time joined with at", "Send the weekly activity report from src/sales.py by noon on "
     "Friday.", "Send the weekly activity report from src/sales.py by Friday at noon."),
    ("day named with this", "Send the weekly activity report from src/sales.py by noon on "
     "Friday.", "By noon this Friday, send the weekly activity report from src/sales.py."),
    ("on or before", "Return the signed lease from src/lease.py by Monday.",
     "Return the signed lease from src/lease.py on or before Monday."),
    ("at the latest", "Return the signed lease from src/lease.py by Monday.",
     "Return the signed lease from src/lease.py by Monday at the latest."),
    ("this day", "Return the signed lease from src/lease.py by Monday.",
     "Return the signed lease from src/lease.py by this Monday."),
    ("due on", "The quarterly tax form in src/tax.py is due Friday.",
     "The quarterly tax form in src/tax.py is due on Friday."),
    ("12-hour clock spelling", "Lock the records room in src/rooms.py after 6 pm.",
     "Lock the records room in src/rooms.py after 6pm."),
    ("point moved", "Return the signed lease from src/lease.py on Monday.",
     "On Monday, return the signed lease from src/lease.py."),
    ("a point locating the deadline", "Send the weekly activity report from src/sales.py by "
     "noon on Friday.", "Send the weekly activity report from src/sales.py on Friday by noon."),
    ("the end of the day", "Return the signed lease from src/lease.py by Monday.",
     "Return the signed lease from src/lease.py by the end of Monday."),
    ("a start with from", "Starting Monday, the porter locks the side door in src/door.py at "
     "18:00.", "From Monday, the porter locks the side door in src/door.py at 18:00."),
    ("a named deadline turned around", "The deadline for the tax form in src/tax.py is "
     "Friday.", "Friday is the deadline for the tax form in src/tax.py."),
    # other uses of "by" stay ordinary words
    ("agent and a day", "The report in src/sales.py is reviewed by the finance team every "
     "Friday.", "Every Friday the finance team reviews the report in src/sales.py."),
    ("means", "Send the signed forms from src/forms.py by courier before Friday.",
     "Before Friday, send the signed forms from src/forms.py by courier."),
    ("amount", "Reduce the backlog in src/queue.py by 10% before Friday.",
     "Before Friday, reduce the backlog in src/queue.py by 10%."),
    ("place", "Keep the archive boxes from src/boxes.py by the door until Friday.",
     "Until Friday, keep the archive boxes from src/boxes.py by the door."),
    ("a day naming a thing", "Send the expense forms from src/forms.py by the Friday courier.",
     "Send the expense forms from src/forms.py by Friday's courier."),
]


def _altered(evidence: str, old: str, new: str) -> str:
    assert evidence.count(old) == 1, (evidence, old)
    return evidence.replace(old, new)


@pytest.mark.parametrize(("name", "evidence", "old", "new"), CHANGED, ids=[c[0] for c in CHANGED])
def test_a_changed_order_on_a_named_time_is_refused(name, evidence, old, new):
    claim = _altered(evidence, old, new)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "direction", (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_a_hold_is_not_restated_as_a_deadline_or_a_point():
    evidence = "Keep the visitor badges from src/badge.py until Friday."
    for new in ("by Friday", "on Friday", "after Friday"):
        assert not check_support(evidence.replace("until Friday", new), [evidence]), new
    assert check_support("Until Friday, keep the visitor badges from src/badge.py.", [evidence])


def test_the_best_aligned_sentence_decides_and_other_cited_sentences_fill_in():
    evidence = ("Send the weekly activity report from src/sales.py by Friday. The office in "
                "src/office.py closes after Friday.")
    assert not check_support("Send the weekly activity report from src/sales.py after Friday.",
                             [evidence])
    assert check_support("The office in src/office.py closes after Friday.", [evidence])
    split = "Send the weekly activity report from src/sales.py. The deadline is Friday."
    claim = "Send the weekly activity report from src/sales.py after Friday."
    assert changed_order(claim, [split]) == ("after Friday", "deadline is Friday")
    assert not check_support(claim, [split])


# -- reading the order of a named time ------------------------------------------------------
def _read(text: str) -> list[tuple[str, set[str]]]:
    return [(o.order, set(o.keys)) for o in orders(text)]


@pytest.mark.parametrize(("text", "expected"), [
    ("Send the report by Friday.", [("by", {"day:friday"})]),
    ("By noon on Friday, send the report.", [("by", {"clock:12:00", "day:friday"})]),
    ("Send it by Friday at 16:00 UTC.", [("by", {"day:friday", "clock:16:00"})]),
    ("Send it no later than 2026-03-19.", [("by", {"date:2026-03-19"})]),
    ("Send it on or before March 19.", [("by", {"month:march"})]),
    ("Upload it before 4 pm.", [("before", {"clock:16:00"})]),
    ("Upload it prior to 16:00 UTC.", [("before", {"clock:16:00"})]),
    ("Lock the room after midnight.", [("after", {"clock:00:00"})]),
    ("The desk has been closed since Friday.", [("from", {"day:friday"})]),
    ("The new rota applies as of Monday.", [("from", {"day:monday"})]),
    ("Starting Monday through Friday, the desk opens late.",
     [("from", {"day:monday", "day:friday"})]),
    ("Starting tomorrow, the desk opens at 08:00.",
     [("from", {"rel:tomorrow"}), ("at", {"clock:08:00"})]),
    ("Close the desk on Monday or Tuesday.", [("at", {"day:monday", "day:tuesday"})]),
    ("The desk is closed Monday to Friday.", [("at", {"day:monday", "day:friday"})]),
    ("Send it by the end of Friday.", [("by", {"day:friday"})]),
    ("The deadline for the weekly report is Friday.", [("by", {"day:friday"})]),
    ("Keep the badges until the end of the month.", [("until", {"edge:end:month"})]),
    ("Send it by close of business on Monday.",
     [("by", {"edge:end:business", "day:monday"})]),
    ("Send it by EOD.", [("by", {"edge:end:day"})]),
    ("Send it by the weekend.", [("by", {"weekend"})]),
    ("The form is due Friday.", [("by", {"day:friday"})]),
    ("Send it on Friday at the latest.", [("by", {"day:friday"})]),
    ("Meet the Friday deadline.", [("by", {"day:friday"})]),
    ("Run the backup on Fridays.", [("at", {"day:friday"})]),
    ("Run the backup every Friday morning.", [("at", {"day:friday", "part:morning"})]),
])
def test_the_words_before_a_named_time_give_its_order(text, expected):
    assert _read(text) == expected


@pytest.mark.parametrize("text", [
    "The report is reviewed by the finance team.",
    "Send the forms by courier.",
    "The essay by Alice Smith is in docs/essay.md.",
    "Increase the cache size by 10%.",
    "Delay the release by 2 days.",
    "Leave the boxes by the door.",
    "Bill the support hours by the month.",
    "Sort the rows by date.",
    "Migrate the tables step by step.",
    "The poll in src/friday.py runs end_of_month checks.",
    "Pass --by-friday to tools/cron.py.",
    "Read https://example.com/friday for the schedule.",
    "May we archive the logs?",
    "The afternoon shift reads the overnight queue.",
])
def test_other_uses_of_by_paths_and_identifiers_name_no_time(text):
    assert orders(text) == ()


@pytest.mark.parametrize("text", [
    "Send the forms by the Friday courier.",
    "Publish the notes after Friday's meeting.",
    "Copy the notes from the Friday meeting.",
])
def test_a_day_that_names_a_thing_orders_nothing(text):
    assert [o.order for o in orders(text)] == ["at"]


@pytest.mark.parametrize(("text", "keys"), [
    ("From Monday, the desk opens late.", {"day:monday"}),
    ("Restore the backup from Friday.", {"day:friday"}),
    ("The desk is closed from Monday to Friday.", {"day:monday", "day:friday"}),
    ("The desk is closed between Monday and Friday.", {"day:monday", "day:friday"}),
])
def test_a_bare_from_or_between_is_a_start_a_source_or_a_period(text, keys):
    (found,) = orders(text)
    assert (found.order, set(found.keys), found.loose) == ("from", keys, True)
    assert order_classes(text) == ()


def test_a_month_that_is_also_a_word_or_a_name_needs_its_capital_and_its_day():
    assert _read("The report may be late on March 3.") == [("at", {"month:march"})]
    assert _read("Teams march on.") == []
    assert _read("The report is approved by June.") == []
    assert _read("March 3 is the cutoff.") == [("by", {"month:march"})]
    assert _read("Send it by January.") == [("by", {"month:january"})]
    assert _read("Send it by Fri.") == [("by", {"day:friday"})]
    assert _read("We sat down after lunch.") == []


def test_order_classes_ignore_points_and_position():
    assert order_classes("Send the report by Friday.") == ("by",)
    assert order_classes("By Friday, send the report.") == ("by",)
    assert order_classes("Send the report on Friday.") == ()
    assert order_classes("Start after Monday and finish by Friday.") == ("after", "by")


@pytest.mark.parametrize(("first", "second", "same"), [
    ("Send the report by Friday.", "By Friday, send the report.", True),
    ("Send the report starting Monday.", "From Monday, send the report.", True),
    ("Restore the backup from Friday.", "Restore Friday's backup.", True),
    ("Send the report by Friday.", "Send the report on Friday.", False),
    ("Send the report starting Monday.", "Send the report on Monday.", False),
    ("Send the report by Friday.", "Send the report from Friday.", False),
])
def test_fold_compares_orders_as_the_support_check_reads_them(first, second, same):
    assert same_orders(first, second) is same
    assert same_orders(second, first) is same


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
    ("Send the weekly activity report from src/sales.py by noon on Friday.", "by noon",
     "after noon", "src/sales.py"),
    ("The office sends the payroll export in src/payroll.py after Friday.", "after Friday",
     "by Friday", "src/payroll.py"),
    ("By the end of the month, reconcile the petty cash in src/cash.py.", "By the end",
     "After the end", "src/cash.py"),
    ("Return the signed lease from src/lease.py on Monday.", "on Monday", "by Monday",
     "src/lease.py"),
]


@pytest.mark.parametrize(("text", "old", "new", "anchor"), MAP_CASES,
                         ids=[c[2] for c in MAP_CASES])
def test_map_prunes_the_changed_order_and_keeps_the_exact_control(text, old, new, anchor):
    claim = _altered(text, old, new)
    exact, _ = _map(text, text, anchor)
    assert exact is not None and exact.claim == text
    changed, reasons = _map(text, claim, anchor)
    assert changed is None and "support.direction" in reasons, reasons
    assert _proposed(text, text, anchor)
    assert not _proposed(claim, text, anchor)


BASE = "Send the weekly activity report from src/sales.py by Friday."


@pytest.mark.parametrize("other", [
    BASE.replace("by Friday", "after Friday"),
    BASE.replace("by Friday", "before Friday"),
    BASE.replace("by Friday", "starting Friday"),
    BASE.replace("by Friday", "until Friday"),
    BASE.replace("by Friday", "on Friday"),
    BASE.replace("by Friday", "Friday"),
    BASE.replace(" by Friday", ""),
], ids=["after", "before", "starting", "until", "on", "bare", "dropped"])
def test_fold_never_merges_another_order_as_the_same_statement(other):
    assert relation(signature(BASE), signature(other)) is Relation.UPDATE
    assert relation(signature(other), signature(BASE)) is Relation.UPDATE


@pytest.mark.parametrize("other", [
    "By Friday, send the weekly activity report from src/sales.py.",
    BASE.replace("by Friday", "by this Friday"),
    BASE,
])
def test_fold_keeps_the_same_deadline_said_another_way(other):
    assert relation(signature(BASE), signature(other)) is Relation.SAME
    assert relation(signature(other), signature(BASE)) is Relation.SAME


def test_fold_keeps_deadlines_on_different_days_apart():
    other = BASE.replace("Friday", "Monday")
    assert relation(signature(BASE), signature(other)) is Relation.DISTINCT


def test_reading_named_times_stays_bounded():
    words = " ".join(f"item{i} on Monday" for i in range(120))
    evidence = f"Send the report from src/sales.py by Friday and file {words}."
    claim = evidence.replace("by Friday", "after Friday")
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        assert relation(signature(claim), signature(evidence)) is Relation.UPDATE
    assert time.perf_counter() - start < 5.0
