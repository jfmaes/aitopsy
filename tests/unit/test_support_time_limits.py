"""A whole time limit is neither dropped from nor invented for the action it binds (synthetic).

"The payroll clerk sends the signed timesheets ... by Friday" gives the sending a deadline.
A rewrite that keeps every other word but leaves the deadline out says something else, and
so does one that gives an unqualified instruction a deadline, a start, a hold, a point in
time or a relative window ("within 10 business days") its citation never states. The shared
support check, Map validation and a proposed Fold text refuse both as ``condition``. A
citation that gives the time to another action (a sibling clause or another sentence) does
not lend it to this one.

Faithful restatements keep their support: the phrase moved, the same time written another
way, a sibling fact or a later relative clause left out with its own deadline, a separate
sentence, the date of a past event, a dated anecdote in a leading clause, a member of a
negated list, several times kept together and ordinary uses of "by" (an author, a means, an
amount, a place), files, identifiers and named things ("the Friday courier").
"""

from __future__ import annotations

import json
import time

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy.support import Evidence, check_support, fold_text_support
from aitopsy.policy.support_time import dropped_or_added, orders

PLAIN = "The payroll clerk sends the signed timesheets from src/payroll.py to the branch office"
FRONT = "the payroll clerk sends the signed timesheets from src/payroll.py to the branch office"

# (name, evidence, statement): the statement leaves out the evidence's whole time limit.
DROPPED = [
    # Keep the relative order even in a past account. Compare the plain clock point below.
    ("order of a past event", "The nightly export in src/export.py failed after midnight.",
     "The nightly export in src/export.py failed."),
    ("named day", f"{PLAIN} by Friday.", f"{PLAIN}."),
    ("deadline opening the sentence", f"By Friday, {FRONT}.", f"{PLAIN}."),
    ("relative day", f"{PLAIN} by tomorrow.", f"{PLAIN}."),
    ("iso date", f"{PLAIN} by 2026-03-19.", f"{PLAIN}."),
    ("clock time", f"{PLAIN} by 16:00 UTC.", f"{PLAIN}."),
    ("noon", f"{PLAIN} by noon.", f"{PLAIN}."),
    ("calendar boundary", f"{PLAIN} by the end of the month.", f"{PLAIN}."),
    ("close of business", f"{PLAIN} by close of business.", f"{PLAIN}."),
    ("start", f"{PLAIN} after Monday.", f"{PLAIN}."),
    ("start word", f"{PLAIN} starting Monday.", f"{PLAIN}."),
    ("hold", f"{PLAIN} until Thursday.", f"{PLAIN}."),
    ("point on a day", f"{PLAIN} on Friday.", f"{PLAIN}."),
    ("point at noon", f"{PLAIN} at noon.", f"{PLAIN}."),
    ("window in business days", f"{PLAIN} within 10 business days.", f"{PLAIN}."),
    ("window as a quantity", f"{PLAIN} within 2 days.", f"{PLAIN}."),
    ("window after an event", f"{PLAIN} 3 days after the monthly close.", f"{PLAIN}."),
    ("passive with its author kept", "The signed timesheets in src/payroll.py are sent to the "
     "branch office by the payroll clerk by Friday.", "The signed timesheets in src/payroll.py "
     "are sent to the branch office by the payroll clerk."),
    ("the day of a day and an hour", f"{PLAIN} by noon on Friday.", f"{PLAIN} by noon."),
    ("the hour of a day and an hour", f"{PLAIN} by Friday at 16:00 UTC.", f"{PLAIN} by Friday."),
    ("restated in the passive", f"{PLAIN} by Friday.", "The signed timesheets from "
     "src/payroll.py are sent to the branch office by the payroll clerk."),
]

# (name, evidence, statement, reason): the statement adds a time limit the evidence lacks.
ADDED = [
    ("named day", f"{PLAIN}.", f"{PLAIN} by Friday.", "condition"),
    ("deadline opening the sentence", f"{PLAIN}.", f"By Friday, {FRONT}.", "condition"),
    ("relative day", f"{PLAIN}.", f"{PLAIN} by tomorrow.", "condition"),
    ("noon", f"{PLAIN}.", f"{PLAIN} by noon.", "condition"),
    ("calendar boundary", f"{PLAIN}.", f"{PLAIN} by the end of the month.", "condition"),
    ("start", f"{PLAIN}.", f"{PLAIN} after Monday.", "condition"),
    ("point on a day", f"{PLAIN}.", f"{PLAIN} on Friday.", "condition"),
    ("recurring day", f"{PLAIN}.", f"{PLAIN} every Friday.", "condition"),
    ("a more precise deadline", f"{PLAIN} by Friday.", f"{PLAIN} by noon on Friday.",
     "condition"),
    # values the literal check already holds to the cited text
    ("iso date", f"{PLAIN}.", f"{PLAIN} by 2026-03-19.", "literal"),
    ("window", f"{PLAIN}.", f"{PLAIN} within 10 business days.", "literal"),
]

# (name, evidence, statement): the evidence gives the time to another action.
MOVED = [
    ("sibling clause", f"{PLAIN}, and the auditor archives the paper receipts by Friday.",
     f"{PLAIN} by Friday."),
    ("sibling clause without a comma",
     f"{PLAIN} and the auditor archives the paper receipts by Friday.", f"{PLAIN} by Friday."),
    ("sibling window", f"{PLAIN} and the auditor archives the paper receipts within 10 "
     "business days.", f"{PLAIN} within 10 business days."),
    ("another sentence", f"{PLAIN}. The deadline is Friday.", f"{PLAIN} by Friday."),
    ("moved between clauses", "Send the weekly report from src/sales.py to the managers by "
     "Friday and archive the paper receipts in src/box.py.", "Send the weekly report from "
     "src/sales.py to the managers and archive the paper receipts in src/box.py by Friday."),
]

# (name, evidence, statement): faithful restatements and ordinary words.
KEPT = [
    ("phrase moved to the front", f"{PLAIN} by Friday.", f"By Friday, {FRONT}."),
    ("phrase moved to the end", f"By Friday, {FRONT}.", f"{PLAIN} by Friday."),
    ("same time another way", f"{PLAIN} by noon on Friday.", f"{PLAIN} by Friday at noon."),
    ("same window another way", f"{PLAIN} within 2 days.", f"{PLAIN} within 48 hours."),
    ("a time value beside a moved phrase", "We observed a delay of 45 seconds in src/cache.py "
     "before startup.", "In src/cache.py we observed a delay of 45 seconds before startup."),
    ("restated in the passive with its deadline", f"{PLAIN} by Friday.", "By Friday, the "
     "signed timesheets from src/payroll.py are sent to the branch office by the payroll clerk."),
    ("sibling restated without the other deadline", "Send the weekly report from src/sales.py "
     "to the managers by Friday, and archive the paper receipts in src/box.py.",
     "Archive the paper receipts in src/box.py."),
    ("sibling without a comma", "Send the weekly report from src/sales.py to the managers by "
     "Friday and archive the paper receipts in src/box.py.",
     "Archive the paper receipts in src/box.py."),
    ("the other sibling restated", "Send the weekly report from src/sales.py to the managers, "
     "and archive the paper receipts in src/box.py by Friday.",
     "Send the weekly report from src/sales.py to the managers."),
    ("sibling restated with its own deadline", "Send the weekly report from src/sales.py to "
     "the managers, and archive the paper receipts in src/box.py by Friday.",
     "Archive the paper receipts in src/box.py by Friday."),
    ("a later relative clause", "Send the weekly report from src/sales.py to the managers, who "
     "approve it by Friday.", "Send the weekly report from src/sales.py to the managers."),
    ("a deadline opening the sentence binds both clauses", "By Friday, send the weekly report "
     "from src/sales.py and archive the receipts in src/box.py.",
     "Archive the receipts in src/box.py by Friday."),
    ("separate sentence", "Send the weekly report from src/sales.py by Friday. The front desk "
     "in src/desk.py closes early.", "The front desk in src/desk.py closes early."),
    ("status report about another event", f"{PLAIN} by Friday. The scanner in src/scan.py was "
     "repaired on Monday.", "The scanner in src/scan.py was repaired."),
    ("dated anecdote in a leading clause", "After the outage on Friday, we restart the cache in "
     "src/cache.py before every deploy.",
     "We restart the cache in src/cache.py before every deploy."),
    ("date of a past event", "We merged the parser fix in src/parse.py on Friday.",
     "We merged the parser fix in src/parse.py."),
    ("time of a past event", "The nightly export in src/export.py failed at midnight.",
     "The nightly export in src/export.py failed."),
    ("past event with order intact", "The nightly export in src/export.py failed after midnight.",
     "After midnight, the nightly export in src/export.py failed."),
    ("two times kept", "Starting Monday, the porter locks the side door in src/door.py at "
     "18:00.", "From Monday, the porter locks the side door in src/door.py at 18:00."),
    ("deadline sentence turned around", "The deadline for the weekly report in src/sales.py is "
     "Friday.", "Friday is the deadline for the weekly report in src/sales.py."),
    ("member of a negated list", "Never deploy src/cache.py on Fridays or weekends.",
     "Never deploy src/cache.py on Fridays."),
    ("passive author and a deadline", "The weekly report in src/sales.py is reviewed by the "
     "finance team by Friday.", "By Friday, the weekly report in src/sales.py is reviewed by "
     "the finance team."),
    # other uses of "by", files, identifiers and named things are no time limit
    ("author", "The report in src/sales.py is reviewed by the finance team.",
     "The finance team reviews the report in src/sales.py."),
    ("means", "Send the signed forms from src/forms.py by courier.",
     "Send the signed forms from src/forms.py by courier."),
    ("amount", "Reduce the backlog in src/queue.py by 10%.",
     "Reduce the backlog in src/queue.py by 10%."),
    ("place", "Keep the archive boxes from src/boxes.py by the door.",
     "Keep the archive boxes from src/boxes.py by the door."),
    ("file and identifier", "The poll in src/friday.py runs end_of_month checks.",
     "The poll in src/friday.py runs end_of_month checks."),
    ("flag", "Pass --by-friday to tools/cron.py.", "Pass --by-friday to tools/cron.py."),
    ("a day naming a thing", "Send the expense forms from src/forms.py by the Friday courier.",
     "Send the expense forms from src/forms.py by Friday's courier."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "claim"), DROPPED, ids=_ids(DROPPED))
def test_a_dropped_time_limit_is_refused(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


@pytest.mark.parametrize(("name", "evidence", "claim", "reason"), ADDED, ids=_ids(ADDED))
def test_an_invented_time_limit_is_refused(name, evidence, claim, reason):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


@pytest.mark.parametrize(("name", "evidence", "claim"), MOVED, ids=_ids(MOVED))
def test_a_time_of_another_action_is_not_lent_to_this_one(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_the_role_of_a_kept_window_stays_with_the_value_checks():
    verdict = check_support(f"{PLAIN} after 2 days.", [f"{PLAIN} within 2 days."])
    assert not verdict and verdict.reason == "operator", verdict


def test_a_clipped_quote_cannot_shed_the_deadline_of_its_sentence():
    context = f"{PLAIN} by Friday."
    quote = PLAIN
    item = Evidence(quote, context=context, offset=0)
    assert check_support(f"{PLAIN} by Friday.", [item])
    verdict = check_support(f"{PLAIN}.", [item])
    assert not verdict and verdict.reason == "condition", verdict


def test_the_pure_reader_names_what_was_dropped_or_added():
    assert dropped_or_added(f"{PLAIN}.", [f"{PLAIN} by Friday."]) == ("dropped", "by Friday")
    assert dropped_or_added(f"{PLAIN} by Friday.", [f"{PLAIN}."]) == ("added", "by Friday")
    assert dropped_or_added(f"{PLAIN}.", [f"{PLAIN} within 10 business days."]) == (
        "dropped", "within 10 business days")
    assert dropped_or_added(f"By Friday, {FRONT}.", [f"{PLAIN} by Friday."]) is None
    assert dropped_or_added(f"{PLAIN}.", [f"{PLAIN}."]) is None
    # a reference that names a thing is a word of the clause, not a limit on it
    assert [o.thing for o in orders("Send the forms by the Friday courier.")] == [True]
    assert [o.thing for o in orders("Send the forms by Friday.")] == [False]


# -- Map validation and a proposed Fold text ---------------------------------------------
def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, claim: str, quote: str, anchor: str) -> bool:
    """A proposed Fold ``text`` for one candidate whose Map-kept ``claim`` cites ``quote``."""
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=claim, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


MAP_CASES = [
    ("dropped deadline", f"{PLAIN} by Friday.", f"{PLAIN}."),
    ("invented deadline", f"{PLAIN}.", f"{PLAIN} by Friday."),
    ("invented point", f"{PLAIN}.", f"{PLAIN} on Friday."),
    ("dropped window", f"{PLAIN} within 10 business days.", f"{PLAIN}."),
    ("dropped start", f"{PLAIN} after Monday.", f"{PLAIN}."),
    ("moved deadline", "The clerk sends the timesheets from src/payroll.py and the auditor "
     "archives the receipts by Friday.", "The clerk sends the timesheets from src/payroll.py "
     "by Friday."),
]


@pytest.mark.parametrize(("name", "text", "claim"), MAP_CASES, ids=_ids(MAP_CASES))
def test_map_prunes_the_change_and_keeps_the_exact_control(name, text, claim):
    exact, _ = _map(text, text, "src/payroll.py")
    assert exact is not None and exact.claim == text, name
    changed, reasons = _map(text, claim, "src/payroll.py")
    assert changed is None and "support.condition" in reasons, (name, reasons)
    assert _proposed(text, text, text, "src/payroll.py")
    assert not _proposed(claim, text, text, "src/payroll.py"), name


MAP_FAITHFUL = [
    ("sibling restated", "Send the weekly report from src/sales.py to the managers by Friday, "
     "and archive the paper receipts in src/box.py.", "Archive the paper receipts in src/box.py.",
     "src/box.py"),
    ("phrase moved", f"{PLAIN} by Friday.", f"By Friday, {FRONT}.", "src/payroll.py"),
    ("past event", "We merged the parser fix in src/parse.py on Friday.",
     "We merged the parser fix in src/parse.py.", "src/parse.py"),
]


@pytest.mark.parametrize(("name", "text", "claim", "anchor"), MAP_FAITHFUL,
                         ids=_ids(MAP_FAITHFUL))
def test_map_and_fold_keep_faithful_restatements(name, text, claim, anchor):
    kept, reasons = _map(text, claim, anchor)
    assert kept is not None and kept.claim == claim, (name, reasons)
    assert _proposed(claim, claim, text, anchor), name


def test_reading_time_limits_stays_bounded():
    items = " ".join(f"item{i} in src/x{i}.py on Monday and" for i in range(120))
    evidence = f"Send the report from src/sales.py by Friday and file {items} the rest."
    claim = evidence.replace(" by Friday", "")
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0
