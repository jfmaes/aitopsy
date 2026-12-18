"""How often an action repeats survives a restatement; a later schedule stays (synthetic).

"Send the approved sales report ... every month" repeats the sending, "Send the approved
sales report ..." does not say that it repeats, and "... on Fridays" names every Friday where
"... on Friday" names one. A rewrite that drops, invents or changes such a recurrence
("every month", "weekly", "each quarter", "every other day", "every 3 days", "twice a week",
"on Fridays", "every morning") says something else, so the shared support check, Map
validation and a proposed Fold text refuse it, while the same schedule in other words
("monthly" for "every month", "every Friday" for "on Fridays", "twice weekly" for "twice a
week") keeps its support. A label ("the weekly report", "the nightly checks"), a path or a
flag ("src/weekly.py", "--daily"), a data rate ("500 MB per month"), a duration ("for a
month"), a deadline ("by the end of the month") and one named day are no recurrence. A
recurrence binds its own clause: a sibling clause may be restated without it, and it is not
lent to another action. Across runs, deterministic Fold reads a later instruction that adds
or removes a schedule as a new version, never as the same statement.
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
from aitopsy.policy.support_time import dropped_or_added, recurrences, time_change

ANCHOR = "src/records.py"
PLAIN = "Send the approved sales report in src/records.py to the regional managers"
FRONT = "send the approved sales report in src/records.py to the regional managers"


def _with(suffix: str) -> str:
    return f"{PLAIN}{suffix}."


def _keys(text: str) -> frozenset[str]:
    return frozenset(key for found in recurrences(text) for key in found.keys)


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


# -- reading a recurrence --------------------------------------------------------------------
SYNONYMS = [
    ("daily", [" daily", " every day", " each day", " once a day", " once per day",
               " once daily", " every 24 hours", " on a daily basis", " every single day"]),
    ("weekly", [" weekly", " every week", " each week", " once a week", " once per week",
                " every 7 days", " at weekly intervals"]),
    ("every two weeks", [" fortnightly", " every fortnight", " every other week",
                         " every second week", " every two weeks", " every 14 days",
                         " once every two weeks"]),
    ("monthly", [" monthly", " every month", " each month", " once a month"]),
    ("quarterly", [" quarterly", " every quarter", " each quarter", " every three months",
                   " every 3 months"]),
    ("yearly", [" annually", " yearly", " every year", " each year", " once a year",
                " every 12 months"]),
    ("hourly", [" hourly", " every hour", " each hour", " once an hour", " every 60 minutes"]),
    ("twice a week", [" twice a week", " twice weekly", " two times a week",
                      " 2 times per week", " twice every week"]),
    ("fridays", [" on Fridays", " every Friday", " each Friday", " weekly on Fridays"]),
    ("nights", [" nightly", " every night", " each night"]),
    ("two days", [" on Mondays and Thursdays", " every Monday and Thursday",
                  " every Monday and every Thursday"]),
]


@pytest.mark.parametrize(("name", "forms"), SYNONYMS, ids=_ids(SYNONYMS))
def test_one_schedule_in_other_words_reads_alike(name, forms):
    found = {_keys(_with(form)) for form in forms}
    assert len(found) == 1 and next(iter(found)), (name, found)


DIFFERENT = [" daily", " every other day", " twice a day", " nightly", " every morning",
             " weekly", " twice a week", " fortnightly", " biweekly", " on Fridays",
             " on Mondays", " every other Friday", " monthly", " quarterly", " annually",
             " every few days", " every 3 days", " every weekday", " on weekends", " hourly",
             " every minute", " every Monday and Thursday"]


def test_other_schedules_read_apart():
    found = [_keys(_with(suffix)) for suffix in DIFFERENT]
    assert all(found), [s for s, keys in zip(DIFFERENT, found, strict=True) if not keys]
    assert len(set(found)) == len(found)


@pytest.mark.parametrize("text", [
    # labels and named things
    "Send the weekly report from src/sales.py.",
    "File this weekly report.",
    "Run the nightly checks in src/checks.py.",
    "Send weekly reports to the managers.",
    "Send daily and weekly reports to the board.",
    "Attend the daily standup in the main office.",
    "Meet the monthly deadline for the tax form.",
    "Restore Friday's backup from src/backup.py.",
    "Close each day's orders in src/orders.py.",
    "Use the 'weekly' policy for the export.",
    'Use the "weekly" policy for the export.',
    "Send weekly user reports to the managers.",
    # a value of a setting
    "Set the retention policy to weekly in ops/backup.sh.",
    "Change the cadence from weekly to monthly.",
    "Keep the cadence: weekly.",
    # paths, flags and identifiers
    "Run src/weekly.py on the archive.",
    "Pass --daily to tools/cron.py.",
    "The daily_job in jobs/monthly.py reads every_day.",
    # data rates, durations, positions and counts of days
    "Keep uploads in src/up.py under 500 MB per month.",
    "The plan allows 10 GB/month.",
    "The gateway allows 100 requests per minute.",
    "Keep the logs for a month.",
    "Pause the import for a week.",
    "The audit closed a month later.",
    "Plan the next two weeks.",
    "Close the books in the last week of the quarter.",
    "Wait a day before retrying the upload.",
    "Charge 5 EUR for every day of delay.",
    "Book three Fridays in March for the workshop.",
    "Answer supplier queries within 5 weekdays.",
    # deadlines and one named day
    "Send it by the end of the month.",
    "Submit the form by month-end.",
    "Send the report by Friday.",
    "Meet the Friday deadline.",
    "Send the report on Friday.",
    # counts of no rate and "every" before no unit of time
    "Retry the upload once.",
    "Publish the summary once a reviewer signs it.",
    "Publish it once a second reviewer signs it.",
    "Run the tests twice.",
    "Notify every vendor about the change.",
    "Rerun the job every time the build fails.",
])
def test_labels_paths_rates_durations_and_deadlines_are_no_recurrence(text):
    assert recurrences(text) == (), recurrences(text)


def test_a_recurrence_names_its_words_and_place():
    (found,) = recurrences("Every other Friday, back up src/db.py.")
    assert found.text == "Every other Friday" and found.start == 0
    (found,) = recurrences(_with(" on Mondays and Thursdays"))
    assert found.text == "Mondays and Thursdays"
    assert {"day:monday", "day:thursday"} <= found.keys
    # a quoted instruction keeps its schedule; only a word quoted on its own is a name
    (found,) = recurrences('The user said: "Send the report weekly".')
    assert found.text == "weekly"
    (found,) = recurrences("Reconcile the ledger every 10 business days.")
    assert found.text == "every 10 business days"


# -- the support check ---------------------------------------------------------------------
# (name, evidence suffix): the statement leaves the evidence's recurrence out.
DROPPED = [
    ("every month", " every month"),
    ("monthly", " monthly"),
    ("daily", " daily"),
    ("weekly", " weekly"),
    ("annually", " annually"),
    ("each quarter", " each quarter"),
    ("every minute", " every minute"),
    ("every other day", " every other day"),
    ("every 3 days", " every 3 days"),
    ("twice a week", " twice a week"),
    ("on Fridays", " on Fridays"),
    ("every morning", " every morning"),
    ("on a weekly basis", " on a weekly basis"),
]


@pytest.mark.parametrize(("name", "suffix"), DROPPED, ids=_ids(DROPPED))
def test_a_dropped_recurrence_is_refused(name, suffix):
    evidence, claim = _with(suffix), _with("")
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


def test_a_recurrence_opening_the_sentence_is_not_dropped_either():
    verdict = check_support(_with(""), [f"Every month, {FRONT}."])
    assert not verdict and verdict.reason == "condition", verdict
    assert check_support(_with(" every month"), [f"Every month, {FRONT}."])


def test_a_past_habit_cannot_be_restated_as_a_single_event():
    evidence = "We sent the report from src/sales.py to the managers every month."
    claim = "We sent the report from src/sales.py to the managers."
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition"
    for previous in (evidence, claim):
        rows = [{"claim": previous, "quote": evidence}]
        assert not fold_text_support("ADD_DECISION", claim, rows)
        assert fold_text_support("ADD_DECISION", evidence, rows)


# (name, statement suffix, reason): the statement invents a recurrence; a number of units or
# a count stays the literal check's to refuse.
ADDED = [
    ("every month", " every month", "condition"),
    ("monthly", " monthly", "condition"),
    ("daily", " daily", "condition"),
    ("weekly", " weekly", "condition"),
    ("annually", " annually", "condition"),
    ("each quarter", " each quarter", "condition"),
    ("every minute", " every minute", "condition"),
    ("every other day", " every other day", "condition"),
    ("on Fridays", " on Fridays", "condition"),
    ("every morning", " every morning", "condition"),
    ("fortnightly", " fortnightly", "condition"),
    ("biweekly", " biweekly", "condition"),
    ("every 3 days", " every 3 days", "literal"),
    ("twice a week", " twice a week", "literal"),
]


@pytest.mark.parametrize(("name", "suffix", "reason"), ADDED, ids=_ids(ADDED))
def test_an_invented_recurrence_is_refused(name, suffix, reason):
    evidence, claim = _with(""), _with(suffix)
    assert check_support(claim, [claim]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# (name, evidence suffix, statement suffix): another schedule in the recurrence's place.
CHANGED = [
    ("every Friday to one Friday", " on Fridays", " on Friday"),
    ("one Friday to every Friday", " on Friday", " on Fridays"),
    ("twice a week to weekly", " twice a week", " weekly"),
    ("every other day to every day", " every other day", " every day"),
    ("every day to every other day", " every day", " every other day"),
    ("daily to nightly", " daily", " nightly"),
    ("every Friday to every other Friday", " every Friday", " every other Friday"),
    ("weekly to fortnightly", " weekly", " fortnightly"),
    ("each month to one month", " by the end of each month", " by the end of the month"),
    ("two days to one", " every Monday and Thursday", " every Monday"),
]


@pytest.mark.parametrize(("name", "old", "new"), CHANGED, ids=_ids(CHANGED))
def test_a_changed_recurrence_is_refused(name, old, new):
    evidence, claim = _with(old), _with(new)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("condition", "subject"), (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# (name, evidence, statement): faithful restatements and other uses of the same words.
FAITHFUL = [
    ("monthly for every month", _with(" every month"), _with(" monthly")),
    ("every month for monthly", _with(" monthly"), _with(" every month")),
    ("each month for monthly", _with(" monthly"), _with(" each month")),
    ("monthly for once a month", _with(" once a month"), _with(" monthly")),
    ("weekly for once a week", _with(" once a week"), _with(" weekly")),
    ("fortnightly for every two weeks", _with(" every two weeks"), _with(" fortnightly")),
    ("every other week for fortnightly", _with(" fortnightly"), _with(" every other week")),
    ("yearly for each year", _with(" each year"), _with(" yearly")),
    ("weekly on a weekly basis", _with(" on a weekly basis"), _with(" weekly")),
    ("monthly for each month", _with(" each month"), _with(" monthly")),
    ("quarterly for every quarter", _with(" every quarter"), _with(" quarterly")),
    ("daily for once a day", _with(" once a day"), _with(" daily")),
    ("twice weekly for twice a week", _with(" twice a week"), _with(" twice weekly")),
    ("twice every week for twice a week", _with(" twice a week"), _with(" twice every week")),
    ("every Friday for on Fridays", _with(" on Fridays"), _with(" every Friday")),
    ("on Fridays for each Friday", _with(" each Friday"), _with(" on Fridays")),
    ("every night for nightly", _with(" nightly"), _with(" every night")),
    ("recurrence moved to the front", _with(" every month"), f"Every month, {FRONT}."),
    ("recurrence moved to the end", f"Weekly, {FRONT}.", _with(" weekly")),
    ("a rate denominator restated with every", "Upload at most 500 MB of logs from "
     "src/up.py per month.", "Upload at most 500 MB of logs from src/up.py every month."),
    ("sibling restated without the other recurrence", "Send the weekly report from "
     "src/sales.py to the managers, and archive the paper receipts in src/box.py every month.",
     "Send the weekly report from src/sales.py to the managers."),
    ("sibling restated with its own recurrence", "Send the weekly report from src/sales.py "
     "to the managers, and archive the paper receipts in src/box.py every month.",
     "Archive the paper receipts in src/box.py every month."),
    ("a recurrence after two objects", "Send the report from src/sales.py and the invoice "
     "every month.", "Send the report from src/sales.py every month."),
    ("member of a negated list", "Never deploy src/cache.py on Fridays or weekends.",
     "Never deploy src/cache.py on Fridays."),
    ("one day for every such day under a negation", "Never deploy src/cache.py on Fridays.",
     "Never deploy src/cache.py on Friday."),
    ("every such day for one day under a negation", "Never deploy src/cache.py on Friday.",
     "Never deploy src/cache.py on Fridays."),
    ("a label kept with a moved day", "Send the weekly report from src/sales.py to the "
     "managers on Friday.", "On Friday, send the weekly report from src/sales.py to the "
     "managers."),
    ("a past habit", "We sent the report from src/sales.py to the managers every month.",
     "Every month, we sent the report from src/sales.py to the managers."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=_ids(FAITHFUL))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# (name, evidence, statement): a recurrence of another action is not lent to this one.
MOVED = [
    ("sibling clause", "Send the weekly report from src/sales.py to the managers, and "
     "archive the paper receipts in src/box.py every month.",
     "Send the weekly report from src/sales.py to the managers every month."),
    ("sibling clause without a comma", "Send the weekly report from src/sales.py to the "
     "managers and archive the paper receipts in src/box.py weekly.",
     "Send the weekly report from src/sales.py to the managers weekly."),
    ("another sentence", "Send the report from src/sales.py to the managers. The audit in "
     "src/audit.py runs every month.",
     "Send the report from src/sales.py to the managers every month."),
    ("a label is no schedule", "Send the weekly report from src/sales.py to the managers.",
     "Send the report from src/sales.py to the managers weekly."),
    ("a schedule is no label", "Send the report from src/sales.py to the managers weekly.",
     "Send the weekly report from src/sales.py to the managers."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), MOVED, ids=_ids(MOVED))
def test_a_recurrence_of_another_action_or_a_label_is_not_lent(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("condition", "subject"), (name, verdict)


# (evidence, statement, supported): household and office sentences.
EVERYDAY = [
    ("Water the tomato plants in the greenhouse every other day.",
     "Water the tomato plants in the greenhouse every day.", False),
    ("Water the tomato plants in the greenhouse every other day.",
     "Water the tomato plants in the greenhouse.", False),
    ("Feed the cat twice a day.", "Feed the cat daily.", False),
    ("Feed the cat twice a day.", "Feed the cat twice daily.", True),
    ("Visit grandma at the care home on Sundays.",
     "Visit grandma at the care home on Sunday.", False),
    ("Visit grandma at the care home on Sundays.",
     "Visit grandma at the care home every Sunday.", True),
    ("Pay the rent to the landlord on the first Monday of every month.",
     "Pay the rent to the landlord on the first Monday of the month.", False),
    ("Change the bed linen in the guest room each week.",
     "Change the bed linen in the guest room weekly.", True),
    ("Take the recycling bins to the curb every Tuesday evening.",
     "Take the recycling bins to the curb on Tuesday evening.", False),
    ("Renew the parking permit at the town hall annually.",
     "Renew the parking permit at the town hall.", False),
    ("Renew the parking permit at the town hall.",
     "Renew the parking permit at the town hall every year.", False),
    ("The cleaner mops the clinic corridors nightly.",
     "Every night the cleaner mops the clinic corridors.", True),
]


@pytest.mark.parametrize(("evidence", "claim", "supported"), EVERYDAY)
def test_everyday_schedules(evidence, claim, supported):
    assert check_support(evidence, [evidence])
    verdict = check_support(claim, [evidence])
    assert bool(verdict) is supported, verdict
    if not supported:
        assert verdict.reason == "condition", verdict


def test_the_pure_reader_names_the_dropped_or_invented_recurrence():
    assert dropped_or_added(_with(""), [_with(" every month")]) == ("dropped", "every month")
    assert dropped_or_added(_with(" weekly"), [_with("")]) == ("added", "weekly")
    assert dropped_or_added(_with(" on Friday"), [_with(" on Fridays")]) == (
        "dropped", "Fridays")
    assert dropped_or_added(_with(" on Fridays"), [_with(" on Friday")]) == ("added", "Fridays")
    assert dropped_or_added(_with(" every Friday"), [_with(" on Fridays")]) is None
    assert dropped_or_added(_with(" monthly"), [_with(" every month")]) is None


# -- Map validation and a proposed Fold text -------------------------------------------------
def _map(text: str, claim: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [ANCHOR])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, quote: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=quote, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([ANCHOR]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


MAP_CASES = [
    ("dropped", _with(" every month"), _with("")),
    ("invented", _with(""), _with(" weekly")),
    ("one day for every one", _with(" on Fridays"), _with(" on Friday")),
    ("every day for every other day", _with(" every other day"), _with(" every day")),
    ("weekly for twice a week", _with(" twice a week"), _with(" weekly")),
]


@pytest.mark.parametrize(("name", "text", "claim"), MAP_CASES, ids=_ids(MAP_CASES))
def test_map_prunes_the_change_and_keeps_the_exact_control(name, text, claim):
    exact, _ = _map(text, text)
    assert exact is not None and exact.claim == text, name
    changed, reasons = _map(text, claim)
    assert changed is None and "support.condition" in reasons, (name, reasons)
    assert _proposed(text, text), name
    assert not _proposed(claim, text), name


@pytest.mark.parametrize("claim", [_with(" monthly"), f"Every month, {FRONT}."])
def test_map_keeps_a_faithful_schedule(claim):
    kept, reasons = _map(_with(" every month"), claim)
    assert kept is not None and kept.claim == claim, reasons


def test_a_fold_text_is_held_to_the_schedule_of_its_quote():
    quote = _with(" every night")
    current = [{"claim": quote, "quote": quote}]
    assert fold_text_support("ADD_DECISION", quote, current)
    verdict = fold_text_support("ADD_DECISION", _with(""), current)
    assert not verdict and verdict.reason == "condition", verdict
    # A claim an earlier build admitted without its quote's schedule, or with one its quote
    # lacks, neither excuses the dropped schedule nor lends the invented one.
    for claim, kept, changed in [(_with(""), quote, _with("")),
                                 (_with(" weekly"), _with(""), _with(" weekly")),
                                 (_with(""), _with(" by Friday"), _with(""))]:
        rows = [{"claim": claim, "quote": kept}]
        assert fold_text_support("ADD_DECISION", kept, rows), (claim, kept)
        verdict = fold_text_support("ADD_DECISION", changed, rows)
        assert not verdict and verdict.reason == "condition", (claim, kept, verdict)


# -- the deterministic Fold across runs ------------------------------------------------------
@pytest.mark.parametrize("suffix", [
    " daily", " weekly", " monthly", " hourly", " annually", " yearly", " nightly",
    " fortnightly", " quarterly", " every month", " twice a week",
])
def test_fold_keeps_a_later_schedule_as_a_new_version(suffix):
    plain, recurring = signature(_with("")), signature(_with(suffix))
    assert relation(plain, recurring) is Relation.UPDATE
    assert relation(recurring, plain) is Relation.UPDATE


def test_fold_reads_every_friday_after_one_friday_as_a_new_version():
    one, every = signature(_with(" on Friday")), signature(_with(" on Fridays"))
    assert relation(one, every) is Relation.UPDATE
    assert relation(every, one) is Relation.UPDATE


@pytest.mark.parametrize(("first", "second"), [
    (" every other day", " every day"), ("", " every morning"), (" weekly", " monthly"),
    (" twice a week", " weekly"), (" daily", " nightly"), (" every Friday", " every other Friday"),
    (" on Fridays", " on Mondays"), ("", " on a weekly basis"), ("", " each quarter"),
    (" every Monday and Thursday", " every Monday"), ("", " every Friday"),
])
def test_fold_never_reads_a_changed_schedule_as_the_same_statement(first, second):
    a, b = signature(_with(first)), signature(_with(second))
    assert relation(a, b) is not Relation.SAME
    assert relation(b, a) is not Relation.SAME


@pytest.mark.parametrize(("first", "second"), [
    (_with(" on Fridays"), _with(" every Friday")),
    (_with(" every month"), f"Every month, {FRONT}."),
    (_with(" monthly"), _with(" every month")),
    (_with(" twice a week"), _with(" twice weekly")),
    ("Send the weekly report from src/sales.py.", "Send the weekly report from src/sales.py."),
    ("Run the nightly checks.", "Run the nightly checks in src/friday.py."),
    ("Keep uploads in src/up.py under 500 MB per month.",
     "Keep uploads in src/up.py under 500 MB."),
    ("Throttle exports in src/cache.py to 40 batches per hour.",
     "Throttle exports in src/cache.py to 40 batches every hour."),
])
def test_one_schedule_or_none_is_no_time_change(first, second):
    assert time_change(first, second) is None
    assert time_change(second, first) is None


@pytest.mark.parametrize(("first", "second"), [
    ("Send the weekly report from src/sales.py to the managers.",
     "Send the monthly report from src/sales.py to the managers."),
    ("Run the nightly checks in src/checks.py.", "Run the weekly checks in src/checks.py."),
    ("Rotate the keys in src/keys.py every Friday.",
     "Archive the logs in src/keys.py every Friday."),
])
def test_fold_keeps_distinct_subjects_and_activities_apart(first, second):
    assert relation(signature(first), signature(second)) is Relation.DISTINCT
    assert relation(signature(second), signature(first)) is Relation.DISTINCT


def test_fold_keeps_restated_schedules_together():
    for first, second in [(_with(" on Fridays"), _with(" every Friday")),
                          ("Send the weekly report from src/sales.py.",
                           "Send the weekly report from src/sales.py.")]:
        assert relation(signature(first), signature(second)) is Relation.SAME
        assert relation(signature(second), signature(first)) is Relation.SAME


def test_a_schedule_change_reads_both_directions_alike():
    pairs = [(_with(""), _with(" weekly")), (_with(" on Friday"), _with(" on Fridays")),
             (_with(" every Friday"), _with(" every other Friday")),
             (_with(" on Fridays"), _with(" every Friday"))]
    for first, second in pairs:
        assert time_change(first, second) == time_change(second, first)
    assert [time_change(*pair) for pair in pairs] == ["added", "added", "replaced", None]


def test_reading_recurrences_stays_bounded():
    items = " ".join(f"item{i} in src/x{i}.py every Monday and" for i in range(120))
    evidence = f"Send the report from src/sales.py every month and file {items} the rest weekly."
    claim = evidence.replace(" every month", "")
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        assert relation(signature(claim), signature(evidence)) is not Relation.SAME
    long_text = " ".join(["Rotate the keys every other Friday and back up src/db.py weekly."]
                         * 2000)
    assert len(recurrences(long_text)) == 4000
    assert time.perf_counter() - start < 5.0
