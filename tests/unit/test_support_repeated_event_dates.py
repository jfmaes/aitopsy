"""A repeated action keeps the date of its own object (synthetic).

"The driver visited the warehouse on Monday and visited the factory on Thursday" reports two
visits of one driver. The second clause leaves its subject out, and both clauses share the
verb, so the subject and the action name both events: only the object or the destination
tells which visit a restatement dates. "The driver visited the factory on Monday" lends the
day of one visit to the other and is refused as ``condition`` by the time reader, the
support check, Map validation, Fold and the real CLI. A noun both objects share ("the bank
account" / "the savings account") tells nothing either. Each visit restated with its own day,
a visit restated without its day, the whole account, a genuine list of objects under one
time, a single dated action and two different actions that share a noun or a place keep
their support.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_time import dropped_or_added


def _pair(evidence: str, first: str, second: str, one: str, two: str
          ) -> list[tuple[str, str, str, str]]:
    """Both swaps of an evidence sentence: (evidence, wrong, faithful) for each object."""
    place = evidence[evidence.rindex(" in "):]
    return [
        (evidence, f"{second} {one}{place}", f"{second} {two}{place}"),
        (evidence, f"{first} {two}{place}", f"{first} {one}{place}"),
    ]


def _rows(name: str, *args: str) -> list:
    wrong_first, wrong_second = _pair(*args)
    return [pytest.param(*wrong_first, id=f"{name}-second"),
            pytest.param(*wrong_second, id=f"{name}-first")]


# (evidence, the first object restated, the second, its day, the other day)
SWAPPED = [
    *_rows("visit", "The driver visited the warehouse on Monday and visited the factory on "
           "Thursday in src/route.py.", "The driver visited the warehouse",
           "The driver visited the factory", "on Monday", "on Thursday"),
    *_rows("approve", "The manager approved the proposal on Monday and approved the budget on "
           "Thursday in src/tasks.py.", "The manager approved the proposal",
           "The manager approved the budget", "on Monday", "on Thursday"),
    *_rows("call", "The teacher called the student on Monday and called the parent on "
           "Thursday in src/tasks.py.", "The teacher called the student",
           "The teacher called the parent", "on Monday", "on Thursday"),
    *_rows("shared object noun", "The office opened the bank account on Monday and opened the "
           "savings account on Thursday in src/tasks.py.", "The office opened the bank account",
           "The office opened the savings account", "on Monday", "on Thursday"),
    *_rows("destination", "The pilot landed at the airport on Monday and landed at the "
           "airfield on Thursday in src/tasks.py.", "The pilot landed at the airport",
           "The pilot landed at the airfield", "on Monday", "on Thursday"),
    *_rows("irregular verb", "The staff paid the landlord on Monday and paid the electrician "
           "on Thursday in src/tasks.py.", "The staff paid the landlord",
           "The staff paid the electrician", "on Monday", "on Thursday"),
    # unseen words: other verbs, nouns, days and time forms
    *_rows("unseen irregular verb", "The dealer sold the van on Tuesday and sold the truck "
           "on Saturday in src/fleet.py.", "The dealer sold the van", "The dealer sold the truck",
           "on Tuesday", "on Saturday"),
    *_rows("unseen shared head", "The bank closed the checking ledger on Wednesday and closed "
           "the loan ledger on Friday in src/bank.py.", "The bank closed the checking ledger",
           "The bank closed the loan ledger", "on Wednesday", "on Friday"),
    *_rows("unseen destination", "The ferry docked at the harbor on Tuesday and docked at the "
           "pier on Sunday in src/port.py.", "The ferry docked at the harbor",
           "The ferry docked at the pier", "on Tuesday", "on Sunday"),
    *_rows("ISO dates", "The nurse visited the clinic on 2026-04-02 and visited the pharmacy "
           "on 2026-04-09 in src/care.py.", "The nurse visited the clinic",
           "The nurse visited the pharmacy", "on 2026-04-02", "on 2026-04-09"),
    *_rows("clock times", "The courier delivered the parcel at 08:00 and delivered the letter "
           "at 17:30 in src/post.py.", "The courier delivered the parcel",
           "The courier delivered the letter", "at 08:00", "at 17:30"),
    *_rows("subject repeated", "The driver visited the warehouse on Monday and the driver "
           "visited the factory on Thursday in src/route.py.", "The driver visited the warehouse",
           "The driver visited the factory", "on Monday", "on Thursday"),
    # two different actions sharing a place or a noun (held before, held still)
    *_rows("different actions, shared place", "The team inspected the office on Monday and "
           "cleaned the office on Friday in src/site.py.", "The team inspected the office",
           "The team cleaned the office", "on Monday", "on Friday"),
]


@pytest.mark.parametrize(("evidence", "wrong", "good"), SWAPPED)
def test_a_repeated_action_keeps_the_date_of_its_own_object(evidence, wrong, good):
    assert check_support(evidence, [evidence]), evidence
    # The time reader refuses the lent day; an earlier check may refuse the rewrite first.
    assert dropped_or_added(wrong, [evidence]) is not None, wrong
    verdict = check_support(wrong, [evidence])
    assert not verdict, (wrong, verdict)
    assert dropped_or_added(good, [evidence]) is None, good
    verdict = check_support(good, [evidence])
    assert verdict, (good, verdict)


def test_the_pure_reader_names_the_lent_day():
    route = ("The driver visited the warehouse on Monday and visited the factory on Thursday "
             "in src/route.py.")
    assert dropped_or_added("The driver visited the factory on Monday in src/route.py.",
                            [route]) == ("added", "Monday")
    assert dropped_or_added("The driver visited the warehouse on Thursday in src/route.py.",
                            [route]) == ("added", "Thursday")
    assert dropped_or_added(route, [route]) is None


# (evidence, statement): faithful restatements keep their support.
KEPT = [
    # a past visit restated without its day, either object
    ("The driver visited the warehouse on Monday and visited the factory on Thursday in "
     "src/route.py.", "The driver visited the factory in src/route.py."),
    ("The driver visited the warehouse on Monday and visited the factory on Thursday in "
     "src/route.py.", "The driver visited the warehouse in src/route.py."),
    ("The ferry docked at the harbor on Tuesday and docked at the pier on Sunday in "
     "src/port.py.", "The ferry docked at the pier in src/port.py."),
    # the whole account
    ("The driver visited the warehouse on Monday and visited the factory on Thursday in "
     "src/route.py.", "The driver visited the warehouse on Monday and visited the factory on "
     "Thursday in src/route.py."),
    # a genuine list of objects under one time
    ("The driver visited the warehouse and the factory on Monday in src/route.py.",
     "The driver visited the factory on Monday in src/route.py."),
    ("Send the report and the invoice in src/send.py by Friday.",
     "Send the invoice in src/send.py by Friday."),
    ("Review the draft and sign the forms in src/forms.py by Friday.",
     "Sign the forms in src/forms.py by Friday."),
    # one dated action
    ("The driver visited the factory on Thursday in src/route.py.",
     "The driver visited the factory on Thursday in src/route.py."),
    ("We merged the fix on Friday in src/fix.py.", "We merged the fix in src/fix.py."),
    # a same-day pair and two different actions
    ("The service restarted and went offline on Monday in src/jobs.py.",
     "The service went offline on Monday in src/jobs.py."),
    ("The flight departed on Monday and arrived on Tuesday in src/travel.py.",
     "The flight arrived on Tuesday in src/travel.py."),
    ("The clerk printed the invoice on Wednesday and mailed it on Saturday in src/mail.py.",
     "The clerk mailed the invoice on Saturday in src/mail.py."),
    # bare objects, which the action already read
    ("The clerk filed invoices on Monday and filed receipts on Tuesday in src/books.py.",
     "The clerk filed invoices on Monday in src/books.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), KEPT)
def test_faithful_restatements_keep_their_support(evidence, claim):
    assert check_support(evidence, [evidence]), evidence
    assert dropped_or_added(claim, [evidence]) is None, claim
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)


# (evidence, statement): a time still binds its own clause.
STILL_REFUSED = [
    # a genuine shared time is not left out of an instruction
    ("Send the report and the invoice in src/send.py by Friday.",
     "Send the invoice in src/send.py."),
    # a day the evidence never gives
    ("The driver visited the warehouse on Monday and visited the factory on Thursday in "
     "src/route.py.", "The driver visited the factory on Friday in src/route.py."),
    # bare objects swapped
    ("The clerk filed invoices on Monday and filed receipts on Tuesday in src/books.py.",
     "The clerk filed invoices on Tuesday in src/books.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), STILL_REFUSED)
def test_a_time_still_binds_its_clause(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict, (claim, verdict)


# -- Map and Fold read the same events --------------------------------------------------------
MAP_FOLD = [SWAPPED[0], SWAPPED[3], SWAPPED[7], SWAPPED[11], SWAPPED[16]]


@pytest.mark.parametrize(("evidence", "wrong", "good"), MAP_FOLD)
def test_map_and_fold_keep_each_object_with_its_date(evidence, wrong, good):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (good, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None and "support.condition" in reasons, (wrong, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), good
    verdict = fold_text_support("ADD_DECISION", wrong, quote)
    assert not verdict and verdict.reason == "condition", (wrong, verdict)
    assert _proposed(good, evidence, anchor), good
    assert not _proposed(wrong, evidence, anchor), wrong


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_each_visit_with_its_own_day(tmp_path):
    typed = ("The driver visited the warehouse on Monday and visited the factory on Thursday "
             "in src/route.py.")
    wrong = "The driver visited the factory on Monday in src/route.py."
    good = "The driver visited the factory on Thursday in src/route.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "lent", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
