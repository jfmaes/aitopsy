"""A date inside a subject's description dates that description, not the main action (synthetic).

In "The draft the editor approved on Thursday went live on Friday" the editor approved the
draft on Thursday and the draft went live on Friday. The boundary between the description
and the main clause is shared by every reader
(:func:`aitopsy.policy.support_predicates.subject_gap`, read by
:func:`aitopsy.policy.support_main_clause.subject_span` and the time reader). It must hold
when the main verb is a common verb the tokenizer reads as a function word ("went", "ran"),
when it is a form of "be" with an adjective or a participle ("was ready", "was published",
"will be online"), and when the description is a reduced passive without "that" and "was"
("The draft prepared on Thursday"). A rewrite that lends the description's date to the main
action is refused; leaving the description out keeps the main date; the description
restated alone keeps its own date and never borrows the main one. A genuine main time
stays mandatory. Ordinary sentences with one action, two joined actions, nouns written
like verbs and two objects open no boundary.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as main
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, the description's date lent to the main verb, the faithful main clause) --
EVENTS = [
    ("finite function verb", "The draft the editor approved on Thursday went live on Friday "
     "in src/news.py.", "The draft went live on Thursday in src/news.py.",
     "The draft went live on Friday in src/news.py."),
    ("function verb in the description", "The job the operator ran on Monday failed on "
     "Thursday in src/jobs.py.", "The job failed on Monday in src/jobs.py.",
     "The job failed on Thursday in src/jobs.py."),
    ("function verb in both", "The batch the clerk ran on Monday ran again on Wednesday in "
     "src/batch.py.", "The batch ran again on Monday in src/batch.py.",
     "The batch ran again on Wednesday in src/batch.py."),
    ("pronoun subject, function main verb", "The migration we planned on Saturday ran on "
     "Tuesday in src/db.py.", "The migration ran on Saturday in src/db.py.",
     "The migration ran on Tuesday in src/db.py."),
    ("reduced passive, passive main verb", "The draft prepared on Thursday was published on "
     "Friday in src/news.py.", "The draft was published on Thursday in src/news.py.",
     "The draft was published on Friday in src/news.py."),
    ("reduced passive, past main verb", "The package received on Tuesday shipped on Friday in "
     "src/post.py.", "The package shipped on Tuesday in src/post.py.",
     "The package shipped on Friday in src/post.py."),
    ("reduced passive, function main verb", "The relay restarted on Monday went offline on "
     "Tuesday in src/power.py.", "The relay went offline on Monday in src/power.py.",
     "The relay went offline on Tuesday in src/power.py."),
    ("be with an adjective", "The page we updated on Sunday was online on Wednesday in "
     "src/web.py.", "The page was online on Sunday in src/web.py.",
     "The page was online on Wednesday in src/web.py."),
    ("be with an adjective after a noun subject", "The draft the team submitted on Monday was "
     "ready on Friday in src/news.py.", "The draft was ready on Monday in src/news.py.",
     "The draft was ready on Friday in src/news.py."),
    ("that and be", "The application that we tested on Monday was ready on Friday in "
     "src/ui.py.", "The application was ready on Monday in src/ui.py.",
     "The application was ready on Friday in src/ui.py."),
    ("that and a function verb", "The job that the team scheduled on Monday ran on Wednesday "
     "in src/jobs.py.", "The job ran on Monday in src/jobs.py.",
     "The job ran on Wednesday in src/jobs.py."),
    ("ISO dates, reduced passive", "The release approved on 2026-04-07 shipped on 2026-04-14 "
     "in src/build.py.", "The release shipped on 2026-04-07 in src/build.py.",
     "The release shipped on 2026-04-14 in src/build.py."),
    ("clock times, reduced passive", "The update scheduled at 08:30 ran at 17:15 in "
     "src/calendar.py.", "The update ran at 08:30 in src/calendar.py.",
     "The update ran at 17:15 in src/calendar.py."),
    ("leading place", "In src/board.py, the story we approved on Monday went live on Saturday.",
     "In src/board.py, the story went live on Monday.",
     "In src/board.py, the story went live on Saturday."),
    ("modal and be", "The report the auditor signed on Monday will be online on Friday in "
     "src/report.py.", "The report will be online on Monday in src/report.py.",
     "The report will be online on Friday in src/report.py."),
    ("adverb in the main group", "The patch the lead approved on Monday never went live on "
     "Friday in src/patch.py.", "The patch never went live on Monday in src/patch.py.",
     "The patch never went live on Friday in src/patch.py."),
    ("negated be", "The ledger the clerk closed on Monday was not ready on Friday in "
     "src/ledger.py.", "The ledger was not ready on Monday in src/ledger.py.",
     "The ledger was not ready on Friday in src/ledger.py."),
    # the boundary that already held keeps holding
    ("plain past main verb", "The file the editor reviewed on Monday expired on Tuesday in "
     "src/file.py.", "The file expired on Monday in src/file.py.",
     "The file expired on Tuesday in src/file.py."),
]


def _params(rows: list[tuple]) -> list:
    return [pytest.param(*row, id=row[0]) for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"), _params(EVENTS))
def test_a_description_date_is_not_lent_to_the_main_action(name, evidence, wrong, good):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(wrong, [evidence])
    assert not verdict, (name, verdict)
    verdict = check_support(good, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"),
                         _params([EVENTS[0], EVENTS[4], EVENTS[7]]))
def test_map_and_fold_read_the_same_boundary(name, evidence, wrong, good):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (name, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None, (name, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), name
    assert not fold_text_support("ADD_DECISION", wrong, quote), name
    assert _proposed(good, evidence, anchor), name
    assert not _proposed(wrong, evidence, anchor), name


# -- the boundary itself ----------------------------------------------------------------------
@pytest.mark.parametrize(("evidence", "described"), [
    ("The draft the editor approved on Thursday went live on Friday in src/news.py.",
     "the editor approved on Thursday"),
    ("The job the operator ran on Monday failed on Thursday in src/jobs.py.",
     "the operator ran on Monday"),
    ("The draft prepared on Thursday was published on Friday in src/news.py.",
     "prepared on Thursday"),
    ("The package received on Tuesday shipped on Friday in src/post.py.",
     "received on Tuesday"),
    ("The page we updated on Sunday was online on Wednesday in src/web.py.",
     "we updated on Sunday"),
    ("The application that we tested on Monday was ready on Friday in src/ui.py.",
     "that we tested on Monday"),
    ("The report the auditor signed on Monday has been ready since Friday.",
     "the auditor signed on Monday"),
    ("In src/board.py, the story we approved on Monday went live on Saturday.",
     "we approved on Monday"),
])
def test_subject_span_closes_before_the_main_group(evidence, described):
    span = main.subject_span(lex.analyse(evidence, evidence=True))
    assert span is not None and evidence[span[0]:span[1]] == described, span


@pytest.mark.parametrize("evidence", [
    # one action, two joined actions of one subject, no main verb after the description
    "The service restarted on Monday in src/power.py.",
    "The service restarted on Monday and went offline on Tuesday in src/power.py.",
    "The draft the editor approved on Thursday.",
    "The package received on Tuesday in src/post.py.",
    # nouns written like verbs, a past participle before the noun, a time after the subject
    "The release notes went live on Friday in src/news.py.",
    "The fixed release shipped on Friday in src/build.py.",
    "The draft was ready on Friday in src/news.py.",
    "The job runs went live on Friday in src/jobs.py.",
    # an object after the past form makes it the main verb
    "The team restarted the relay on Monday in src/power.py.",
    "The operator ran the job on Monday in src/jobs.py.",
    # two objects and a description with an object of its own
    "The clerk gave the nurse the signed form on Monday in src/forms.py.",
    "The nurse the clerk gave the form signed it in src/forms.py.",
    # a passive agent is no reduced description this reader opens
    "The clerk sends the auditor reports approved by the manager.",
])
def test_no_boundary_where_there_is_none(evidence):
    sent = lex.analyse(evidence, evidence=True)
    assert preds.subject_gap(sent) is None, evidence
    assert main.subject_span(sent) is None, evidence


# -- both actions keep their own dates ---------------------------------------------------------
@pytest.mark.parametrize(("evidence", "inner", "borrowed"), [
    ("The draft the editor approved on Thursday went live on Friday in src/news.py.",
     "The editor approved the draft on Thursday.", "The editor approved the draft on Friday."),
    ("The package received on Tuesday shipped on Friday in src/post.py.",
     "The package was received on Tuesday.", "The package was received on Friday."),
    ("The page we updated on Sunday was online on Wednesday in src/web.py.",
     "We updated the page on Sunday.", "We updated the page on Wednesday."),
])
def test_the_description_alone_keeps_its_own_date(evidence, inner, borrowed):
    assert check_support(inner, [evidence]), inner
    assert not check_support(borrowed, [evidence]), borrowed


# A past account may leave the plain date of its event out (as "The draft went live on
# Friday" -> "The draft went live" already may); a deadline or a coming time may not.
@pytest.mark.parametrize(("evidence", "kept", "dropped"), [
    ("The draft the editor approved on Thursday must go live by Friday in src/news.py.",
     "The draft must go live by Friday in src/news.py.", "The draft must go live in "
     "src/news.py."),
    ("The draft prepared on Thursday must be published by Friday in src/news.py.",
     "The draft must be published by Friday in src/news.py.", "The draft must be published "
     "in src/news.py."),
    ("The page we updated on Sunday will be online by Wednesday in src/web.py.",
     "The page will be online by Wednesday in src/web.py.", "The page will be online in "
     "src/web.py."),
    ("The job the operator ran on Monday must run again by Friday in src/jobs.py.",
     "The job must run again by Friday in src/jobs.py.", "The job must run again in "
     "src/jobs.py."),
])
def test_a_main_time_stays_mandatory_beside_a_description(evidence, kept, dropped):
    assert check_support(evidence, [evidence]), evidence
    assert check_support(kept, [evidence]), kept
    verdict = check_support(dropped, [evidence])
    assert not verdict and verdict.reason == "condition", (dropped, verdict)


@pytest.mark.parametrize(("evidence", "good"), [
    # the same day for both actions
    ("The draft the editor approved on Friday went live on Friday in src/news.py.",
     "The draft went live on Friday in src/news.py."),
    ("The package received on Friday shipped on Friday in src/post.py.",
     "The package shipped on Friday in src/post.py."),
    # the main time without a dated description
    ("The draft the editor approved went live on Friday in src/news.py.",
     "The draft went live on Friday in src/news.py."),
])
def test_simultaneous_and_undated_descriptions_keep_the_main_date(evidence, good):
    assert check_support(evidence, [evidence]), evidence
    assert check_support(good, [evidence]), good


@pytest.mark.parametrize(("evidence", "kept", "refused"), [
    # two joined actions are independent events, each with its own date
    ("The service restarted on Monday and crashed on Tuesday in src/power.py.",
     "The service crashed on Tuesday in src/power.py.",
     "The service crashed on Monday in src/power.py."),
    # one plain action keeps its one date
    ("The operator ran the job on Monday in src/jobs.py.",
     "The operator ran the job on Monday in src/jobs.py.",
     "The operator ran the job on Friday in src/jobs.py."),
])
def test_ordinary_controls_keep_their_reading(evidence, kept, refused):
    assert check_support(kept, [evidence]), kept
    assert not check_support(refused, [evidence]), refused


def test_the_boundary_reading_stays_bounded():
    nouns = " ".join(f"module{n}" for n in range(30))
    evidence = (f"The {nouns} the operator ran on Tuesday was ready on Saturday in src/x.py. "
                "The draft prepared on Monday went live on Friday in src/news.py.")
    start = time.perf_counter()
    for n in range(40):
        sent = lex.analyse(evidence.replace("Tuesday", f"day {n}"), evidence=True)
        main.subject_span(sent)
        preds.predicates(sent)
    check_support("The draft went live on Monday in src/news.py.", [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the exact text and the faithful main clause are delivered, never the lent date
DELIVERED = [EVENTS[0], EVENTS[5], EVENTS[8]]


@pytest.mark.parametrize(("name", "typed", "wrong", "good"), _params(DELIVERED))
def test_the_cli_delivers_the_true_date_and_never_the_lent_one(tmp_path, name, typed, wrong,
                                                              good):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "lent", typed, wrong)
    assert not any(wrong in body for body in bodies), (name, accepted, bodies)
