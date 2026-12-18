"""A repeated action keeps each count with its own time (synthetic).

"The worker ran 5 times on Monday and ran 3 times on Tuesday" reports two counts of one
action. The action alone cannot tell them apart: only the time a count shares a clause
with does. A restatement keeps each count with its own time ("ran 3 times on Tuesday");
one that lends a count to the other time ("ran 5 times on Tuesday", "restarted once in
July") is refused by the count and time readers, the support check, Map validation, Fold
and the real CLI, in both directions of the swap. "once", "twice" and "thrice" are counts
here, read alike in a statement and in its evidence, so the whole quotation and each
faithful short form keep their support. A count of another verb stays independent, and so
does a count of the same verb on another object.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_time as timing
from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_time import dropped_or_added

# the public reasons of a changed count, a lent time, a value bound to other words or an
# invented one
_REFUSED = {"condition", "value_binding", "subject", "literal"}


def _swaps(name: str, subject: str, first: str, second: str, place: str = "") -> list:
    """Both swaps of "<subject> <verb> <count> <time> and <verb> <count> <time>".

    ``first`` and ``second`` are ``(verb, count, time)``; each row is (evidence, wrong,
    faithful): the faithful one keeps a count with its time, the wrong one lends it.
    """
    (v1, c1, t1), (v2, c2, t2) = first, second
    evidence = f"{subject} {v1} {c1} {t1} and {v2} {c2} {t2}{place}."
    return [
        pytest.param(evidence, f"{subject} {v2} {c1} {t2}{place}.",
                     f"{subject} {v2} {c2} {t2}{place}.", id=f"{name}-second"),
        pytest.param(evidence, f"{subject} {v1} {c2} {t1}{place}.",
                     f"{subject} {v1} {c1} {t1}{place}.", id=f"{name}-first"),
    ]


SWAPPED = [
    *_swaps("numerals", "The worker in src/jobs.py", ("ran", "5 times", "on Monday"),
            ("ran", "3 times", "on Tuesday")),
    *_swaps("twice first", "The cron in src/cron.py", ("fired", "twice", "on Wednesday"),
            ("fired", "4 times", "on Saturday")),
    *_swaps("twice second", "The relay in src/relay.py", ("tripped", "6 times", "on Sunday"),
            ("tripped", "twice", "on Thursday")),
    *_swaps("once and months", "The gateway in src/net.py", ("rebooted", "once", "in April"),
            ("rebooted", "7 times", "in July")),
    *_swaps("once later", "The sensor in src/probe.py", ("failed", "3 times", "on Friday"),
            ("failed", "once", "on Monday")),
    *_swaps("relative days", "The bell in src/bell.py", ("rang", "twice", "yesterday"),
            ("rang", "5 times", "today")),
    *_swaps("spelled numbers", "The pump in src/pump.py",
            ("stalled", "three times", "in January"), ("stalled", "nine times", "in October")),
    *_swaps("periods", "The squad in src/team.py", ("trained", "2 times", "last week"),
            ("trained", "6 times", "this week")),
    *_swaps("thrice", "The alarm in src/alarm.py", ("sounded", "thrice", "on Tuesday"),
            ("sounded", "8 times", "on Saturday")),
    *_swaps("ISO dates", "The nurse in src/care.py", ("visited", "4 times", "on 2026-04-02"),
            ("visited", "twice", "on 2026-04-09")),
    # month words that are also ordinary words or names, dated by "in"/"during"
    *_swaps("ambiguous months", "The router in src/router.py", ("rebooted", "once", "in March"),
            ("rebooted", "6 times", "in May")),
    *_swaps("ambiguous months later", "The fan in src/fan.py", ("halted", "4 times", "in August"),
            ("halted", "9 times", "during June")),
]


def test_a_month_word_dates_a_clause_only_as_a_month():
    """"in May" dates a rule; "in May Lee's folder" or "in June's report" names a thing."""
    dated = "The clerk in src/desk.py must file the invoice in May."
    assert dropped_or_added("The clerk in src/desk.py must file the invoice.", [dated])
    for named in ("The clerk in src/desk.py must file the invoice in May Lee's folder.",
                  "The clerk in src/desk.py must file the invoice in June's report.",
                  "The clerk in src/desk.py may file the invoice in may."):
        assert dropped_or_added(named, [named]) is None, named
        short = named[:named.rindex(" in ")] + "."
        assert dropped_or_added(short, [named]) is None, (short, named)


@pytest.mark.parametrize(("evidence", "wrong", "good"), SWAPPED)
def test_each_count_keeps_its_own_time(evidence, wrong, good):
    assert check_support(evidence, [evidence]), evidence
    assert check_support(good, [evidence]), good
    verdict = check_support(wrong, [evidence])
    assert not verdict and verdict.reason in _REFUSED, (wrong, verdict)


@pytest.mark.parametrize(("evidence", "wrong", "good"), SWAPPED)
def test_the_time_reader_reads_count_words_alike(evidence, wrong, good):
    """A statement's "twice" is the count its evidence reads, never a word of its own."""
    assert dropped_or_added(evidence, [evidence]) is None, evidence
    assert dropped_or_added(good, [evidence]) is None, good


@pytest.mark.parametrize(("evidence", "wrong", "good"), SWAPPED)
def test_the_count_reader_pairs_each_count_with_its_time(evidence, wrong, good):
    cited = lex.analyse(evidence, evidence=True)
    assert not force.shifts(lex.analyse(good), cited), good
    assert not force.shifts(lex.analyse(evidence), cited), evidence
    changed = force.shifts(lex.analyse(wrong), cited)
    assert any(s.kind == "exchange" and s.family == "quantifier" for s in changed), (
        wrong, changed)


INDEPENDENT = [
    # another verb keeps a count of its own on its own day
    ("The job in src/train.py ran twice on Monday and failed 3 times on Friday.",
     "The job in src/train.py failed 3 times on Friday.",
     "The job in src/train.py failed twice on Friday."),
    ("The job in src/train.py ran twice on Monday and failed 3 times on Friday.",
     "The job in src/train.py ran twice on Monday.",
     "The job in src/train.py ran 3 times on Monday."),
    # the same verb on another object, one date shared by the sentence
    ("On Monday the clerk in src/desk.py filed the report twice and filed the invoice 4 "
     "times.", "On Monday the clerk in src/desk.py filed the invoice 4 times.",
     "On Monday the clerk in src/desk.py filed the report 4 times."),
    ("The clerk in src/desk.py filed the report twice on Monday and filed the invoice 4 "
     "times on Monday.", "The clerk in src/desk.py filed the report twice on Monday.",
     "The clerk in src/desk.py filed the invoice twice on Monday."),
]


@pytest.mark.parametrize(("evidence", "good", "wrong"), INDEPENDENT)
def test_a_count_of_another_verb_or_object_stays_its_own(evidence, good, wrong):
    assert check_support(evidence, [evidence]), evidence
    assert check_support(good, [evidence]), good
    verdict = check_support(wrong, [evidence])
    assert not verdict and verdict.reason in _REFUSED, (wrong, verdict)


def test_count_lookups_share_the_sentence_scan():
    sent = lex.analyse("The courier arrived twice on Monday and arrived thrice on Friday.",
                       evidence=True)
    with patch.object(timing, "_merged", wraps=timing._merged) as scans:
        assert timing.times_at(sent, sent.text.index("twice")) == {"day:monday"}
        assert timing.times_at(sent, sent.text.index("thrice")) == {"day:friday"}
        assert scans.call_count <= 1


def test_one_count_over_two_dates_is_one_count():
    """Two dates and a single count: the count is not split or lent to one of them."""
    evidence = "The backup in src/backup.py failed 3 times on Monday and on Friday."
    assert check_support(evidence, [evidence]), evidence
    for wrong in ("The backup in src/backup.py failed twice on Monday and on Friday.",
                  "The backup in src/backup.py failed 4 times on Monday and on Friday."):
        verdict = check_support(wrong, [evidence])
        assert not verdict and verdict.reason in _REFUSED, (wrong, verdict)


def test_a_temporal_once_is_no_count():
    """"Once" opening a clause is a conjunction: it neither counts nor dates a count."""
    evidence = "Once the import finished on Monday, the job in src/jobs.py ran 3 times."
    assert check_support(evidence, [evidence]), evidence
    verdict = check_support("Once the import finished on Monday, the job in src/jobs.py ran "
                            "twice.", [evidence])
    assert not verdict and verdict.reason in _REFUSED, verdict


MAP_FOLD = [
    ("The gateway in src/net.py rebooted once in April and rebooted 7 times in July.",
     "The gateway in src/net.py rebooted once in July.",
     "The gateway in src/net.py rebooted 7 times in July."),
    ("The cron in src/cron.py fired twice on Wednesday and fired 4 times on Saturday.",
     "The cron in src/cron.py fired 4 times on Wednesday.",
     "The cron in src/cron.py fired twice on Wednesday."),
]


@pytest.mark.parametrize(("evidence", "wrong", "good"), MAP_FOLD)
def test_map_and_fold_keep_each_count_with_its_time(evidence, wrong, good):
    anchor = _anchor(evidence)
    for claim in (evidence, good):
        kept, reasons = _map(evidence, claim, anchor)
        assert kept is not None and kept.claim == claim, (claim, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None, (wrong, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), good
    verdict = fold_text_support("ADD_DECISION", wrong, quote)
    assert not verdict and verdict.reason in _REFUSED, (wrong, verdict)
    # A whole Fold proposal: the quotation itself passes, a lent count never does. (A
    # proposal of a short form is also judged by Fold's own decision semantics.)
    assert _proposed(evidence, evidence, anchor), evidence
    assert not _proposed(wrong, evidence, anchor), wrong


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_each_count_with_its_own_time(tmp_path):
    typed = "The gateway in src/net.py rebooted twice in April and rebooted 7 times in July."
    good = "The gateway in src/net.py rebooted 7 times in July."
    wrong = "The gateway in src/net.py rebooted twice in July."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "lent", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
