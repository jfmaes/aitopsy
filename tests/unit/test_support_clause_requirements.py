"""Every independently stated prerequisite of an action is kept.

Synthetic cases only. "When the server is ready and the queue is empty, send the reports
in src/status.py" needs both descriptions, although neither "ready" nor "empty" is one of
the configured setting states: a restatement that drops either is not supported, in either
order, with the condition before or after the action and with a repeated marker. Two
statements of fact ("the server is ready and the queue is empty") stay citable one by one.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support

ACT = "send the reports in src/status.py"
MARKERS = ["When", "If", "While", "Once", "Provided", "Only when", "Whenever"]
# (first prerequisite, second prerequisite): descriptions alone or next to a state.
PAIRS = [
    ("the server is ready", "the queue is empty"),
    ("the queue is empty", "mirroring is enabled"),
    ("tracing is disabled", "the server is ready"),
    ("the upload port is closed", "the server is ready"),
    ("the server is fully ready", "the old queue is not empty"),
    ("it is ready", "the queue is empty"),
]
PAIR_IDS = ["two descriptions", "description then state", "state then description",
            "qualified state", "adverb and negation", "pronoun"]


def _required(text: str) -> list[states.Reading]:
    return [r for r in states.readings(lex.analyse(text)) if r.required]


@pytest.mark.parametrize("marker", MARKERS)
@pytest.mark.parametrize(("first", "second"), PAIRS, ids=PAIR_IDS)
def test_a_leading_condition_keeps_every_prerequisite(marker, first, second):
    evidence = f"{marker} {first} and {second}, {ACT}."
    assert len(_required(evidence)) == 2, (evidence, states.readings(lex.analyse(evidence)))
    assert check_support(evidence, [evidence]), evidence
    if " not " not in f" {first} {second} ":
        # A negated condition moved in front is judged by the negation scope, not here.
        swapped = f"{marker} {second} and {first}, {ACT}."
        assert check_support(swapped, [evidence]), (swapped, check_support(swapped, [evidence]))
    for part in (first, second):
        dropped = f"{marker} {part}, {ACT}."
        assert not check_support(dropped, [evidence]), (evidence, dropped)


@pytest.mark.parametrize(("first", "second"), PAIRS[:4], ids=PAIR_IDS[:4])
def test_a_trailing_or_unpunctuated_condition_keeps_every_prerequisite(first, second):
    trailing = f"Send the reports in src/status.py when {first} and {second}."
    assert check_support(trailing, [trailing])
    assert check_support(f"When {second} and {first}, {ACT}.", [trailing])
    bare = f"When {first} and {second} {ACT}."
    assert len(_required(bare)) == 2, bare
    for part in (first, second):
        assert not check_support(f"Send the reports in src/status.py when {part}.",
                                 [trailing]), (trailing, part)
        assert not check_support(f"When {part}, {ACT}.", [bare]), (bare, part)


@pytest.mark.parametrize(("first", "second"), PAIRS[:3], ids=PAIR_IDS[:3])
def test_a_repeated_marker_still_joins_the_condition(first, second):
    evidence = f"When {first} and when {second}, {ACT}."
    assert len(_required(evidence)) == 2, (evidence, states.readings(lex.analyse(evidence)))
    assert check_support(evidence, [evidence])
    for part in (first, second):
        assert not check_support(f"When {part}, {ACT}.", [evidence]), (evidence, part)


def test_a_negated_action_keeps_every_prerequisite():
    evidence = f"When the server is ready and the queue is empty, do not {ACT}."
    assert check_support(evidence, [evidence])
    assert not check_support(f"When the server is ready, do not {ACT}.", [evidence])
    assert not check_support(f"When the queue is empty, do not {ACT}.", [evidence])
    assert not check_support(f"When the server is ready and the queue is empty, {ACT}.",
                             [evidence])


def test_a_reversed_description_is_not_a_restatement():
    evidence = f"When the server is ready and the queue is empty, {ACT}."
    assert not check_support(f"When the server is not ready and the queue is empty, {ACT}.",
                             [evidence])


def test_a_description_is_not_read_as_a_coordinated_setting():
    found = states.readings(lex.analyse(f"When the server is ready and tracing is disabled, "
                                        f"{ACT}."))
    assert {r.setting for r in found} == {frozenset({"server"}), frozenset({"trac"})}, found


def test_a_single_described_condition_stays_optional():
    one = f"When the server is ready, {ACT}."
    assert not _required(one)
    assert check_support(one, [one])


FACTS = [
    ("The server is ready and the queue is empty in src/status.py.",
     "The server is ready in src/status.py.", "The queue is empty in src/status.py."),
    ("In src/status.py the server is ready and mirroring is enabled.",
     "In src/status.py the server is ready.", "In src/status.py mirroring is enabled."),
]


@pytest.mark.parametrize(("evidence", "first", "second"), FACTS)
def test_independent_facts_stay_individually_citable(evidence, first, second):
    assert not _required(evidence), evidence
    for part in (first, second):
        assert check_support(part, [evidence]), (evidence, part)


def test_a_separate_observation_after_a_condition_stays_optional():
    kept = f"When the server is ready, {ACT}."
    for evidence in (f"{kept} The queue is empty in src/status.py.",
                     f"{kept[:-1]}; the queue is empty."):
        assert check_support(kept, [evidence]), evidence


def test_the_reading_stays_bounded_on_a_long_condition():
    clause = " and ".join(f"the queue{n} is empty{n}" for n in range(400))
    sent = lex.analyse(f"When {clause}, {ACT}.")
    began = time.perf_counter()
    found = states.readings(sent)
    assert time.perf_counter() - began < 5
    assert all(len(r.setting) <= lex.STATE_MAX_SETTING for r in found)


# -- the real CLI -------------------------------------------------------------------------------
def test_the_cli_refuses_a_dropped_description_and_keeps_the_faithful_order(tmp_path):
    typed = f"When the server is ready and the queue is empty, {ACT}."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    faithful = f"When the queue is empty and the server is ready, {ACT}."
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
    dropped = f"When the server is ready, {ACT}."
    _accepted, bodies = _deliver(tmp_path / "dropped", typed, dropped)
    assert not bodies, bodies
