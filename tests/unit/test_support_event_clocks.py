"""An event and the description of its subject can have different clock times."""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

EVENTS = [
    ("The permit we got on Monday expired on Friday in src/permit.py.",
     "The permit expired on {} in src/permit.py.", "Monday", "Friday"),
    ("The check done on Wednesday was recorded on Thursday in src/audit.py.",
     "The check was recorded on {} in src/audit.py.", "Wednesday", "Thursday"),
    ("The copy the publisher made at 11:20 arrived at 12:45 in src/copy.py.",
     "The copy arrived at {} in src/copy.py.", "11:20", "12:45"),
    ("The event created at 07:30 began at 09:00 in src/schedule.py.",
     "The event began at {} in src/schedule.py.", "07:30", "09:00"),
    ("The job the planner scheduled at 09:00 failed at 11:00 in src/team.py.",
     "The job failed at {} in src/team.py.", "09:00", "11:00"),
    ("The bulletin that we printed at 21:30 went live at 06:45 in src/site.py.",
     "The bulletin went live at {} in src/site.py.", "21:30", "06:45"),
]


@pytest.mark.parametrize(("evidence", "sentence", "earlier", "actual"), EVENTS)
def test_the_reported_event_keeps_its_time(evidence, sentence, earlier, actual):
    assert check_support(evidence, [evidence])
    anchor = _anchor(evidence)
    assert _proposed(evidence, evidence, anchor)
    for clock, correct in ((earlier, False), (actual, True)):
        text = sentence.format(clock)
        assert check_support(text, [evidence]).supported is correct
        mapped, _ = _map(evidence, text, anchor)
        assert (mapped is not None) is correct
        quote = [{"claim": evidence, "quote": evidence}]
        assert bool(fold_text_support("ADD_DECISION", text, quote)) is correct
        # A proposed Fold rewrite of an existing two-clock claim must retain
        # both values. Map can select the main event from the longer quote.
        assert _proposed(text, evidence, anchor) is (correct and ":" not in earlier)
        if mapped is not None:
            assert _proposed(text, mapped.claim, anchor)


@pytest.mark.parametrize(("evidence", "sentence", "earlier", "actual"), EVENTS[:2] + EVENTS[3:4])
def test_the_reader_reopens_the_correct_time(tmp_path, evidence, sentence, earlier, actual):
    wrong = sentence.format(earlier)
    good = sentence.format(actual)
    for label, claim in (("bad", wrong), ("good", good), ("exact", evidence)):
        accepted, bodies = _deliver(tmp_path / label, evidence, claim)
        if claim == wrong:
            assert not bodies
        else:
            assert accepted and any(claim in body for body in bodies)


@pytest.mark.parametrize(("evidence", "wrong"), [
    ("Send the report at 12:00 and the letter at 17:00.", "Send the report at 17:00."),
    ("The worker read 30 entries and wrote 80 entries.", "The worker read 80 entries."),
    ("The job got delayed on Monday.", "The job got delayed on Tuesday."),
    ("The review had ended on Thursday.", "The review had ended on Wednesday."),
])
def test_other_values_and_auxiliary_groups_keep_their_binding(evidence, wrong):
    assert check_support(evidence, [evidence])
    assert not check_support(wrong, [evidence])
