"""Map validation applies the one support policy: short turns, withdrawals and relations.

Synthetic units only. Each test pairs what must be kept (a complete short typed turn, a
reply that answers rather than denies, a faithful paraphrase) with the variant that must
be pruned (a fragment, a question, a draft, a sentence its own turn or the user's next
typed reply withdraws, a swapped relation), and checks the bounded reason code.
"""

from __future__ import annotations

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy.support import reply_contests


def _run(turns, claim, quote, *, kind="knowledge_doc", anchors=("src/cache.py",), turn=None):
    view = _view(list(turns))
    cand = _cand(kind, claim, quote, list(anchors))
    if turn is not None:
        cand["quote_turn"] = turn
    disp = _disposition(view, [cand])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") or v["check"] for v in result.violations}


@pytest.mark.parametrize("text", [
    "Set src/cache.py timeout to 45s.",
    "Never use src/cache.py on Windows.",
    "Correction: src/cache.py uses 45s.",
])
def test_a_complete_short_typed_technical_turn_is_quotable_whole(text):
    kept, reasons = _run([("human_typed", text)], text, text)
    assert kept is not None and kept.quote == text, reasons


@pytest.mark.parametrize(("turns", "quote"), [
    ([("human_typed", "Never use src/cache.py on Windows hosts when the cache is cold.")],
     "Never use src/cache.py on Windows"),
    ([("human_typed", "Use src/cache.py on Windows?")], "Use src/cache.py on Windows?"),
    ([("human_typed", "See src/cache.py.")], "See src/cache.py."),
    ([("human_typed", "Please look at the cache."),
      ("assistant", "Set src/cache.py timeout to 45s.")], "Set src/cache.py timeout to 45s."),
])
def test_short_fragments_questions_and_untyped_turns_stay_below_the_minimum(turns, quote):
    kept, reasons = _run(turns, quote.rstrip("?."), quote)
    assert kept is None and reasons


def test_a_sentence_its_own_turn_withdraws_is_pruned():
    first = "Set the proxy timeout in src/cache.py to 45 seconds before reconnecting."
    kept, reasons = _run([("human_typed", first + " That advice was wrong.")], first, first)
    assert kept is None and "support.retracted" in reasons
    kept, _ = _run([("human_typed", first + " That keeps reconnects stable.")], first, first)
    assert kept is not None


def test_a_draft_label_is_not_an_instruction():
    body = "Set the proxy timeout in src/cache.py to 45 seconds before reconnecting."
    kept, reasons = _run([("human_typed", "Draft idea: " + body)], body, body)
    assert kept is None and "support.hedged" in reasons


CLAIM = "All cache tests in src/cache.py pass after the timeout change"
SAID = "All cache tests in src/cache.py pass after the timeout change."


@pytest.mark.parametrize(("reply", "denied"), [
    ("no, that is wrong, the cache tests still fail on my machine", True),
    ("That's not right, two of them fail.", True),
    ("Wrong. Run them again with the slow marker.", True),
    ("The suite still fails for me.", True),
    ("No problem, thanks for checking.", False),
    ("No errors.", False),
    ("No issues here!", False),
    ("No more failures, go ahead.", False),
    ("No regressions observed.", False),
    ("No errors? That is wrong.", True),
    ("No errors in the cache, but the live test failed.", True),
    ("Great, now update the changelog.", False),
])
def test_the_users_next_typed_reply_can_deny_an_assistant_turn(reply, denied):
    turns = [("human_typed", "Please run the cache tests after the timeout change."),
             ("assistant", SAID), ("human_typed", reply)]
    kept, reasons = _run(turns, CLAIM, SAID, turn=1)
    assert (kept is None) is denied, (reply, reasons)
    if denied:
        assert "support.retracted" in reasons


def test_a_no_that_answers_a_question_is_not_a_denial():
    said = "I updated the timeout in src/cache.py to 45 seconds. Should I also update the README?"
    assert not reply_contests("No.", said)
    assert reply_contests("No.", "I updated the timeout in src/cache.py to 45 seconds.")
    turns = [("human_typed", "Please change the cache timeout."), ("assistant", said),
             ("human_typed", "No.")]
    quote = "I updated the timeout in src/cache.py to 45 seconds."
    kept, reasons = _run(turns, "The timeout in src/cache.py was updated to 45 seconds", quote,
                         turn=1)
    assert kept is not None, reasons


def test_no_errors_can_still_dispute_a_failure_report():
    assert reply_contests("No errors.", "The tests in src/cache.py failed.")
    assert reply_contests("No failures.", "Three tests passed, two failed.")
    assert reply_contests("No issues here!", "This is still broken.")


@pytest.mark.parametrize(("quote", "good", "bad", "reason"), [
    ("Copy the nightly dump from src/cache.py to the archive bucket before pruning.",
     "Before pruning, copy the nightly dump to the archive bucket from src/cache.py.",
     "Copy the nightly dump from the archive bucket to src/cache.py before pruning.", "role"),
    ("The cache rebuild in src/cache.py was verified on macOS last week.",
     "src/cache.py cache rebuild was verified on macOS last week.",
     "The cache rebuild in src/cache.py was verified on Windows last week.", "name"),
    ("Flush src/cache.py on deploy unless the warm flag is set for the release.",
     "Unless the warm flag is set for the release, flush src/cache.py on deploy.",
     "Flush src/cache.py on deploy for the release.", "condition"),
])
def test_map_rejects_changed_relations_with_the_policy_reason(quote, good, bad, reason):
    kept, reasons = _run([("human_typed", quote)], good, quote)
    assert kept is not None, reasons
    kept, reasons = _run([("human_typed", quote)], bad, quote)
    assert kept is None and f"support.{reason}" in reasons, reasons
