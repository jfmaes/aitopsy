"""An idea, plan, request to someone else or report is not an instruction (synthetic).

"We considered pruning the index" weighs an action; "The crew planned to repaint the shed
but the owner refused" reports a plan that was turned down; "We asked the courier to
redeliver the parcel" asks a third party; "The clerk archived the ledger" reports a change
that already happened; "The panel debated whether to merge the forks" asks a question.
None of them tells the reader to prune, repaint, redeliver, archive or merge, so a
restatement as a bare command ("Prune the index.", even "Rotate src/keys.py." with a file
as its only object) is refused. A direct instruction, a positive decision, an instruction
elsewhere in the same sentence, a request addressed to the reader and a faithful
restatement of the idea keep their support. Verbs and objects differ from the
qualification probes on purpose; nothing here is special-cased.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_intent import commanded
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong restatement as a command)
WRONG = [
    ("considered gerund", "We considered pruning the index in src/search.py.",
     "Prune the index in src/search.py."),
    ("progressive consideration", "The crew is weighing repainting the shed in src/yard.py.",
     "Repaint the shed in src/yard.py."),
    ("discussed gerund", "The panel discussed shortening the survey in src/poll.py.",
     "Shorten the survey in src/poll.py."),
    ("thought about", "We thought about muting the alarms in src/alerts.py.",
     "Mute the alarms in src/alerts.py."),
    ("suggested then refused", "Lena suggested caching the tiles in src/map.py but the "
     "owners refused.", "Cache the tiles in src/map.py."),
    ("plan later refused", "The crew planned to repaint the shed in src/yard.py but the "
     "owner refused the work.", "Repaint the shed in src/yard.py."),
    ("plan with a file object", "We planned to rotate src/keys.py but the auditors "
     "refused the change.", "Rotate src/keys.py."),
    ("wish", "We wanted to compress src/blob.py before the audit.", "Compress src/blob.py."),
    ("attempt", "The crew tried to unblock the drain in src/pipe.py.",
     "Unblock the drain in src/pipe.py."),
    ("request to a third party", "We asked the courier to redeliver the parcel in "
     "src/post.py.", "Redeliver the parcel in src/post.py."),
    ("passive rejected proposal", "The idea to rebuild the cache in src/store.py was "
     "rejected by the board.", "Rebuild the cache in src/store.py."),
    ("rejected gerund subject", "Mirroring the uploads to the backup was rejected in "
     "src/sync.py.", "Mirror the uploads to the backup in src/sync.py."),
    ("whether to", "The panel debated whether to merge the forks in src/repo.py.",
     "Merge the forks in src/repo.py."),
    ("past report", "The clerk archived the ledger in src/books.py.",
     "Archive the ledger in src/books.py."),
    ("past report short verb", "We used the spare printer in src/office.py.",
     "Use the spare printer in src/office.py."),
    ("considered then kept", "The crew considered draining the pool and then kept the "
     "pool in src/yard.py.", "Drain the pool in src/yard.py."),
]

# (name, evidence, faithful restatement)
KEPT = [
    ("faithful consideration", "We considered pruning the index in src/search.py.",
     "We considered pruning the index in src/search.py."),
    ("faithful refused plan", "The crew planned to repaint the shed in src/yard.py but the "
     "owner refused the work.", "The crew planned to repaint the shed in src/yard.py but "
     "the owner refused the work."),
    ("faithful file plan", "We planned to rotate src/keys.py but the auditors refused the "
     "change.", "We planned to rotate src/keys.py but the auditors refused the change."),
    ("faithful report", "The clerk archived the ledger in src/books.py.",
     "The clerk archived the ledger in src/books.py."),
    ("direct instruction", "Please prune the index in src/search.py.",
     "Prune the index in src/search.py."),
    ("file instruction", "Rotate src/keys.py before each quarterly audit.",
     "Rotate src/keys.py before each quarterly audit."),
    ("positive decision", "We decided to prune the index in src/search.py.",
     "Prune the index in src/search.py."),
    ("chosen action", "We chose to use SQLite instead of Postgres in src/store.py.",
     "Use SQLite instead of Postgres in src/store.py."),
    ("instruction elsewhere", "We considered pruning the index, so prune the index in "
     "src/search.py.", "Prune the index in src/search.py."),
    ("request to the reader", "The owner asked us to repaint the shed in src/yard.py.",
     "Repaint the shed in src/yard.py."),
    ("same vocabulary command", "Repaint the shed and mute the alarms in src/yard.py.",
     "Repaint the shed in src/yard.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_an_idea_plan_or_report_is_no_command(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    assert any(s.family == "modal" for s in shifts(analyse(wrong), analyse(evidence))), name
    assert not check_support(wrong, [evidence]), name
    anchor = _anchor(evidence)
    assert _map(evidence, wrong, anchor)[0] is None, name
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(wrong, evidence, anchor), name


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_ideas_and_real_instructions_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is not None and kept.claim == claim, (name, reasons)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_a_file_as_the_only_object_is_read_without_overrun():
    for text in ("Rotate src/keys.py.", "Rotate src/keys.py", "We archived, so rotate src/keys.py",
                 "Rotate", "so rotate"):
        commanded(analyse(text))  # never an IndexError
    assert commanded(analyse("Rotate src/keys.py.")) == (0,)


def test_many_considered_actions_stay_bounded():
    joins = " and ".join(f"pruning the item{i}" for i in range(60))
    text = f"We considered {joins} in src/search.py."
    start = time.perf_counter()
    assert not check_support("Prune the item7 in src/search.py.", [text])
    assert time.perf_counter() - start < 5.0


def test_the_cli_delivers_the_refused_plan_and_not_the_command(tmp_path):
    typed = "We planned to rotate src/keys.py but the auditors refused the change."
    wrong = "Rotate src/keys.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_keeps_a_consideration_and_refuses_its_command(tmp_path):
    typed = "The panel debated whether to merge the forks in src/repo.py."
    wrong = "Merge the forks in src/repo.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_keeps_a_positive_decision_as_a_command(tmp_path):
    typed = "We decided to prune the index in src/search.py."
    good = "Prune the index in src/search.py."
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and any(good in body for body in bodies), bodies


@pytest.mark.parametrize("opening", [
    "Consider", "Please consider", "Discuss", "Evaluate", "Explore", "Investigate",
    "Weigh", "Suggest", "Propose", "Allow", "Think about", "Plan on",
])
def test_a_directive_to_consider_an_action_cannot_authorize_it(opening):
    cite = f"{opening} using the spare printer in src/office.py."
    order = "Use the spare printer in src/office.py."
    assert check_support(cite, [cite])
    assert not check_support(order, [cite])
    assert not fold_text_support("ADD_DECISION", order, [{"claim": cite, "quote": cite}])


@pytest.mark.parametrize("opening", ["Keep", "Continue", "Begin", "Start", "Resume"])
def test_an_instruction_to_start_or_continue_contains_the_action(opening):
    cite = f"{opening} monitoring the shared queue in src/tasks.py."
    assert check_support("Monitor the shared queue in src/tasks.py.", [cite])


def test_cli_keeps_the_request_to_evaluate_without_ordering_the_change(tmp_path):
    cite = "Please evaluate replacing the spare printer in src/office.py."
    order = "Replace the spare printer in src/office.py."
    admitted, bodies = _deliver(tmp_path / "question", cite, cite)
    assert admitted and any(cite in body for body in bodies)
    admitted, bodies = _deliver(tmp_path / "order", cite, order)
    assert not admitted and not bodies
