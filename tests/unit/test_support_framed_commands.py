"""A refused, discontinued or rejected action is not an instruction to perform it (synthetic).

"The clerk refused to archive the ledger" reports that the ledger was *not* archived; "Quit
polling the mirror" tells the reader to stop; "The council scrapped the proposal to widen
the road" rejects an intention. None of them instructs anyone to archive, poll or widen,
so a restatement as a bare command ("Archive the ledger", "Please approve the budget",
"Just renew the lease") is refused, and so is the reverse: a refusal or a discontinuation
claimed for a direct instruction. A direct instruction the evidence really gives stays
citable, even beside a refusal of the same verb on another object, and so do a faithful
restatement of the refusal, a positive decision and an action reported done. Verbs and
objects differ from the qualification probes on purpose; nothing here is special-cased.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong restatement)
WRONG = [
    ("refusal to bare command", "The clerk refused to archive the ledger in src/books.py.",
     "Archive the ledger in src/books.py."),
    ("declined to polite request", "The board declined to approve the budget in "
     "src/fund.py.", "Please approve the budget in src/fund.py."),
    ("failure to short command", "The office failed to renew the lease in src/rent.py.",
     "Just renew the lease in src/rent.py."),
    ("discontinuation gerund", "Quit polling the mirror in src/sync.py.",
     "Poll the mirror in src/sync.py."),
    ("reported discontinuation", "The crew stopped painting the fence in src/yard.py.",
     "Paint the fence in src/yard.py."),
    ("short gerund", "The office ceased using the spare printer in src/office.py.",
     "Use the spare printer in src/office.py."),
    ("negative decision", "We voted against merging the forks in src/repo.py.",
     "Merge the forks in src/repo.py."),
    ("rejected intention", "The council scrapped the proposal to widen the road in "
     "src/town.py.", "Widen the road in src/town.py."),
    ("withdrawn request", "The tenant withdrew the request to repaint the hall in "
     "src/flat.py.", "Repaint the hall in src/flat.py."),
    # the reverse: an instruction restated as refused, discontinued or rejected
    ("command to discontinuation", "Poll the mirror in src/sync.py.",
     "Stop polling the mirror in src/sync.py."),
    ("command to negative decision", "Merge the forks in src/repo.py.",
     "We voted against merging the forks in src/repo.py."),
    ("request to refusal", "Please approve the budget in src/fund.py.",
     "We declined to approve the budget in src/fund.py."),
    ("command to rejected intention", "Widen the road in src/town.py.",
     "The council scrapped the plan to widen the road in src/town.py."),
]

# (name, evidence, faithful restatement)
KEPT = [
    ("faithful refusal", "The clerk refused to archive the ledger in src/books.py.",
     "The clerk refused to archive the ledger in src/books.py."),
    ("faithful discontinuation", "Quit polling the mirror in src/sync.py.",
     "Quit polling the mirror in src/sync.py."),
    ("faithful rejection", "We voted against merging the forks in src/repo.py.",
     "We voted against merging the forks in src/repo.py."),
    ("direct instruction", "Please approve the budget in src/fund.py.",
     "Approve the budget in src/fund.py."),
    ("instruction on another object", "Quit polling the mirror and poll the origin in "
     "src/sync.py.", "Poll the origin in src/sync.py."),
    ("instruction beside a refusal", "The clerk refused to archive the ledger, so archive "
     "the receipts in src/books.py.", "Archive the receipts in src/books.py."),
    ("positive decision", "We decided to use SQLite in src/store.py.",
     "Use SQLite in src/store.py."),
    ("really completed", "The clerk refused to archive the ledger but archived the "
     "receipts in src/books.py.", "The clerk archived the receipts in src/books.py."),
    ("history kept", "The crew stopped painting the fence in src/yard.py.",
     "The crew painted the fence in src/yard.py."),
    ("plain command", "Archive the quarterly ledger before each audit in src/books.py.",
     "Archive the quarterly ledger before each audit in src/books.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_withheld_action_and_an_instruction_do_not_restate_each_other(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    assert any(s.family == "modal" for s in shifts(analyse(wrong), analyse(evidence))), name
    assert not check_support(wrong, [evidence]), name
    anchor = _anchor(evidence)
    assert _map(evidence, wrong, anchor)[0] is None, name
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(wrong, evidence, anchor), name


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_instructions_and_refusals_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is not None and kept.claim == claim, (name, reasons)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_many_framed_actions_stay_bounded():
    joins = " and ".join(f"to check the item{i}" for i in range(60))
    text = f"The auditor refused {joins} in src/audit.py."
    start = time.perf_counter()
    assert not check_support("Check the item7 in src/audit.py.", [text])
    assert check_support("Check the item7 in src/audit.py.", ["Check the item7 in src/audit.py."])
    assert time.perf_counter() - start < 5.0


def test_the_cli_delivers_the_refusal_and_not_the_command(tmp_path):
    typed = "The board declined to approve the budget in src/fund.py."
    wrong = "Approve the budget in src/fund.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_keeps_a_direct_instruction(tmp_path):
    typed = "Quit polling the mirror and poll the origin in src/sync.py."
    good = "Poll the origin in src/sync.py."
    wrong = "Poll the mirror in src/sync.py."
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "wrong", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
