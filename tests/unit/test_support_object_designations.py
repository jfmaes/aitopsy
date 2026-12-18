"""One of two objects told apart by a designator keeps its own action (synthetic).

"The tenant asked to renew the first lease but renewed the second lease" renews only the
second lease: an ordinal, a number label, a month or a daypart in front of the shared noun
identifies the object, so the requested first lease is not reported renewed, the second
lease is, and the plan on the first lease is not a plan on the second. The same holds
without a frame ("copied the first chapter but mailed the second chapter") and for
position words ("first"/"last") that each describe their own object. Exact quotes, the
earlier clause cited alone, a true completion and plain separate events keep their
support. Nouns, verbs and designators differ from the qualification probes on purpose.
"""

from __future__ import annotations

import json
import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_intent import intent_shifts
from aitopsy.policy.support_lex import analyse

LEASE = "The tenant asked to renew the first lease but renewed the second lease in src/rent.py."
PARCEL = ("The courier planned to deliver the fourth parcel but delivered the second parcel "
          "in src/post.py.")
ACCOUNT = "The auditor planned to close the account 7 but closed the account 9 in src/bank.py."
MONTH = ("The tenant wanted to renew the March lease but renewed the April lease in "
         "src/rent.py.")
ROUTE = ("The pilot planned to check the morning route but checked the evening route in "
         "src/air.py.")
LAST = ("The courier planned to deliver the first parcel but delivered the last parcel in "
        "src/post.py.")
CHAPTER = "The editor copied the first chapter but mailed the second chapter in src/book.py."
CONTRACT = "The clerk signed contract 4 and filed contract 6 in src/desk.py."
DONE = ("The tenant asked to renew the first lease and renewed the first lease in "
        "src/rent.py.")

# (name, evidence, wrong restatement)
WRONG = [
    ("requested ordinal reported done", LEASE, "The tenant renewed the first lease in "
     "src/rent.py."),
    ("later ordinal planned", PARCEL, "The courier delivered the fourth parcel in "
     "src/post.py."),
    ("number label planned", ACCOUNT, "The auditor closed the account 7 in src/bank.py."),
    ("month planned", MONTH, "The tenant renewed the March lease in src/rent.py."),
    ("month read as a modal", "The tenant wanted to renew the May lease but renewed the "
     "June lease in src/rent.py.", "The tenant renewed the May lease in src/rent.py."),
    ("daypart planned", ROUTE, "The pilot checked the morning route in src/air.py."),
    ("first planned, last done", LAST, "The courier delivered the first parcel in "
     "src/post.py."),
    ("plan moved to the done object", LEASE, "The tenant asked to renew the second lease in "
     "src/rent.py."),
    ("other verb's ordinal", CHAPTER, "The editor mailed the first chapter in src/book.py."),
    ("other verb's number", CONTRACT, "The clerk filed contract 4 in src/desk.py."),
]

# (name, evidence, faithful restatement)
KEPT = [
    ("done ordinal", LEASE, "The tenant renewed the second lease in src/rent.py."),
    ("done earlier ordinal", PARCEL, "The courier delivered the second parcel in "
     "src/post.py."),
    ("done number label", ACCOUNT, "The auditor closed the account 9 in src/bank.py."),
    ("done month", MONTH, "The tenant renewed the April lease in src/rent.py."),
    ("done daypart", ROUTE, "The pilot checked the evening route in src/air.py."),
    ("done last", LAST, "The courier delivered the last parcel in src/post.py."),
    ("earlier clause alone", LEASE, "The tenant asked to renew the first lease in "
     "src/rent.py."),
    ("earlier position clause alone", LAST, "The courier planned to deliver the first "
     "parcel in src/post.py."),
    ("second verb's ordinal", CHAPTER, "The editor mailed the second chapter in "
     "src/book.py."),
    ("first verb's ordinal", CHAPTER, "The editor copied the first chapter in src/book.py."),
    ("separate events", CONTRACT, "The clerk filed contract 6 in src/desk.py."),
    ("separate first event", CONTRACT, "The clerk signed contract 4 in src/desk.py."),
    ("true completion", DONE, "The tenant renewed the first lease in src/rent.py."),
    ("exact quote", LEASE, LEASE),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_designated_object_keeps_its_own_action(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(wrong, [evidence])
    assert not verdict, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_designated_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


def test_the_designator_binds_the_report_and_the_frame_both_ways():
    cited = analyse(LEASE)
    assert intent_shifts(analyse("The tenant renewed the first lease in src/rent.py."),
                         cited) == (("dropped", ("asked", "renewed")),)
    assert intent_shifts(analyse("The tenant renewed the second lease in src/rent.py."),
                         cited) == ()
    assert intent_shifts(analyse("The tenant asked to renew the second lease in "
                                 "src/rent.py."), cited) == (("added", ("asked", "renew")),)
    assert intent_shifts(analyse("The tenant asked to renew the first lease in "
                                 "src/rent.py."), cited) == ()
    # Number labels and words before the noun bind the same way.
    assert intent_shifts(analyse("The auditor closed the account 7 in src/bank.py."),
                         analyse(ACCOUNT))[0][0] == "dropped"
    assert intent_shifts(analyse("The pilot checked the morning route in src/air.py."),
                         analyse(ROUTE))[0][0] == "dropped"
    # A pronoun or an object left unwritten still leaves the object open.
    assert intent_shifts(analyse("The clerks sorted the mail in src/post.py."), analyse(
        "The clerks agreed to sort the mail and sorted it on Monday in src/post.py.")) == ()


def test_a_position_word_matched_by_its_own_object_is_no_exchange():
    cited = analyse(LAST)
    for claim in ("The courier delivered the last parcel in src/post.py.",
                  "The courier planned to deliver the first parcel in src/post.py."):
        assert not [s for s in shifts(analyse(claim), cited) if s.family == "position"], claim
    # The position word still may not be exchanged where the cited text has only one.
    plain = analyse("The courier delivered the first parcel in src/post.py.")
    found = shifts(analyse("The courier delivered the last parcel in src/post.py."), plain)
    assert any(s.family == "position" and s.kind == "exchange" for s in found), found


def test_many_designated_objects_stay_bounded():
    planned = " and ".join(f"to close the account {i}" for i in range(40))
    closed = " and ".join(f"closed the account {i}" for i in range(100, 140))
    text = f"The auditor planned {planned} but {closed} in src/bank.py."
    start = time.perf_counter()
    assert not check_support("The auditor closed the account 3 in src/bank.py.", [text])
    assert check_support("The auditor closed the account 103 in src/bank.py.", [text])
    assert time.perf_counter() - start < 3.0


# -- Map, Fold text and the Fold proposal read the same bindings ----------------------------
MAP_FOLD = [(LEASE, KEPT[0][2], WRONG[0][2]), (ACCOUNT, KEPT[2][2], WRONG[2][2]),
            (LAST, KEPT[5][2], WRONG[5][2]), (CHAPTER, KEPT[8][2], WRONG[7][2])]


@pytest.mark.parametrize(("evidence", "good", "wrong"), MAP_FOLD,
                         ids=["ordinal", "label", "position", "other verb"])
def test_map_and_fold_keep_the_designated_object(evidence, good, wrong):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (good, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None, (wrong, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), good
    assert not fold_text_support("ADD_DECISION", wrong, quote), wrong
    # The exact quote folds as itself; a Fold text that keeps the quote's claim may not
    # drop its other value (text_preserves), so the shorter texts fold from the claim Map
    # admitted, cited by the same quote.
    assert _proposed(evidence, evidence, anchor), evidence
    assert not _proposed(wrong, evidence, anchor), wrong
    assert _folded(good, good, evidence, anchor), good
    assert not _folded(wrong, wrong, evidence, anchor), wrong
    assert not _folded(wrong, good, evidence, anchor), wrong


def _folded(text: str, claim: str, quote: str, anchor: str) -> bool:
    """A Fold proposal adding ``text`` from one candidate stating ``claim`` for ``quote``."""
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=claim, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_the_done_object_and_not_the_requested_one(tmp_path):
    good = "The tenant renewed the second lease in src/rent.py."
    wrong = "The tenant renewed the first lease in src/rent.py."
    accepted, bodies = _deliver(tmp_path / "exact", LEASE, LEASE)
    assert accepted and any(LEASE in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", LEASE, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "requested", LEASE, wrong)
    assert not any(wrong in body for body in bodies), bodies
