"""A framed action and the same action reported done are two facts, never one revision.

"We asked the courier to redeliver the parcel" reports a request; "The courier redelivered
the parcel" reports a delivery. The Fold keeps both current whichever comes first, on the
deterministic path (:func:`relation`, the cue check of :func:`cue_grounded`) and when it
validates a model's ``SUPERSEDE`` (:func:`fold_checks._supersedes`). The frame status is
the support check's reading (:mod:`aitopsy.policy.support_intent`), so a replacement cue
that is itself the framed or reported verb ("intended to replace" / "replaced") supersedes
nothing. Real corrections, value edits, changed modality, exchanged frames and duplicates
keep their earlier relations. Synthetic statements only.
"""

from __future__ import annotations

import json

import pytest

from aitopsy.pipeline import fold_checks
from aitopsy.pipeline.fold_fastpath import SUPERSEDE_RE, anchor_set
from aitopsy.pipeline.fold_semantics import Relation, cue_grounded, relation, signature

PATH = "src/work.py"
# (framed action, the same action reported done)
PAIRS = {
    "planned_quantity": ("The packer intended to ship 15 boxes in src/work.py.",
                         "The packer shipped 11 boxes in src/work.py."),
    "requested_due_date": ("We asked the courier to return the package by Friday in src/work.py.",
                           "The courier returned the package on Friday in src/work.py."),
    "promised_replacements": ("The office promised to replace 7 chairs in src/work.py.",
                              "The office replaced 4 chairs in src/work.py."),
    "asked": ("We asked the courier to redeliver the parcel in src/work.py.",
              "The courier redelivered the parcel in src/work.py."),
    "asked_long": ("We asked the courier to redeliver the international parcel before Friday "
                   "in src/work.py.",
                   "The courier redelivered the international parcel before Friday in "
                   "src/work.py."),
    "intended_replace": ("The team intended to replace the damaged primary office monitor in "
                         "src/work.py.",
                         "The team replaced the damaged primary office monitor in "
                         "src/work.py."),
    "promised": ("The landlord promised to repaint the north stairwell in src/work.py.",
                 "The landlord repainted the north stairwell in src/work.py."),
    "told": ("We told the gardener to trim the courtyard hedges in src/work.py.",
             "The gardener trimmed the courtyard hedges in src/work.py."),
    "refused_replace": ("The landlord refused to replace the cracked lobby window in "
                        "src/work.py.",
                        "The landlord replaced the cracked lobby window in src/work.py."),
}
# A replacement cue that names the thing replaced, against the statement it corrects.
CORRECTION = ("Replace the old driver in src/work.py with the vendor driver.",
              "Use the old driver in src/work.py.")


def _rows(claim: str) -> dict[str, str]:
    return {"claim": claim, "anchors_json": json.dumps([PATH])}


def _pairs() -> list[tuple[str, str, str]]:
    return [(f"{name}{'_reverse' if rev else ''}", *(pair[::-1] if rev else pair))
            for name, pair in sorted(PAIRS.items()) for rev in (False, True)]


@pytest.mark.parametrize(("name", "first", "later"), _pairs(), ids=[p[0] for p in _pairs()])
def test_a_framed_action_and_its_report_are_distinct(name: str, first: str, later: str) -> None:
    assert relation(signature(later), signature(first)) is Relation.DISTINCT, name


@pytest.mark.parametrize(("name", "first", "later"), _pairs(), ids=[p[0] for p in _pairs()])
def test_a_replacement_cue_never_grounds_across_a_frame(name: str, first: str,
                                                         later: str) -> None:
    anchors = anchor_set(later, [PATH])
    assert not cue_grounded(later, signature(later), signature(first), anchors), name


@pytest.mark.parametrize(("name", "first", "later"), _pairs(), ids=[p[0] for p in _pairs()])
def test_a_model_supersede_across_a_frame_is_refused(name: str, first: str, later: str) -> None:
    assert not fold_checks._supersedes(_rows(later), first), name


def test_the_replace_verb_is_a_supersede_cue_in_the_controls() -> None:
    """The replace pairs above do carry a cue; only the frame keeps them apart."""
    assert SUPERSEDE_RE.search(PAIRS["intended_replace"][1])
    assert SUPERSEDE_RE.search(CORRECTION[0])


ALT_PATH = "src/cache.py"
ALT_OLD = "For the release coordinator, retain the violet logs in src/cache.py by Friday."
# A later command that names the earlier command's action as the alternative it excludes.
ALTERNATIVES = {
    "instead_of": ("For the release coordinator, purge the violet logs in src/cache.py by "
                   "Friday instead of retaining the violet logs."),
    "rather_than": ("Purge the violet logs in src/cache.py by Friday rather than retaining "
                    "the violet logs."),
}
# The same alternative asked of someone, planned, promised or reported done, and a refusal:
# frames, never a correction of the command.
ALT_FRAMES = {
    "request": ("We asked the coordinator to purge the violet logs in src/cache.py by Friday "
                "instead of retaining the violet logs."),
    "plan": ("The coordinator planned to purge the violet logs in src/cache.py by Friday "
             "instead of retaining the violet logs."),
    "future": ("The coordinator will purge the violet logs in src/cache.py by Friday instead "
               "of retaining the violet logs."),
    "report": ("The coordinator purged the violet logs in src/cache.py on Friday instead of "
               "retaining the violet logs."),
    "refusal": "The coordinator refused to retain the violet logs in src/cache.py by Friday.",
}


def _alt_rows(claim: str) -> dict[str, str]:
    return {"claim": claim, "anchors_json": json.dumps([ALT_PATH])}


@pytest.mark.parametrize("name", sorted(ALTERNATIVES))
def test_an_explicit_alternative_to_a_command_supersedes_it(name: str) -> None:
    new = ALTERNATIVES[name]
    sig, old = signature(new), signature(ALT_OLD)
    assert SUPERSEDE_RE.search(new), name
    assert cue_grounded(new, sig, old, anchor_set(new, [ALT_PATH])), name
    assert fold_checks._supersedes(_alt_rows(new), ALT_OLD), name


@pytest.mark.parametrize("name", sorted(ALT_FRAMES))
def test_a_framed_alternative_never_supersedes_a_command(name: str) -> None:
    new = ALT_FRAMES[name]
    sig, old = signature(new), signature(ALT_OLD)
    assert relation(sig, old) is Relation.DISTINCT, name
    assert not cue_grounded(new, sig, old, anchor_set(new, [ALT_PATH])), name
    assert not fold_checks._supersedes(_alt_rows(new), ALT_OLD), name


def test_a_real_correction_with_a_replacement_cue_still_supersedes() -> None:
    new, old = CORRECTION
    anchors = anchor_set(new, [PATH])
    assert cue_grounded(new, signature(new), signature(old), anchors)
    assert fold_checks._supersedes(_rows(new), old)


@pytest.mark.parametrize(("first", "later", "want"), [
    ("Set the delay to 4 seconds in src/work.py.",
     "Set the delay to 10 seconds in src/work.py.", Relation.UPDATE),
    ("The site operator should review the draft in src/work.py.",
     "The site operator must review the draft in src/work.py.", Relation.UPDATE),
    ("We asked the courier to redeliver the parcel in src/work.py.",
     "We asked the courier to redeliver the parcel in src/work.py.", Relation.SAME),
    ("The courier redelivered the parcel in src/work.py.",
     "The courier redelivered the parcel in src/work.py.", Relation.SAME),
    ("Write the invoice summaries from source.csv to staged.csv with src/work.py.",
     "Write the invoice summaries from staged.csv to source.csv with src/work.py.",
     Relation.UPDATE),
    ("We asked the courier to redeliver the parcel in src/work.py.",
     "We asked the courier to redeliver the parcel at 09:00 in src/work.py.",
     Relation.UPDATE),
], ids=["value_edit", "modality", "duplicate_request", "duplicate_report", "direction",
        "request_gains_a_time"])
def test_controls_keep_their_relations(first: str, later: str, want: Relation) -> None:
    assert relation(signature(later), signature(first)) is want
    assert relation(signature(first), signature(later)) is want
