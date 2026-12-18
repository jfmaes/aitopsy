"""A framed action stays framed when its verb is hidden or a second action is reported (synthetic).

"We asked the porter to lock the gate and return the keys" frames *both* verbs; "The
surveyor promised to carefully measure the plot" frames "measure", not the adverb; "The
chair asked for the minutes to be circulated" frames the passive participle; and "A crew
was hired to repaint the hall" is a purpose, not a repainted hall. When the same sentence
also reports the verb done ("planned to paint the fence but painted the shed"), that report
only covers its own object and subject: the planned fence is still not painted. Genuine
completions, pronoun completions, shorter true restatements, plain reports, futures and
different verbs keep their support. Nouns and verbs differ from the qualification probes on
purpose; nothing here is special-cased.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_intent import framed, intent_shifts, reported
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong restatement that reports a framed action as done)
WRONG = [
    ("second coordinated verb", "We asked the porter to lock the gate and return the keys "
     "in src/lodge.py.", "The porter returned the keys in src/lodge.py."),
    ("coordinated refusal", "The warden refused to inspect the cells and file the report "
     "in src/jail.py.", "The warden filed the report in src/jail.py."),
    ("second infinitive", "The treasurer agreed to audit the books and to publish the "
     "figures in src/club.py.", "The treasurer published the figures in src/club.py."),
    ("adverb before the verb", "The surveyor promised to carefully measure the plot in "
     "src/land.py.", "The surveyor measured the plot in src/land.py."),
    ("passive infinitive", "The chair asked for the minutes to be circulated in "
     "src/meeting.py.", "The minutes were circulated in src/meeting.py."),
    ("indefinite passive purpose", "A crew was hired to repaint the hall in src/venue.py.",
     "The hall was repainted in src/venue.py."),
    ("other object done after but", "The gardener planned to prune the hedge but pruned "
     "the roses in src/yard.py.", "The gardener pruned the hedge in src/yard.py."),
    ("other object done after and", "The nurse wanted to vaccinate the twins and vaccinated "
     "the baby in src/clinic.py.", "The nurse vaccinated the twins in src/clinic.py."),
    ("other subject done", "We asked the plumber to flush the pipes and the tenant flushed "
     "the pipes in src/flat.py.", "The plumber flushed the pipes in src/flat.py."),
]

# (name, evidence, faithful restatement)
KEPT = [
    ("first framed verb kept alone", "We asked the porter to lock the gate and return the "
     "keys in src/lodge.py.", "We asked the porter to lock the gate in src/lodge.py."),
    ("other object really done", "The gardener planned to prune the hedge but pruned the "
     "roses in src/yard.py.", "The gardener pruned the roses in src/yard.py."),
    ("other object really done after and", "The nurse wanted to vaccinate the twins and "
     "vaccinated the baby in src/clinic.py.", "The nurse vaccinated the baby in "
     "src/clinic.py."),
    ("completion with a pronoun", "The clerks agreed to sort the mail and sorted it on "
     "Monday in src/post.py.", "The clerks sorted the mail in src/post.py."),
    ("request then the same action", "We asked the plumber to flush the pipes and then the "
     "plumber flushed the pipes in src/flat.py.", "The plumber flushed the pipes in "
     "src/flat.py."),
    ("plain past", "The gardener pruned the hedge in src/yard.py.",
     "The gardener pruned the hedge in src/yard.py."),
    ("future kept", "The surveyor will measure the plot in src/land.py.",
     "The surveyor will measure the plot in src/land.py."),
    ("different verb reported", "The gardener planned to prune the hedge and watered the "
     "roses in src/yard.py.", "The gardener watered the roses in src/yard.py."),
    ("adverb frame kept", "The surveyor promised to carefully measure the plot in "
     "src/land.py.", "The surveyor promised to measure the plot in src/land.py."),
    ("hiring reported", "A crew was hired to repaint the hall in src/venue.py.",
     "A crew was hired in src/venue.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_hidden_or_shadowed_framed_action_is_not_reported_done(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    found = intent_shifts(analyse(wrong), analyse(evidence))
    assert found and found[0][0] == "dropped", (name, found)
    assert any(s.family == "modal" for s in shifts(analyse(wrong), analyse(evidence))), name
    verdict = check_support(wrong, [evidence])
    assert not verdict, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    assert not [s for s in intent_shifts(analyse(claim), analyse(evidence))
                if s[0] in ("dropped", "added")], name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


def test_the_framed_verbs_are_bound_through_adverbs_auxiliaries_and_joins():
    def read(text: str) -> list[tuple[str, str, str]]:
        return [(a.frame, a.surface, a.cls) for a in framed(analyse(text))]

    assert read("We asked the porter to lock the gate and return the keys in "
                "src/lodge.py.") == [("asked", "lock", "request"), ("asked", "return",
                                                                     "request")]
    assert read("The treasurer agreed to audit the books and to publish the figures in "
                "src/club.py.") == [("agreed", "audit", "intent"), ("agreed", "publish",
                                                                    "intent")]
    # The "-ly" word stays framed too: it may itself be the verb ("to supply the parts").
    assert ("promised", "measure", "intent") in read(
        "The surveyor promised to carefully measure the plot in src/land.py.")
    assert read("The office failed to supply the forms in src/office.py.") == [
        ("failed", "supply", "refusal")]
    assert read("The chair asked for the minutes to be circulated in src/meeting.py.") == [
        ("asked", "circulated", "request")]
    assert read("A crew was hired to repaint the hall in src/venue.py.") == [
        ("hired", "repaint", "purpose")]
    # An inflected verb after the join is the sentence's own report, not a framed one.
    sent = analyse("The gardener planned to prune the hedge but pruned the roses in "
                   "src/yard.py.")
    assert read(sent.text) == [("planned", "prune", "intent")]
    assert [a.surface for a in reported(sent)] == ["planned", "pruned"]


@pytest.mark.parametrize("text", [
    "The importer was changed to skip empty rows in src/csv.py.",
    "The panel was ready to be honest in src/hr.py.",
    "We moved the boxes to the attic and sorted the files in src/move.py.",
    "The engineer managed to quickly repair the index in src/search.py.",
])
def test_no_new_frames_appear_where_none_are_written(text):
    assert framed(analyse(text)) == (), text


def test_a_plan_on_the_wrong_object_is_an_added_frame():
    evidence = analyse("The gardener planned to prune the hedge but pruned the roses in "
                       "src/yard.py.")
    stated = analyse("The gardener planned to prune the roses in src/yard.py.")
    assert ("added", ("planned", "prune")) in intent_shifts(stated, evidence)
    same = analyse("The gardener planned to prune the hedge in src/yard.py.")
    assert intent_shifts(same, evidence) == ()


def test_many_actions_stay_bounded():
    joins = " and ".join(f"to check the item{i}" for i in range(60))
    done = " and ".join(f"checked the box{i}" for i in range(60))
    text = f"The auditor asked the clerk {joins} but {done} in src/audit.py."
    claim = "The clerk checked the item3 in src/audit.py."
    start = time.perf_counter()
    sent = analyse(text)
    acts = framed(sent)
    assert len(acts) == 60, len(acts)
    assert intent_shifts(analyse(claim), sent)[0][0] == "dropped"
    assert time.perf_counter() - start < 2.0
    # No frame at all: the reported actions of a plain pair are not read for nothing.
    reported.cache_clear()
    plain = analyse("The clerk checked the box in src/audit.py.")
    assert intent_shifts(plain, plain) == ()
    assert intent_shifts(analyse("The clerk checked the boxes in src/audit.py."), plain) == ()
    assert reported.cache_info().currsize == 0


# -- Map and Fold read the same bindings -----------------------------------------------------
MAP_FOLD = [(WRONG[0], KEPT[0][2]), (WRONG[3], KEPT[8][2]), (WRONG[6], KEPT[1][2])]


@pytest.mark.parametrize(("row", "good"), MAP_FOLD, ids=[r[0][0] for r in MAP_FOLD])
def test_map_and_fold_refuse_the_hidden_action(row, good):
    name, evidence, wrong = row
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (good, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None, (name, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), good
    assert not fold_text_support("ADD_DECISION", wrong, quote), wrong
    assert _proposed(good, evidence, anchor), good
    assert not _proposed(wrong, evidence, anchor), wrong


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_the_real_completion_and_not_the_planned_one(tmp_path):
    typed = "The gardener planned to prune the hedge but pruned the roses in src/yard.py."
    good = "The gardener pruned the roses in src/yard.py."
    wrong = "The gardener pruned the hedge in src/yard.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "planned", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
