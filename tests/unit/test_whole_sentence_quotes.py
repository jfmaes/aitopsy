"""Whole-sentence quotes: one complete visible sentence of 21-40 words, claimed verbatim.

Synthetic units only. Each accepted case cites exactly its sentence (turn, offsets and
bytes); each refused case names its bounded reason code. The ordinary 8-20 word quote,
the short typed fixes and the direct self-report keep their own rules.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.domain.artifact import (
    MAX_QUOTE_WORDS,
    MAX_VERBATIM_CHARS,
    MAX_VERBATIM_WORDS,
    VERBATIM_KINDS,
    ArtifactKind,
    CandidateClaim,
    whole_sentence_budget,
)
from aitopsy.domain.evidence import SpanRef
from aitopsy.pipeline.map_view import visible_slices
from aitopsy.pipeline.prompts import PROMPT_VERSIONS, map_rules_for
from aitopsy.pipeline.triage import UnitView
from aitopsy.pipeline.validators import validate_submission

HT, AS = "human_typed", "assistant"
TYPED = ("Retain the original receipt identifier for each imported purchase in src/cache.py so "
         "that if two users submit the same order during a network failure the billing worker "
         "can still refuse the second charge.")
OBS = ("The analytics worker in src/cache.py must retain the timezone supplied with each event "
       "until the archive has been processed and verified by the destination.")
RULE = ("Never attempt the full migration from src/cache.py on a shared staging database "
        "before the read-only compatibility check and the backup verification have both "
        "completed successfully on the replica.")
LONG = ("Include the account balance adjustment in src/cache.py after sorting the records by "
        "their original transaction dates, but never copy the running total from a file "
        "received from an unverified source.")
ASK = "Please review how the cache worker handles time zones and duplicate orders."
# Two complete sentences (24 words), a 25-word cut of TYPED, and a command in prose: each
# is beyond what the ordinary 8-20 word quote or the 25-word typed short fix covers.
JOINED = ("Keep src/cache.py fast during the nightly copy window. Retain the receipt identifier "
          "for each purchase in src/cache.py so the worker refuses duplicates.")
CLIPPED = " ".join(TYPED.split()[:25])
PUSH = ("Run git push --force from src/cache.py only after the release branch has been rebased "
        "onto main and the full regression suite has passed twice.")


def _run(turns, claim, quote, *, kind="knowledge_doc", anchors=("src/cache.py",), turn=None,
         reader=None, bucket=None, view=None):
    view = view or _view(list(turns), reader=reader)
    cand = _cand(kind, claim, quote, list(anchors))
    if turn is not None:
        cand["quote_turn"] = turn
    if bucket is not None:
        cand["bucket"] = bucket
    disp = _disposition(view, [cand])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") or v["check"] for v in result.violations}


def _cited(view: UnitView, kept) -> str:
    ref = kept.span_ref
    text = view.texts_by_turn()[ref.turn_start]
    assert ref == SpanRef.from_text(view.conv_id, ref.turn_start, ref.turn_end, text,
                                    ref.char_start, ref.char_end)
    return text[ref.char_start:ref.char_end]


def _exact(length: int, topic: str) -> str:
    """Complete, distinct filler sentences of exactly ``length`` characters."""
    text, k = "", 0
    while length - len(text) > 100:
        text += f"Filler {topic} {k} keeps the nightly report steady. "
        k += 1
    return text + "Padding " + "z" * (length - len(text) - 9) + "."


# -- the contract --------------------------------------------------------------------------
def test_contract_constants_and_typed_budget():
    assert (MAX_QUOTE_WORDS, MAX_VERBATIM_WORDS, MAX_VERBATIM_CHARS) == (20, 40, 420)
    assert dict(VERBATIM_KINDS) == {
        HT: frozenset({"knowledge_doc", "memory_map", "rule", "preference"}),
        AS: frozenset({"knowledge_doc", "memory_map"}),
    }
    assert whole_sentence_budget(TYPED, "  " + TYPED + "\n")
    assert not whole_sentence_budget(TYPED.replace("second", "first"), TYPED)
    assert not whole_sentence_budget(OBS[:-1] + " and the report.", OBS)
    assert not whole_sentence_budget(" ".join(["word"] * 41) + ".", " ".join(["word"] * 41) + ".")
    padded = "— " * 21 + "src/cache.py"
    assert not whole_sentence_budget(padded, padded)  # punctuation is not a word
    twenty = " ".join(TYPED.split()[:20])
    assert not whole_sentence_budget(twenty, twenty)  # ordinary quotes keep their own rule
    wide = " ".join(["src/cache_module_name.py"] * 21) + "."
    assert len(wide) > MAX_VERBATIM_CHARS and not whole_sentence_budget(wide, wide)
    ref = SpanRef.from_text("c", 0, 0, TYPED, 0, len(TYPED))
    claim = CandidateClaim("cd", "r", "c", 0, ArtifactKind.KNOWLEDGE_DOC, TYPED, TYPED, ref)
    assert claim.word_budget_ok()
    paraphrase = CandidateClaim("cd", "r", "c", 0, ArtifactKind.KNOWLEDGE_DOC,
                                "Keep receipt ids in src/cache.py.", TYPED, ref)
    assert not paraphrase.word_budget_ok()
    skill = CandidateClaim("cd", "r", "c", 0, ArtifactKind.SKILL, TYPED, TYPED, ref)
    assert not skill.word_budget_ok()


def test_prompt_p15_and_submission_schema_explain_the_whole_sentence():
    assert PROMPT_VERSIONS["map.v1"] == "map.v1/p15"
    rules = map_rules_for()
    for phrase in ("WHOLE SENTENCE", "21-40 words", "420 characters", "IDENTICAL text",
                   "quote_turn", "Never join or trim sentences", "tool output"):
        assert phrase in rules, phrase
    schema = json.loads((Path(__file__).resolve().parents[2] / "schemas" / "v1" /
                         "map-v1.json").read_text(encoding="utf-8"))
    cand = schema["$defs"]["candidate"]["properties"]
    assert cand["quote"]["maxLength"] == cand["claim"]["maxLength"] == MAX_VERBATIM_CHARS
    assert "whole visible sentence" in cand["quote"]["description"]


# -- accepted: exactly the sentence, by its true author ------------------------------------
def test_a_typed_whole_turn_sentence_is_kept_and_cites_its_exact_bytes():
    view = _view([(HT, TYPED)])
    kept, reasons = _run([], TYPED, TYPED, turn=0, view=view)
    assert kept is not None, reasons
    assert kept.claim == kept.quote == TYPED == _cited(view, kept)
    assert (kept.span_ref.turn_start, kept.span_ref.char_start, kept.span_ref.char_end) == (
        0, 0, len(TYPED))


def test_an_assistant_observation_inside_its_turn_is_kept_with_its_offsets():
    reply = "I checked the worker. " + OBS + " Without it the nightly report shifts by one hour."
    view = _view([(HT, ASK), (AS, reply)])
    kept, reasons = _run([], OBS, OBS, turn=1, view=view)
    assert kept is not None, reasons
    assert _cited(view, kept) == OBS and kept.span_ref.char_start == reply.index(OBS)
    # the same sentence offered as an assistant rule or preference is refused
    for kind in ("rule", "preference", "workflow", "skill", "hook", "config_patch"):
        refused, why = _run([], OBS, OBS, turn=1, view=view, kind=kind)
        assert refused is None and "quote.whole.kind" in why, (kind, why)


@pytest.mark.parametrize(("kind", "text"), [
    ("rule", RULE),
    ("knowledge_doc", LONG),
    ("preference", "I prefer running the slow integration tests for src/cache.py only on the "
                   "nightly runner because the shared laptop overheats during the long suite."),
])
def test_typed_statements_rules_and_preferences_inside_a_longer_turn(kind, text):
    turn = "Two notes for the cache work. " + text + " Thanks for checking."
    view = _view([(HT, turn), (AS, "Understood, I will keep both notes in mind.")])
    kept, reasons = _run([], text, text, kind=kind, turn=0, view=view)
    assert kept is not None, (kind, reasons)
    assert _cited(view, kept) == text and kept.kind == kind


@pytest.mark.parametrize(("before", "kept_expected"), [
    ("## Cache policy\n", True),  # the line after a heading
    ("Decision:\n", True),  # a line introduced by a label
    ("Some context without a full stop\n\n", True),  # a new paragraph
    ("We agreed on the following for the billing worker\n", False),  # a wrapped line
    ("See the note below, i.e. ", False),  # continues after an abbreviation
])
def test_a_sentence_starts_a_turn_paragraph_line_or_follows_a_finished_one(before,
                                                                         kept_expected):
    kept, reasons = _run([(HT, before + TYPED)], TYPED, TYPED, turn=0)
    assert (kept is not None) is kept_expected, reasons
    if not kept_expected:
        assert "quote.whole.partial" in reasons, reasons


def test_a_sentence_inside_a_shown_part_of_a_sliced_turn_is_kept():
    text = _exact(800, "alpha") + " " + OBS + " " + _exact(3000, "beta")
    view = _view([(HT, ASK), (AS, text)])
    parts = visible_slices(view)[1]
    assert len(parts) > 1 and parts[0].start == 0 and parts[0].end < len(text)
    kept, reasons = _run([], OBS, OBS, turn=1, view=view)
    assert kept is not None, reasons
    assert kept.span_ref.char_start == text.index(OBS) == 801 and _cited(view, kept) == OBS


def test_a_part_boundary_never_hides_a_suffix_of_the_sentence():
    text = _exact(1829, "alpha") + " " + LONG + " " + _exact(2000, "beta")
    view = _view([(HT, ASK), (AS, text)])
    first = visible_slices(view)[1][0]
    lo = text.index(LONG)
    assert lo == 1830 and lo < first.end < lo + len(LONG), "the first part must cut LONG"
    shown = text[lo:first.end].rstrip()
    assert MAX_QUOTE_WORDS < len(shown.split()) <= MAX_VERBATIM_WORDS
    whole, why = _run([], LONG, LONG, turn=1, view=view)
    assert whole is None and "quote.whole.unshown" in why, why
    prefix, why = _run([], shown, shown, turn=1, view=view)
    assert prefix is None and "quote.whole.partial" in why, why


def test_a_part_that_opens_mid_sentence_is_not_a_sentence_start():
    start = 2600
    text = (_exact(start - 1, "alpha") + " " + LONG + " "
            + _exact(1129 - len(LONG), "omega"))  # the tail opens 30 characters into LONG
    view = _view([(HT, ASK), (AS, text)])
    tail = visible_slices(view)[1][-1]
    assert text.index(LONG) == start < tail.start < start + len(LONG)
    shown = text[tail.start:start + len(LONG)]
    assert shown.endswith(".") and MAX_QUOTE_WORDS < len(shown.split()) <= MAX_VERBATIM_WORDS
    kept, why = _run([], shown, shown, turn=1, view=view)
    assert kept is None and "quote.whole.partial" in why, why


# -- refused: anything looser than one whole, plain, visible sentence ---------------------
@pytest.mark.parametrize(("turns", "claim", "quote", "turn", "kind", "reason"), [
    ([(HT, TYPED)], TYPED.split(" so that")[0] + ".", TYPED, 0, "knowledge_doc",
     "quote.whole.claim"),
    ([(HT, TYPED)], TYPED, TYPED, None, "knowledge_doc", "quote.whole.quote_turn"),
    ([(HT, ASK), ("human_pasted", OBS)], OBS, OBS, 1, "knowledge_doc", "quote.whole.author"),
    ([(HT, ASK), ("tool_result", OBS)], OBS, OBS, 1, "knowledge_doc", "quote.whole.author"),
    ([(HT, ASK), ("peer_agent", OBS)], OBS, OBS, 1, "knowledge_doc", "quote.whole.author"),
    ([(HT, TYPED)], TYPED, TYPED, 0, "workflow", "quote.whole.kind"),
    ([(HT, TYPED[:-1] + "?")], TYPED[:-1] + "?", TYPED[:-1] + "?", 0, "knowledge_doc",
     "quote.whole.mood"),
    ([(HT, "Draft idea: " + TYPED)], "Draft idea: " + TYPED, "Draft idea: " + TYPED, 0,
     "knowledge_doc", "quote.whole.mood"),
    ([(HT, TYPED.replace("can still", "might"))], TYPED.replace("can still", "might"),
     TYPED.replace("can still", "might"), 0, "knowledge_doc", "quote.whole.mood"),
    ([(HT, TYPED + " That rule was wrong.")], TYPED, TYPED, 0, "knowledge_doc",
     "quote.whole.denied"),
    ([(HT, "It is a mistake to say the following:\n" + TYPED)], TYPED, TYPED, 0,
     "knowledge_doc", "quote.whole.denied"),
    ([(HT, ASK), (AS, OBS), (HT, "No, that is wrong, the worker drops the timezone.")],
     OBS, OBS, 1, "knowledge_doc", "quote.whole.denied"),
    ([(HT, OBS + " " + TYPED)], OBS + " " + TYPED, OBS + " " + TYPED, 0, "knowledge_doc",
     "quote.length"),
    ([(HT, "Two notes. " + JOINED)], JOINED, JOINED, 0, "knowledge_doc", "quote.whole.partial"),
    ([(HT, TYPED)], CLIPPED, CLIPPED, 0, "knowledge_doc", "quote.whole.partial"),
    ([(HT, "Keep the export small, e.g. " + TYPED)], TYPED, TYPED, 0, "knowledge_doc",
     "quote.whole.partial"),
    ([(HT, TYPED.replace("refuse", "re\u200bfuse"))], TYPED.replace("refuse", "re\u200bfuse"),
     TYPED.replace("refuse", "re\u200bfuse"), 0, "knowledge_doc", "quote.whole.hidden"),
    ([(HT, TYPED.replace(" charge.", " charge <!-- except on Fridays -->."))],
     TYPED.replace(" charge.", " charge <!-- except on Fridays -->."),
     TYPED.replace(" charge.", " charge <!-- except on Fridays -->."), 0, "knowledge_doc",
     "quote.whole.hidden"),
    ([(HT, "```\n" + TYPED + "\n```")], TYPED, TYPED, 0, "knowledge_doc", "quote.whole.code"),
    ([(HT, TYPED.replace("the billing worker", "`uv run billing --refuse`"))],
     TYPED.replace("the billing worker", "`uv run billing --refuse`"),
     TYPED.replace("the billing worker", "`uv run billing --refuse`"), 0, "knowledge_doc",
     "quote.whole.code"),
    ([(HT, "Two release notes. " + PUSH)], PUSH, PUSH, 0, "knowledge_doc", "quote.whole.code"),
    ([(HT, "- " + TYPED)], "- " + TYPED, "- " + TYPED, 0, "knowledge_doc",
     "quote.whole.structure"),
    ([(HT, "## " + TYPED)], "## " + TYPED, "## " + TYPED, 0, "knowledge_doc",
     "quote.whole.structure"),
    ([(HT, ASK), (AS, "I will update src/cache.py so the worker retains the timezone supplied "
      "with each event until the archive has been verified by the destination.")],
     "I will update src/cache.py so the worker retains the timezone supplied with each event "
     "until the archive has been verified by the destination.",
     "I will update src/cache.py so the worker retains the timezone supplied with each event "
     "until the archive has been verified by the destination.", 1, "knowledge_doc",
     "quote.whole.narration"),
    ([(HT, ASK), (AS, "Please " + OBS[0].lower() + OBS[1:])],
     "Please " + OBS[0].lower() + OBS[1:], "Please " + OBS[0].lower() + OBS[1:], 1,
     "knowledge_doc", "quote.whole.narration"),
    ([(HT, ASK), (AS, OBS), (HT, "Agreed. " + OBS)], OBS, OBS, 2, "knowledge_doc",
     "quote.whole.echo"),
    ([(HT, TYPED + " " + TYPED)], TYPED, TYPED, 0, "knowledge_doc", "quote.whole.ambiguous"),
    ([(HT, TYPED)], TYPED.lower(), TYPED.lower(), 0, "knowledge_doc", "quote.whole.inexact"),
    ([(HT, TYPED.replace(" so that", "  so that"))], TYPED, TYPED, 0, "knowledge_doc",
     "quote.whole.inexact"),
    ([(HT, TYPED.replace("purchase", "item"))], TYPED, TYPED, 0, "knowledge_doc",
     "quote.whole.not_found"),
])
def test_anything_looser_than_one_whole_plain_sentence_is_refused(turns, claim, quote, turn,
                                                                  kind, reason):
    kept, reasons = _run(turns, claim, quote, kind=kind, turn=turn)
    assert kept is None and reason in reasons, reasons


def test_punctuation_runs_overlong_quotes_and_missing_anchors_are_refused():
    padded = "— " * 21 + "src/cache.py"
    assert "quote.whole.length" in _run([(HT, padded)], padded, padded, turn=0)[1]
    over = TYPED[:-1] + (" during the nightly reconciliation window and the weekly audit of "
                         "every regional ledger export.")
    assert len(over.split()) > MAX_VERBATIM_WORDS
    assert "quote.length" in _run([(HT, over)], over, over, turn=0)[1]
    plain = ("Always wait for the team lead to confirm the plan before starting any of the long "
             "running jobs that touch the shared customer records.")
    assert "quote.whole.anchor" in _run([(HT, plain)], plain, plain, turn=0,
                                        anchors=("records",))[1]
    # a declared multi-word domain phrase is a named anchor
    kept, reasons = _run([(HT, plain)], plain, plain, turn=0, anchors=("shared customer records",))
    assert kept is not None, reasons


def test_profile_statements_keep_the_direct_self_report_rule():
    bio = ("My personal website at alice.example.test runs the same src/cache.py build that we "
           "ship to the customers every second Tuesday of the month.")
    kept, reasons = _run([(HT, bio), (AS, "Noted.")], bio, bio, turn=0, reader="private")
    assert kept is None and any(r.startswith(("profile.", "quote.whole.profile"))
                                for r in reasons), reasons
    hosted = ("Keep the dashboards for src/cache.py on grafana.example.test reachable only from "
              "the office network until the new single sign-on proxy has been fully verified.")
    kept, reasons = _run([(HT, "One more note. " + hosted)], hosted, hosted, turn=0,
                         bucket="personal")
    assert kept is None and "profile.whole_sentence" in reasons, reasons


def test_promotion_and_hidden_turn_safeguards_still_apply():
    # An assistant memory map stating an imperative ("must") is never promoted.
    view = _view([(HT, ASK), (AS, OBS)])
    kept, reasons = _run([], OBS, OBS, kind="memory_map", turn=1, view=view)
    assert kept is None and any(r.startswith(("injection.", "promotion.")) for r in reasons)
    hidden = UnitView("cv-hidden", 0, 0, 2, ((0, HT, ASK), (1, AS, OBS)), "demo", "local_only",
                      turn_kinds={1: "thinking"})
    kept, reasons = _run([], OBS, OBS, turn=1, view=hidden)
    assert kept is None and "quote_turn.hidden" in reasons, reasons


def test_a_refused_whole_sentence_is_pruned_with_a_bounded_omission():
    view = _view([(HT, TYPED + " " + RULE)])
    good = _cand("knowledge_doc", TYPED, TYPED, ["src/cache.py"])
    good["quote_turn"] = 0
    clipped = " ".join(RULE.split()[:24])
    bad = _cand("rule", clipped, clipped, ["src/cache.py"])
    bad["quote_turn"] = 0
    disp = _disposition(view, [good, bad])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK, prune_invalid=True)
    assert result.ok and [c.quote for c in result.decisions[view.unit_id].candidates] == [TYPED]
    (omission,) = result.omissions
    assert (omission.index, omission.check, omission.reason) == (1, "C3_quote",
                                                                 "quote.whole.partial")
    assert clipped not in json.dumps(omission.to_dict())


def test_ordinary_quotes_short_fixes_and_self_reports_are_unchanged():
    said = "The billing worker in src/cache.py refuses the second charge for a duplicate order."
    excerpt = "billing worker in src/cache.py refuses the second charge for a duplicate order"
    view = _view([(HT, ASK), (AS, said)])
    kept, reasons = _run([], "The " + excerpt, excerpt, turn=1, view=view)
    assert kept is not None and kept.quote == excerpt, reasons
    # a clipped ordinary quote still cannot shed the limit of the sentence it was cut from
    clipped = "worker in src/cache.py must retain the timezone supplied with each event"
    kept, reasons = _run([(HT, ASK), (AS, OBS)], "The analytics " + clipped, clipped, turn=1)
    assert kept is None and "support.condition" in reasons, reasons
    short = "Never use src/cache.py on Windows."
    kept, reasons = _run([(HT, short)], short, short)
    assert kept is not None, reasons
    # a typed instruction of up to 25 words still qualifies as a short fix, paraphrased
    fix = ("Apply the schema migration in src/cache.py before processing the support tickets, "
           "except when the archive was produced by the version 2 converter.")
    kept, reasons = _run([(HT, fix)], "Apply the src/cache.py schema migration before "
                         "processing support tickets, except when the archive was produced by "
                         "the version 2 converter.", fix)
    assert kept is not None, reasons
