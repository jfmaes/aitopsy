"""``review-loss`` review-only paraphrase leads and paging (``leads_paraphrase_review``).

Held documents cite private reasoning. A visible turn of the same frozen unit restates the
statement in other word order: that is listed for review, never verified, never named in
text, and never matched when the scope, a value, a qualifier, the subject, the case of an
identifier or the polarity changed, when it is a question, plan, list item or quotation of
a withdrawn claim, or when another visible turn of the unit contradicts it.
"""

from __future__ import annotations

import contextlib
import json
import shlex

import pytest
from loss_board_fixtures import PROJECT, Case, files, seed, write
from proposal_fixtures import isolate, make_cli

from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import loss_paraphrase as lp
from aitopsy.pipeline.loss_review import COUNTERS

CANARY = "PRIVATE_REASONING"


def claim(i: int) -> str:
    return f"Always page Lumen{i} exports in src/exporter.py by 25 rows for the audit."


def reordered(i: int) -> str:
    return f"For the audit, always page Lumen{i} exports in src/exporter.py by 25 rows."


def held(i: int, *visible: tuple[str, str, str], statement: str | None = None) -> Case:
    """A document held because its only citation is private reasoning (turn 1)."""
    turns = [("human_typed", "text", "Look at src/exporter.py for the audit."),
             ("assistant", "thinking", f"{CANARY} {i}. {claim(i)}"), *visible]
    return Case(statement or claim(i), turns)


def typed(text: str) -> tuple[str, str, str]:
    return ("human_typed", "text", text)


def said(text: str) -> tuple[str, str, str]:
    return ("assistant", "text", text)


# -- the lexical matcher itself ---------------------------------------------------------
def test_one_phrase_may_move_but_nothing_may_be_scrambled() -> None:
    words = ["page", "lumen", "export", "path", "row"]
    assert lp.one_move(words, [words[-1], *words[:-1]])  # a trailing phrase moved first
    assert lp.one_move(words, ["page", "export", "path", "lumen", "row"])
    assert lp.one_move(words, list(words))
    assert not lp.one_move(words, ["page", "path", "export", "lumen", "row"])  # swapped
    assert not lp.one_move(words, ["lumen", "page", "path", "export", "row"])  # two moves
    assert not lp.one_move(words, [*words, "row"])


@pytest.mark.parametrize("text,same", [
    (reordered(3), True),
    (reordered(3).replace("the audit", "the release"), False),      # changed scope
    (reordered(3).replace("25 rows", "26 rows"), False),             # changed value
    (reordered(3).replace("always", "never"), False),                # negated
    (reordered(3).replace("always", "only"), False),                 # changed qualifier
    (reordered(3).replace("Lumen3", "lumen3"), False),               # changed case
    ("For the audit, always page src/exporter.py exports in Lumen3 by 25 rows.", False),
    (reordered(3).replace("rows.", "rows in staging."), False),      # an extra word
])
def test_same_words_needs_every_word_value_and_qualifier(text: str, same: bool) -> None:
    mine = lp.piece([claim(3)])
    assert lp.same_words(mine, lp.piece([text])) is same


def test_questions_plans_and_hedges_are_not_plain() -> None:
    for text in ("Should we always page Lumen3 exports in src/exporter.py by 25 rows?",
                 "Let's always page Lumen3 exports in src/exporter.py by 25 rows.",
                 "I will always page Lumen3 exports in src/exporter.py by 25 rows.",
                 "Maybe always page Lumen3 exports in src/exporter.py by 25 rows.",
                 "If needed, always page Lumen3 exports in src/exporter.py by 25 rows."):
        assert not lp.piece([text]).plain, text
    assert lp.piece([reordered(3)]).plain


# -- the command ---------------------------------------------------------------------------
CASES = {
    "typed": held(0, typed(reordered(0))),
    "assistant": held(1, said(reordered(1))),
    "two_turns": held(2, typed(reordered(2)), said(reordered(2))),
    "question_first": held(3, typed("Should we always page Lumen3 exports in "
                                    "src/exporter.py by 25 rows for the audit?"),
                           said(reordered(3))),
    "changed_scope": held(4, typed(reordered(4).replace("the audit", "the release"))),
    "added_limit": held(5, typed(reordered(5)[:-1] + ", but only in staging.")),
    "scrambled": held(6, typed("For the audit, always page src/exporter.py exports in Lumen6 "
                               "by 25 rows.")),
    "case": held(7, typed(reordered(7).replace("Lumen7", "LUMEN7"))),
    "plan": held(8, typed("Let's always page Lumen8 exports in src/exporter.py by 25 rows "
                          "for the audit.")),
    "list_item": held(9, typed("Notes:\n- " + reordered(9))),
    "framed": held(10, typed("It is wrong to say: " + reordered(10))),
    "retracted": held(11, said(reordered(11) + " That advice was wrong.")),
    "contested": held(12, said(reordered(12)), typed("No, that is wrong.")),
    "competing_negation": held(13, typed(reordered(13)),
                               said(reordered(13).replace("always", "never"))),
    "competing_value": held(14, typed(reordered(14)),
                            said(reordered(14).replace("25 rows", "30 rows"))),
    "suppressed_turn": Case(claim(15), [typed("Look at src/exporter.py for the audit."),
                                        ("assistant", "thinking", f"{CANARY} 15."),
                                        typed(reordered(15))], suppress=((2, 2),)),
    "pasted_copy_of_withdrawn": Case(claim(16), [
        typed("Look at src/exporter.py for the audit."), typed(reordered(16)),
        ("assistant", "thinking", f"{CANARY} 16."), said(reordered(16))],
        cite=2, suppress=((1, 1),)),
    "personal": held(17, typed("I previously worked at Lisbonia as an operations analyst. "
                               + reordered(17))),
    "code": held(18, said("```text\n" + reordered(18) + "\n```")),
    "colon_frame": held(19, said("Here is what the old notes claimed:\n" + reordered(19))),
    "verbatim": held(20, typed(claim(20)), said(reordered(20))),
}
POSITIVE = {"typed": ["human_typed"], "assistant": ["assistant"],
            "two_turns": ["human_typed", "assistant"], "question_first": ["assistant"]}


@pytest.fixture
def board(tmp_path, monkeypatch):
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    return cli, seed(root, CASES)


def test_only_credible_restatements_become_review_only_leads(board) -> None:
    cli, labels = board
    before = files(cli.root)
    detail = cli("review-loss", "--run", "r", "--limit", "200")
    counts = cli("review-loss", "--run", "r", "--limit", "0")
    assert set(counts) == {"schema", "ok", "limit", "counts"} and counts["counts"] == detail[
        "counts"]
    c = detail["counts"]
    leads = {e["document"]: e for e in detail["examples"] if e.get("lead") == "paraphrase_review"}
    found = {label for label, info in labels.items() if info["aid"] in leads}
    assert found == set(POSITIVE)
    assert c["leads_paraphrase_review"] == len(POSITIVE)
    assert c["leads_verified"] == c["lead_support_spans"] == 1  # the verbatim one stays exact
    assert sum(c[k] for k in COUNTERS if k.startswith("leads_")) == c["documents_held"]
    for label, authors in POSITIVE.items():
        lead = leads[labels[label]["aid"]]
        assert lead["kind"] == "lead" and lead["review_only"] is True
        assert lead["hold"] == "reasoning" and lead["project_key"] == PROJECT
        assert lead["support_authors"] == authors
        assert len(lead["support"]) == len(lead["open"]) == len(authors)
        for ref, command in zip(lead["support"], lead["open"], strict=True):
            argv = shlex.split(command)
            assert argv == ["aitopsy", "show", ref, "--run", "r", "--project", PROJECT]
            shown = cli(*argv[1:])
            assert shown["verified"] is True and shown["text"] == reordered(
                int(labels[label]["statement"].split("Lumen")[1].split()[0]))
    verified = [e for e in detail["examples"] if e.get("lead") == "verified"]
    assert [e["document"] for e in verified] == [labels["verbatim"]["aid"]]
    assert files(cli.root) == before


def test_no_text_hidden_citation_or_withdrawn_excerpt_is_output(board) -> None:
    cli, labels = board
    detail = cli("review-loss", "--run", "r", "--limit", "200")
    text = json.dumps(detail)
    for word in (CANARY, "Lumen", "exporter", "Lisbonia", "staging", "wrong", "old notes"):
        assert word not in text
    for info in labels.values():
        assert info["refs"][info["cite"]] not in text  # the rejected citation never appears
    assert labels["suppressed_turn"]["refs"][2] not in text
    actions = {a["reason"]: a for a in detail["actions"]}
    assert "leads_paraphrase_review" in actions and "leads_verified" in actions
    assert actions["leads_paraphrase_review"]["meaning"] != actions["leads_verified"]["meaning"]
    assert "not verified" in actions["leads_paraphrase_review"]["meaning"]


def test_pages_are_disjoint_ordered_and_reach_every_example(board) -> None:
    cli, _labels = board
    everything = cli("review-loss", "--run", "r", "--limit", "200")
    assert "next_offset" not in everything and everything["examples_truncated"] is False
    shown: list[dict] = []
    page = cli("review-loss", "--run", "r", "--limit", "3")
    for _ in range(50):
        assert page["counts"] == everything["counts"]
        shown.extend(page["examples"])
        if page.get("next_offset") is None:
            break
        assert page["next_offset"] == len(shown) and page["examples_truncated"] is True
        page = cli("review-loss", "--run", "r", "--limit", "3", "--offset", str(len(shown)))
    assert shown == everything["examples"]
    kinds = [(e["kind"], e.get("lead")) for e in shown]
    assert kinds.index(("lead", "paraphrase_review")) > kinds.index(("lead", "verified"))
    assert max(i for i, k in enumerate(kinds) if k[0] == "lead") < min(
        i for i, k in enumerate(kinds) if k[0] == "held")
    beyond = cli("review-loss", "--run", "r", "--limit", "5", "--offset", "100000")
    assert beyond["examples"] == [] and "next_offset" not in beyond
    assert cli.refused("review-loss", "--run", "r", "--offset", "-1")["code"] == "usage_error"


def test_a_statement_failing_its_own_check_is_not_restated(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    fact = claim(40)
    other = fact.replace("25 rows", "45 rows")
    cases = {
        # The statement passed; only its rationale failed: a restatement may be reviewed.
        "rationale": Case(fact, [typed(fact), said(reordered(40))], cite=0,
                          rationales=[fact.replace("25 rows", "90 rows")]),
        # The statement itself misstates its citation: never matched elsewhere.
        "statement": Case(other, [typed(fact), said(reordered(40).replace("25", "45"))],
                          cite=0),
    }
    labels = seed(root, cases)
    detail = cli("review-loss", "--run", "r", "--limit", "50")
    c = detail["counts"]
    assert c["held_unsupported"] == 2
    assert c["unsupported_section_rationale"] == c["unsupported_section_statement"] == 1
    assert c["leads_paraphrase_review"] == 1
    outcome = {e["document"]: e["lead"] for e in detail["examples"] if "lead" in e}
    assert outcome[labels["rationale"]["aid"]] == "paraphrase_review"
    assert outcome[labels["statement"]["aid"]] != "paraphrase_review"
    assert "90 rows" not in json.dumps(detail) and "Lumen" not in json.dumps(detail)


def test_another_project_or_a_later_edit_never_supports(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    labels = seed(root, {"elsewhere": held(50, typed(reordered(50))),
                         "later": held(51, typed("Look again at the exporter notes."))})
    # The document claims another project than the one its evidence was frozen in.
    write(root, "UPDATE artifacts SET project_key = 'harbor-b' WHERE artifact_id = ?",
          (labels["elsewhere"]["aid"],))
    with contextlib.closing(open_projection(root / "state" / "projection.sqlite")) as proj, proj:
        proj.execute("UPDATE projection_turns SET text = ?, source_revision = 'v2' WHERE "
                     "conv_id = ? AND turn_index = 2",
                     (reordered(51), labels["later"]["conv"]))
    c = cli("review-loss", "--run", "r", "--limit", "0")["counts"]
    assert c["leads_paraphrase_review"] == 0 and c["documents_held"] == 2
