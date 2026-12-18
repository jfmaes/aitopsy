"""A choice comes from the statement that makes the decision (plan item 162).

"We compared the annual and monthly plans in src/cost.py. We chose the monthly plan."
never supports "We chose the annual plan in src/cost.py.": the option a statement gives
to a selection verb ("chose", "picked", "selected", "settled on", "Use") needs a cited
decision that selects it. A comparison, an evaluated list or the rejected side of a choice
in another sentence or clause names an alternative, not the decision. The file reference
of the comparison is kept when the decided option is clear, two choices actually made
are both kept, and an option licensed by other exact evidence ("The annual plan is still
used ...") stays citable. Every session, state directory, config and sink is synthetic
and under ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_assignments as assignments
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

PLANS = "We compared the annual and monthly plans in src/cost.py. We chose the monthly plan."
LOGIN = ("We reviewed two login options in src/auth.py. "
         "We selected the backup key over the email link.")
INDEX = ("We considered making the index public in src/index.py. "
         "We chose to keep the index private.")
STORE = "We evaluated Redis and SQLite in src/store.py and settled on SQLite."
TREES = "We compared the oak and maple samples in src/floor.py. The team picks maple."
PORTAL = ("We compared the old portal and the new portal in src/ui.py. "
          "The old portal was chosen.")
CABLE = "We picked the red cable in src/wire.py after comparing the red cable and the gray cable."
BOTH = ("We compared the annual and monthly plans in src/cost.py. "
        "We chose the annual plan for staff and the monthly plan for contractors.")
TWICE = ("We compared Cedar and Elm in src/store.py. We chose Elm for the archive. "
         "We also chose Cedar for the cache.")
APART = "We chose Elm for storage in src/store.py. We picked Oak for the floor."
STILL = ("We chose the monthly plan in src/cost.py. "
         "The annual plan is still used for legacy accounts.")
ALSO = ("We selected the backup key over the email link in src/auth.py. "
        "Use the email link for account recovery.")
FORMER = "We used the old exporter in src/data.py until June and now use the local one."

ALTERED = [
    # an alternative of a comparison in another sentence, with an omitted plural head
    (PLANS, "We chose the annual plan in src/cost.py.", "annual plan", "monthly plan"),
    # a rejected alternative given as a Use instruction
    (LOGIN, "Use the email link in src/auth.py.", "email link", "backup key"),
    # a considered action given as the decision
    (INDEX, "We chose to make the index public in src/index.py.",
     "make the index public", "keep the index private"),
    # an evaluated alternative in an earlier clause of the same sentence
    (STORE, "We settled on Redis in src/store.py.", "Redis", "SQLite"),
    # inflection of the verb and of the shared head
    (TREES, "The team picked the oak samples in src/floor.py.", "oak samples", "maple"),
    (PLANS, "We select the annual plans in src/cost.py.", "annual plans", "monthly plan"),
    # a repeated head and a passive decision
    (PORTAL, "We chose the new portal for src/ui.py.", "new portal", "old portal"),
    (PORTAL, "Use the new portal in src/ui.py.", "new portal", "old portal"),
    # the alternative of a comparison in a trailing clause
    (CABLE, "We picked the gray cable in src/wire.py.", "gray cable", "red cable"),
]

KEPT = [
    # the decided option, with the file of the comparison
    (PLANS, "We chose the monthly plan in src/cost.py."),
    (LOGIN, "Use the backup key in src/auth.py."),
    (INDEX, "We chose to keep the index private in src/index.py."),
    (STORE, "We settled on SQLite in src/store.py."),
    (TREES, "The team picked maple in src/floor.py."),
    (PORTAL, "We chose the old portal for src/ui.py."),
    (CABLE, "We picked the red cable in src/wire.py."),
    # contrasting choices actually made, and independently chosen items
    (BOTH, "We chose the annual plan for staff in src/cost.py."),
    (BOTH, "We chose the monthly plan for contractors in src/cost.py."),
    (TWICE, "We chose Cedar for the cache in src/store.py."),
    (TWICE, "We chose Elm for the archive in src/store.py."),
    (APART, "We picked Oak for the floor in src/store.py."),
    # other exact supporting evidence for the item
    (STILL, "The annual plan is still used for legacy accounts in src/cost.py."),
    (ALSO, "Use the email link for account recovery in src/auth.py."),
    # a word evidence reads as a number ("one") is still the same word
    (FORMER, "We now use the local one in src/data.py."),
    # no decision to compare with, a negated or a planned selection
    ("We compared the annual and monthly plans in src/cost.py.",
     "We compared the annual plan in src/cost.py."),
    (PLANS, "We did not choose the annual plan in src/cost.py."),
    (PLANS, "We might choose the annual plan in src/cost.py."),
]


def _excerpts(quote: str) -> list[lex.Sentence]:
    return lex.sentences(quote, evidence=True)


@pytest.mark.parametrize(("quote", "claim", "stated", "cited"), ALTERED)
def test_the_option_needs_the_sentence_that_decides(quote: str, claim: str, stated: str,
                                                    cited: str) -> None:
    got = assignments.unsupported_choice(lex.analyse(claim), _excerpts(quote))
    assert got == (stated, cited), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_decided_or_otherwise_licensed_option_is_kept(quote: str, claim: str) -> None:
    assert assignments.unsupported_choice(lex.analyse(claim), _excerpts(quote)) is None, claim


@pytest.mark.parametrize("quote", sorted({q for q, *_ in ALTERED + KEPT}))
def test_every_cited_sentence_supports_itself(quote: str) -> None:
    sents = _excerpts(quote)
    for sent in sents:
        assert assignments.unsupported_choice(lex.analyse(sent.text), sents) is None, sent.text


def test_a_clipped_citation_keeps_its_reading() -> None:
    # a decision cut off before its object decides nothing
    clipped = _excerpts("We compared the annual and monthly plans in src/cost.py. We chose")
    assert assignments.unsupported_choice(
        lex.analyse("We chose the annual plan in src/cost.py."), clipped) is None
    # a clip that keeps the decision still decides it
    clip = _excerpts("annual and monthly plans in src/cost.py. We chose the monthly plan")
    assert assignments.unsupported_choice(
        lex.analyse("We chose the annual plan in src/cost.py."), clip) == (
            "annual plan", "monthly plan")


def test_reading_is_bounded_on_hostile_text() -> None:
    options = " and ".join(f"o{i}" for i in range(500))
    quote = f"We compared {options} in src/x.py. " + " ".join(
        f"We chose o{i}." for i in range(200))
    sents = _excerpts(quote)
    claim = lex.analyse("We chose " + ", ".join(f"o{i}" for i in range(400)) + ".")
    got = assignments.unsupported_choice(claim, sents)
    assert got is None or len(got) == 2


@pytest.mark.parametrize(("quote", "claim", "stated", "cited"), ALTERED)
def test_check_support_refuses_an_undecided_option(quote: str, claim: str, stated: str,
                                                   cited: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


# Faithful restatements the whole check keeps (the negated, planned and undecided rows of
# KEPT are left to other readings; the private index row is refused before this reading).
FAITHFUL = [row for row in KEPT[:15]
            if row[1] != "We chose to keep the index private in src/index.py."]


@pytest.mark.parametrize(("quote", "claim"), FAITHFUL)
def test_check_support_keeps_a_faithful_choice(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize(("words", "equivalent", "wrong"), [
    ("two retries", "2 retries", "3 retries"),
    ("one backup per day", "1 backup per day", "1 backup per hour"),
    ("less than 20 jobs", "< 20 jobs", "<= 20 jobs"),
])
def test_a_numeric_limit_is_not_a_choice_between_two_options(words, equivalent, wrong):
    rule = "Use {} for the customer import policy in src/queue.py."
    assert check_support(rule.format(equivalent), [rule.format(words)])
    assert not check_support(rule.format(wrong), [rule.format(words)])


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
def _setup(root: Path) -> Cli:
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(root / "kb.sqlite"))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    return Cli(root / "state", config)


def _session(home: Path, workspace: Path, rows: list[tuple[str, str]]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000162"
    log = home / ".claude" / "projects" / "-ws-decided" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"decided-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _deliver(root: Path, quote: str, claim: str) -> dict[str, Any]:
    cli = _setup(root)
    alpha = root / "projects" / "alpha"
    _session(root / "home", alpha,
             [("user", quote), ("assistant", "I will record the decision.")])
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "decided-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    anchor = next(w.rstrip(".,") for w in quote.split() if w.startswith("src/"))
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the decision", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}],
    }]}
    (root / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    code, _reply = cli.raw("work", "submit", lease["lease_id"], str(root / "answer.json"))
    if code:
        return {"rejected": True}
    result = cli("run", "--plan", plan)
    assert result["status"] == "COMPLETED", json.dumps(result, default=str)[:1500]
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    with contextlib.closing(sqlite3.connect((root / "kb.sqlite").resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        bodies = [str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]
    key = project_key_for_path(str(alpha))
    hits = [r for r in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if r["kind"] == "knowledge_doc"]
    opened = [cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
              for hit in hits for ref in hit["citations"]]
    return {"checks": len(report["invariants"]), "bodies": bodies,
            "opened": [o["verified"] and o["text"] == quote for o in opened]}


@pytest.mark.parametrize(("quote", "claim"), [
    (PLANS, "We chose the annual plan in src/cost.py."),
    (LOGIN, "Use the email link in src/auth.py."),
    (STORE, "We settled on Redis in src/store.py."),
])
def test_cli_refuses_an_option_no_cited_decision_selects(tmp_path: Path, quote: str,
                                                          claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (PLANS, "We chose the monthly plan in src/cost.py."),
    (LOGIN, "Use the backup key in src/auth.py."),
    (STORE, "We settled on SQLite in src/store.py."),
])
def test_cli_delivers_the_decided_option_with_its_file(tmp_path: Path, quote: str,
                                                       claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
