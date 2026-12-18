"""Each trigger or time keeps its own consequence, even when one sentence holds several rules.

"When the auditor signs src/gate.py, promote the node; when the auditor locks the vault,
halt the worker." never supports "When the auditor signs src/gate.py, halt the worker", and
no rule lends another rule's object ("the worker") or place ("in the vault") to its main
action. A pronoun of the cited consequence ("promote it") may still be named. Synthetic
text only.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as main
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support

SIGN = "When the auditor signs src/gate.py, promote the node"
LOCK = "when the auditor locks the vault, halt the worker"

# (evidence, unsupported claim): a trigger or time with the words of another rule.
WRONG = [
    # several rules in one sentence: a semicolon, "but when", a repeated time word
    ([f"{SIGN}; {LOCK}."], "When the auditor signs src/gate.py, halt the worker."),
    ([f"{LOCK[0].upper()}{LOCK[1:]}; {SIGN[0].lower()}{SIGN[1:]}."],
     "When the auditor signs src/gate.py, halt the worker."),
    ([f"{SIGN}; {LOCK}."], "Halt the worker when the auditor signs src/gate.py."),
    ([f"{SIGN}, but {LOCK}."], "When the auditor signs src/gate.py, halt the worker."),
    (["After review in src/gate.py, accept the request; after rejection, close the case."],
     "After review in src/gate.py, close the case."),
    (["Once the import completes in src/review.py, record the result; once the backup "
      "completes, close the ticket."], "Once the import completes in src/review.py, "
                                       "close the ticket."),
    (["Publish the report when officers approve src/gate.py; archive the draft when the "
      "clerk files the invoice."], "Archive the draft when officers approve src/gate.py."),
    # dated rules
    (["On Monday in src/ops.py, inspect the receipt. On Tuesday, pay the vendor."],
     "On Monday in src/ops.py, pay the vendor."),
    (["On Monday in src/ops.py, inspect the receipt; on Tuesday, pay the vendor."],
     "On Monday in src/ops.py, pay the vendor."),
    (["On Monday in src/ops.py, inspect the receipt. On Tuesday, pay the vendor."],
     "Pay the vendor on Monday in src/ops.py."),
    # an object or a place lent by another rule, in one quote or across quotes
    ([f"{SIGN}. When the auditor locks the vault, halt the worker."],
     "When the auditor signs src/gate.py, promote the node and the worker."),
    ([f"{SIGN}.", "When the auditor locks the vault, halt the worker."],
     "When the auditor signs src/gate.py, promote the node and the worker."),
    ([f"{SIGN}. When the auditor locks the vault, halt the worker."],
     "When the auditor signs src/gate.py, promote the node in the vault."),
    ([f"{SIGN}; {LOCK}."], "When the auditor signs src/gate.py, promote the node in the vault."),
    (["When the report arrives in src/pay.py, call the clerk. If the review fails, notify "
      "the officer."], "When the report arrives in src/pay.py, call the clerk and the officer."),
    (["When the report arrives in src/pay.py, call the clerk; if the review fails, notify "
      "the officer."], "Call the clerk and the officer when the report arrives in src/pay.py."),
]

# (evidence, faithful claim)
FAITHFUL = [
    ([f"{SIGN}; {LOCK}."], f"{SIGN}."),
    ([f"{SIGN}; {LOCK}."], f"{SIGN}; {LOCK}."),
    ([f"{SIGN}; {LOCK}."], "Promote the node when the auditor signs src/gate.py."),
    ([f"{SIGN}; {LOCK}."], "When the auditor locks the vault, halt the worker."),
    ([f"{SIGN}, but {LOCK}."], "Once the auditor signs src/gate.py, promote the node."),
    ([f"{SIGN}, but {LOCK}."], "When the auditor signs src/gate.py, the node is promoted."),
    (["After review in src/gate.py, accept the request; after rejection, close the case."],
     "After review in src/gate.py, accept the request."),
    (["On Monday in src/ops.py, inspect the receipt. On Tuesday, pay the vendor."],
     "On Monday in src/ops.py, inspect the receipt."),
    (["On Monday in src/ops.py, inspect the receipt; on Tuesday, pay the vendor."],
     "Inspect the receipt on Monday in src/ops.py."),
    # the same trigger twice may be joined, also inside one sentence
    (["When the auditor signs src/gate.py, promote the node; when the auditor signs "
      "src/gate.py, notify the clerk."],
     "When the auditor signs src/gate.py, promote the node and notify the clerk."),
    # a shortened consequence
    (["When the auditor signs src/gate.py, delete the stale keys and rotate the vault; "
      "when the vault locks, halt the queue."],
     "When the auditor signs src/gate.py, rotate the vault."),
    # a pronoun named by another cited sentence, in one quote or across quotes
    (["The primary node stores the ledger. When the auditor signs src/gate.py, promote it."],
     "When the auditor signs src/gate.py, promote the primary node."),
    (["When the primary node fails, page the admin. When the auditor signs src/gate.py, "
      "promote it."], "When the auditor signs src/gate.py, promote the primary node."),
    (["When the primary node fails, page the admin.",
      "When the auditor signs src/gate.py, promote it."],
     "When the auditor signs src/gate.py, promote the primary node."),
]


def _id(row: tuple[list[str], str]) -> str:
    return row[1][:60]


@pytest.mark.parametrize("evidence,claim", WRONG, ids=[_id(r) for r in WRONG])
def test_a_rule_never_takes_the_words_of_another_rule(evidence: list[str], claim: str) -> None:
    assert not check_support(claim, evidence)


@pytest.mark.parametrize("evidence,claim", FAITHFUL, ids=[_id(r) for r in FAITHFUL])
def test_the_rule_itself_and_its_restatements_stay_supported(
        evidence: list[str], claim: str) -> None:
    result = check_support(claim, evidence)
    assert result, result.describe()


def _borrowed(claim: str, evidence: str) -> tuple[str, str] | None:
    sent = lex.analyse(evidence, evidence=True)
    return main.borrowed(lex.analyse(claim), sent, slots.Vocabulary.of((sent,)))


def test_the_pure_reader_names_the_word_another_rule_lends() -> None:
    joined = f"{SIGN}; {LOCK}."
    assert _borrowed("When the auditor signs src/gate.py, halt the worker.", joined) == (
        "halt", "promote")
    assert _borrowed("When the auditor signs src/gate.py, promote the node in the vault.",
                     joined) == ("vault", "promote")
    assert _borrowed(f"{SIGN}.", joined) is None
    assert _borrowed("When the auditor locks the vault, halt the worker.", joined) is None


def test_names_and_earlier_times_open_no_new_rule() -> None:
    """A path, a time inside a trigger or a list after a comma is no second rule."""
    for text in ("When the auditor signs src/when.py, promote the node.",
                 "When the auditor signs src/gate.py on Monday, promote the node.",
                 "When the auditor signs src/gate.py, promote the node, the queue and the "
                 "worker.",
                 "Promote the node, then halt the worker when the auditor signs src/gate.py."):
        sent = lex.analyse(text, evidence=True)
        assert len(main._rules(sent)) == 1, text
    assert len(main._rules(lex.analyse(f"{SIGN}; {LOCK}.", evidence=True))) == 2
    assert len(main._rules(lex.analyse(f"{SIGN}, but {LOCK}.", evidence=True))) == 2


def test_reading_many_rules_stays_bounded() -> None:
    rules = "; ".join(f"when the auditor signs src/g{k}.py, promote node {k}" for k in range(40))
    sent = lex.analyse(f"W{rules[1:]}.", evidence=True)
    started = time.perf_counter()
    for k in range(40):
        main.borrowed(lex.analyse(f"When the auditor signs src/g{k}.py, promote node 3."),
                      sent, slots.Vocabulary.of((sent,)))
    assert time.perf_counter() - started < 2.0
    assert len(main._rules(sent)) <= main._MAX_RULES


# -- a real local CLI journey: map, fold, deliver, search ----------------------------------
QUOTE = ("When the auditor signs src/gate.py, promote the node; when the auditor locks the "
         "vault, halt the worker.")
DATED = "On Monday in src/ops.py, inspect the receipt. On Tuesday, pay the vendor."
CLI_ROWS = [  # (quote, unsupported claim, faithful claim)
    (QUOTE, "When the auditor signs src/gate.py, halt the worker.",
     "Promote the node when the auditor signs src/gate.py."),
    (QUOTE, "When the auditor signs src/gate.py, promote the node in the vault.",
     "When the auditor locks the vault, halt the worker."),
    (DATED, "On Monday in src/ops.py, pay the vendor.",
     "On Monday in src/ops.py, inspect the receipt."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-707070707098"
    logs = home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = [dict(step_index=k, cwd=str(repo), ts=f"2026-03-01T10:0{k}:00Z", type="USER_INPUT",
                 text=t) for k, t in enumerate(texts)]
    for name in ("transcript.jsonl", "transcript_full.jsonl"):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _submission(lease: dict[str, Any], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    t = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == t)
    cands = []
    for claim, quote in pairs:
        row = next(r for r in unit["turns"] if quote in r.get("text", ""))
        cands.append({"kind": "knowledge_doc", "claim": claim, "quote": quote,
                      "quote_turn": row["turn"], "bucket": "general_dev",
                      "anchors": [next(w.rstrip(".,") for w in quote.split() if "/" in w)]})
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review joined rules", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def _bodies(path: Path) -> str:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return "\n".join(str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind != 'memory_map'"))


def test_the_cli_prunes_a_borrowed_consequence_and_delivers_the_rule(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    repo = tmp_path / "rules"
    repo.mkdir()
    home = tmp_path / "home"
    _session(home, repo, [QUOTE, DATED])
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan)["lease"]
    assert lease
    pairs = [(QUOTE, QUOTE), (DATED, DATED)]
    pairs += [(bad, quote) for quote, bad, _good in CLI_ROWS]
    pairs += [(good, quote) for quote, _bad, good in CLI_ROWS]
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(_submission(lease, pairs)), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    assert code == 0, reply
    data = reply["data"]
    assert data["accepted"], data
    pruned = {p["candidate_index"]: p["reason"] for p in data["pruned"]}
    n = len(CLI_ROWS)
    assert set(pruned) == set(range(2, 2 + n)), data["pruned"]
    assert all(reason.startswith("support.") for reason in pruned.values()), pruned

    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    assert cli("sync")["ok"]
    bodies = _bodies(kb)
    assert QUOTE in bodies and DATED in bodies
    for _quote, bad, _good in CLI_ROWS:
        assert bad not in bodies
