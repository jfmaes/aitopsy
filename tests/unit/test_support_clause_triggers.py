"""Each action keeps its own trigger, even when the trigger follows the action.

"Pay the vendor after approval and refund the client after review" never supports "Pay
the vendor after review": a second action that shares the sentence (after "and", "or", a
semicolon or in a sentence of its own) keeps its own prerequisite, whether it names another
verb or the same verb with another object, and whichever side the trigger stands on. A
prescriptive rule never loses the event clause that must precede or follow it ("Deploy
after the tests pass" is not "Deploy"), while a past account or a bare event noun ("after
the outage") may be incidental timing, and a list of conditions or one shared prerequisite
is never split. Synthetic text only.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as main
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support

PAY = "Pay the vendor after approval and refund the client after review in src/orders.py."
DEPLOY = "Deploy after the tests pass and restart after the migration finishes in src/orders.py."
SHIP = ("Send the invoice when the order arrives and ship the parcel when the payment clears "
        "in src/orders.py.")
CALL = "Call the porter before dinner and call the chef before lunch in src/orders.py."
GAPPED = "Call the porter before dinner and the chef before lunch in src/orders.py."
LEADING = ("When the order arrives, send the invoice and when the payment clears, ship the "
           "parcel in src/orders.py.")

# (evidence, unsupported claim)
WRONG = [
    # a trigger taken from the other action: another verb, both directions
    ([PAY], "Pay the vendor after review in src/orders.py."),
    ([PAY], "Refund the client after approval in src/orders.py."),
    ([DEPLOY], "Deploy after the migration finishes in src/orders.py."),
    ([SHIP], "Ship the parcel when the order arrives in src/orders.py."),
    ([SHIP], "When the order arrives, ship the parcel in src/orders.py."),
    (["Call the porter before dinner and ring the chef before lunch in src/orders.py."],
     "Call the porter before lunch in src/orders.py."),
    (["Pay the vendor after approval or refund the client after review in src/orders.py."],
     "Pay the vendor after review in src/orders.py."),
    # a semicolon, a period and independent evidence
    (["Deploy after the tests pass; restart after the migration finishes in src/orders.py."],
     "Deploy after the migration finishes in src/orders.py."),
    (["Pay the vendor after approval. Refund the client after review in src/orders.py."],
     "Pay the vendor after review in src/orders.py."),
    (["Pay the vendor after approval.", "Refund the client after review in src/orders.py."],
     "Pay the vendor after review in src/orders.py."),
    # the same verb with another object, said again or shared
    ([CALL], "Call the chef before dinner in src/orders.py."),
    ([GAPPED], "Call the chef before dinner in src/orders.py."),
    # triggers that open their rules
    ([LEADING], "When the order arrives, ship the parcel in src/orders.py."),
    ([LEADING], "Ship the parcel when the order arrives in src/orders.py."),
    # a mandatory trigger of a prescriptive rule dropped
    (["Deploy after the tests pass in src/orders.py."], "Deploy in src/orders.py."),
    ([DEPLOY], "Deploy in src/orders.py."),
    (["Tag the commit before the release ships in src/orders.py."],
     "Tag the commit in src/orders.py."),
    # the direction of the trigger changed
    (["Deploy after the tests pass in src/orders.py."],
     "Deploy before the tests pass in src/orders.py."),
]

# (evidence, faithful claim): exact controls, the right pairing, and lists left whole
FAITHFUL = [
    ([PAY], PAY),
    ([DEPLOY], DEPLOY),
    ([SHIP], SHIP),
    ([PAY], "Pay the vendor after approval in src/orders.py."),
    ([PAY], "Refund the client after review in src/orders.py."),
    ([PAY], "After approval, pay the vendor in src/orders.py."),
    ([CALL], "Call the chef before lunch in src/orders.py."),
    ([LEADING], "When the payment clears, ship the parcel in src/orders.py."),
    (["Pay the vendor after approval. Refund the client after review in src/orders.py."],
     "Pay the vendor after approval in src/orders.py."),
    (["Deploy after the tests pass; restart after the migration finishes in src/orders.py."],
     "Deploy after the tests pass in src/orders.py."),
    (["Pay the vendor after approval.", "Refund the client after review in src/orders.py."],
     "Refund the client after review in src/orders.py."),
    # a list of conditions and one shared requirement stay one rule
    (["Deploy after the tests pass and the build finishes in src/orders.py."],
     "Deploy after the tests pass and the build finishes in src/orders.py."),
    # an ordinary report may omit incidental timing; an unrelated fact stays
    (["We deployed after the tests passed in src/orders.py."], "We deployed in src/orders.py."),
    (["The vendor ships parcels from src/orders.py."],
     "The vendor ships parcels from src/orders.py."),
]


def _id(row: tuple[list[str], str]) -> str:
    return f"{row[1][:50]}<-{row[0][0][:30]}"


@pytest.mark.parametrize("evidence,claim", WRONG, ids=[_id(r) for r in WRONG])
def test_an_action_never_takes_or_loses_a_trigger(evidence: list[str], claim: str) -> None:
    assert not check_support(claim, evidence)


@pytest.mark.parametrize("evidence,claim", FAITHFUL, ids=[_id(r) for r in FAITHFUL])
def test_each_action_with_its_own_trigger_stays_supported(
        evidence: list[str], claim: str) -> None:
    result = check_support(claim, evidence)
    assert result, result.describe()


def _borrowed(claim: str, evidence: str) -> tuple[str, str] | None:
    sent = lex.analyse(evidence, evidence=True)
    return main.borrowed(lex.analyse(claim), sent, slots.Vocabulary.of((sent,)))


def _count(text: str) -> int:
    return len(main._rules(lex.analyse(text, evidence=True)))


def test_true_pairs_split_and_lists_stay_whole() -> None:
    for text in (PAY, DEPLOY, SHIP, CALL, GAPPED, LEADING,
                 "Close the gate if the bell rings and open the garage if the horn sounds "
                 "in src/orders.py."):
        assert _count(text) == 2, text
    for text in ("Deploy after the tests pass and the build finishes in src/orders.py.",
                 "Deploy and restart after the tests pass in src/orders.py.",
                 "After the tests pass and the build finishes, deploy in src/orders.py.",
                 "Deploy after the tests pass in src/orders.py."):
        assert _count(text) == 1, text


def test_trigger_joins_name_only_the_coordinator_of_separate_rules() -> None:
    def joins(text: str) -> list[str]:
        sent = lex.analyse(text, evidence=True)
        return [sent.text[k:k + 3] for k in sorted(main.trigger_joins(sent))]

    for text in (PAY, DEPLOY, SHIP, CALL, GAPPED, LEADING):
        assert joins(text) == ["and"], text
    assert joins("Pay the vendor after approval or refund the client after review "
                 "in src/orders.py.") == ["or "]
    assert joins("When the auditor signs src/gate.py, promote the node, but when the auditor "
                 "locks the vault, halt the worker.") == ["but"]
    for text in ("Deploy after the tests pass and the build finishes in src/orders.py.",
                 "Deploy and restart after the tests pass in src/orders.py.",
                 "After the tests pass and the build finishes, deploy in src/orders.py.",
                 "Deploy after the tests pass; restart after the migration finishes.",
                 "When the auditor signs src/gate.py, promote the node, the queue and the "
                 "worker."):
        assert joins(text) == [], text


def test_the_pure_reader_keeps_each_pairing() -> None:
    """The reader refuses a crossed or dropped trigger and leaves each faithful pairing,
    including those the force reader still refuses (an integration point, not this one)."""
    assert _borrowed("Pay the vendor after review in src/orders.py.", PAY) is not None
    assert _borrowed("Ship the parcel when the order arrives in src/orders.py.", SHIP)
    assert _borrowed("Call the chef before dinner in src/orders.py.", GAPPED)
    assert _borrowed("Deploy in src/orders.py.", DEPLOY) == ("deploy", "after")
    for claim, quote in (
            ("Deploy after the tests pass in src/orders.py.", DEPLOY),
            ("Restart after the migration finishes in src/orders.py.", DEPLOY),
            ("Send the invoice when the order arrives in src/orders.py.", SHIP),
            ("Call the chef before lunch in src/orders.py.", GAPPED),
            ("Call the porter before dinner in src/orders.py.", GAPPED),
            ("Close the gate if the bell rings in src/orders.py.",
             "Close the gate if the bell rings and open the garage if the horn sounds "
             "in src/orders.py."),
            ("We deployed in src/orders.py.",
             "We deployed after the tests passed in src/orders.py."),
            ("Run the backup in src/orders.py.",
             "Run the backup after midnight in src/orders.py."),  # a time: the time reader's
            ("Pay the vendor in src/orders.py.",  # a bare event noun may be incidental
             "Pay the vendor after the outage in src/orders.py.")):
        assert _borrowed(claim, quote) is None, claim


# -- a real local CLI journey: map, fold, deliver, search ----------------------------------
CLI_ROWS = [  # (quote, unsupported claim, faithful claim)
    (PAY, "Pay the vendor after review in src/orders.py.",
     "Pay the vendor after approval in src/orders.py."),
    (SHIP, "Ship the parcel when the order arrives in src/orders.py.", SHIP),
    ("Deploy after the tests pass in src/orders.py.", "Deploy in src/orders.py.",
     "Deploy after the tests pass in src/orders.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-707070707136"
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
                          "intent": "Review paired triggers", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def _bodies(path: Path) -> str:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return "\n".join(str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind != 'memory_map'"))


def test_the_cli_prunes_a_crossed_or_dropped_trigger_and_delivers_the_rule(
        tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    repo = tmp_path / "rules"
    repo.mkdir()
    home = tmp_path / "home"
    quotes = list(dict.fromkeys(q for q, _b, _g in CLI_ROWS))
    _session(home, repo, quotes)
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan)["lease"]
    assert lease
    pairs = [(q, q) for q in quotes]
    pairs += [(bad, quote) for quote, bad, _good in CLI_ROWS]
    pairs += [(good, quote) for quote, _bad, good in CLI_ROWS]
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(_submission(lease, pairs)), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    assert code == 0, reply
    data = reply["data"]
    assert data["accepted"], data
    pruned = {p["candidate_index"]: p["reason"] for p in data["pruned"]}
    start = len(quotes)
    assert set(pruned) == set(range(start, start + len(CLI_ROWS))), data["pruned"]
    assert all(reason.startswith("support.") for reason in pruned.values()), pruned

    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    assert cli("sync")["ok"]
    bodies = _bodies(kb)
    for quote, bad, good in CLI_ROWS:
        assert quote in bodies and good in bodies
        assert bad not in bodies
