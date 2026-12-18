"""Equivalent ordering phrases pair two lists like "respectively".

"Send Ana and Ravi the agenda and the minutes in that order in src/orders.py." gives Ana
the agenda and Ravi the minutes, exactly as ", respectively" would. So do "(respectively)",
"[respectively]", ", resp.", ", correspondingly", "in the same order" and "in this order".
A shortened statement is compared with the pair its source gives the member it names; a
traded partner borrows nothing. The phrase is positional only right after a real second
list. Synthetic text only.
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
from aitopsy.policy import support_respectively as respectively
from aitopsy.policy.support import Evidence, check_support

LOC = " in src/orders.py."
NAMED = "Send Ana and Ravi the agenda and the minutes in that order" + LOC
PRICE = "Alpha and Beta cost $3 and $9 in that order" + LOC
OWNER = "Ana and Ravi own the budget and the roster (respectively)" + LOC
ABBR = "Send Ana and Ravi the agenda and the minutes, resp." + LOC
ABBR_COMMA = "Send Ana and Ravi the agenda and the minutes, resp.," + LOC
ABBR_PAREN = "Send Ana and Ravi the agenda and the minutes (resp.)" + LOC
ADVERB = "Send Ana and Ravi the agenda and the minutes, correspondingly" + LOC
COMMA = "Ana and Ravi own the budget and the roster, in that order" + LOC
BRACKET = "Ana and Ravi own the budget and the roster [respectively]" + LOC
ORDERED = "Mail the letter and the parcel to Madrid and Rome in that order" + LOC
SAME = "Ana and Ravi own the budget and the roster in the same order" + LOC
THIS = "Ana and Ravi own the budget and the roster, in this order" + LOC
PARENS = "Ana and Ravi own the budget and the roster (in that order)" + LOC
END = "Send Ana and Ravi the agenda and the minutes, resp."

# (source, faithful pair, traded pair): both directions of every list
ROWS = [
    (NAMED, "Send Ana the agenda in src/orders.py.", "Send Ana the minutes in src/orders.py."),
    (NAMED, "Send Ravi the minutes in src/orders.py.", "Send Ravi the agenda in src/orders.py."),
    (PRICE, "Beta costs $9 in src/orders.py.", "Beta costs $3 in src/orders.py."),
    (PRICE, "Alpha costs $3 in src/orders.py.", "Alpha costs $9 in src/orders.py."),
    (OWNER, "Ana owns the budget in src/orders.py.", "Ana owns the roster in src/orders.py."),
    (OWNER, "Ravi owns the roster in src/orders.py.", "Ravi owns the budget in src/orders.py."),
    (ABBR, "Send Ana the agenda in src/orders.py.", "Send Ana the minutes in src/orders.py."),
    (ABBR, "Send Ravi the minutes in src/orders.py.", "Send Ravi the agenda in src/orders.py."),
    (ABBR_COMMA, "Send Ana the agenda in src/orders.py.",
     "Send Ana the minutes in src/orders.py."),
    (ABBR_PAREN, "Send Ravi the minutes in src/orders.py.",
     "Send Ravi the agenda in src/orders.py."),
    (ADVERB, "Send Ravi the minutes in src/orders.py.", "Send Ravi the agenda in src/orders.py."),
    (ADVERB, "Send Ana the agenda in src/orders.py.", "Send Ana the minutes in src/orders.py."),
    (COMMA, "Ravi owns the roster in src/orders.py.", "Ravi owns the budget in src/orders.py."),
    (BRACKET, "Ana owns the budget in src/orders.py.", "Ana owns the roster in src/orders.py."),
    (ORDERED, "Mail the letter to Madrid in src/orders.py.",
     "Mail the letter to Rome in src/orders.py."),
    (ORDERED, "Mail the parcel to Rome in src/orders.py.",
     "Mail the parcel to Madrid in src/orders.py."),
    (SAME, "Ravi owns the roster in src/orders.py.", "Ravi owns the budget in src/orders.py."),
    (THIS, "Ana owns the budget in src/orders.py.", "Ana owns the roster in src/orders.py."),
    (PARENS, "Ravi owns the roster in src/orders.py.", "Ravi owns the budget in src/orders.py."),
    (END, "Send Ana the agenda.", "Send Ana the minutes."),
]
SOURCES = sorted({row[0] for row in ROWS})


def _id(row: tuple[str, ...]) -> str:
    return row[2][:50] + " | " + row[0][-40:]


@pytest.mark.parametrize("source,good,bad", ROWS, ids=[_id(r) for r in ROWS])
def test_an_ordering_phrase_pairs_like_respectively(source: str, good: str, bad: str) -> None:
    for summary in (False, True):
        assert not check_support(bad, [source], summary=summary)
    result = check_support(good, [source])
    assert result, result.describe()


@pytest.mark.parametrize("source", SOURCES)
def test_the_exact_source_stays_supported(source: str) -> None:
    for summary in (False, True):
        result = check_support(source, [source], summary=summary)
        assert result, result.describe()
        assert check_support("- " + source, ["- " + source], summary=summary)


@pytest.mark.parametrize("statement", [
    "Send Ravi and Ana the minutes and the agenda, respectively in src/orders.py.",
    "Send Ravi and Ana the minutes and the agenda in that order in src/orders.py.",
])
def test_both_lists_reordered_together_keep_the_pairs(statement: str) -> None:
    assert check_support(statement, [NAMED])
    crossed = statement.replace("Ravi and Ana", "Ana and Ravi")
    assert not check_support(crossed, [NAMED])
    assert not check_support(crossed, [ABBR])


def test_the_reader_names_the_source_pair() -> None:
    assert respectively.pair("Send Ana the minutes in src/orders.py", NAMED) == (
        "Send Ana the agenda in src/orders.py.")
    assert respectively.pair("Ana owns the roster", OWNER) == "Ana own the budget in src/orders.py."
    assert respectively.pair("Mail the letter to Rome", ORDERED) == (
        "Mail the letter to Madrid in src/orders.py.")
    assert respectively.pair("Beta costs $3", PRICE) == "Beta cost $9 in src/orders.py."
    # a single list in order, or a phrase away from the second list, is a sequence
    assert respectively.pair("Run the build", "Run the build and the tests in that order.") is None
    assert respectively.pair("Ana owns the budget",
                             "In that order, Ana and Ravi own the budget and the roster.") is None
    assert respectively.pair("Ana owns the budget",
                             "Ana and Ravi own the budget and the roster in that order of "
                             "priority.") is None
    # two markers, or a marker inside a path, are no pairing
    assert respectively.pair("Ana owns the budget",
                             "Ana and Ravi own the budget and the roster, respectively, "
                             "in that order.") is None
    assert respectively.pair("Write the report", "Write the report and the summary in "
                             "src/resp.py and src/b.py.") is None


def test_an_ordinary_sentence_keeps_its_ordinary_checks() -> None:
    plain = "Write the report and the summary in src/resp.py."
    assert check_support("Write the report in src/resp.py.", [plain])
    sequence = "Run the build and the tests in that order in src/ci.py."
    assert check_support(sequence, [sequence])
    assert not check_support("Run the deploy in src/ci.py.", [sequence])
    unrelated = "Archive the minutes in src/archive.py."
    assert check_support(unrelated, [NAMED, unrelated])
    # another quote stating the other pairing itself still supports it
    other = "Send Ana the minutes in src/orders.py."
    assert check_support(other, [NAMED, other])
    assert check_support(other, [ABBR, other])


def test_a_partial_quote_is_never_widened() -> None:
    cut = "Send Ana and Ravi the agenda and the minutes, resp."
    item = Evidence(cut, context=ABBR, offset=0)
    assert not check_support("Send Ana the minutes in src/orders.py.", [item])
    assert not check_support("Send Ana the agenda in src/orders.py.", [item])
    head = Evidence("Send Ana and Ravi the agenda and the minutes", context=NAMED, offset=0)
    assert not check_support("Send Ana the minutes in src/orders.py.", [head])
    assert not check_support("Send Ana the agenda in src/orders.py.", [head])


def test_an_ambiguous_pairing_lends_nothing() -> None:
    twin = "Pay Nora and Nora 20 and 30 euros in that order in src/orders.py."
    assert not check_support("Pay Nora 30 euros in src/orders.py.", [twin])
    assert not check_support("Pay Nora 20 euros in src/orders.py.", [twin])
    assert check_support(twin, [twin])


# -- a real local CLI journey: map, run, verify, sync, search -----------------------------
CLI_ROWS = [  # (quote, traded claim, faithful claim)
    (NAMED, "Send Ana the minutes in src/orders.py.", "Send Ana the agenda in src/orders.py."),
    (ABBR, "Send Ravi the agenda in src/orders.py.", "Send Ravi the minutes in src/orders.py."),
    (PRICE, "Beta costs $3 in src/orders.py.", "Beta costs $9 in src/orders.py."),
    (BRACKET, "Ana owns the roster in src/orders.py.", "Ana owns the budget in src/orders.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-707070707137"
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
                      "anchors": ["src/orders.py"]})
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review ordered lists", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def _bodies(path: Path) -> str:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return "\n".join(str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind != 'memory_map'"))


def test_the_cli_prunes_traded_partners_and_delivers_the_pairs(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    repo = tmp_path / "orders"
    repo.mkdir()
    home = tmp_path / "home"
    quotes = [row[0] for row in CLI_ROWS]
    _session(home, repo, quotes)
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan)["lease"]
    assert lease
    pairs = [(quote, quote) for quote in quotes]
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
    assert set(pruned) == set(range(n, 2 * n)), data["pruned"]
    assert all(reason.startswith("support.") for reason in pruned.values()), pruned

    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    bodies = _bodies(kb)
    for quote, bad, good in CLI_ROWS:
        assert quote in bodies and good in bodies, good
        assert bad not in bodies, bad
