"""A value stays with the field label that states it (plan item 135).

"Budget: $500. Spent: $300" never supports "Budget: $300", and "The owner is Ana and
the reviewer is Ravi" never supports "Ravi is the owner": short ``Label: value`` fields
and ``X is A`` assignments keep their values across punctuation, clauses, sentences and
quotes, in either direction and in either form. Exact clips, ordinary shortenings,
shared labels, unrelated clauses and headings are kept. An earlier validated claim (a
Fold paraphrase) never lends a value its quote assigns to another field.
Every session, state directory, config and sink is synthetic and under ``tmp_path``.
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
from aitopsy.policy.support import Evidence, check_support

BUDGET = "Budget: $500. Spent: $300 in src/orders.py."
OWNERS = "Owner: Ana. Reviewer: Ravi in src/orders.py."
JOINED = "The owner is Ana and the reviewer is Ravi in src/orders.py."
HOSTS = "Primary host: alpha.internal. Backup host: beta.internal in src/orders.py."

SWAPS = [
    (BUDGET, "Budget: $300 in src/orders.py."),
    (BUDGET, "Spent: $500 in src/orders.py."),
    ("Deadline: Friday. Launch: Monday in src/orders.py.", "Deadline: Monday in src/orders.py."),
    (OWNERS, "Owner: Ravi in src/orders.py."),
    (OWNERS, "Reviewer: Ana in src/orders.py."),
    ("Approver: Ana. Requester: Ravi in src/orders.py.", "Approver: Ravi in src/orders.py."),
    ("Assignee: Ana; Reviewer: Ravi in src/orders.py.", "Reviewer: Ana in src/orders.py."),
    (JOINED, "The owner is Ravi in src/orders.py."),
    (JOINED, "Ravi is the owner in src/orders.py."),
    (OWNERS, "The owner is Ravi in src/orders.py."),
    (HOSTS, "Primary host: beta.internal in src/orders.py."),
    (HOSTS, "Backup host: alpha.internal in src/orders.py."),
    ("Owner: Ana Lopez. Reviewer: Ravi Shah in src/orders.py.",
     "Owner: Ravi Shah in src/orders.py."),
    ("Ticket: ORD-17. Parent: ORD-12 in src/orders.py.", "Ticket: ORD-12 in src/orders.py."),
    ("Status: green. Trend: red in src/orders.py.", "Status: red in src/orders.py."),
    ("Price: $40. Shipping: $5 in src/orders.py.", "Shipping: $40 in src/orders.py."),
]

KEPT = [
    (BUDGET, "Budget: $500 in src/orders.py."),
    (BUDGET, "Spent: $300 in src/orders.py."),
    (OWNERS, "Owner: Ana in src/orders.py."),
    (OWNERS, "Reviewer: Ravi in src/orders.py."),
    (OWNERS, "The owner is Ana in src/orders.py."),
    (JOINED, "The owner is Ana in src/orders.py."),
    (JOINED, "Ana is the owner in src/orders.py."),
    (JOINED, "The reviewer is Ravi in src/orders.py."),
    (HOSTS, "Primary host: alpha.internal in src/orders.py."),
    (HOSTS, "Host: beta.internal in src/orders.py."),
    ("Owner: Ana Lopez. Reviewer: Ravi Shah in src/orders.py.", "Owner: Ana in src/orders.py."),
    ("Ticket: ORD-17. Parent: ORD-12 in src/orders.py.", "Parent: ORD-12 in src/orders.py."),
    ("The deadline is Friday and the launch is Monday in src/orders.py.",
     "The deadline is Friday in src/orders.py."),
    ("The owner is Ana and the build is green in src/orders.py.",
     "The build is green in src/orders.py."),
    ("The build is fast and reliable in src/orders.py.", "The build is reliable in src/orders.py."),
    ("Summary: the parser rejects empty rows in src/orders.py.",
     "Summary: the parser rejects empty rows in src/orders.py."),
    ("Summary: the parser rejects empty rows in src/orders.py.",
     "The parser rejects empty rows in src/orders.py."),
    # A coordinated subject shares its value; a qualified sibling keeps its own.
    ("Chat alerts and pager pings are disabled, while urgent chat alerts are enabled in "
     "src/orders.py.", "Pager pings are disabled in src/orders.py."),
    ("Chat alerts and pager pings are disabled, while urgent chat alerts are enabled in "
     "src/orders.py.", "Urgent chat alerts are enabled in src/orders.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_a_value_is_not_moved_to_another_field(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert not verdict, claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_field_keeps_its_own_value(quote: str, claim: str) -> None:
    assert check_support(claim, [quote]).supported, check_support(claim, [quote]).describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_the_swap_is_reported_as_a_value_binding() -> None:
    verdict = check_support("Owner: Ravi in src/orders.py.", [OWNERS])
    assert verdict.reason == "value_binding"
    assert check_support("Primary host: beta.internal in src/orders.py.", [HOSTS]).reason == (
        "value_binding")


def test_fields_are_read_across_separate_quotes() -> None:
    quotes = ["Owner: Ana.", "Reviewer: Ravi in src/orders.py."]
    assert not check_support("Owner: Ravi in src/orders.py.", quotes)
    assert check_support("Reviewer: Ravi in src/orders.py.", quotes)


def test_a_fold_paraphrase_never_lends_a_moved_value() -> None:
    earlier = Evidence("Owner: Ravi in src/orders.py.", paraphrase=True)
    assert not check_support("Owner: Ravi in src/orders.py.", [earlier, OWNERS])
    assert check_support("Owner: Ana in src/orders.py.",
                         [Evidence("Owner: Ana in src/orders.py.", paraphrase=True), OWNERS])


def test_field_reading_is_bounded_on_hostile_text() -> None:
    quote = " ".join(f"Label{i}: v{i};" for i in range(400)) + " in src/orders.py."
    assert check_support("Label3: v3 in src/orders.py.", [quote]) is not None
    assert not check_support("Label3: v7 in src/orders.py.", [quote])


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
    sid = "00000000-0000-4000-8000-000000000135"
    log = home / ".claude" / "projects" / "-ws-fields" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"field-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _deliver(root: Path, quote: str, claim: str) -> dict[str, Any]:
    cli = _setup(root)
    alpha = root / "projects" / "alpha"
    _session(root / "home", alpha,
             [("user", quote), ("assistant", "I will check the order settings.")])
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "field-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the order fields", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": ["src/orders.py"], "bucket": "general_dev"}],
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
            "authority": [h["authority"] for h in hits],
            "opened": [o["verified"] and o["text"] == quote for o in opened]}


@pytest.mark.parametrize(("quote", "claim"), [
    (BUDGET, "Budget: $300 in src/orders.py."),
    (BUDGET, "Spent: $500 in src/orders.py."),
    (JOINED, "Ravi is the owner in src/orders.py."),
])
def test_cli_refuses_a_moved_value(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (BUDGET, BUDGET, "human_verified"),
    (BUDGET, "Spent: $300 in src/orders.py.", "human_verified"),  # a whole cited sentence
    (BUDGET, "Budget: $500 in src/orders.py.", "chat_extract"),
    (JOINED, "Ana is the owner in src/orders.py.", "chat_extract"),
])
def test_cli_delivers_exact_and_faithful_fields(tmp_path: Path, quote: str, claim: str,
                                                authority: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]


def test_cli_keeps_the_independent_restriction_on_a_hostname_quote(tmp_path: Path) -> None:
    # The whole quotation fails an upstream restriction of its own; a field check
    # neither lifts it nor is needed for it.
    assert _deliver(tmp_path / "a", HOSTS, HOSTS) == {"rejected": True}
    assert _deliver(tmp_path / "b", HOSTS, "Primary host: beta.internal in src/orders.py.") == {
        "rejected": True}
