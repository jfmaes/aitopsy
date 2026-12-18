"""Parallel statements keep their pairs (plan item 141).

"Ana owns billing and Ravi owns search" never supports "Ana owns search", and
"alpha.example.com (primary) and beta.example.com (backup)" never supports
"beta.example.com (primary)": a statement that restates one member of a parallel pair
keeps that member's own subject and object, or its own parenthetical role, in either
direction. Exact and faithful restatements, identical roles, parenthetical definitions,
shortened names and independent clauses are kept. Every session, state directory,
config and sink is synthetic and under ``tmp_path``.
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

HOSTS = "Use alpha.example.com (primary) and beta.example.com (backup) in src/ops.py."
PEOPLE = "Use Ana (lead) and Ravi (deputy) in src/ops.py."
LABELS = "Owner (Ana) and reviewer (Ravi) in src/ops.py."
TEAMS = "Ana (billing) and Ravi (search) are on call in src/ops.py."
OWNS = "Ana owns billing and Ravi owns search in src/ops.py."
LEADS = "Thomas leads research and Laura leads support in src/ops.py."
FILES = "Stella files the return and Hugo files the receipt in src/ops.py."
HANDLES = "Fran handles bookings and Lucas handles payments in src/ops.py."
NAMED = "Ana runs support and Noah covers billing in src/ops.py."
EDITORS = "Anna (editor) and Ian (publisher) in src/orders.py."
FULL = "Thomas Moore leads research and Laura Kim leads support in src/ops.py."
SIZES = "Ana (2 GB) and Ravi (4 GB) are quotas in src/ops.py."
CONFIGS = "Ana (deploy.yaml) and Ravi (build.yaml) are owners in src/ops.py."

SWAPS = [
    (HOSTS, "Use beta.example.com (primary) in src/ops.py."),
    (HOSTS, "Use alpha.example.com (backup) in src/ops.py."),
    (PEOPLE, "Use Ravi (lead) in src/ops.py."),
    (PEOPLE, "Use Ana (deputy) in src/ops.py."),
    (LABELS, "Owner (Ravi) in src/ops.py."),
    (LABELS, "Reviewer (Ana) in src/ops.py."),
    (TEAMS, "Ana (search) is on call in src/ops.py."),
    (TEAMS, "Ravi (billing) is on call in src/ops.py."),
    (OWNS, "Ana owns search in src/ops.py."),
    (OWNS, "Ravi owns billing in src/ops.py."),
    (LEADS, "Thomas leads support in src/ops.py."),
    (LEADS, "Laura leads research in src/ops.py."),
    (FILES, "Stella files the receipt in src/ops.py."),
    (HANDLES, "Fran handles payments in src/ops.py."),
    (HANDLES, "Lucas handles bookings in src/ops.py."),
    # across a coordinator or punctuation change
    ("Ana owns billing, while Ravi owns search in src/ops.py.", "Ana owns search in src/ops.py."),
    ("Ana owns billing; Ravi owns search in src/ops.py.", "Ana owns search in src/ops.py."),
    ("Ana owns billing, and Ravi owns search in src/ops.py.", "Ana owns search in src/ops.py."),
    # inconsistent shortening of a full name
    (FULL, "Thomas leads support in src/ops.py."),
    (FULL, "Laura leads research in src/ops.py."),
    ("Ana Lopez (lead) and Ravi Shah (deputy) in src/ops.py.", "Ravi (lead) in src/ops.py."),
    # the other member states its object with another verb
    (NAMED, "Ana runs billing in src/ops.py."),
    (NAMED, "Noah covers support in src/ops.py."),
    # a parenthetical role restated with a copula
    (EDITORS, "Ian is the editor in src/orders.py."),
    (EDITORS, "The editor is Ian in src/orders.py."),
    (EDITORS, "Anna is the publisher in src/orders.py."),
    # measured terms and file names as roles
    (SIZES, "Ana (4 GB) is a quota in src/ops.py."),
    (CONFIGS, "Ana (build.yaml) is an owner in src/ops.py."),
]

KEPT = [
    (HOSTS, "Use alpha.example.com (primary) in src/ops.py."),
    (HOSTS, "Use beta.example.com (backup) in src/ops.py."),
    (PEOPLE, "Use Ana (lead) in src/ops.py."),
    (LABELS, "Owner (Ana) in src/ops.py."),
    (TEAMS, "Ana (billing) is on call in src/ops.py."),
    (TEAMS, "Ravi (search) is on call in src/ops.py."),
    (OWNS, "Ana owns billing in src/ops.py."),
    (OWNS, "Ravi owns search in src/ops.py."),
    (LEADS, "Thomas leads research in src/ops.py."),
    (FILES, "Stella files the return in src/ops.py."),
    (HANDLES, "Fran handles bookings in src/ops.py."),
    (HANDLES, "Lucas handles payments in src/ops.py."),
    ("Ana owns billing; Ravi owns search in src/ops.py.", "Ravi owns search in src/ops.py."),
    (NAMED, "Ana runs support in src/ops.py."),
    (NAMED, "Noah covers billing in src/ops.py."),
    ("Ana runs support and billing in src/ops.py.", "Ana runs billing in src/ops.py."),
    (EDITORS, "Anna is the editor in src/orders.py."),
    (EDITORS, "The publisher is Ian in src/orders.py."),
    # a list of objects is one member: its later stretch has no verb of its own
    ("On Friday, the night auditors message the payroll analysts and the field engineers "
     "about the overtime report in src/payroll.py.",
     "On Friday, the night auditors message about the overtime report in src/payroll.py."),
    # consistent shortening and alternate name forms
    (FULL, "Thomas leads research in src/ops.py."),
    (FULL, "Moore leads research in src/ops.py."),
    ("Ana Lopez (lead) and Ravi Shah (deputy) in src/ops.py.", "Ana (lead) in src/ops.py."),
    ("Ana Lopez (lead) and Ravi Shah (deputy) in src/ops.py.", "Shah (deputy) in src/ops.py."),
    # identical roles, definitions, aliases and asides
    ("Use Ana (lead) and Ravi (lead) in src/ops.py.", "Use Ravi (lead) in src/ops.py."),
    ("Enable multi-factor authentication (MFA) and single sign-on (SSO) in src/ops.py.",
     "Enable single sign-on (SSO) in src/ops.py."),
    ("Enable multi-factor authentication (MFA) and single sign-on (SSO) in src/ops.py.",
     "Enable MFA in src/ops.py."),
    ("Ana (our lead) reviews the parser in src/ops.py.", "Ana reviews the parser in src/ops.py."),
    (SIZES, "Ravi (4 GB) is a quota in src/ops.py."),
    (CONFIGS, "Ravi (build.yaml) is an owner in src/ops.py."),
    # one verb shared by both members: either clause alone
    ("Ana reviews code and Ravi reviews code in src/ops.py.", "Ravi reviews code in src/ops.py."),
    ("Ana reviews backend code and Ravi reviews frontend code in src/ops.py.",
     "Ana reviews backend code in src/ops.py."),
    # a subject carried over the coordinator, with a repeated noun: one member, not two
    ("The seller promised to email the store managers but emailed the store clerks in "
     "src/office.py.", "The seller emailed the store clerks in src/office.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_a_parallel_member_keeps_its_own_pair(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_faithful_member_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_the_moved_hook_names_both_words() -> None:
    quote = lex.analyse(OWNS, evidence=True)
    assert assignments.moved(lex.analyse("Ana owns search in src/ops.py."), [quote]) == (
        "search", "billing")
    assert assignments.moved(lex.analyse("Use beta.example.com (primary) in src/ops.py."),
                             [lex.analyse(HOSTS, evidence=True)]) == ("primary", "backup")
    assert assignments.moved(lex.analyse("Ana owns billing in src/ops.py."), [quote]) is None
    # offsets of the original sentences are untouched
    assert quote.text == OWNS


@pytest.mark.parametrize("key", ["PAPER_TYPE", "paper_type", "paperType", "layout2d"])
def test_a_setting_name_is_not_a_verb_in_a_parallel_clause(key: str) -> None:
    quote = f"Export {key}=color:booklet before the final binding in src/print.py."
    claim = f"Export {key} before binding in src/print.py."
    source = lex.analyse(quote, evidence=True)
    assert assignments.moved(lex.analyse(claim), [source]) is None
    assert check_support(claim, [quote])
    assert check_support(quote, [quote])


def test_a_setting_can_still_be_an_object_of_a_real_verb() -> None:
    source = "Alma owns EDITOR_MODE and Dean owns PRINTER_MODE in src/print.py."
    assert not check_support("Dean owns EDITOR_MODE in src/print.py.", [source])
    assert check_support("Alma owns EDITOR_MODE in src/print.py.", [source])


def test_reading_is_bounded_on_hostile_text() -> None:
    quote = " and ".join(f"N{i} owns t{i}" for i in range(400)) + " in src/ops.py."
    paren = " and ".join(f"n{i} (r{i})" for i in range(400)) + " in src/ops.py."
    assert check_support("N3 owns t3 in src/ops.py.", [quote]) is not None
    assert check_support("n3 (r3) in src/ops.py.", [paren]) is not None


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
    sid = "00000000-0000-4000-8000-000000000141"
    log = home / ".claude" / "projects" / "-ws-parallel" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"parallel-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _deliver(root: Path, quote: str, claim: str) -> dict[str, Any]:
    cli = _setup(root)
    alpha = root / "projects" / "alpha"
    _session(root / "home", alpha,
             [("user", quote), ("assistant", "I will check the ops owners.")])
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "parallel-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the ops owners", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": ["src/ops.py"], "bucket": "general_dev"}],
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
    (HOSTS, "Use beta.example.com (primary) in src/ops.py."),
    (TEAMS, "Ana (search) is on call in src/ops.py."),
    (OWNS, "Ana owns search in src/ops.py."),
    (HANDLES, "Fran handles payments in src/ops.py."),
    (NAMED, "Ana runs billing in src/ops.py."),
    (EDITORS, "Ian is the editor in src/orders.py."),
])
def test_cli_refuses_a_borrowed_pair(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (OWNS, OWNS, "human_verified"),
    (HOSTS, "Use alpha.example.com (primary) in src/ops.py.", "chat_extract"),
    (OWNS, "Ana owns billing in src/ops.py.", "chat_extract"),
    (EDITORS, "Anna is the editor in src/orders.py.", "chat_extract"),
])
def test_cli_delivers_exact_and_faithful_members(tmp_path: Path, quote: str, claim: str,
                                                 authority: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]
