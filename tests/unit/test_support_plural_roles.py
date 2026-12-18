"""A shortened statement keeps the actor of its action when plural roles take a base verb.

Synthetic cases only. In "The account officers email the warehouse managers about the
checklist in src/jobs.py" a plural noun ("officers", "managers") reads like an inflected
verb and the base verb ("email") like a noun, so the predicate reader finds no single
main verb. Dropping the object and making it the subject ("The warehouse managers email
about the checklist in src/jobs.py") must still be refused, also for an unfamiliar verb,
bare plurals, shared titles, adverbs, auxiliaries, another inflection or number of the
verb, a moved place or time and a dropped recipient after "to". The genuine short form
("The account officers email about the checklist in src/jobs.py"), omitted names, a
passive restatement, coordinated subjects, a second clause that does name the promoted
people as actors and the exact quote stay supported, through the shared check and the
real CLI.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, write_session

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

QUOTE = "The account officers email the warehouse managers about the checklist in src/jobs.py."

# (name, evidence, the promoted recipient's statement, the true actor's statement or "")
CASES = [
    ("plain", QUOTE,
     "The warehouse managers email about the checklist in src/jobs.py.",
     "The account officers email about the checklist in src/jobs.py."),
    ("bare-plural",
     "Account officers email warehouse managers about retries in src/jobs.py.",
     "Warehouse managers email about retries in src/jobs.py.",
     "Account officers email about retries in src/jobs.py."),
    ("bare-claim", QUOTE,
     "Warehouse managers email about the checklist in src/jobs.py.",
     "Account officers email about the checklist in src/jobs.py."),
    ("unfamiliar-verb",
     "The account officers ping the warehouse managers about the checklist in src/jobs.py.",
     "The warehouse managers ping about the checklist in src/jobs.py.",
     "The account officers ping about the checklist in src/jobs.py."),
    ("notify",
     "The account officers notify the warehouse managers about the checklist in src/jobs.py.",
     "The warehouse managers notify about the checklist in src/jobs.py.",
     "The account officers notify about the checklist in src/jobs.py."),
    ("ask",
     "The account officers ask the warehouse managers about the checklist in src/jobs.py.",
     "The warehouse managers ask about the checklist in src/jobs.py.",
     "The account officers ask about the checklist in src/jobs.py."),
    ("shared-title",
     "The project managers email the account managers about the checklist in src/jobs.py.",
     "The account managers email about the checklist in src/jobs.py.",
     "The project managers email about the checklist in src/jobs.py."),
    ("shared-service",
     "The billing services brief the audit services about retries in src/jobs.py.",
     "The audit services brief about retries in src/jobs.py.",
     "The billing services brief about retries in src/jobs.py."),
    ("past", QUOTE,
     "The warehouse managers emailed about the checklist in src/jobs.py.",
     "The account officers emailed about the checklist in src/jobs.py."),
    ("singular-claim", QUOTE,
     "The warehouse manager emails about the checklist in src/jobs.py.",
     ""),
    ("singular-actor",
     "The account officer emails the warehouse managers about the checklist in src/jobs.py.",
     "The warehouse managers email about the checklist in src/jobs.py.",
     "The account officer emails about the checklist in src/jobs.py."),
    ("singular-object",
     "The account officers email the warehouse manager about the checklist in src/jobs.py.",
     "The warehouse manager emails about the checklist in src/jobs.py.",
     "The account officers email about the checklist in src/jobs.py."),
    ("place-moved", QUOTE,
     "The warehouse managers in src/jobs.py email about the checklist.",
     "The account officers in src/jobs.py email about the checklist."),
    ("place-fronted", QUOTE,
     "In src/jobs.py, the warehouse managers email about the checklist.",
     ""),
    ("place-subject",
     "The account officers in src/jobs.py remind the warehouse managers about retry limits.",
     "The warehouse managers in src/jobs.py remind about retry limits.",
     "The account officers in src/jobs.py remind about retry limits."),
    ("team-qualifier",
     "The account officers in the finance team email the warehouse managers about the "
     "checklist in src/jobs.py.",
     "The warehouse managers in the finance team email about the checklist in src/jobs.py.",
     ""),
    ("adverb",
     "The account officers regularly email the warehouse managers about updates in "
     "src/jobs.py.",
     "The warehouse managers regularly email about updates in src/jobs.py.",
     "The account officers regularly email about updates in src/jobs.py."),
    ("adverb-after",
     "The account officers email the warehouse managers directly about the checklist in "
     "src/jobs.py.",
     "The warehouse managers email directly about the checklist in src/jobs.py.",
     ""),
    ("modal", QUOTE.replace("officers email", "officers will email"),
     "The warehouse managers will email about the checklist in src/jobs.py.",
     "The account officers will email about the checklist in src/jobs.py."),
    ("modal-mismatch", QUOTE,
     "The warehouse managers will email about the checklist in src/jobs.py.",
     ""),
    ("perfect",
     "The account officers have emailed the warehouse managers about the checklist in "
     "src/jobs.py.",
     "The warehouse managers have emailed about the checklist in src/jobs.py.",
     "The account officers have emailed about the checklist in src/jobs.py."),
    ("time",
     "The account officers email the warehouse managers on Monday about the checklist in "
     "src/jobs.py.",
     "The warehouse managers email on Monday about the checklist in src/jobs.py.",
     "The account officers email on Monday about the checklist in src/jobs.py."),
    ("time-fronted",
     "On Monday the account officers email the warehouse managers about the checklist in "
     "src/jobs.py.",
     "On Monday the warehouse managers email about the checklist in src/jobs.py.",
     "On Monday the account officers email about the checklist in src/jobs.py."),
    ("longer-path",
     "The account officers email the warehouse managers about the checklist through the "
     "portal in src/jobs.py.",
     "The warehouse managers email about the checklist through the portal in src/jobs.py.",
     "The account officers email about the checklist through the portal in src/jobs.py."),
    ("no-complement", QUOTE, "The warehouse managers email.", ""),
    ("coordinated-object",
     "The account officers email the warehouse managers and the vendors about the checklist "
     "in src/jobs.py.",
     "The vendors email about the checklist in src/jobs.py.",
     "The account officers email about the checklist in src/jobs.py."),
    ("to-bare",
     "Account officers send the findings to warehouse managers in src/jobs.py.",
     "Warehouse managers send the findings in src/jobs.py.",
     "Account officers send the findings in src/jobs.py."),
    ("to-shared-title",
     "The lead technicians deliver the findings to the lead operators in src/jobs.py.",
     "The lead operators deliver the findings in src/jobs.py.",
     "The lead technicians deliver the findings in src/jobs.py."),
]


@pytest.mark.parametrize(("name", "evidence", "wrong", "right"), CASES,
                         ids=[c[0] for c in CASES])
def test_the_recipient_never_takes_the_action(name: str, evidence: str, wrong: str,
                                              right: str) -> None:
    assert check_support(evidence, [evidence]), name
    assert not check_support(wrong, [evidence]), name
    if right:
        assert check_support(right, [evidence]), name


# Truthful readings the structural check must keep.
KEPT = [
    (QUOTE, "The officers email about the checklist in src/jobs.py."),
    (QUOTE, "The account officers email the warehouse managers in src/jobs.py."),
    (QUOTE, "The warehouse managers are emailed about the checklist in src/jobs.py."),
    (QUOTE, "The account officers email the warehouse managers about the checklist."),
    ("The warehouse managers are emailed by the account officers about the checklist in "
     "src/jobs.py.",
     "The account officers email the warehouse managers about the checklist in src/jobs.py."),
    ("The warehouse managers are emailed by the account officers about the checklist in "
     "src/jobs.py.",
     "The account officers email about the checklist in src/jobs.py."),
    ("The account officers and the warehouse managers email the vendors about the checklist "
     "in src/jobs.py.",
     "The warehouse managers email about the checklist in src/jobs.py."),
    ("The account officers email the warehouse managers, and the warehouse managers email "
     "the vendors about the checklist in src/jobs.py.",
     "The warehouse managers email about the checklist in src/jobs.py."),
    ("The account officers email the warehouse managers, and the warehouse managers email "
     "the vendors about the checklist in src/jobs.py.",
     "The warehouse managers email the vendors about the checklist in src/jobs.py."),
    ("After the account officers email the warehouse managers, the warehouse managers "
     "update the checklist in src/jobs.py.",
     "The warehouse managers update the checklist in src/jobs.py."),
    ("The vendors read the email the warehouse managers wrote about the checklist in "
     "src/jobs.py.",
     "The warehouse managers wrote about the checklist in src/jobs.py."),
    ("The account officers email the warehouse managers about the checklist in src/jobs.py "
     "on Monday.",
     "On Monday the account officers email about the checklist in src/jobs.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), KEPT)
def test_truthful_restatements_stay_supported(evidence: str, claim: str) -> None:
    assert check_support(claim, [evidence])


# Wrong readings that were already refused stay refused.
REFUSED = [
    ("The editors in src/jobs.py report outages to the managers on Monday.",
     "The managers in src/jobs.py report outages on Monday."),
    ("The clerks in src/jobs.py send receipts to the contractors on Friday.",
     "The contractors in src/jobs.py send receipts on Friday."),
    ("The account officer emails the warehouse manager about the checklist in src/jobs.py.",
     "The warehouse manager emails about the checklist in src/jobs.py."),
    (QUOTE, "The warehouse managers email the account officers about the checklist in "
            "src/jobs.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), REFUSED)
def test_earlier_refusals_stay(evidence: str, claim: str) -> None:
    assert not check_support(claim, [evidence])


def test_reading_cost_stays_bounded() -> None:
    tail = " ".join(f"about the item{i} with the vendors{i} in src/m{i}.py" for i in range(60))
    evidence = f"The account officers email the warehouse managers {tail}."
    claim = f"The warehouse managers email {tail}."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(evidence, [evidence])
        assert not check_support(claim, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the promoted recipient is never delivered, the true actor is ----------------
def _anchor(text: str) -> str:
    return next(lit.surface for lit in lex.hard_literals(text) if lit.kind == "path")


def _deliver(tmp_path: Path, typed: str, claim: str) -> tuple[bool, list[str]]:
    """One synthetic session through plan-run, a pull worker's Map answer stating ``claim``
    for the typed ``typed``, run, verify and sync into a local SQLite knowledge base:
    ``(submission accepted, delivered knowledge bodies)``."""
    home, workspace = tmp_path / "profile", tmp_path / "app"
    write_session(home, 1, workspace, typed, "I will check the configuration first.")
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      '[sink]\nkind = "sqlite"\ndestination = '
                      + json.dumps(str(tmp_path / "kb.sqlite"))
                      + "\n[sink.options]\naccept_private = true\n", encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "plural-roles", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    answer = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the module behaviour", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": typed,
                        "anchors": [_anchor(typed)], "bucket": "general_dev"}]}]}
    path = tmp_path / "answer.json"
    path.write_text(json.dumps(answer), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    accepted = code == 0 and reply["data"].get("accepted", True)
    if code == 0:
        result = cli("run", "--plan", plan)
        assert result["status"] == "COMPLETED", result
        assert cli("verify", "--run", plan, "--level", "all")["ok"]
        assert cli("sync")["ok"]
    kb = tmp_path / "kb.sqlite"
    if not kb.exists():
        return accepted, []
    with contextlib.closing(sqlite3.connect(kb.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as conn:
        bodies = [str(b) for (b,) in conn.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]
    return accepted, bodies


DELIVERED = [c for c in CASES if c[3] and c[0] in {
    "plain", "bare-plural", "unfamiliar-verb", "shared-title", "place-subject", "to-bare"}]


@pytest.mark.parametrize(("name", "evidence", "wrong", "right"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_true_actor_and_never_the_promoted_recipient(
        tmp_path: Path, name: str, evidence: str, wrong: str, right: str) -> None:
    _accepted, bodies = _deliver(tmp_path / "wrong", evidence, wrong)
    assert not bodies, (name, bodies)
    accepted, bodies = _deliver(tmp_path / "right", evidence, right)
    assert accepted and len(bodies) == 1 and right in bodies[0], (name, bodies)


def test_the_cli_delivers_the_exact_quote(tmp_path: Path) -> None:
    accepted, bodies = _deliver(tmp_path, QUOTE, QUOTE)
    assert accepted and len(bodies) == 1 and QUOTE in bodies[0], bodies
