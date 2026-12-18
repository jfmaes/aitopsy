"""An actor stays attached to its own clause when a path, time or other participant sits
nearby.

Synthetic cases only. A relative description whose own subject acts on the noun before it
("the report that the auditor approved in src/jobs.py") keeps that subject as the actor
even when a place or time closes it; a relative description after a post-modified noun
("the auditor in src/jobs.py who deleted the logs") describes that noun. A participant
after "from", "with", "about" or "to" never becomes the actor when the statement drops its
phrase, also when both participants share a title or modifier ("the billing service" /
"the auth service"), the object is a bare plural, the verb follows an auxiliary or is a
reporting verb, or the verb is in the present tense. The true actor and the typed
sentence stay supported, through the shared check and through the real CLI.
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

# (name, evidence, the wrong actor's statement, the true actor's statement or "")
CASES = [
    # -- an object relative closed by a place or a time
    ("relative-path",
     "The clerk archived the report that the auditor approved in src/jobs.py.",
     "The clerk approved the report in src/jobs.py.",
     "The auditor approved the report in src/jobs.py."),
    ("relative-day",
     "The clerk archived the report that the auditor approved on Monday.",
     "The clerk approved the report on Monday.",
     "The auditor approved the report on Monday."),
    ("relative-which-plural",
     "The clerk in src/jobs.py archived the reports which auditors signed on Monday.",
     "The clerk in src/jobs.py signed the reports on Monday.",
     "Auditors signed the reports on Monday."),
    ("relative-whom",
     "The manager thanked the auditor whom the clerk notified in src/jobs.py.",
     "The manager notified the auditor in src/jobs.py.",
     "The clerk notified the auditor in src/jobs.py."),
    ("relative-two-adjuncts",
     "The clerk archived the report that the auditor approved in src/jobs.py on Monday.",
     "The clerk approved the report in src/jobs.py on Monday.",
     "The auditor approved the report in src/jobs.py on Monday."),
    # -- a subject relative after a post-modified noun
    ("post-who",
     "The clerk notified the auditor in src/jobs.py who deleted the logs.",
     "The clerk deleted the logs in src/jobs.py.",
     "The auditor deleted the logs in src/jobs.py."),
    ("post-that",
     "The manager called the worker in src/jobs.py that purged the caches.",
     "The manager purged the caches in src/jobs.py.",
     "The worker purged the caches in src/jobs.py."),
    ("post-comma",
     "The clerk notified the auditor in src/jobs.py, who deleted the logs.",
     "The clerk deleted the logs in src/jobs.py.",
     "The auditor deleted the logs in src/jobs.py."),
    ("post-of",
     "The clerk in src/jobs.py notified the head of finance who deleted the logs.",
     "The clerk in src/jobs.py deleted the logs.",
     ""),
    # -- a participant after a preposition sharing a word with the actor
    ("service",
     "The billing service in src/jobs.py requested a token from the auth service.",
     "The auth service in src/jobs.py requested a token.",
     "The billing service in src/jobs.py requested a token."),
    ("manager",
     "The account manager in src/jobs.py received the report from the vendor manager.",
     "The vendor manager in src/jobs.py received the report.",
     "The account manager in src/jobs.py received the report."),
    ("senior",
     "The senior clerk in src/jobs.py discussed the budget with the senior auditor.",
     "The senior auditor in src/jobs.py discussed the budget.",
     "The senior clerk in src/jobs.py discussed the budget."),
    ("worker",
     "The primary worker in src/jobs.py copied the snapshot from the replica worker.",
     "The replica worker in src/jobs.py copied the snapshot.",
     "The primary worker in src/jobs.py copied the snapshot."),
    # -- a reporting verb with a bare plural object or an auxiliary
    ("reported-bare",
     "The editor in src/jobs.py reported outages to the manager on Monday.",
     "The manager in src/jobs.py reported outages on Monday.",
     "The editor in src/jobs.py reported outages on Monday."),
    ("reported-aux",
     "The editor in src/jobs.py has reported the outage to the manager.",
     "The manager in src/jobs.py has reported the outage.",
     "The editor in src/jobs.py has reported the outage."),
    ("reported-plural",
     "The editors in src/jobs.py reported outages to the managers.",
     "The managers in src/jobs.py reported outages.",
     "The editors in src/jobs.py reported outages."),
    ("reported-modal",
     "The editor in src/jobs.py will report the outage to the manager.",
     "The manager in src/jobs.py will report the outage.",
     "The editor in src/jobs.py will report the outage."),
    # -- a dropped object before "about", in the present or with a bare noun
    ("present",
     "The account officer emails the warehouse manager about the checklist in src/jobs.py.",
     "The warehouse manager emails about the checklist in src/jobs.py.",
     "The account officer emails about the checklist in src/jobs.py."),
    ("bare",
     "The account officer emailed the warehouse manager about retries in src/jobs.py.",
     "The warehouse manager emailed about retries in src/jobs.py.",
     "The account officer emailed about retries in src/jobs.py."),
    ("present-has",
     "The team lead has emailed the team editor about the checklist in src/jobs.py.",
     "The team editor has emailed about the checklist in src/jobs.py.",
     "The team lead has emailed about the checklist in src/jobs.py."),
    ("about-memo",
     "The team lead in src/jobs.py issued a memo about the team editor.",
     "The team editor in src/jobs.py issued a memo.",
     "The team lead in src/jobs.py issued a memo."),
]


@pytest.mark.parametrize(("name", "evidence", "wrong", "right"), CASES,
                         ids=[c[0] for c in CASES])
def test_the_actor_of_each_clause_is_kept(name: str, evidence: str, wrong: str,
                                          right: str) -> None:
    assert check_support(evidence, [evidence]), name
    assert not check_support(wrong, [evidence]), name
    if right:
        assert check_support(right, [evidence]), name


# Truthful readings the role checks must keep.
KEPT = [
    ("The clerk archived the report that the auditor approved in src/jobs.py.",
     "The clerk archived the report."),
    ("The clerk archived the report that the auditor approved.",
     "The auditor approved the report."),
    ("The clerk notified the auditor in src/jobs.py who deleted the logs.",
     "The clerk notified the auditor in src/jobs.py."),
    ("The billing service in src/jobs.py requested a token from the auth service.",
     "The billing service in src/jobs.py requested a token from the auth service."),
    ("The editor in src/jobs.py reported outages to the manager on Monday.",
     "The editor in src/jobs.py reported outages to the manager."),
    ("The account officer emails the warehouse manager about the checklist in src/jobs.py.",
     "The account officer emails the warehouse manager in src/jobs.py."),
    ("The clerk in src/jobs.py sent the report to the auditor who approved the budget.",
     "The auditor approved the budget."),
    ("The clerk in src/jobs.py received the report from the auditor who approved the budget.",
     "The auditor approved the budget."),
    ("The worker retries three times before giving up on the upload in src/jobs.py.",
     "The upload worker retries three times before giving up in src/jobs.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), KEPT)
def test_truthful_restatements_stay_supported(evidence: str, claim: str) -> None:
    assert check_support(claim, [evidence])


# Wrong readings that were already refused stay refused.
REFUSED = [
    ("The clerk archived the report that the auditor approved.",
     "The clerk approved the report."),
    ("The clerk notified the auditor who deleted the logs.",
     "The clerk deleted the logs."),
    ("The clerk in src/jobs.py received the report from the auditor.",
     "The auditor in src/jobs.py received the report."),
    ("The editor in src/jobs.py reported the outage to the manager on Monday.",
     "The manager in src/jobs.py reported the outage on Monday."),
    ("The account officer emailed the warehouse manager about the checklist in src/jobs.py.",
     "The warehouse manager emailed about the checklist in src/jobs.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), REFUSED)
def test_earlier_refusals_stay(evidence: str, claim: str) -> None:
    assert not check_support(claim, [evidence])


def test_attachment_reading_cost_stays_bounded() -> None:
    tail = " ".join(f"in src/m{i}.py with the auditor{i} from the vendor{i}" for i in range(60))
    evidence = f"The clerk archived the report that the auditor approved {tail}."
    claim = f"The clerk approved the report {tail}."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(evidence, [evidence])
        check_support(claim, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the wrong actor is never delivered, the true one is ------------------------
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
    lease = cli("work", "claim", "--worker", "role-attachments", "--run", plan)["lease"]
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


DELIVERED = [c for c in CASES if "src/jobs.py" in c[1] and c[0] in {
    "relative-path", "post-who", "service", "manager", "senior", "reported-bare",
    "reported-aux", "present", "bare", "worker", "post-that"}]


@pytest.mark.parametrize(("name", "evidence", "wrong", "right"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_true_actor_and_never_the_wrong_one(
        tmp_path: Path, name: str, evidence: str, wrong: str, right: str) -> None:
    _accepted, bodies = _deliver(tmp_path / "wrong", evidence, wrong)
    assert not bodies, (name, bodies)
    accepted, bodies = _deliver(tmp_path / "right", evidence, right)
    assert accepted and len(bodies) == 1 and right in bodies[0], (name, bodies)
