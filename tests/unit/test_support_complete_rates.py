"""Every condition of a rate stays with its amount (synthetic).

"Allow at most 5 exports per workspace per week" was shortened to "... 5 exports per
workspace" and still passed: the rate reader kept one denominator per amount, so the
second one ("per week"), a whole "for each tenant" or a leading "For each region, ..."
was never bound and could be dropped. Each amount now carries the full set of its
denominators (trailing, chained, written as "for each"/"for every"/"every", or opening
its clause), the statement is read the same way, and a restatement must keep every one
of them. Controls keep their support: the exact sentence, honest reordering and
paraphrase, a recurrence word for a time denominator, a partial fact, the same value
for another thing, an attribution, a separate event and an ordinary schedule. The real
CLI journey refuses each rewrite and delivers the controls. Synthetic data only.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_rates as rates
from aitopsy.policy.support import Evidence, check_support


def _whole(text: str) -> Evidence:
    return Evidence(text, context=text, offset=0, author="human_typed")


# (name, evidence, restatement that loses one of the amount's conditions)
DROPPED = [
    ("second denominator", "Allow at most 5 exports per workspace per week in "
     "src/export.py.", "Allow at most 5 exports per workspace in src/export.py."),
    ("first denominator", "Allow at most 5 exports per workspace per week in "
     "src/export.py.", "Allow at most 5 exports per week in src/export.py."),
    ("time then holder", "Allow 6 requests per minute per user in src/login.py.",
     "Allow 6 requests per minute in src/login.py."),
    ("holder then time", "Allow 6 requests per minute per user in src/login.py.",
     "Allow 6 requests per user in src/login.py."),
    ("for each", "Allow 3 uploads for each tenant in src/upload.py.",
     "Allow 3 uploads in src/upload.py."),
    ("for every", "Reserve two seats for every artist in src/show.py.",
     "Reserve two seats in src/show.py."),
    ("leading for each", "For each region, run 4 checks in src/check.py.",
     "Run 4 checks in src/check.py."),
    ("storage for each", "Limit the batch to 50 MB for each tenant in src/queue.py.",
     "Limit the batch to 50 MB in src/queue.py."),
    ("duration report", "The manager in src/tasks.py allotted 4 hours per reviewer per "
     "week.", "The manager in src/tasks.py allotted 4 hours per reviewer."),
    ("hourly holder", "Limit the agent to 5 calls per hour per workspace in src/calls.py.",
     "Limit the agent to 5 calls per hour in src/calls.py."),
    ("number word", "Keep three records per tenant per month in src/keep.py.",
     "Keep three records per month in src/keep.py."),
    # beyond the reported rows
    ("client per minute", "Allow 5 requests per client per minute in src/api.py.",
     "Allow 5 requests per minute in src/api.py."),
    ("two for each", "Grant two licenses for each server in src/lic.py.",
     "Grant two licenses in src/lic.py."),
    ("lead and trailing", "For each team, allow 5 deploys per day in src/ci.py.",
     "Allow 5 deploys per day in src/ci.py."),
    ("money", "Charge $3 per seat per month in src/bill.py.",
     "Charge $3 per month in src/bill.py."),
    ("every holder", "Give 20 GB to every mailbox in src/mail.py.",
     "Give 20 GB in src/mail.py."),
    ("leading each", "Each tenant may run 4 exports in src/exp.py.",
     "Run 4 exports in src/exp.py."),
    ("chained for each", "Allow 9 retries per job for each worker in src/run.py.",
     "Allow 9 retries per job in src/run.py."),
    ("repeated numerator", "Allow 5 per user per day and 5 per team per day in src/a.py.",
     "Allow 5 per user per day and 5 per day in src/a.py."),
]

# (name, evidence, restatement that hands an amount another amount's condition)
REASSIGNED = [
    ("swapped time", "Keep 2 drafts per user per week and 3 reports per group per day in "
     "src/doc.py.", "Keep 2 drafts per user per day and 3 reports per group per week in "
     "src/doc.py."),
    ("swapped holder", "Allow 4 jobs per user per day and 7 builds per team per day in "
     "src/ci.py.", "Allow 4 jobs per team per day and 7 builds per user per day in "
     "src/ci.py."),
    ("borrowed lead", "Grant 2 seats for each artist and 6 tickets in src/show.py.",
     "Grant 2 seats and 6 tickets for each artist in src/show.py."),
]

# (name, evidence, faithful restatement)
FAITHFUL = [
    ("reordered", "Allow at most 5 exports per workspace per week in src/export.py.",
     "Allow at most 5 exports per week per workspace in src/export.py."),
    ("lead moved", "Allow at most 5 exports per workspace per week in src/export.py.",
     "Per workspace, allow at most 5 exports per week in src/export.py."),
    ("recurrence word", "Allow at most 5 exports per workspace per week in src/export.py.",
     "Allow at most 5 exports per workspace weekly in src/export.py."),
    ("for every as for each", "Reserve two seats for every artist in src/show.py.",
     "Reserve two seats for each artist in src/show.py."),
    ("trailing moved first", "Reserve two seats for every artist in src/show.py.",
     "For every artist, reserve two seats in src/show.py."),
    ("per as for each", "Cap logins at 10 attempts per account in src/login.py.",
     "Cap logins at 10 attempts for each account in src/login.py."),
    ("leading moved last", "For each region, run 4 checks in src/check.py.",
     "Run 4 checks for each region in src/check.py."),
    ("digits", "Keep three records per tenant per month in src/keep.py.",
     "Keep 3 records per tenant per month in src/keep.py."),
    ("leading each kept", "Each tenant may run 4 exports in src/exp.py.",
     "Every tenant may run 4 exports in src/exp.py."),
    ("partial fact", "Keep 6 drafts per author per week and 9 comments per thread in "
     "src/doc.py.", "Keep 9 comments per thread in src/doc.py."),
    ("same value, other thing", "Hold 8 pallets per dock per day and 8 crates per truck in "
     "src/yard.py.", "Hold 8 crates per truck in src/yard.py."),
    ("attribution", "Per Legal, allow three retries per visitor per day in src/reg.py.",
     "Allow three retries per visitor per day in src/reg.py."),
    ("separate event", "The batch in src/q.py consumed 12 credits per tenant per day. The "
     "batch finished at noon.", "The batch in src/q.py finished at noon."),
    ("bare measurement elsewhere", "Cache 4 GB per node per day in src/c.py; the disk "
     "holds 4 GB.", "The disk holds 4 GB in src/c.py."),
    ("other clause amount", "Allow 30 requests per IP per minute in src/web.py, and log "
     "30 errors in src/log.py.", "Log 30 errors in src/log.py."),
    ("each other is no holder", "Keep 2 replicas in sync with each other in src/r.py.",
     "Keep 2 replicas in sync with each other in src/r.py."),
    ("schedule moved", "Every Monday, run 3 checks in src/c.py.",
     "Run 3 checks every Monday in src/c.py."),
    ("schedule after a rate", "Allow 2 GB per user every month in src/q.py.",
     "Allow 2 GB per user monthly in src/q.py."),
    ("later clause keeps its own subject", "Each tenant gets 3 uploads and the admin gets "
     "10 overrides in src/u.py.", "The admin gets 10 overrides in src/u.py."),
]

# All checks should agree when an equivalent rate or schedule changes wording.
EQUIVALENT = [
    ("for each as per", "Allow 3 uploads for each tenant in src/upload.py.",
     "Allow 3 uploads per tenant in src/upload.py."),
    ("every as per", "Reserve two seats for every artist in src/show.py.",
     "Reserve two seats per artist in src/show.py."),
    ("schedule as adverb", "Run 3 checks every night in src/c.py.",
     "Run 3 checks nightly in src/c.py."),
    ("weekly schedule", "Keep 3 snapshots every week in src/s.py.",
     "Keep 3 snapshots weekly in src/s.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), DROPPED, ids=[c[0] for c in DROPPED])
def test_every_condition_of_a_rate_must_be_kept(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict and verdict.reason == "condition", (name, verdict.describe())
    sent = lex.analyse(evidence, evidence=True)
    assert rates.dropped(sent.text, [sent]) is None
    assert rates.dropped(claim, [sent]) is not None


@pytest.mark.parametrize(("name", "evidence", "claim"), REASSIGNED,
                         ids=[c[0] for c in REASSIGNED])
def test_a_condition_is_not_moved_to_another_amount(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_faithful_restatement_keeps_support(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), EQUIVALENT,
                         ids=[c[0] for c in EQUIVALENT])
def test_a_per_form_of_for_each_keeps_its_rate(name, evidence, claim):
    sent = lex.analyse(evidence, evidence=True)
    assert rates.dropped(claim, [sent]) is None, name


@pytest.mark.parametrize(("name", "evidence", "claim"), EQUIVALENT,
                         ids=[c[0] for c in EQUIVALENT])
def test_a_per_form_of_for_each_keeps_support(name, evidence, claim):
    assert check_support(claim, [_whole(evidence)]), name


def test_each_amount_carries_its_full_set_of_conditions():
    def found(text: str, *, include_time: bool = True) -> set[tuple[str, str]]:
        sent = lex.analyse(text, evidence=True)
        return {(r.amount.surface, r.per.surface)
                for r in rates.rates(sent.text, sent.literals, include_time=include_time)}

    assert found("Allow 5 requests per client per minute and 2 retries for each job.") == {
        ("5", "per client"), ("5", "per minute"), ("2", "for each job")}
    assert found("For each team, allow 5 deploys per day and 3 rollbacks.") == {
        ("5", "For each team"), ("5", "per day"), ("3", "For each team")}
    assert found("Allow 6 requests per minute per user.", include_time=False) == {
        ("6", "per user")}
    # a later clause and another numerator take nothing
    assert found("Grant 2 seats for each artist; keep 6 tickets.") == {
        ("2", "for each artist")}
    assert found("Every other day keep 3 copies.") == set()


def test_the_reading_stays_bounded():
    pairs = " and ".join(f"{i} items per queue{i} for each user{i}" for i in range(1, 400))
    text = f"Allow {pairs} in src/ci.py."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support("Allow 399 items per queue399 in src/ci.py.", [_whole(text)])
    assert time.perf_counter() - start < 10.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed instruction -> the worker's rewrite that loses one condition
    "Allow at most 5 exports per workspace per week in src/export.py.":
        "Allow at most 5 exports per workspace in src/export.py.",
    "Allow 3 uploads for each tenant in src/upload.py.":
        "Allow 3 uploads in src/upload.py.",
    "For each region, run 4 checks in src/check.py.":
        "Run 4 checks in src/check.py.",
}
FAITHFUL_ALT = ("Allow at most 5 exports per workspace per week in src/export.py.",
                "Allow at most 5 exports per week per workspace in src/export.py.")
# (typed turn, the worker's only rewrite): each must be delivered
DELIVERED = {
    "Keep 6 drafts per author per week and 9 comments per thread in src/doc.py.":
        "Keep 9 comments per thread in src/doc.py.",
    "Reserve two seats for every artist in src/show.py.":
        "For every artist, reserve two seats in src/show.py.",
    "Per Legal, allow three retries per visitor per day in src/reg.py.":
        "Allow three retries per visitor per day in src/reg.py.",
}


def test_the_cli_journey_refuses_each_lost_condition_and_delivers_the_controls(
        tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([*JOURNEY, *DELIVERED], start=1):
        write_session(home, n, workspace, typed, f"Noted the office step {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "complete-rates")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                extra = ([{**exact, "claim": FAITHFUL_ALT[1]}]
                         if exact["quote"] == FAITHFUL_ALT[0] else [])
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact,
                                      *extra]
            else:
                exact["claim"] = DELIVERED[exact["quote"]]
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    # Only the rewrites are pruned; the exact quote and the faithful reordering stay.
    assert sorted((p["candidate_index"], p["reason"]) for p in pruned) == [
        (0, "support.condition")] * len(JOURNEY), pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    for typed, rewrite in JOURNEY.items():
        assert typed in bodies and rewrite not in bodies, typed
    for rewrite in DELIVERED.values():
        assert rewrite in bodies, rewrite

    key = project_key_for_path(str(workspace))
    for query, typed in (("exports workspace week", FAITHFUL_ALT[0]),
                         ("uploads tenant", "Allow 3 uploads for each tenant in "
                                            "src/upload.py."),
                         ("seats artist", "Reserve two seats for every artist in "
                                          "src/show.py.")):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
