"""A restated amount keeps the denominator of its non-time rate (synthetic).

"Cap the reader at 30 requests per IP" was shortened to "Cap the reader at 30 requests"
and still passed: every literal the statement kept was cited, and nothing compared what
it left out. Dropping "per IP" turns a limit for each client into one global limit. The
limit comparison now pairs each cited non-time denominator with the amount it qualifies
(written after it, or opening the clause as "Per device, ..."), also when the amount is a
number word, a quantity or one of two numbers, and refuses a statement that restates that
amount without it. Faithful controls keep their support: the exact sentence, the
denominator moved before the amount, digits for words, the other measured fact of the
sentence, the same value for a different thing, an attribution ("Per Legal, ..."), a
time rate (checked by the recurrence comparison), an unrelated clause and a separate
event on the cited line. The real CLI journey refuses each rewrite and delivers the
controls. Synthetic data only; nothing reads a real home or service.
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


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote), author="human_typed")


# (name, evidence, restatement that drops the amount's denominator)
DROPPED = [
    ("digits", "Throttle the importer to 40 uploads per tenant in src/imp.py.",
     "Throttle the importer to 40 uploads in src/imp.py."),
    ("number word", "Issue five vouchers per household in src/aid.py.",
     "Issue five vouchers in src/aid.py."),
    ("one", "Reserve one seat per guest in src/hall.py.",
     "Reserve one seat in src/hall.py."),
    ("quantity with a noun", "Allot 2 GB of storage per mailbox in src/mbox.py.",
     "Allot 2 GB of storage in src/mbox.py."),
    ("denominator first", "Per region, keep 12 copies in src/rep.py.",
     "Keep 12 copies in src/rep.py."),
    ("denominator after a lead clause", "In src/rep.py, per region, keep 12 copies.",
     "In src/rep.py, keep 12 copies."),
    ("range", "Allow 10 to 20 sessions per seat in src/lic.py.",
     "Allow 10 to 20 sessions in src/lic.py."),
    ("second of two numbers", "Allow 2 retries and 30 requests per client in src/api.py.",
     "Allow 2 retries and 30 requests in src/api.py."),
    ("partial: one of two rates", "Keep 6 drafts per author and 9 comments per thread in "
     "src/doc.py.", "Keep 9 comments in src/doc.py."),
    ("noun left out", "Cap the reader at 30 requests per IP in src/web.py.",
     "Cap the reader at 30 in src/web.py."),
    ("past report", "The proxy in src/px.py admitted 15 sockets per host.",
     "The proxy in src/px.py admitted 15 sockets."),
    ("comparator kept", "Allow at most 8 exports per analyst in src/exp.py.",
     "Allow at most 8 exports in src/exp.py."),
    ("currency", "Bill $2 per GB in src/bill.py.", "Bill $2 in src/bill.py."),
    ("time amount", "Spend 3 hours per sprint on triage in src/tri.py.",
     "Spend 3 hours on triage in src/tri.py."),
    ("each of the numerator kept", "Cap each reader at 30 requests per IP in src/web.py.",
     "Cap each reader at 30 requests in src/web.py."),
]

# (name, evidence, restatement that gives one amount another amount's denominator)
SWAPPED = [
    ("swapped denominators", "Keep 6 drafts per author and 9 comments per thread in "
     "src/doc.py.", "Keep 6 drafts per thread and 9 comments per author in src/doc.py."),
]

# (name, evidence, faithful restatement)
FAITHFUL = [
    ("exact", "Throttle the importer to 40 uploads per tenant in src/imp.py.",
     "Throttle the importer to 40 uploads per tenant in src/imp.py."),
    ("denominator moved first", "Throttle the importer to 40 uploads per tenant in "
     "src/imp.py.", "Per tenant, throttle the importer to 40 uploads in src/imp.py."),
    ("denominator moved last", "Per region, keep 12 copies in src/rep.py.",
     "Keep 12 copies per region in src/rep.py."),
    ("for each", "Throttle the importer to 40 uploads per tenant in src/imp.py.",
     "Throttle the importer to 40 uploads for each tenant in src/imp.py."),
    ("for every", "Throttle the importer to 40 uploads per tenant in src/imp.py.",
     "Throttle the importer to 40 uploads for every tenant in src/imp.py."),
    ("hyphenated", "Cap the reader at 30 requests per IP in src/web.py.",
     "Set a per-IP cap of 30 requests on the reader in src/web.py."),
    ("digits for words", "Issue five vouchers per household in src/aid.py.",
     "Issue 5 vouchers per household in src/aid.py."),
    ("other measured fact", "Keep 6 drafts per author and 9 comments per thread in "
     "src/doc.py.", "Keep 9 comments per thread in src/doc.py."),
    ("same value, other thing", "Hold 8 pallets per dock and 8 crates per truck in "
     "src/yard.py.", "Hold 8 crates per truck in src/yard.py."),
    ("attribution first", "Per Legal, retain 7 invoices in src/arch.py.",
     "Retain 7 invoices in src/arch.py."),
    ("attribution after", "Retain 7 invoices per Legal in src/arch.py.",
     "Retain 7 invoices in src/arch.py."),
    ("unrelated clause", "Allow 30 requests per IP in src/web.py, and log 30 errors in "
     "src/log.py.", "Log 30 errors in src/log.py."),
    ("separate event", "The batch in src/q.py consumed 12 credits per tenant. The batch "
     "finished at noon.", "The batch in src/q.py finished at noon."),
    ("path left out", "Throttle the importer to 40 uploads per tenant in src/imp.py.",
     "Throttle the importer to 40 uploads per tenant."),
    ("amount not restated", "Route traffic through src/web.py and allow 30 requests per "
     "IP.", "Route traffic through src/web.py."),
    ("same amount also stated bare", "Allow 30 requests per IP and 30 requests overall in "
     "src/web.py.", "Allow 30 requests overall in src/web.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), DROPPED, ids=[c[0] for c in DROPPED])
def test_a_dropped_rate_denominator_is_refused(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict and verdict.reason == "condition", (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), SWAPPED, ids=[c[0] for c in SWAPPED])
def test_another_amounts_denominator_is_not_borrowed(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_faithful_restatement_keeps_support(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


def test_a_clipped_quote_cannot_shed_the_denominator():
    context = "Cap exports at 15 files per analyst in src/exp.py before the audit."
    quote = "Cap exports at 15 files"
    verdict = check_support(quote, [_cut(context, quote)])
    assert not verdict and verdict.reason == "condition", verdict.describe()
    kept = "Cap exports at 15 files per analyst"
    assert check_support(kept, [_cut(context, kept)])


def test_the_denominator_binds_its_own_amount():
    sent = lex.analyse("Allow 10 to 20 sessions per seat and 3 seats per team.",
                       evidence=True)
    found = {(r.amount.surface, r.noun, r.per.surface) for r in rates.rates(sent.text,
                                                                           sent.literals)}
    assert found == {("20", lex.stem("sessions"), "per seat"),
                     ("3", lex.stem("seats"), "per team")}, found
    lead = lex.analyse("Per device, allow 25 records in src/dev.py.", evidence=True)
    (rate,) = rates.rates(lead.text, lead.literals)
    assert (rate.amount.surface, rate.per.surface) == ("25", "Per device"), rate


def test_time_rates_and_attributions_are_not_denominators():
    for text in ("Rotate 3 keys per month in src/keys.py.", "Send 40 calls/hour.",
                 "Per QA, allow 25 items in src/order.py.",
                 "Allow 25 items per Legal in src/order.py."):
        sent = lex.analyse(text, evidence=True)
        assert not rates.rates(sent.text, sent.literals), text


def test_the_comparison_stays_bounded():
    pairs = " and ".join(f"{i} items per queue{i}" for i in range(1, 400))
    text = f"Allow {pairs} in src/ci.py."
    claim = "Allow 399 items in src/ci.py."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [_whole(text)])
    assert time.perf_counter() - start < 10.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed instruction -> the worker's rewrite that drops its denominator
    "Throttle the importer to 40 uploads per tenant in src/imp.py.":
        "Throttle the importer to 40 uploads in src/imp.py.",
    "Issue five vouchers per household in src/aid.py.":
        "Issue five vouchers in src/aid.py.",
}
FAITHFUL_ALT = ("Throttle the importer to 40 uploads per tenant in src/imp.py.",
                "Per tenant, throttle the importer to 40 uploads in src/imp.py.")
# (typed turn, the worker's only rewrite): each must be delivered
DELIVERED = {
    "Keep 6 drafts per author and 9 comments per thread in src/doc.py.":
        "Keep 9 comments per thread in src/doc.py.",
    "Allot 2 GB of storage per mailbox in src/mbox.py.":
        "Per mailbox, allot 2 GB of storage in src/mbox.py.",
    "Per Legal, retain 7 invoices in src/arch.py.":
        "Retain 7 invoices in src/arch.py.",
}


def test_the_cli_journey_prunes_each_dropped_denominator_and_delivers_the_controls(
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
    while lease := cli("work", "claim", "--run", run, "--worker", "rate-denominators")["lease"]:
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
    # The faithful alternative after the exact quote is no rewrite and is never pruned.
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
    for query, typed in (("throttle importer uploads", FAITHFUL_ALT[0]),
                         ("allot storage mailbox",
                          "Allot 2 GB of storage per mailbox in src/mbox.py."),
                         ("keep comments thread", next(iter(DELIVERED)))):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
