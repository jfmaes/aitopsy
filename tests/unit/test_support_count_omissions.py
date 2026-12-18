"""A dropped zero or bound count, and an invented "once", lose their support (synthetic).

A restatement could leave a value out and still pass: "approved zero requests" became
"approved requests", "must not sign the return twice" a ban on signing it at all, "must
check every account twice" an open-ended duty, and "signed the report before the outage"
gained a new "once". The shared force comparison now keeps a cited zero and a count a rule
binds to its own action or object, and treats a new frequency "once" as a claim, while a
new zero needs a negation of the same words. Accurate controls keep their support: the
exact or clipped quotation, a digit for "zero" and for other words, a separate
true fact from another clause, a positive count of a past event left out, and the
conjunction "once". The real CLI journey refuses each rewrite and delivers the controls.
Synthetic data only; nothing reads a real home or service.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_force as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import Evidence, check_support


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote), author="human_typed")


def _whole(text: str) -> Evidence:
    return _cut(text, text)


# (name, evidence, restatement that drops or invents a count)
ALTERED = [
    ("past zero dropped", "The panel in src/grants.py funded zero proposals last spring.",
     "The panel in src/grants.py funded proposals last spring."),
    ("digit zero, passive, moved", "In src/votes.py, 0 ballots were rejected by the clerk.",
     "Ballots were rejected by the clerk in src/votes.py."),
    ("zero with a modifier", "The scanner in src/scan.py flagged zero unsigned packages.",
     "The scanner in src/scan.py flagged unsigned packages."),
    ("zero in a clause beside a count",
     "The robot in src/arm.py lifted zero crates, and the crane lifted three.",
     "The robot in src/arm.py lifted crates."),
    ("imperative zero", "Leave zero tokens in the cache of src/auth.py.",
     "Leave tokens in the cache of src/auth.py."),
    ("present zero", "Our desk in src/desk.py answers zero calls on Sundays.",
     "Our desk in src/desk.py answers calls on Sundays."),
    ("zero of a whole", "The filter in src/mail.py blocked zero of the incoming messages.",
     "The filter in src/mail.py blocked the incoming messages."),
    ("zero quantity unit", "The cache in src/cache.py held zero bytes after the purge.",
     "The cache in src/cache.py held bytes after the purge."),
    ("ban on a repeat", "Operators in src/pay.py must never run the payout twice.",
     "Operators in src/pay.py must never run the payout."),
    ("duty count in words", "The checker in src/ci.py must retry each build three times.",
     "The checker in src/ci.py must retry each build."),
    ("duty count in digits", "Every node in src/raft.py must hold 5 votes before commit.",
     "Every node in src/raft.py must hold votes before commit."),
    ("conditional duty", "If the disk fails, the agent in src/disk.py must copy the logs "
     "twice.", "If the disk fails, the agent in src/disk.py must copy the logs."),
    ("imperative count", "Print two receipts for every refund in src/till.py.",
     "Print receipts for every refund in src/till.py."),
    ("new once on a rule", "The porter must lock the gate in src/gate.py at night.",
     "The porter must lock the gate once in src/gate.py at night."),
    ("new once on a past event", "The pilot in src/fly.py checked the fuel before takeoff.",
     "The pilot in src/fly.py checked the fuel once before takeoff."),
    ("zero from an unrelated negation",
     "The judge in src/court.py heard appeals but did not publish them.",
     "The judge in src/court.py heard zero appeals."),
    ("digit zero from another actor's negation",
     "The bank in src/bank.py did not refund the fee, and the clerk cleared checks.",
     "The clerk cleared 0 checks in src/bank.py."),
    ("ban on a zero quantity", "The sweeper in src/tmp.py must never write zero bytes "
     "to the log.", "The sweeper in src/tmp.py must never write bytes to the log."),
    ("rule bound dropped", "The importer in src/db.py must keep at most 3 copies of each "
     "file.", "The importer in src/db.py must keep copies of each file."),
    ("instruction duration dropped", "Wait 5 minutes before retrying the job in "
     "src/retry.py.", "Wait before retrying the job in src/retry.py."),
]
# An earlier check of the shared support policy refuses these with its own reason; the
# force comparison still reports the value (for Fold) without changing that reason.
EARLIER = {"zero from an unrelated negation": "subject",
           "digit zero from another actor's negation": "literal"}

# (name, evidence, faithful restatement)
FAITHFUL = [
    ("clipped zero clause", "The robot in src/arm.py lifted zero crates, and the crane "
     "lifted three.", "The robot in src/arm.py lifted zero crates."),
    ("digit for zero", "The panel in src/grants.py funded zero proposals last spring.",
     "The panel in src/grants.py funded 0 proposals last spring."),
    ("rule bound kept", "The importer in src/db.py must keep at most 3 copies of each "
     "file.", "The importer in src/db.py must keep at most three copies of each file."),
    ("known set named by a count", "Restart the 2 workers in src/pool.py after a deploy.",
     "Restart the workers in src/pool.py after a deploy."),
    ("ban restated in words", "The clerk in src/jobs.py must not sign the return twice.",
     "The clerk in src/jobs.py must not sign the return two times."),
    ("ban restated as a bound", "The clerk in src/jobs.py must not sign the return twice.",
     "The clerk in src/jobs.py must not sign the return more than once."),
    ("clipped zero, unrelated negation left out", "The guard in src/gate.py checked zero "
     "badges, but the nurse did not check the doors.",
     "The guard in src/gate.py checked zero badges."),
    ("digits for a duty count", "The checker in src/ci.py must retry each build three "
     "times.", "The checker in src/ci.py must retry each build 3 times."),
    ("ban kept, other clause left out", "Operators in src/pay.py must never run the payout "
     "twice, and refunds stay manual.", "Operators in src/pay.py must never run the payout "
     "twice."),
    ("past positive count left out", "The courier in src/post.py delivered 12 parcels on "
     "Monday.", "The courier in src/post.py delivered parcels on Monday."),
    ("past repeat left out", "The invoice in src/bill.py was sent twice.",
     "The invoice in src/bill.py was sent."),
    ("past count and detail left out", "The reviewer signed 4 documents in src/mail.py and "
     "left early.", "The reviewer signed documents in src/mail.py."),
    ("conjunction once, reordered", "The clerk in src/pay.py files receipts once payroll "
     "closes.", "Once payroll closes, the clerk in src/pay.py files receipts."),
    ("frequency once kept", "Run the backup in src/backup.py once a day.",
     "Run the backup in src/backup.py once a day."),
    ("other secondary clause left out", "Keep zero backups on the server in src/cleanup.py, "
     "because disks are small.", "Keep zero backups on the server in src/cleanup.py."),
]


# Faithful for this comparison, though another check of the shared policy (``subject``,
# ``role``, ``polarity``) refuses them for its own reasons, outside this module.
FORCE_FAITHFUL = [
    ("separate true fact", "The robot in src/arm.py lifted zero crates, and the crane "
     "lifted three.", "The crane lifted three crates."),
    ("separate fact, count left out", "The robot in src/arm.py lifted zero crates, and "
     "the crane lifted three.", "The crane lifted crates."),
    ("zero reordered", "The panel in src/grants.py funded zero proposals last spring.",
     "Last spring, the panel in src/grants.py funded zero proposals."),
    ("no for zero", "The panel in src/grants.py funded zero proposals last spring.",
     "The panel in src/grants.py funded no proposals last spring."),
    ("zero for no", "The panel in src/grants.py funded no proposals last spring.",
     "The panel in src/grants.py funded zero proposals last spring."),
    ("zero for a negation of its own words", "The guard in src/gate.py did not check "
     "the badges.", "The guard in src/gate.py checked zero badges."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), ALTERED, ids=[c[0] for c in ALTERED])
def test_a_dropped_or_invented_count_is_refused_and_its_evidence_kept(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    want = EARLIER.get(name, "condition")
    assert not verdict and verdict.reason == want, (name, verdict.describe())
    assert sf.statement_shifts(evidence, claim), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_faithful_count_restatement_keeps_support(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())
    assert not sf.shifts(lex.analyse(claim), lex.analyse(evidence, evidence=True)), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FORCE_FAITHFUL,
                         ids=[c[0] for c in FORCE_FAITHFUL])
def test_the_force_comparison_reports_nothing_for_a_faithful_count(name, evidence, claim):
    assert not sf.shifts(lex.analyse(claim), lex.analyse(evidence, evidence=True)), name


def test_a_clipped_quote_keeps_its_zero_and_cannot_shed_it():
    context = "The robot in src/arm.py lifted zero crates, and the crane lifted three."
    clip = _cut(context, "The robot in src/arm.py lifted zero crates")
    assert check_support("The robot in src/arm.py lifted zero crates.", [clip])
    verdict = check_support("The robot in src/arm.py lifted crates.", [clip])
    assert not verdict and verdict.reason == "condition", verdict.describe()


def test_the_dropped_value_shift_names_the_value():
    cited = lex.analyse("The importer in src/db.py must keep 3 copies of each file.",
                        evidence=True)
    stated = lex.analyse("The importer in src/db.py must keep copies of each file.")
    found = sf.shifts(stated, cited)
    assert ("dropped", "quantifier", ("3",)) in [tuple(s) for s in found], found


def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


@pytest.mark.parametrize(("name", "evidence", "claim"), ALTERED[::4], ids=[
    c[0] for c in ALTERED[::4]])
def test_map_validation_refuses_the_altered_count(name, evidence, claim):
    anchor = next(w.strip(".,") for w in evidence.split() if w.startswith("src/"))
    exact, _ = _map(evidence, evidence, anchor)
    assert exact is not None and exact.claim == evidence, name
    changed, reasons = _map(evidence, claim, anchor)
    want = "support." + EARLIER.get(name, "condition")
    assert changed is None and want in reasons, (name, reasons)


def test_reading_dropped_counts_stays_bounded():
    items = ", ".join(f"zero forms{i} for user{i} in src/f{i}.py" for i in range(150))
    rule = f"The clerk signed {items}."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(rule, [_whole(rule)])
        assert not check_support(rule.replace("zero forms7", "forms7"), [_whole(rule)])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed sentence -> the worker's rewrite that drops or invents a count
    "The grants office in src/fund.py approved zero requests last month.":
        "The grants office in src/fund.py approved requests last month.",
    "The archiver in src/archive.py must not compress the ledger twice.":
        "The archiver in src/archive.py must not compress the ledger.",
    "The courier in src/route.py scanned the parcel before dispatch.":
        "The courier in src/route.py scanned the parcel once before dispatch.",
}
FAITHFUL_ALT = ("The grants office in src/fund.py approved zero requests last month.",
                "The grants office in src/fund.py approved 0 requests last month.")
SHORTER = ("The packer in src/pack.py sealed 40 crates on Friday, and the van left late.",
           "The packer in src/pack.py sealed crates on Friday.")


def test_the_cli_journey_prunes_each_altered_count_and_delivers_the_controls(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([*JOURNEY, SHORTER[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the office rule {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    # Each altered count comes first with the exact sentence as its control (and, for the
    # zero, a faithful digit alternative); the shorter past report comes alone.
    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "count-omissions")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                extra = ([{**exact, "claim": FAITHFUL_ALT[1]}]
                         if exact["quote"] == FAITHFUL_ALT[0] else [])
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact,
                                      *extra]
            else:
                assert exact["quote"] == SHORTER[0]
                exact["claim"] = SHORTER[1]
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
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
    assert SHORTER[1] in bodies

    # Every delivered note reopens the exact typed sentence it cites, in its own project.
    key = project_key_for_path(str(workspace))
    for query, typed in (("grants office requests", next(iter(JOURNEY))),
                         ("packer sealed crates", SHORTER[0])):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
