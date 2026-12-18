"""Number words keep their value in the shared force comparison (synthetic).

Evidence reads "zero", "one", "single", "once", "twice" and "thrice" as values, while a
statement reads them as words, so the literal check never compares them: "The pool size in
src/pool.py must be two" was restated as "must be zero" and "the invoice was sent twice"
as "was sent once". The force comparison now reads both sentences the same way and binds
each value to what it counts and to the words that govern it, so a changed, borrowed or
invented value is refused (``condition``) by the shared support check, Map validation, a
proposed Fold text and the real CLI journey, on rules and on plain past reports alike.
Accurate shorter restatements, digits for words, the same quantity in other units, "a"
or "a single" for "one", the conjunction "once", the pronoun "one" and "single" as an
adjective keep their support. A changed "must" and transferred roles stay refused.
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
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_force as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import Evidence, check_support


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote), author="human_typed")


def _whole(text: str) -> Evidence:
    return _cut(text, text)


# (name, evidence, restatement that changes a value)
CHANGED = [
    ("ban zero to one", "The backoff limit in src/backoff.py must not be zero.",
     "The backoff limit in src/backoff.py must not be one."),
    ("ban one to zero", "The backoff limit in src/backoff.py must not be one.",
     "The backoff limit in src/backoff.py must not be zero."),
    ("rule two to zero", "The pool size in src/pool.py must be two.",
     "The pool size in src/pool.py must be zero."),
    ("rule zero to one", "The pool size in src/pool.py must be zero.",
     "The pool size in src/pool.py must be one."),
    ("report one to zero", "The pool size in src/pool.py is one.",
     "The pool size in src/pool.py is zero."),
    ("report zero to one", "The pool size in src/pool.py is zero.",
     "The pool size in src/pool.py is one."),
    ("instruction two to zero", "Print two labels for each parcel in src/ship.py.",
     "Print zero labels for each parcel in src/ship.py."),
    ("rule twice to once", "The invoice in src/bill.py must be sent twice.",
     "The invoice in src/bill.py must be sent once."),
    ("rule once to twice", "The invoice in src/bill.py must be sent once.",
     "The invoice in src/bill.py must be sent twice."),
    ("past twice to once", "The invoice in src/bill.py was sent twice.",
     "The invoice in src/bill.py was sent once."),
    ("past once to twice", "The invoice in src/bill.py was sent once.",
     "The invoice in src/bill.py was sent twice."),
    ("past twice to thrice", "The importer in src/import.py retried twice.",
     "The importer in src/import.py retried thrice."),
    ("per item one to zero", "The nurse logs one dose per patient in src/ward.py.",
     "The nurse logs zero doses per patient in src/ward.py."),
    ("ban count one to zero", "The mirror must not keep one snapshot of the disk in src/disk.py.",
     "The mirror must not keep zero snapshots of the disk in src/disk.py."),
    ("ban count zero to single",
     "The mirror must not keep zero snapshots of the disk in src/disk.py.",
     "The mirror must not keep a single snapshot of the disk in src/disk.py."),
    ("unit zero to one", "The scratch buffer in src/cache.py must be zero bytes.",
     "The scratch buffer in src/cache.py must be one byte."),
    ("moved and punctuated", "In src/pool.py, the pool size must be two.",
     "The pool size must be zero in src/pool.py."),
    ("borrowed from the other clause",
     "Each worker in src/pool.py handles one queue, and the leader handles two.",
     "Each worker in src/pool.py handles two queues."),
    ("invented count", "The invoice in src/bill.py must be sent to the auditor.",
     "The invoice in src/bill.py must be sent twice to the auditor."),
    ("borrowed past count",
     "The worker in src/pool.py retries twice, and the leader retries once.",
     "The worker in src/pool.py retries once."),
    ("invented past count", "The importer in src/import.py retried before the outage.",
     "The importer in src/import.py retried twice before the outage."),
]
# An earlier check of the shared support policy already refuses these, with its own reason;
# the force comparison still reports the value (for Fold) without changing that reason.
EARLIER = {"per item one to zero": "subject", "borrowed from the other clause": "value_binding",
           "invented count": "subject"}
MAPPED = [row for n, row in enumerate(CHANGED) if n % 4 == 0 or row[0] in (
    "moved and punctuated", "borrowed past count", "invented past count")]

# (name, evidence, faithful restatement)
FAITHFUL = [
    ("shorter ban", "The backoff limit in src/backoff.py must not be zero, and retries stay "
     "local.", "The backoff limit in src/backoff.py must not be zero."),
    ("shorter ban without its place", "In src/backoff.py, the backoff limit must not be zero.",
     "The backoff limit must not be zero."),
    ("shorter ban on a count", "A volume in src/disk.py must not have zero snapshots, and "
     "backups stay encrypted.", "A volume in src/disk.py must not have zero snapshots."),
    ("shorter rule with one", "The updater in src/jobs.py must not use one worker, and the "
     "task runs locally.", "The updater in src/jobs.py must not use one worker."),
    ("digit for a word", "The pool size in src/pool.py must be two.",
     "The pool size in src/pool.py must be 2."),
    ("digit for zero", "The backoff limit in src/backoff.py must not be zero.",
     "The backoff limit in src/backoff.py must not be 0."),
    ("digit count", "Print two labels for each parcel in src/ship.py.",
     "Print 2 labels for each parcel in src/ship.py."),
    ("a single for one", "The nurse logs one dose per patient in src/ward.py.",
     "The nurse logs a single dose per patient in src/ward.py."),
    ("a for one", "The nurse logs one dose per patient in src/ward.py.",
     "The nurse logs a dose per patient in src/ward.py."),
    ("same unit value", "The scratch buffer in src/cache.py must be zero bytes.",
     "The scratch buffer in src/cache.py must be 0 bytes."),
    ("secondary material left out", "The invoice in src/bill.py must be sent twice to the "
     "auditor.", "The invoice in src/bill.py must be sent twice."),
    ("past report shorter", "The invoice in src/bill.py was sent twice, and the clerk went "
     "home.", "The invoice in src/bill.py was sent twice."),
    ("own clause of two values",
     "Each worker in src/pool.py handles one queue, and the leader handles two.",
     "Each worker in src/pool.py handles one queue."),
    ("conjunction once, reordered", "Once the queue drains, the worker in src/queue.py stops.",
     "The worker in src/queue.py stops once the queue drains."),
    ("pronoun one", "Use the fast mirror in src/mirror.py, not the slow one.",
     "Use the fast mirror in src/mirror.py, not the slow one."),
    ("single as an adjective", "Keep a single source of truth for prices in src/price.py.",
     "Keep one source of truth for prices in src/price.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), CHANGED, ids=[c[0] for c in CHANGED])
def test_a_changed_value_word_is_refused_and_its_evidence_kept(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    want = EARLIER.get(name, "condition")
    assert not verdict and verdict.reason == want, (name, verdict.describe())
    # The shared comparison reports it whichever sentence states it first.
    assert sf.statement_shifts(evidence, claim), name


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_faithful_value_restatement_keeps_support(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())
    assert not sf.shifts(lex.analyse(claim), lex.analyse(evidence, evidence=True)), name


def test_a_changed_must_and_transferred_roles_stay_refused():
    rule = "The pool size in src/pool.py must be two."
    verdict = check_support("The pool size in src/pool.py should be two.", [_whole(rule)])
    assert not verdict and verdict.reason == "modality", verdict.describe()
    sent = "The clerk sends the invoice twice to the auditor in src/bill.py."
    swapped = "The auditor sends the invoice twice to the clerk in src/bill.py."
    assert check_support(sent, [_whole(sent)])
    assert not check_support(swapped, [_whole(sent)])


def test_values_read_as_evidence_reads_them_on_both_sides():
    """A statement's "zero" binds the same words as its cited "zero": no modal shortcut."""
    cited = lex.analyse("The backoff limit in src/backoff.py must not be zero, and retries "
                        "stay local.", evidence=True)
    stated = lex.analyse("The backoff limit in src/backoff.py must not be zero.")
    assert not sf.shifts(stated, cited)
    changed = lex.analyse("The backoff limit in src/backoff.py must not be one.")
    found = sf.shifts(changed, cited)
    assert found and found[0].family == "quantifier", found
    # The public marks of a statement are unchanged: "one" is still a word there.
    assert all(m.family != "value" for m in sf.marks(stated))


# -- Map and Fold -----------------------------------------------------------------------
def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, claim: str, quote: str, anchor: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=claim, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


@pytest.mark.parametrize(("name", "evidence", "claim"), MAPPED, ids=[c[0] for c in MAPPED])
def test_map_and_fold_refuse_the_changed_value(name, evidence, claim):
    anchor = next(w.strip(".,") for w in evidence.split() if w.startswith("src/"))
    exact, _ = _map(evidence, evidence, anchor)
    assert exact is not None and exact.claim == evidence, name
    changed, reasons = _map(evidence, claim, anchor)
    want = "support." + EARLIER.get(name, "condition")
    assert changed is None and want in reasons, (name, reasons)
    assert _proposed(evidence, evidence, evidence, anchor)
    assert not _proposed(claim, evidence, evidence, anchor), name


def test_reading_values_stays_bounded():
    items = ", ".join(f"one form{i} for user{i} twice in src/f{i}.py" for i in range(150))
    rule = f"The clerk must send {items}."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(rule, [_whole(rule)])
        assert not check_support(rule.replace("twice in src/f7.py", "once in src/f7.py"),
                                 [_whole(rule)])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed sentence -> the worker's rewrite with another value
    "The retry budget in src/budget.py must not be zero, and the logs stay local.":
        "The retry budget in src/budget.py must not be one.",
    "The quarterly invoice in src/invoice.py was filed twice.":
        "The quarterly invoice in src/invoice.py was filed once.",
}
SHORTER = ("The spare pool in src/spare.py must not have zero replicas, and backups stay "
           "encrypted.", "The spare pool in src/spare.py must not have zero replicas.")


def test_the_cli_journey_prunes_each_changed_value_and_delivers_the_controls(tmp_path: Path):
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

    # Each changed value comes first with the exact sentence as its control; the shorter
    # faithful restatement comes alone.
    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "word-values")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact]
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
    for query, typed in (("quarterly invoice filed", list(JOURNEY)[1]),
                         ("spare pool replicas", SHORTER[0])):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
