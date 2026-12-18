"""Each count in a list under one shared verb keeps its own item and destination (synthetic).

"Bake 12 muffins and 4 loaves" supported "Bake 12 loaves": the shared verb was bound only
to the first count, so a later noun tied both numbers and either was accepted. Measured
quantities ("16 GB to the db and 4 GB to the cache") had no item at all, so the faithful
"Allocate 4 GB to the cache" was refused as an exchange with the verb's first value. A
count, a word number or a measured quantity now pairs with the list member whose counted
noun, measured thing ("of storage") or recipient, price or place it restates; a closing
file path is not a member's destination. Both directions of every wrong pairing are
refused and both faithful shortenings kept, for lists of two and three, with an Oxford
comma, word numbers, a past report and two clauses. The real CLI journey prunes a
borrowed count and delivers the faithful shortening. Synthetic data only.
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
from aitopsy.policy.support import Evidence, check_support


def _whole(text: str) -> Evidence:
    return Evidence(text, context=text, offset=0, author="human_typed")


# (name, evidence, [(first count's own form, later count's own form)], borrowed forms)
LISTS = [
    ("nouns", "Bake 12 muffins and 4 loaves in src/kit.py.",
     ["Bake 12 muffins in src/kit.py.", "Bake 4 loaves in src/kit.py."],
     ["Bake 12 loaves in src/kit.py.", "Bake 4 muffins in src/kit.py."]),
    ("word numbers", "Store two cartons and four crates in src/kit.py.",
     ["Store two cartons in src/kit.py.", "Store four crates in src/kit.py."],
     ["Store two crates in src/kit.py.", "Store four cartons in src/kit.py."]),
    ("shared deadline", "Hire 2 cooks and 3 drivers by Friday in src/kit.py.",
     ["Hire 2 cooks by Friday in src/kit.py.", "Hire 3 drivers by Friday in src/kit.py."],
     ["Hire 2 drivers by Friday in src/kit.py.", "Hire 3 cooks by Friday in src/kit.py."]),
    ("noun and place", "Mail 2 parcels to Ghent and 6 letters to Bruges in src/kit.py.",
     ["Mail 2 parcels to Ghent in src/kit.py.", "Mail 6 letters to Bruges in src/kit.py."],
     ["Mail 2 letters to Bruges in src/kit.py.", "Mail 6 parcels to Ghent in src/kit.py."]),
    ("price per purpose", "Charge Lena 40 euros for rent and 10 euros for water.",
     ["Charge Lena 40 euros for rent.", "Charge Lena 10 euros for water."],
     ["Charge Lena 40 euros for water.", "Charge Lena 10 euros for rent."]),
    ("size per recipient", "Allocate 16 GB to the db and 4 GB to the cache.",
     ["Allocate 16 GB to the db.", "Allocate 4 GB to the cache."],
     ["Allocate 16 GB to the cache.", "Allocate 4 GB to the db."]),
    ("measured thing", "Reserve 5 GB of memory and 9 GB of storage.",
     ["Reserve 5 GB of memory.", "Reserve 9 GB of storage."],
     ["Reserve 5 GB of storage.", "Reserve 9 GB of memory."]),
    ("containers", "Store 2 batches of bread and 4 loaves.",
     ["Store 2 batches of bread.", "Store 4 loaves."],
     ["Store 2 loaves.", "Store 4 batches of bread."]),
    ("contents", "Order 3 boxes of yarn and 6 boxes of beads.",
     ["Order 3 boxes of yarn.", "Order 6 boxes of beads."],
     ["Order 3 boxes of beads.", "Order 6 boxes of yarn."]),
    ("polite request", "Allocate 12 GB to the server and 5 GB to the cache.",
     ["Please allocate 12 GB to the server.", "Please allocate 5 GB to the cache."],
     ["Please allocate 12 GB to the cache.", "Please allocate 5 GB to the server."]),
    ("time allowances", "Allow 9 minutes for loading, 6 minutes for sorting, and "
     "13 minutes for unloading.",
     ["Allow 6 minutes for sorting.", "Allow 13 minutes for unloading."],
     ["Allow 9 minutes for sorting.", "Allow 6 minutes for unloading."]),
    ("durations", "Budget 10 minutes for setup and 8 minutes for packing.",
     ["Budget 10 minutes for setup.", "Budget 8 minutes for packing."],
     ["Budget 10 minutes for packing.", "Budget 8 minutes for setup."]),
    ("past report", "We sent 3 invoices to Abril and 6 receipts to Tobin.",
     ["We sent 3 invoices to Abril.", "We sent 6 receipts to Tobin."],
     ["We sent 3 receipts to Tobin.", "We sent 6 invoices to Abril."]),
    ("three, first and last", "Plant 5 oaks, 7 elms and 9 pines in src/kit.py.",
     ["Plant 5 oaks in src/kit.py.", "Plant 9 pines in src/kit.py."],
     ["Plant 5 pines in src/kit.py.", "Plant 9 oaks in src/kit.py."]),
    ("three, Oxford comma", "Send 9 maps to Kate, 5 surveys to Jon, and 8 guides to Alan.",
     ["Send 5 surveys to Jon.", "Send 8 guides to Alan."],
     ["Send 5 guides to Alan.", "Send 8 surveys to Jon."]),
    ("shared suffix", "Plant 5 oak trees and 7 elm trees in src/kit.py.",
     ["Plant 5 oak trees in src/kit.py.", "Plant 7 elm trees in src/kit.py."],
     ["Plant 5 elm trees in src/kit.py.", "Plant 7 oak trees in src/kit.py."]),
    ("second clause", "Open the depot in src/kit.py, then ship 8 boxes to the library and "
     "2 parcels to the station.",
     ["Ship 8 boxes to the library.", "Ship 2 parcels to the station."],
     ["Ship 8 parcels to the station.", "Ship 2 boxes to the library."]),
]

CASES = [(f"{name} {i}", ev, claim) for name, ev, good, _ in LISTS
         for i, claim in enumerate(good)]
BORROWED = [(f"{name} {i}", ev, claim) for name, ev, _, bad in LISTS
            for i, claim in enumerate(bad)]

# (name, evidence, faithful restatement) beyond the per-item shortenings
FAITHFUL = [
    ("equal counts", "Buy 3 apples and 3 pears in src/kit.py.", "Buy 3 pears in src/kit.py."),
    ("two of three kept", "Plant 5 oaks, 7 elms and 9 pines in src/kit.py.",
     "Plant 5 oaks and 9 pines in src/kit.py."),
    ("same noun, own place", "Ship crate 7 to London and crate 9 to York in src/jobs.py.",
     "Ship crate 9 to York in src/jobs.py."),
    ("count without its noun's place", "Mail 2 parcels to Ghent and 6 letters to Bruges.",
     "Mail 6 letters."),
]

# (name, evidence, wrong restatement): controls the list reading must not license
CONTROLS = [
    ("opposite permission", "Allow 3 minutes for sorting and deny 8 minutes for loading.",
     "Allow 8 minutes for loading."),
    ("unrelated duration", "Allow 3 minutes for sorting, then wait 8 minutes for loading.",
     "Allow 8 minutes for loading."),
    ("different task", "Allow 3 minutes for sorting and 8 minutes for loading.",
     "Allow 8 minutes for sorting."),
    ("and opens another action", "Bake 12 muffins and box 4 loaves in src/kit.py.",
     "Bake 4 loaves in src/kit.py."),
    ("same noun, other place", "Ship crate 7 to London and crate 9 to York in src/jobs.py.",
     "Ship crate 7 to York in src/jobs.py."),
    ("closing path is not a destination", "Mail 2 parcels to Ghent and 6 letters in "
     "src/kit.py.", "Mail 2 letters in src/kit.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), CASES, ids=[c[0] for c in CASES])
def test_each_count_keeps_its_own_item(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), BORROWED, ids=[c[0] for c in BORROWED])
def test_a_count_borrowed_from_another_item_is_refused(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, claim)
    assert verdict.reason in {"condition", "value_binding"}, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_list_forms_keep_support(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize(("name", "evidence", "claim"), CONTROLS, ids=[c[0] for c in CONTROLS])
def test_controls_stay_refused(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, claim)


def test_matching_a_long_list_stays_bounded():
    members = ", ".join(f"{i} item{i}s to place{i}" for i in range(2, 400))
    evidence = f"Ship {members} and 1 item1s to place1 in src/kit.py."
    start = time.perf_counter()
    assert check_support("Ship 7 item7s to place7 in src/kit.py.", [_whole(evidence)])
    assert not check_support("Ship 7 item8s to place8 in src/kit.py.", [_whole(evidence)])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
TYPED = "Mail 2 parcels to Ghent and 6 letters to Bruges in src/dispatch.py."
BORROW = "Mail 2 letters to Bruges in src/dispatch.py."
SHORT = "Mail 6 letters to Bruges in src/dispatch.py."
OTHER = ("Allocate 16 GB to the db and 4 GB to the cache in src/dispatch.py.",
         "Allocate 4 GB to the cache in src/dispatch.py.")


def test_the_cli_journey_prunes_a_borrowed_count_and_delivers_shortenings(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([TYPED, OTHER[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the office step {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "count-assignments")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] == TYPED:
                unit["candidates"] = [{**exact, "claim": BORROW}, {**exact, "claim": SHORT}]
            else:
                assert exact["quote"] == OTHER[0]
                exact["claim"] = OTHER[1]
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    assert [p["candidate_index"] for p in pruned] == [0], pruned
    assert pruned[0]["reason"] in {"support.condition", "support.value_binding"}, pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    assert BORROW not in bodies and SHORT in bodies and OTHER[1] in bodies

    key = project_key_for_path(str(workspace))
    for query, typed in (("mail letters bruges", TYPED), ("allocate cache", OTHER[0])):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
