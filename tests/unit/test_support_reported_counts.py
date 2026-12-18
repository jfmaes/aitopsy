"""Each occurrence count in a short report stays with the action it measures (synthetic).

"The deploy ran 3 times on Monday and failed twice" supported "The deploy failed 3 times":
an occurrence count was paired with the cited counts by the words it shares, and a shared
subject, file, day or object tied both actions, so either count was accepted. A file every
clause shares also made the whole report one table cell, so the faithful "filed four
times" was refused as the first action's "twice", and a cited "once" before "but" was no
value at all, so "failed once" read as invented. A count now pairs with the cited count of
the same action (its verb and particle, "logged in" is not "logged out") where one is
stated; otherwise the earlier pairing stands. Both directions of every swap are refused and
both faithful shortenings kept, with numerals, count words, "once", a duration, a shared
object, a particle and three actions. Legitimate omissions of a past count, an unrelated
clause and a single repeated action stay supported. Map (the support check), Fold (the
statement comparison) and the real CLI journey are exercised. Synthetic data only.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.policy.support import Evidence, check_support
from aitopsy.policy.support_force import statement_shifts


def _whole(text: str) -> Evidence:
    return Evidence(text, context=text, offset=0, author="human_typed")


# (name, evidence, faithful shortenings, swapped counts in both directions)
REPORTS = [
    ("numerals, shared day", "The sync in src/mirror.py ran 6 times on Tuesday and stalled twice.",
     ["The sync in src/mirror.py stalled twice.",
      "The sync in src/mirror.py ran 6 times on Tuesday."],
     ["The sync in src/mirror.py stalled 6 times on Tuesday.",
      "The sync in src/mirror.py ran twice on Tuesday."]),
    ("count words", "The printer in src/press.py jammed three times and restarted five times.",
     ["The printer in src/press.py jammed three times.",
      "The printer in src/press.py restarted five times.",
      "The printer in src/press.py jammed 3 times."],
     ["The printer in src/press.py jammed five times.",
      "The printer in src/press.py restarted three times."]),
    ("once", "The upload in src/send.py stalled once but succeeded 7 times.",
     ["The upload in src/send.py stalled once.", "The upload in src/send.py succeeded 7 times."],
     ["The upload in src/send.py stalled 7 times.", "The upload in src/send.py succeeded once."]),
    ("shared object", "We cleaned the filter 4 times and replaced it twice in src/pump.py.",
     ["We cleaned the filter 4 times in src/pump.py.",
      "We replaced the filter twice in src/pump.py."],
     ["We replaced the filter 4 times in src/pump.py.",
      "We cleaned the filter twice in src/pump.py."]),
    ("particle", "The guard in src/gate.py checked in 3 times and checked out twice.",
     ["The guard in src/gate.py checked out twice.",
      "The guard in src/gate.py checked in 3 times."],
     ["The guard in src/gate.py checked out 3 times.",
      "The guard in src/gate.py checked in twice."]),
    ("three actions", "The baker in src/oven.py kneaded twice, folded three times and shaped "
     "five times.",
     ["The baker in src/oven.py shaped five times.", "The baker in src/oven.py kneaded twice.",
      "The baker in src/oven.py folded three times."],
     ["The baker in src/oven.py shaped twice.", "The baker in src/oven.py kneaded five times.",
      "The baker in src/oven.py folded twice."]),
    ("subject after", "The night batch opened twice and closed four times in src/batch.py.",
     ["The night batch closed four times in src/batch.py.",
      "The night batch opened twice in src/batch.py."],
     ["The night batch opened four times in src/batch.py.",
      "The night batch closed twice in src/batch.py."]),
    ("duration", "The heater in src/heat.py ran for 2 hours and tripped 3 times.",
     ["The heater in src/heat.py tripped 3 times.", "The heater in src/heat.py ran for 2 hours."],
     ["The heater in src/heat.py tripped 2 times."]),
]

CASES = [(name, evidence, claim) for name, evidence, good, _bad in REPORTS for claim in good]
SWAPS = [(name, evidence, claim) for name, evidence, _good, bad in REPORTS for claim in bad]


@pytest.mark.parametrize(("name", "evidence", "claim"), CASES)
def test_a_count_restated_with_its_own_action_is_supported(name, evidence, claim):
    assert check_support(claim, [_whole(evidence)]), (name, claim)


@pytest.mark.parametrize(("name", "evidence", "claim"), SWAPS)
def test_a_count_moved_to_another_action_is_refused(name, evidence, claim):
    assert not check_support(claim, [_whole(evidence)]), (name, claim)


@pytest.mark.parametrize(("evidence", "claim"), [
    # A single repeated action: its own count, and its count left out of a past report.
    ("The pump in src/pump.py stalled twice.", "The pump in src/pump.py stalled twice."),
    ("The pump in src/pump.py stalled twice.", "The pump in src/pump.py stalled."),
    ("The sync in src/mirror.py ran 6 times on Tuesday and stalled twice.",
     "The sync in src/mirror.py stalled."),
    ("The printer in src/press.py jammed three times and restarted five times.",
     "The printer in src/press.py jammed."),
    # An unrelated clause with its own count does not take the action's.
    ("The sync in src/mirror.py stalled twice, and Mia phoned 6 times.",
     "The sync in src/mirror.py stalled twice."),
    # The same action twice: its first count kept.
    ("The job in src/cron.py ran twice on Monday and ran 4 times on Friday.",
     "The job in src/cron.py ran twice."),
])
def test_ordinary_reports_and_omissions_stay_supported(evidence, claim):
    assert check_support(claim, [_whole(evidence)]), claim


@pytest.mark.parametrize(("evidence", "claim"), [
    ("The pump in src/pump.py stalled twice.", "The pump in src/pump.py stalled 3 times."),
    ("The job in src/cron.py ran twice on Monday and ran 4 times on Friday.",
     "The job in src/cron.py ran twice on Friday."),
    ("The sync in src/mirror.py stalled twice, and Mia phoned 6 times.",
     "The sync in src/mirror.py stalled 6 times."),
])
def test_controls_that_change_a_count_stay_refused(evidence, claim):
    assert not check_support(claim, [_whole(evidence)]), claim


@pytest.mark.parametrize(("a", "b"), [
    ("The sync in src/mirror.py ran 6 times and stalled twice.",
     "The sync in src/mirror.py stalled 6 times and ran twice."),
    ("The guard in src/gate.py checked in 3 times and checked out twice.",
     "The guard in src/gate.py checked out 3 times and checked in twice."),
    ("The printer in src/press.py jammed three times and restarted five times.",
     "The printer in src/press.py jammed five times and restarted three times."),
])
def test_fold_reads_a_swap_of_counts_between_actions(a, b):
    assert statement_shifts(a, b)
    assert statement_shifts(b, a)


@pytest.mark.parametrize(("a", "b"), [
    ("The printer in src/press.py jammed three times and restarted five times.",
     "The printer in src/press.py restarted 5 times and jammed 3 times."),
    ("The guard in src/gate.py checked in 3 times and checked out twice.",
     "The guard in src/gate.py checked out 2 times and checked in three times."),
])
def test_fold_keeps_the_same_counts_reordered_or_respelled(a, b):
    assert not statement_shifts(a, b)


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
TYPED = "The sync in src/mirror.py ran 6 times on Tuesday and stalled twice."
MOVED = "The sync in src/mirror.py stalled 6 times on Tuesday."
KEPT = "The sync in src/mirror.py stalled twice."
OTHER = ("The baker in src/oven.py kneaded twice, folded three times and shaped five times.",
         "The baker in src/oven.py shaped twice.", "The baker in src/oven.py shaped five times.")


def test_the_cli_journey_prunes_a_moved_count_and_delivers_shortenings(tmp_path: Path):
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
    while lease := cli("work", "claim", "--run", run, "--worker", "reported-counts")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            wrong, right = (MOVED, KEPT) if exact["quote"] == TYPED else OTHER[1:]
            assert exact["quote"] in {TYPED, OTHER[0]}
            unit["candidates"] = [{**exact, "claim": wrong}, {**exact, "claim": right}]
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    assert sorted(p["candidate_index"] for p in pruned) == [0, 0], pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    assert MOVED not in bodies and OTHER[1] not in bodies
    assert KEPT in bodies and OTHER[2] in bodies

    key = project_key_for_path(str(workspace))
    for query, typed in (("sync stalled", TYPED), ("baker shaped", OTHER[0])):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
