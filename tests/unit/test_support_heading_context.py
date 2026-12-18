"""A shortened excerpt keeps the heading it really has, never one made by clipping.

"Set `chunk_fee` per KB — check the alignment" is a fee per kilobyte: cutting the
quotation at "KB" makes the denominator read like the source of the instruction. "Set the
exact label: QA — check the badge" sets a spelling: cutting at "QA" turns the label value
into the subject of an unrelated assertion. An honest heading after an edited identifier
("Updated `max_size` per QA — ...") still names its source, whatever that source is called.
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


def _clipped(lead: str, part: str):
    return check_support(part, [Evidence(part, context=lead + part, offset=len(lead))])


# A rate after an edited field: the word after "per" is a unit or a counted technical thing.
RATES = [
    ("Set `chunk_fee` per ", "KB — check the alignment in src/gate.py before writing."),
    ("Configure `burst_limit` per ", "IP — drop excess packets immediately in src/gate.py."),
    ("Select `worker_cap` per ", "CPU — check the thread affinity in src/gate.py before launch."),
    ("Set `page_cache` per ", "MB — check the eviction order in src/gate.py before release."),
    ("Update `shader_slots` per ", "GPU — check the driver queue in src/gate.py before launch."),
    ("Set `ring_size` per ", "NIC — check the interrupt layout in src/gate.py before launch."),
    ("Configure `disk_quota` per ", "VM — check the volume mounts in src/gate.py before boot."),
    ("Set `call_budget` per ", "API — check the retry window in src/gate.py before release."),
    ("Set the field `session_cap` per ", "ID — check the token store in src/gate.py today."),
    ("- Updated `max_size` per ", "GB — src/report.py records the results before release."),
    ("Configure `operation_limit` per ", "TASK — check the change in src/session.py."),
    ("Update `rate_limit` per ", "LUN — review the settings in src/block.py."),
]
# A literal label, value or field named right before the quotation start.
LABELS = [
    ("Set the exact label: ", "QA — check the badge layout in src/gate.py before release."),
    ("Set the exact label ", "QA — check the badge layout in src/gate.py before release."),
    ("Set the label for the badge to ", "QA — check the layout in src/gate.py before release."),
    ("The badge caption = ", "QA — check the layout in src/gate.py before release."),
    ("The menu must display ", "SRE — check the layout in src/gate.py before release."),
    ("Rename the key to ", "OPS — check the layout in src/gate.py before release."),
    ("Name the button ", "OK — check the label in src/confirm.py."),
    ("Call the new tab ", "PLAN — confirm the text in src/ui.py."),
    ("The status code is ", "OK — compare the result in src/status.py."),
]
# Honest headings: an edited identifier or field, then its source, whatever it is called.
SOURCES = [
    ("- Updated `max_size` per ", "QA — src/report.py records the results before release."),
    ("Renamed `get_profile` per ", "SRE — src/report.py records the results before release."),
    ("We changed `cache_ttl` per ", "DBA — check the eviction order in src/gate.py today."),
    ("Removed `legacy_flag` per ", "HR — the staff process the payroll using src/pay.py."),
    ("Enabled `--fast-path` per ", "OPS — check the thread affinity in src/gate.py today."),
    ("We revised the flag `cache_size` per ", "CEO — src/watch.py shows the history."),
    ("We changed `rate_limit` per ", "QA — check the change in src/session.py."),
    ("Guidance per ", "QA — check the badge layout in src/gate.py before release."),
    ("Note: ", "QA checks the badge layout in src/gate.py before release."),
    ("Decision: ", "QA — check the badge layout in src/gate.py before release."),
]


@pytest.mark.parametrize(("lead", "part"), RATES + LABELS)
def test_a_heading_made_by_clipping_is_refused(lead, part):
    full = lead + part
    assert check_support(full, [full])
    assert not _clipped(lead, part)


@pytest.mark.parametrize(("lead", "part"), SOURCES)
def test_an_honest_heading_after_an_edit_keeps_support(lead, part):
    assert check_support(lead + part, [lead + part])
    assert _clipped(lead, part)


def test_the_source_heading_still_has_to_match_its_name():
    lead, part = SOURCES[0]
    assert not check_support(part.replace("QA", "HR", 1),
                             [Evidence(part, context=lead + part, offset=len(lead))])


def test_a_label_outside_the_quote_differs_from_one_naming_the_source():
    part = "QA — check the badge layout in src/gate.py before release."
    assert not _clipped("Set the exact label: ", part)
    assert _clipped("Advice per ", part)
    assert _clipped("Changed `badge_text` per ", part)


@pytest.mark.parametrize(("lead", "part"), [
    ("We decided the ", "server restarts nightly in src/a.py."),
    ("Set the exact label: QA on the badge. ", "Check the layout in src/gate.py today."),
    ("Per the runbook, ", "QA checks the badge layout in src/gate.py before release."),
])
def test_an_ordinary_clip_keeps_support(lead, part):
    # Only a spelling-sensitive start right after its label or rate is held to it.
    assert _clipped(lead, part)


# ---- one real local CLI journey -------------------------------------------------------
JOURNEY = {lead + part: part for lead, part in RATES[:3] + LABELS[:2]}
HONEST = SOURCES[0][0] + SOURCES[0][1]
HONEST_PART = SOURCES[0][1]
FAITHFUL = ("Set `chunk_fee` per KB — check the alignment in src/gate.py before writing.",
            "Set `chunk_fee` per KB, then check the alignment in src/gate.py before writing.")


def test_the_cli_journey_prunes_clipped_headings_and_delivers_the_controls(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "gate"
    for n, typed in enumerate([*JOURNEY, HONEST], start=1):
        write_session(home, n, workspace, typed, f"Noted the gate step {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "heading-context")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                part = JOURNEY[exact["quote"]]
                extra = ([{**exact, "claim": FAITHFUL[1]}]
                         if exact["quote"] == FAITHFUL[0] else [])
                unit["candidates"] = [{**exact, "quote": part, "claim": part}, exact, *extra]
            else:
                assert exact["quote"] == HONEST
                exact["quote"] = exact["claim"] = HONEST_PART
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    assert [p["candidate_index"] for p in pruned] == [0] * len(JOURNEY), pruned
    assert all(p["reason"].startswith("support.") for p in pruned), pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    for typed, part in JOURNEY.items():
        assert typed in bodies, typed
        assert not any(line.strip().startswith(part) for line in bodies.splitlines()), part
    # The faithful alternative was never pruned (above); Fold may keep either wording.
    assert FAITHFUL[0] in bodies or FAITHFUL[1] in bodies
    assert HONEST_PART in bodies

    key = project_key_for_path(str(workspace))
    found = cli("search", "exact label badge layout", "--project", key, "--limit", "25")
    opened = [cli("show", r["span_ref"]) for r in found["results"]
              if r["source"] == "kb" and r["span_ref"]]
    # The two label sessions differ by one colon; Fold may keep either exact sentence.
    exact = {lead + part for lead, part in LABELS[:2]}
    assert any(o["verified"] and o["text"] in exact and o["project_id"] == key
               for o in opened), [(o["verified"], o["text"]) for o in opened]
