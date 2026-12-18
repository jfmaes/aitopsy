"""``aitopsy lessons`` evidence: a demonstrated change, failure cycles and scan windows.

Generated sessions in three transcript formats (all under ``tmp_path``) go through
``plan-run`` with no inference backend and are read back through the real CLI. Positive
and negative controls cover what may substantiate a change (an assistant's report of a
performed action, an edit with its own typed success) and what never does (filler,
intent, questions, denials, failure reports, status prose, rejected or unpaired edits),
the order of failures, passes and regressions inside one episode, which commands are
verification runs, and paging through every conversation of a project. Nothing is
written and nothing from a transcript is executed.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from lesson_fixtures import SCENARIOS
from lesson_fixtures import write as write_session
from proposal_fixtures import Cli, drain, isolate, make_cli

from aitopsy.cli import build_parser
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, ContentBlock, MessageKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.utilization import lesson_view
from aitopsy.utilization.detector_kit import DetectorContext, observed_checks
from aitopsy.utilization.detectors_session import d10_false_done
from aitopsy.utilization.features import Session, extract_features
from aitopsy.utilization.lesson_view import Scope, render
from aitopsy.utilization.lessons import Turn, change_report, extract_traces
from aitopsy.utilization.outcomes import is_verification, status_masked

FORMATS = ("claude", "codex", "antigravity")
CHECK = "pytest tests/test_ledger.py"
REQUEST = "Find out why the ledger totals break in src/ledger.py for refunds ({ticket})."
FAILURE = "KeyError: 'currency' raised in src/ledger.py\nFAILED tests/test_ledger.py::test_refund"
PASSED = "9 passed in 0.52s"
REPORT = "I defaulted the currency to the account currency in src/ledger.py."
SECOND = "I rounded refunds half-even in src/ledger.py as well."
NOTE = "The first failure happened while the refund was being read."
DENIED = "The user doesn't want to proceed with this tool use. The tool use was rejected."

Step = tuple[Any, ...]  # ("user"|"say", text) ("call", id, cmd) ("result", id, text, exit)
#                          ("edit", id) ("edit_result", id, ok)


def _fail(cid: str, command: str = CHECK) -> list[Step]:
    return [("call", cid, command), ("result", cid, FAILURE, 1)]


def _pass(cid: str, command: str = CHECK, text: str = PASSED) -> list[Step]:
    return [("call", cid, command), ("result", cid, text, 0)]


def _says(text: str) -> list[Step]:
    return [("user", REQUEST), *_fail("a"), ("say", text), *_pass("b")]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("withdraw", ["decision", "artifact", "source_edited"])
def test_lessons_respect_withdrawn_change_citations(tmp_path, monkeypatch, fmt, withdraw):
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    home, work = root / "sources", root / "work" / "ledger"
    work.mkdir(parents=True)
    key = project_key_for_path(str(work))
    _write(home, fmt, "withdrawn", _says(REPORT), work, 1)
    _write(home, fmt, "independent", _says(SECOND), work, 2)

    def candidate(unit):
        phrase = next(t["text"] for t in unit["turns"] if t["text"] in (REPORT, SECOND))
        return [{"kind": "knowledge_doc", "claim": phrase, "quote": phrase,
                 "anchors": ["src/ledger.py"], "bucket": "general_dev"}]

    run = cli("plan-run", "--root", str(home))["plan_id"]
    drain(cli, candidate)
    cli("run", "--plan", run)
    (decision,) = cli.query("SELECT decision_id, span_refs_json FROM decision_records "
                            "WHERE statement = ?", (REPORT,))
    (ref,) = json.loads(decision["span_refs_json"])
    (artifact,) = cli.query("SELECT artifact_id FROM artifact_evidence WHERE span_ref = ? "
                            "AND verified = 1 AND artifact_id NOT LIKE 'ar_mm_%'", (ref,))
    if withdraw == "source_edited":
        # A re-import edits the cited turn but keeps a copy of the old text later
        # in the conversation. Only the original pin still proves the association.
        steps = _says(REPORT)
        steps.insert(3, ("say", NOTE))
        _write(home, fmt, "withdrawn", steps, work, 1)
        run = cli("plan-run", "--root", str(home))["plan_id"]
    args = ("lessons", "--project", key, "--run", run, "--status", "confirmed")
    before = cli(*args)
    assert REPORT in json.dumps(before) and SECOND in json.dumps(before)
    target = artifact["artifact_id"] if withdraw == "artifact" else decision["decision_id"]
    cli("suppress", "--ids", target, "--reason", "OPERATOR_RETRACT")
    after = cli(*args)
    assert REPORT not in json.dumps(after)
    assert SECOND in json.dumps(after)
    assert len(after["lessons"]) == 1


# name -> (steps, expected status per lesson in turn order)
CASES: dict[str, tuple[list[Step], list[str]]] = {
    "report": (_says(REPORT), ["confirmed"]),
    "typed_edit": ([("user", REQUEST), *_fail("a"), ("edit", "e"), ("edit_result", "e", True),
                    *_pass("b")], ["confirmed"]),
    "report_and_edit": ([("user", REQUEST), *_fail("a"), ("say", REPORT), ("edit", "e"),
                         ("edit_result", "e", True), *_pass("b")], ["confirmed"]),
    "rejected_edit": ([("user", REQUEST), *_fail("a"), ("edit", "e"),
                       ("edit_result", "e", False), *_pass("b")], ["pass_without_change"]),
    "unpaired_edit": ([("user", REQUEST), *_fail("a"), ("edit", "e"), *_pass("b")],
                      ["pass_without_change"]),
    "intent": (_says("I will default the currency in src/ledger.py next."),
               ["pass_without_change"]),
    "denial": (_says("I did not change src/ledger.py, so I am running the suite again."),
               ["pass_without_change"]),
    "question": (_says("Should I default the currency in src/ledger.py?"),
                 ["pass_without_change"]),
    "status": (_says("All the ledger tests pass now."), ["pass_without_change"]),
    "failed_report": (_says("The patch to src/ledger.py could not be applied."),
                      ["pass_without_change"]),
    "filler": (_says("Thanks for waiting while the suite runs."), ["pass_without_change"]),
    "later_fix": ([("user", REQUEST), *_fail("a"), ("say", NOTE), *_pass("b"), *_fail("c"),
                   ("say", REPORT), *_pass("d")], ["pass_without_change", "confirmed"]),
    "regression_then_fix": ([("user", REQUEST), *_fail("a"), ("say", REPORT), *_pass("b"),
                             *_fail("c"), ("say", SECOND), *_pass("d")],
                            ["regressed", "confirmed"]),
    "regression_only": ([("user", REQUEST), *_fail("a"), ("say", REPORT), *_pass("b"),
                         *_fail("c")], ["regressed"]),
    "exit_zero_only": ([("user", REQUEST), *_fail("a"), ("say", REPORT), ("call", "b", CHECK),
                        ("result", "b", "Collecting tests ...", 0)], ["unverified"]),
    "denied_rerun": ([("user", REQUEST), *_fail("a"), ("say", REPORT), ("call", "b", CHECK),
                      ("result", "b", DENIED, 1)], ["unverified"]),
    "masked": ([("user", REQUEST), *_fail("a", CHECK + " | tail -5"), ("say", REPORT),
                *_pass("b", CHECK + " | tail -5")], []),
    "echoed": ([("user", REQUEST), *_fail("a", "echo " + CHECK), ("say", REPORT),
                *_pass("b", "echo " + CHECK)], []),
}
HELD = {"rejected_edit": "edit_failed", "unpaired_edit": "edit_unconfirmed",
        "intent": "intent", "denial": "negated", "question": "question", "status": "status",
        "failed_report": "negated", "filler": "filler"}


# -- writing generated sessions ------------------------------------------------------------
def _claude(sid: str, cwd: str, steps: Sequence[Step], day: int) -> list[dict[str, Any]]:
    rows = []
    for k, step in enumerate(steps):
        role = step[0]
        author = "assistant" if role in ("say", "call", "edit") else "user"
        if role == "call":
            content: Any = [{"type": "tool_use", "id": step[1], "name": "Bash",
                             "input": {"command": step[2]}}]
        elif role == "edit":
            content = [{"type": "tool_use", "id": step[1], "name": "Edit",
                        "input": {"file_path": "src/ledger.py", "old_string": "cur",
                                  "new_string": "currency"}}]
        elif role in ("result", "edit_result"):
            ok = (step[3] == 0) if role == "result" else step[2]
            text = step[2] if role == "result" else (
                "The file src/ledger.py has been updated." if ok else
                "Edit rejected: the string to replace was not found.")
            content = [{"type": "tool_result", "tool_use_id": step[1], "content": text,
                        "is_error": not ok}]
        else:
            content = step[1]
        rows.append({"type": author, "uuid": f"{sid}-{k}", "sessionId": sid, "cwd": cwd,
                     "timestamp": f"2026-05-{day:02d}T08:{k:02d}:00Z",
                     "message": {"role": author, "content": content}})
    return rows


def _codex(sid: str, cwd: str, steps: Sequence[Step], day: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"timestamp": f"2026-05-{day:02d}T08:00:00Z",
                                   "type": "session_meta",
                                   "payload": {"id": sid, "cwd": cwd, "instructions": ""}}]
    for k, step in enumerate(steps, 1):
        role = step[0]
        if role == "call":
            body: dict[str, Any] = {"type": "function_call", "name": "exec_command",
                                    "call_id": step[1],
                                    "arguments": json.dumps({"cmd": step[2]})}
        elif role == "result":
            body = {"type": "function_call_output", "call_id": step[1],
                    "output": json.dumps({"output": step[2],
                                          "metadata": {"exit_code": step[3]}})}
        elif role == "edit":
            body = {"type": "custom_tool_call", "name": "apply_patch", "call_id": step[1],
                    "input": "*** Begin Patch\n*** Update File: src/ledger.py\n-cur\n+currency"
                             "\n*** End Patch"}
        elif role == "edit_result":
            ok = step[2]
            body = {"type": "custom_tool_call_output", "call_id": step[1],
                    "output": json.dumps({"output": "Success. Updated the following files:\n"
                                          "M src/ledger.py\n" if ok else
                                          "Failed to apply the patch: context not found",
                                          "metadata": {"exit_code": 0 if ok else 1}})}
        else:
            kind = "input_text" if role == "user" else "output_text"
            body = {"type": "message", "role": "user" if role == "user" else "assistant",
                    "content": [{"type": kind, "text": step[1]}]}
        rows.append({"timestamp": f"2026-05-{day:02d}T08:{k:02d}:00Z", "type": "response_item",
                     "payload": body})
    return rows


def _antigravity(sid: str, cwd: str, steps: Sequence[Step], day: int) -> list[dict[str, Any]]:
    rows = []
    for k, step in enumerate(steps):
        role = step[0]
        row: dict[str, Any] = {"cwd": cwd, "step_index": k,
                               "ts": f"2026-05-{day:02d}T08:{k:02d}:00Z"}
        if role == "call":
            row.update(type="PLANNER_RESPONSE", tool_calls=[
                {"name": "run_command", "id": step[1], "args": {"command": step[2]}}])
        elif role == "edit":
            row.update(type="PLANNER_RESPONSE", tool_calls=[
                {"name": "replace_file_content", "id": step[1],
                 "args": {"TargetFile": "src/ledger.py", "ReplacementContent": "currency"}}])
        elif role == "result":
            row.update(type="TOOL_RESULT", tool_call_id=step[1], text=step[2],
                       exit_code=step[3], is_error=bool(step[3]))
        elif role == "edit_result":
            row.update(type="TOOL_RESULT", tool_call_id=step[1], is_error=not step[2],
                       text="Edited src/ledger.py" if step[2] else "Edit failed: no match")
        elif role == "say":
            row.update(type="PLANNER_RESPONSE", content=step[1])
        else:
            row.update(type="USER_INPUT", text=step[1])
        rows.append(row)
    return rows


def _write(home: Path, fmt: str, name: str, steps: Sequence[Step], workspace: Path,
           day: int) -> str:
    sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-lesson-evidence/{fmt}/{name}"))
    ticket = f"ticket {fmt}-{name}"
    steps = [tuple(str(v).replace("{ticket}", ticket) if isinstance(v, str) else v
                   for v in step) for step in steps]
    writer = {"claude": _claude, "codex": _codex, "antigravity": _antigravity}[fmt]
    rows = writer(sid, str(workspace), steps, day)
    if fmt == "claude":
        path = home / ".claude" / "projects" / "-ledger" / f"{sid}.jsonl"
    elif fmt == "codex":
        path = (home / ".codex" / "sessions" / "2026" / "05" / f"{day:02d}"
                / f"rollout-2026-05-{day:02d}T08-00-00-{sid}.jsonl")
    else:
        path = (home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated"
                / "logs" / "transcript.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return sid


def _state(cli: Cli) -> dict[str, str]:
    return {str(p.relative_to(cli.state)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else "dir" for p in cli.state.rglob("*")
            if not p.name.endswith(("-wal", "-shm"))}


def _every_lesson(cli: Cli, *args: str) -> list[dict[str, Any]]:
    """Every lesson of every scan window, page by page."""
    out: list[dict[str, Any]] = []
    scan, offset = 0, 0
    for _ in range(200):
        data = cli("lessons", *args, "--limit", "50", "--offset", str(offset),
                   "--scan-offset", str(scan))
        out.extend(data["lessons"])
        if "next_offset" in data:
            offset = data["next_offset"]
        elif "next_scan_offset" in data:
            scan, offset = data["next_scan_offset"], 0
        else:
            return out
    raise AssertionError("paging did not end")


@pytest.fixture(scope="module")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("lesson-evidence")
    with pytest.MonkeyPatch.context() as monkeypatch:
        root = isolate(monkeypatch, tmp_path)
        cli = make_cli(root, mode="none")
        home, work = root / "sources", root / "work" / "ledger"
        work.mkdir(parents=True)
        sids: dict[str, tuple[str, str]] = {}
        for i, (fmt, name) in enumerate((f, n) for f in FORMATS for n in CASES):
            sids[_write(home, fmt, name, CASES[name][0], work, 1 + i % 28)] = (fmt, name)
        plan = cli("plan-run", "--root", str(home))
        convs = {str(r["conv_id"]): sids.get(str(r["native_id"]))
                 for r in cli.query("SELECT conv_id, native_id FROM conversations")}
        key = project_key_for_path(str(work))
        before = _state(cli)
        lessons = _every_lesson(cli, "--project", key, "--run", plan["plan_id"])
        assert _state(cli) == before  # reading never writes
        by_case: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for lesson in lessons:
            by_case.setdefault(convs[lesson["conversation"]], []).append(lesson)
        for rows in by_case.values():
            rows.sort(key=lambda lesson: lesson["check"]["turn"])
        yield {"cli": cli, "key": key, "run": plan["plan_id"], "by_case": by_case,
               "lessons": lessons}


# -- real CLI: what substantiates a change -------------------------------------------------
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", list(CASES))
def test_each_control_keeps_its_outcome(seeded, fmt: str, name: str) -> None:
    rows = seeded["by_case"].get((fmt, name), [])
    assert [lesson["status"] for lesson in rows] == CASES[name][1], (fmt, name)


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_report_is_labelled_and_a_typed_edit_is_proof(seeded, fmt: str) -> None:
    (report,) = seeded["by_case"][(fmt, "report")]
    roles = {s["role"]: s for s in report["steps"]}
    assert roles["change"]["evidence"] == "assistant_report" and roles["change"]["text"] == REPORT
    assert "change_reported_only" in report["uncertainty"]
    (edit,) = seeded["by_case"][(fmt, "typed_edit")]
    roles = {s["role"]: s for s in edit["steps"]}
    assert roles["change"]["evidence"] == "edit_tool_call"
    assert "text" not in roles["change"] and "span_ref" not in roles["change"]  # args unseen
    assert "change_reported_only" not in edit["uncertainty"]
    (both,) = seeded["by_case"][(fmt, "report_and_edit")]
    roles = {s["role"]: s for s in both["steps"]}
    assert roles["change"]["text"] == REPORT and roles["edit"]["evidence"] == "edit_tool_call"
    assert "change_reported_only" not in both["uncertainty"]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", list(HELD))
def test_a_held_change_is_explained_and_kept_visible(seeded, fmt: str, name: str) -> None:
    (lesson,) = seeded["by_case"][(fmt, name)]
    assert f"change_held_{HELD[name]}" in lesson["uncertainty"]
    roles = {s["role"]: s for s in lesson["steps"]}
    assert {"problem", "failure", "held_change", "outcome"} <= set(roles)
    assert "change" not in roles and roles["held_change"]["reason"] == HELD[name]
    assert roles["outcome"]["status"] == "passed" and PASSED in roles["outcome"]["text"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_cycles_keep_history_and_the_latest_resolution(seeded, fmt: str) -> None:
    first, latest = seeded["by_case"][(fmt, "later_fix")]
    assert (first["cycle"], first["cycles"], latest["cycle"], latest["cycles"]) == (1, 2, 2, 2)
    early = {s["role"]: s for s in first["steps"]}
    late = {s["role"]: s for s in latest["steps"]}
    assert early["regression"]["turn"] == late["failure"]["turn"]  # the right failure
    assert late["change"]["text"] == REPORT and late["change"]["turn"] > late["failure"]["turn"]
    assert late["outcome"]["turn"] > late["change"]["turn"] and first["id"] != latest["id"]
    regressed, fixed = seeded["by_case"][(fmt, "regression_then_fix")]
    assert {s["role"] for s in regressed["steps"]} >= {"change", "outcome", "regression"}
    assert {s["role"]: s for s in fixed["steps"]}["change"]["text"] == SECOND
    for lesson in seeded["by_case"][(fmt, "later_fix")] + [regressed, fixed]:
        turns = [s["turn"] for s in lesson["steps"]]
        assert turns == sorted(turns)  # steps follow the transcript
        assert all(s["role"] != "change" or s["turn"] > lesson["steps"][1]["turn"]
                   for s in lesson["steps"])


def test_uncertain_reruns_name_their_reason(seeded) -> None:
    for fmt in FORMATS:
        (zero,) = seeded["by_case"][(fmt, "exit_zero_only")]
        rerun = zero["steps"][-1]
        assert rerun["role"] == "rerun_result"
        # Claude records no exit code; elsewhere exit 0 has no summary behind it.
        assert ("unknown" if fmt == "claude" else "no_pass_summary") in zero["uncertainty"]
        (denied,) = seeded["by_case"][(fmt, "denied_rerun")]
        assert "denied" in denied["uncertainty"] and denied["status"] == "unverified"
    text = json.dumps(seeded["lessons"])
    assert "| tail" not in text and "echo pytest" not in text  # never a verification run


def test_counts_cover_the_window_and_occurrences_count_conversations(seeded) -> None:
    cli, key = seeded["cli"], seeded["key"]
    data = cli("lessons", "--project", key, "--status", "confirmed", "--limit", "50")
    assert data["counts"]["conversations_scanned"] == data["counts"]["conversations_pinned"]
    assert data["scan_offset"] == 0 and "next_scan_offset" not in data
    # 5 conversations per format confirm the same check (two of them in a later cycle);
    # occurrences count conversations, never cycles.
    assert {lesson["occurrences"] for lesson in data["lessons"]} == {3 * 5}


# -- real CLI: scan windows ----------------------------------------------------------------
def _window_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                    ) -> tuple[Cli, str, str, list[str]]:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    home, work = root / "sources", root / "work" / "ledger"
    work.mkdir(parents=True)
    names = [f"probe{i}" for i in range(7)]
    for i, name in enumerate(names):
        write_session(home, FORMATS[i % 3], name, SCENARIOS["supported"], work, 1 + i)
    plan = cli("plan-run", "--root", str(home))
    return cli, project_key_for_path(str(work)), plan["plan_id"], names


@pytest.mark.parametrize(("budget", "value"), [("MAX_CONVERSATIONS", 2), ("MAX_TURNS", 9)])
def test_scan_windows_reach_every_conversation(tmp_path, monkeypatch, budget, value) -> None:
    cli, key, run, _names = _window_project(tmp_path, monkeypatch)
    every = {x["id"] for x in cli("lessons", "--project", key, "--run", run)["lessons"]}
    assert len(every) == 7
    before = _state(cli)
    monkeypatch.setattr(lesson_view, budget, value)
    first = cli("lessons", "--project", key, "--run", run)
    assert first["next_scan_offset"] < 7 and first["truncated"] == ["conversations"]
    assert any("--scan-offset" in hint for hint in first["hints"])
    for query, expected in (("", every), ("probe5", None)):
        seen: list[str] = []
        scanned = 0
        scan, offset = 0, 0
        while True:
            args = [query] if query else []
            data = cli("lessons", *args, "--project", key, "--run", run, "--limit", "1",
                       "--offset", str(offset), "--scan-offset", str(scan))
            seen.extend(x["id"] for x in data["lessons"])
            if offset == 0:
                scanned += data["counts"]["conversations_scanned"]
            if "next_offset" in data:
                offset = data["next_offset"]
            elif "next_scan_offset" in data:
                assert data["next_scan_offset"] > scan
                scan, offset = data["next_scan_offset"], 0
            else:
                break
        assert len(seen) == len(set(seen)) and scanned == 7
        assert set(seen) == expected if expected else len(seen) == 1
    assert _state(cli) == before


def test_scan_offset_usage_and_edges(tmp_path, monkeypatch) -> None:
    cli, key, run, _names = _window_project(tmp_path, monkeypatch)
    assert cli.refused("lessons", "--project", key, "--scan-offset", "-1")["code"] == \
        "usage_error"
    past = cli("lessons", "--project", key, "--run", run, "--scan-offset", "50")
    assert past["lessons"] == [] and past["counts"]["conversations_scanned"] == 0
    assert any("past the last pinned conversation" in hint for hint in past["hints"])
    tail = cli("lessons", "--project", key, "--run", run, "--scan-offset", "5")
    assert tail["counts"]["conversations_scanned"] == 2 and tail["scan_offset"] == 5
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        build_parser().parse_args(["lessons", "--help"])
    assert "--scan-offset" in out.getvalue() and "next_scan_offset" in out.getvalue()


# -- pure: change reports ------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "I changed the reader to keep an empty title in src/catalog.py.",
    "I've updated `parse_title` in src/catalog.py.",
    "We now default the title in src/catalog.py.",
    "Fixed the empty title check in src/catalog.py.",
    "I read the log and replaced the stale fixture in tests/conftest.py.",
    "I normalised the missing title in src/catalog.py.",
    "I wired the validator into the invoice import path.",
    "Let me check. I clamped the discount at zero in src/prices.py. Running it again.",
])
def test_reports_of_a_performed_change(text: str) -> None:
    report = change_report(text)
    assert report.accepted and report.window is not None
    start, end = report.window
    assert text[start:end].strip() and "check." not in text[start:end]


@pytest.mark.parametrize(("text", "reason"), [
    ("I will normalize the title in src/catalog.py before the next release.", "intent"),
    ("I'm going to change the reader.", "intent"),
    ("If I change the reader, the test passes.", "intent"),
    ("Should I change the import in src/catalog.py?", "question"),
    ("Maybe I changed the wrong file.", "hedged"),
    ("I did not change anything in src/catalog.py. Retrying the suite.", "negated"),
    ("I changed nothing in src/catalog.py.", "negated"),
    ("The edit could not be applied to src/catalog.py.", "negated"),
    ("All tests passed now.", "status"),
    ("Fixed!", "status"),
    ("What a nice afternoon for reading documentation.", "filler"),
    ('The log says "I fixed the importer in src/a.py".', "filler"),
    ("> I fixed the importer in src/a.py", "filler"),
    ("```\nI fixed the importer in src/a.py\n```", "filler"),
    ("Updated tests are failing in src/x.py.", "status"),
])
def test_what_never_substantiates_a_change(text: str, reason: str) -> None:
    report = change_report(text)
    assert not report.accepted and report.reason == reason


# -- pure: verification commands -----------------------------------------------------------
@pytest.mark.parametrize("command", [
    "pytest tests/test_docs.py", "python -m pytest -q tests/test_prices.py",
    "cd src && python3 -m pytest -x", "uv run --offline pytest -q", "cargo test --lib",
    "./.venv/bin/ruff check src", "npm run test", r"C:\work\.venv\Scripts\python.exe -m pytest",
    r".venv\Scripts\pytest.exe -q", "PYTHONPATH=src timeout 600 pytest -x",
    "bash -lc 'cd src && pytest -q'", 'cmd /c "cd /d C:\\work && pytest"',
    'powershell -NoProfile -Command "pytest -q"', "uv run -m pytest", "npx --yes jest",
    "source .venv/bin/activate && pytest", "docker compose run --rm app pytest -q",
    "make -C src test", "go test ./...", 'exec_command({"cmd": "pytest -q"})',
    "pytest -q 2>&1 | tail -20",
])
def test_verification_runs(command: str) -> None:
    assert is_verification(command)


@pytest.mark.parametrize("command", [
    "echo pytest tests/test_docs.py", "rg pytest pyproject.toml", "python -m pip show pytest",
    "pytest --version", "pytest --collect-only", "echo '17 passed' # pytest",
    "cat docs/pytest.md", "pytest tests/test_docs.py || true", "pip install pytest",
    "uv pip install pytest", "ruff format src", "pytest &", "echo $(pytest)",
    "for f in a b; do pytest $f; done", "pytest | xargs echo", "jest --listTests",
    "go test -list .", "make -n test", "pytest && git commit -am wip", "ls tests/pytest",
    'Edit({"file_path": "tests/test_pytest.py"})', "python -c 'import pytest'",
])
def test_not_verification_runs(command: str) -> None:
    assert not is_verification(command)


@pytest.mark.parametrize(("command", "masked"), [
    ("pytest -q 2>&1 | tail -20", True), ("pytest > log 2>&1; tail -n 20 log", True),
    ("set -o pipefail; pytest | tail", False), ("pytest && echo ok", False),
    ("set -e; pytest; echo done", False), ("ruff check; pytest", True), ("pytest", False),
])
def test_a_masked_status_is_never_the_runners(command: str, masked: bool) -> None:
    assert status_masked(command) is masked


# -- pure: one shared reader for D10, skill gates and lessons -----------------------------
def _session(command: str, output: str, **meta: Any) -> Session:
    events = []

    def add(author: AuthorKind, kind: MessageKind, text: str, **extra: Any) -> None:
        turn = len(events)
        events.append(CanonicalEvent(f"s-{turn}", "s", turn, author, kind,
                                     (ContentBlock(kind, text, meta=extra),)))

    add(AuthorKind.HUMAN_TYPED, MessageKind.TEXT, "Fix the catalog import.")
    add(AuthorKind.TOOL_CALL, MessageKind.COMMAND, command, tool="bash", command=command,
        tool_use_id="b")
    add(AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO, output, tool_use_id="b", **meta)
    add(AuthorKind.ASSISTANT, MessageKind.TEXT, "All tests passed and the importer is fixed.")
    return Session("s", tuple(events))


@pytest.mark.parametrize(("command", "output", "meta", "verified", "shown"), [
    ("pytest -q", "17 passed in 1.2s", {"exit_code": 0}, True, True),
    # The summary still proves the pass, but a piped command is never shown in a gate.
    ("pytest -q | tail -3", "17 passed in 1.2s", {"exit_code": 0}, True, False),
    ("pytest -q | tail -3", "collected 17 items", {"exit_code": 0}, False, False),
    ("pytest -q || true", "17 passed in 1.2s", {"exit_code": 0}, False, False),
    ("echo pytest -q", "pytest -q", {"exit_code": 0}, False, False),
    ("pytest -q", DENIED, {"is_error": True}, False, False),
])
def test_d10_and_skill_gates_share_the_reader(command, output, meta, verified, shown) -> None:
    session = _session(command, output, **meta)
    flagged = bool(d10_false_done(extract_features(session), DetectorContext()))
    assert flagged is not verified
    gate = observed_checks(session)
    assert bool(gate) is shown
    if gate:  # a gate cites the observed tool result, never the call alone
        assert gate[0]["span_ref"].startswith("s:2-2#")
    feats = extract_features(session)
    assert bool(feats.verification_steps) is is_verification(command)


# -- pure: ordering, pairing and episodes ----------------------------------------------------
def _turns(rows: list[tuple[str, str, str]]) -> dict[int, Turn]:
    return {i: Turn(i, author, kind, text) for i, (author, kind, text) in enumerate(rows)}


def _call(cmd: str = CHECK) -> tuple[str, str, str]:
    return ("tool_call", "command", json.dumps({"command": cmd}).join(("Bash(", ")")))


FAIL_ROW = ("tool_result", "error", FAILURE)
PASS_ROW = ("tool_result", "tool_io", PASSED)
SAY_ROW = ("assistant", "text", REPORT)


def _status(*pairs: tuple[int, int, bool]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for call, result, ok in pairs:
        out[call] = {"tool_use_id": f"id{call}"}
        out[result] = {"tool_use_id": f"id{call}", "is_error": not ok, "call_turn": call}
    return out


def test_a_pass_started_before_the_failure_was_emitted_never_answers_it() -> None:
    turns = _turns([("human_typed", "text", "Fix it."), _call(), _call(), SAY_ROW,
                    PASS_ROW, FAIL_ROW])
    (trace,) = extract_traces("c", turns, _status((2, 4, True), (1, 5, False)), {})
    assert trace.outcome == "unresolved" and "overlapping_run" in trace.uncertain


def test_repeated_attempts_and_interleaved_checks() -> None:
    other = "pytest tests/test_rates.py"
    turns = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW,
                    ("assistant", "text", SECOND), _call(), FAIL_ROW, SAY_ROW, _call(other),
                    _call(), PASS_ROW, PASS_ROW])
    status = _status((1, 2, False), (4, 5, False), (7, 10, True), (8, 9, True))
    traces = extract_traces("c", turns, status, {})
    (trace,) = [t for t in traces if t.key == CHECK]
    assert trace.outcome == "confirmed" and trace.failure.call == 1
    assert [run.call for _changes, run in trace.attempts] == [4] and trace.changes == (6,)
    assert trace.final is not None and trace.final.result == 9  # its own id, not order


def test_ambiguous_ids_and_episode_boundaries_pair_nothing() -> None:
    turns = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW, SAY_ROW, _call(),
                    PASS_ROW])
    status = _status((1, 2, False), (4, 5, True))
    assert [t.outcome for t in extract_traces("c", turns, status, {})] == ["confirmed"]
    split = extract_traces("c", turns, status, {"episodes": [[0, 3], [4, 5]]})
    assert [t.outcome for t in split] == ["unresolved"]
    reused = dict(status)
    reused[5] = {**status[5], "call_turn": 1}  # a second claimant of call 1: no binding
    assert extract_traces("c", turns, reused, {}) == []  # the failure itself is unbound


def test_an_edit_proves_a_change_only_before_the_rerun_started() -> None:
    edit = ("tool_call", "tool_io", 'Edit({"file_path": "src/ledger.py"})')
    done = ("tool_result", "tool_io", "File edited.")
    on_time = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW, edit, done,
                      _call(), PASS_ROW])
    status = _status((1, 2, False), (3, 4, True), (5, 6, True))
    (trace,) = extract_traces("c", on_time, status, {})
    assert trace.outcome == "confirmed" and trace.changes == (3,)
    late = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW, edit, _call(),
                   done, PASS_ROW])
    status = _status((1, 2, False), (3, 5, True), (4, 6, True))
    (trace,) = extract_traces("c", late, status, {})
    assert trace.outcome == "pass_without_change"
    assert trace.held == ((3, "edit_unconfirmed"),)


def test_a_held_candidate_never_withholds_its_lesson() -> None:
    held = "I will check whether my landlord in Lisbon can wait for the refund."
    turns = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW,
                    ("assistant", "text", held), _call(), PASS_ROW])
    status = _status((1, 2, False), (4, 5, True))
    (trace,) = extract_traces("c", turns, status, {})
    assert trace.outcome == "pass_without_change" and trace.held == ((3, "intent"),)

    def scope(blocked: bool, personal: bool, reader: PrivacyLane) -> Scope:
        return Scope("c", "r", turns, "current", PrivacyLane.LOCAL_ONLY, reader,
                     lambda conv, a, b: blocked and a <= 3 <= b,
                     lambda text: personal and text == held,
                     lambda conv, a, b, own: own, status)

    shown = render(scope(False, False, PrivacyLane.LOCAL_ONLY), trace)
    assert "held_change" in {s["role"] for s in shown["steps"]}
    assert "change_held_intent" in shown["uncertainty"]
    for hidden in (scope(True, False, PrivacyLane.LOCAL_ONLY),
                   scope(False, True, PrivacyLane.LOCAL_ONLY)):
        record = render(hidden, trace)  # the lesson stays, its context does not
        assert "held_change" not in {s["role"] for s in record["steps"]}
        assert not any(code.startswith("change_held") for code in record["uncertainty"])
        assert "Lisbon" not in json.dumps(record)
    private = render(scope(False, True, PrivacyLane.PRIVATE), trace)
    assert private["lane"] == "private"
    assert {s["role"]: s for s in private["steps"]}["held_change"]["personal"] is True


def test_rendered_steps_stay_inside_their_cycle() -> None:
    turns = _turns([("human_typed", "text", "Fix it."), _call(), FAIL_ROW,
                    ("assistant", "text", NOTE), _call(), PASS_ROW, _call(), FAIL_ROW, SAY_ROW,
                    _call(), PASS_ROW])
    status = _status((1, 2, False), (4, 5, True), (6, 7, False), (9, 10, True))
    first, latest = extract_traces("c", turns, status, {})
    scope = Scope("c", "r", turns, "current", PrivacyLane.LOCAL_ONLY, PrivacyLane.LOCAL_ONLY,
                  lambda conv, a, b: False, lambda text: False,
                  lambda conv, a, b, own: own, status)
    one, two = render(scope, first), render(scope, latest)
    assert one["status"] == "pass_without_change" and two["status"] == "confirmed"
    assert [s["turn"] for s in two["steps"]] == [0, 7, 8, 10]  # its own failure and change
    assert {s["role"]: s["turn"] for s in one["steps"]}["regression"] == 7
    assert one["id"] != two["id"] and CHECK not in json.dumps([one["id"], two["id"]])
