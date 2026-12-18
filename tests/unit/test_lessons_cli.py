"""``aitopsy lessons``: evidenced failure -> change -> re-run sequences, read-only, no worker.

Generated sessions in three transcript formats are planned once with no inference backend.
Only a typed failure, a visible change and a typed pass of the *same* check, bound by the
pinned call ids inside one conversation, is ``confirmed``; every control keeps its own
outcome. Hidden reasoning never appears, a same-named checkout stays in its own project,
every cited step reopens through ``aitopsy show`` and nothing is written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from lesson_fixtures import (
    CHANGE,
    CHECK,
    PASSED,
    REASONING,
    REQUEST,
    SCENARIOS,
    SECOND,
    Step,
    fail,
    passing,
    say,
    ticket,
    user,
    write,
)
from proposal_fixtures import Cli, isolate, make_cli

from aitopsy.domain.evidence import SpanRef, hash8
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.utilization.lessons import Turn, extract_traces, parse_call

FORMATS = ("claude", "codex", "antigravity")
EXPECTED = {
    "supported": "confirmed", "two_attempts": "confirmed", "nonzero": "failed_attempt",
    "unknown": "unverified", "regressed": "regressed", "no_change": "pass_without_change",
    "claim_only": "unresolved", "other_check": "unresolved", "interleaved": "unverified",
    "reused_id": None,  # the result's id is reused: no unambiguous pairing, no lesson
}


def _state(cli: Cli) -> dict[str, str]:
    """Every file digest and every directory under the state dir (a reader creates none)."""
    return {str(p.relative_to(cli.state)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else "dir" for p in cli.state.rglob("*")
            if not p.name.endswith(("-wal", "-shm"))}


def _seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
          scenarios: dict[str, list[Step]] | None = None) -> dict[str, Any]:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    home, work, other = root / "sources", root / "work" / "ledger", root / "elsewhere" / "ledger"
    work.mkdir(parents=True)
    other.mkdir(parents=True)
    sids: dict[str, tuple[str, str]] = {}
    for i, (fmt, (name, steps)) in enumerate(
            (f, item) for f in FORMATS for item in (scenarios or SCENARIOS).items()):
        sids[write(home, fmt, name, steps, work, 1 + i % 28)] = (fmt, name)
    foreign = write(home, "claude", "foreign", SCENARIOS["supported"], other, 3)
    plan = cli("plan-run", "--root", str(home))
    convs = {str(r["conv_id"]): str(r["native_id"])
             for r in cli.query("SELECT conv_id, native_id FROM conversations")}
    return {"cli": cli, "run": plan["plan_id"], "key": project_key_for_path(str(work)),
            "foreign_key": project_key_for_path(str(other)), "home": home, "sids": sids,
            "case": {c: sids.get(n, ("claude", "foreign") if n == foreign else None)
                     for c, n in convs.items()}}


@pytest.fixture
def seeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _seed(tmp_path, monkeypatch)


def test_only_evidenced_recoveries_are_confirmed_in_every_format(seeded) -> None:
    cli, key = seeded["cli"], seeded["key"]
    before = _state(cli)
    data = cli("lessons", "--project", key, "--limit", "50")
    found = {seeded["case"][lesson["conversation"]]: lesson for lesson in data["lessons"]}
    for fmt in FORMATS:
        for name, outcome in EXPECTED.items():
            got = found.get((fmt, name))
            assert (got and got["status"]) == outcome, (fmt, name, got and got["status"])
    assert data["counts"]["confirmed"] == 6 and data["matched"] == len(data["lessons"]) == 27
    assert sum(data["counts"][k] for k in set(EXPECTED.values()) - {None}) == 27
    assert data["counts"]["unsupported_claims"] == 3
    assert all(lesson["review_only"] and lesson["run_id"] == seeded["run"]
               for lesson in data["lessons"])
    text = json.dumps(data)
    assert REASONING.split()[0] not in text  # private reasoning is never shown or counted
    assert ("claude", "foreign") not in found
    assert _state(cli) == before
    # Confirmed lessons come first; a single observation is never promoted.
    assert [lesson["status"] for lesson in data["lessons"][:6]] == ["confirmed"] * 6
    assert {lesson["occurrences"] for lesson in data["lessons"][:6]} == {6}


def test_a_confirmed_lesson_cites_each_step_and_reopens_through_show(seeded) -> None:
    cli, key = seeded["cli"], seeded["key"]
    data = cli("lessons", "--project", key, "--status", "confirmed", "--limit", "50")
    for lesson in data["lessons"]:
        fmt, name = seeded["case"][lesson["conversation"]]
        steps = {step["role"]: step for step in lesson["steps"]}
        assert steps["problem"]["text"] == REQUEST.format(ticket=ticket(fmt, name))
        assert steps["change"]["text"] == CHANGE
        assert steps["failure"]["status"] == "failed" and steps["outcome"]["status"] == "passed"
        assert PASSED in steps["outcome"]["text"]
        check = lesson["check"]
        assert check["command"] == CHECK
        assert SpanRef.parse(check["command_ref"]).digest == hash8(CHECK)
        if name == "two_attempts":  # the first fix failed: it is never shown as the solution
            assert steps["attempt"]["text"] == SECOND
            assert steps["attempt_result"]["status"] == "failed"
        for step in lesson["steps"]:
            shown = cli("show", step["span_ref"], "--project", key, "--lane", "local_only")
            assert shown["verified"] and shown["text"] == step["text"], (fmt, step["role"])
        assert lesson["open"].startswith(f"aitopsy show {steps['outcome']['span_ref']} ")
        assert lesson["revision"] == "current" and lesson["harness"]


def test_controls_keep_their_uncertainty(seeded) -> None:
    cli, key = seeded["cli"], seeded["key"]
    data = cli("lessons", "--project", key, "--limit", "50")
    by_case = {seeded["case"][lesson["conversation"]]: lesson for lesson in data["lessons"]}
    for fmt in FORMATS:
        roles = {s["role"]: s for s in by_case[(fmt, "nonzero")]["steps"]}
        assert roles["result"]["status"] == "failed" and PASSED in roles["result"]["text"]
        # Claude Code reports only is_error; the others carry the exact exit code.
        assert roles["result"].get("exit_code") == (None if fmt == "claude" else 4)
        rerun = by_case[(fmt, "unknown")]["steps"][-1]
        assert rerun["role"] == "rerun_result" and rerun["status"] == "unknown"
        assert "different_check_passed" in by_case[(fmt, "other_check")]["uncertainty"]
        assert "no_paired_result" in by_case[(fmt, "interleaved")]["uncertainty"]
        claim = by_case[(fmt, "claim_only")]
        assert [s["role"] for s in claim["steps"]][-1] == "unsupported_claim"
        assert {s["role"] for s in by_case[(fmt, "regressed")]["steps"]} >= {"outcome",
                                                                             "regression"}
        assert "change" not in {s["role"] for s in by_case[(fmt, "no_change")]["steps"]}


def test_scope_filters_paging_and_usage(seeded) -> None:
    cli, key, foreign = seeded["cli"], seeded["key"], seeded["foreign_key"]
    listed = cli("lessons", "--list-projects")
    assert {p["project_key"] for p in listed["projects"]} == {key, foreign}
    other = cli("lessons", "--project", foreign)
    assert [lesson["status"] for lesson in other["lessons"]] == ["confirmed"]
    assert seeded["case"][other["lessons"][0]["conversation"]] == ("claude", "foreign")
    page = cli("lessons", "--project", key, "--limit", "2")
    assert page["count"] == 2 and page["next_offset"] == 2
    rest = cli("lessons", "--project", key, "--limit", "2", "--offset", "2")
    assert {x["id"] for x in rest["lessons"]}.isdisjoint({x["id"] for x in page["lessons"]})
    assert cli("lessons", "refunds", "--project", key)["matched"] == 27
    assert cli("lessons", "no-such-word", "--project", key)["matched"] == 0
    assert cli.refused("lessons")["code"] == "usage_error"
    assert cli.refused("lessons", "--project", key, "--run", "run_missing")["code"] == \
        "usage_error"
    assert cli.refused("lessons", "--project", key, "--limit", "0")["code"] == "usage_error"


def test_suppressed_and_personal_steps_are_withheld(tmp_path, monkeypatch) -> None:
    personal = ("I previously worked at Brightfield as an operations analyst. "
                "Find out why src/ledger.py breaks.")
    seeded = _seed(tmp_path, monkeypatch, {
        "supported": SCENARIOS["supported"],
        "personal": [user(personal), *fail("a"), say(), *passing("b")],
    })
    cli, key = seeded["cli"], seeded["key"]
    first = cli("lessons", "--project", key, "--status", "confirmed")
    assert first["counts"]["withheld_personal"] == 3 and first["counts"]["confirmed"] == 3
    assert "Brightfield" not in json.dumps(first)
    private = cli("lessons", "--project", key, "--status", "confirmed", "--max-lane", "private")
    assert private["counts"]["confirmed"] == 6
    assert {x["lane"] for x in private["lessons"]} == {"local_only", "private"}
    target = first["lessons"][0]
    change = next(s for s in target["steps"] if s["role"] == "change")
    cli("suppress", "--evidence", f"{target['conversation']}:{change['turn']}-{change['turn']}")
    after = cli("lessons", "--project", key, "--status", "confirmed")
    assert after["counts"]["withheld_suppressed"] == 1 and after["counts"]["confirmed"] == 2
    assert target["id"] not in {x["id"] for x in after["lessons"]}


def test_a_changed_source_keeps_its_frozen_lesson_reopenable_by_run(tmp_path, monkeypatch):
    seeded = _seed(tmp_path, monkeypatch, {"supported": SCENARIOS["supported"]})
    cli, key, old_run = seeded["cli"], seeded["key"], seeded["run"]
    sid = next(s for s, case in seeded["sids"].items() if case == ("claude", "supported"))
    log = seeded["home"] / ".claude" / "projects" / "-ledger" / f"{sid}.jsonl"
    rows = log.read_text(encoding="utf-8").splitlines()
    extra = json.loads(rows[0])
    extra.update(uuid=extra["uuid"] + "-late", timestamp="2026-04-01T09:30:00Z",
                 message={"role": "user", "content": "Thanks, that settles the refunds."})
    log.write_text("\n".join([*rows, json.dumps(extra)]) + "\n", encoding="utf-8")
    cli("plan-run", "--root", str(seeded["home"]))
    newest = cli("lessons", "--project", key, "--status", "confirmed")
    assert newest["counts"]["confirmed"] == 3 and newest["counts"]["historical"] == 0
    frozen = cli("lessons", "--project", key, "--status", "confirmed", "--run", old_run)
    changed = [x for x in frozen["lessons"] if x["revision"] == "changed"]
    assert len(changed) == 1 and frozen["counts"]["historical"] == 1
    assert f"--run {old_run} --project {key}" in changed[0]["open"]
    assert any("frozen version" in hint for hint in frozen["hints"])


# -- pure helpers --------------------------------------------------------------------------
@pytest.mark.parametrize(("text", "name", "command", "verbatim"), [
    ('Bash({"command": "pytest -q tests"})', "Bash", "pytest -q tests", True),
    ('exec_command({"cmd": "ruff check src"})', "exec_command", "ruff check src", True),
    ('run({"command": "echo \\"x\\" && pytest"})', "run", 'echo "x" && pytest', False),
    ('exec({"cmd": ["bash", "-lc", "pytest"]})', "exec", "bash -lc pytest", False),
    ("pytest tests/test_a.py", None, "pytest tests/test_a.py", True),
    ("Bash(not json)", "Bash", None, False),
])
def test_parse_call_quotes_a_command_only_when_it_is_verbatim(text, name, command, verbatim):
    got_name, got_command, span = parse_call(text)
    assert (got_name, got_command) == (name, command)
    assert (span is not None) == verbatim
    if span is not None:
        assert text[span[0]:span[1]] == command


def _turns(rows: list[tuple[str, str, str]]) -> dict[int, Turn]:
    return {i: Turn(i, author, kind, text) for i, (author, kind, text) in enumerate(rows)}


ROWS = [("human_typed", "text", "Fix the refunds."),
        ("tool_call", "command", 'Bash({"command": "pytest tests/test_ledger.py"})'),
        ("tool_result", "error", "FAILED tests/test_ledger.py::test_refund"),
        ("assistant", "text", "I changed src/ledger.py."),
        ("tool_call", "command", 'Bash({"command": "pytest tests/test_ledger.py"})'),
        ("tool_result", "tool_io", "9 passed in 0.5s")]
TYPED = {1: {"tool_use_id": "a"}, 2: {"tool_use_id": "a", "is_error": True, "call_turn": 1},
         4: {"tool_use_id": "b"}, 5: {"tool_use_id": "b", "is_error": False, "call_turn": 4}}


def test_extract_needs_typed_status_one_episode_and_a_visible_change() -> None:
    turns = _turns(ROWS)
    (trace,) = extract_traces("c", turns, TYPED, {"episodes": [[0, 5]]})
    assert trace.outcome == "confirmed" and trace.changes == (3,)
    assert extract_traces("c", turns, {}, {"episodes": [[0, 5]]}) == []  # legacy: no status
    split = extract_traces("c", turns, TYPED, {"episodes": [[0, 2], [3, 5]]})
    assert [t.outcome for t in split] == ["unresolved"]  # never paired across episodes
    untyped = {**TYPED, 5: {"tool_use_id": "b", "call_turn": 4}}
    (trace,) = extract_traces("c", turns, untyped, {"episodes": [[0, 5]]})
    assert trace.outcome == "unverified" and trace.uncertain == ("untyped_passed",)
    hidden = dict(turns)
    hidden[3] = Turn(3, "assistant", "thinking", "I changed src/ledger.py.")
    (trace,) = extract_traces("c", hidden, TYPED, {"episodes": [[0, 5]]})
    assert trace.outcome == "pass_without_change"  # reasoning is never a change


def test_the_no_worker_demo_runs_from_a_fresh_profile(tmp_path, monkeypatch) -> None:
    import importlib.util

    root = isolate(monkeypatch, tmp_path)
    spec = importlib.util.spec_from_file_location(
        "lessons_demo", Path(__file__).resolve().parents[2] / "examples" / "lessons_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = root / "demo"
    work.mkdir()
    result = module.demo(work)
    assert result["lesson"]["status"] == "confirmed" and result["lesson"]["reopened"]
    assert result["lesson"]["check"] == module.CHECK
    assert result["other_outcomes"] == {"unresolved": 1, "unsupported_claims": 1}
    assert not any((root / "home").rglob("*"))  # the profile stays empty


def _scope(turns: dict[int, Turn], status: dict[int, dict[str, Any]], *,
           personal: bool = False) -> Any:
    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.utilization.lesson_view import Scope

    return Scope("c", "r", turns, "current", PrivacyLane.LOCAL_ONLY, PrivacyLane.LOCAL_ONLY,
                 lambda conv, a, b: False, lambda text: personal,
                 lambda conv, a, b, own: own, status)


def test_a_typed_correction_is_its_own_step_and_cut_output_is_never_quoted() -> None:
    from aitopsy.utilization.lesson_view import Withheld, render

    rows = [*ROWS[:3], ("human_typed", "text", "No, keep the currency from the invoice."),
            *ROWS[3:]]
    turns = _turns(rows)
    status = {1: {"tool_use_id": "a"}, 2: {"tool_use_id": "a", "is_error": True, "call_turn": 1},
              5: {"tool_use_id": "b"},
              6: {"tool_use_id": "b", "is_error": False, "call_turn": 5}}
    (trace,) = extract_traces("c", turns, status, {"episodes": [[0, 6]]})
    assert trace.outcome == "confirmed" and trace.corrections == (3,) and trace.changes == (4,)
    record = render(_scope(turns, status), trace)
    roles = [s["role"] for s in record["steps"]]
    assert roles == ["problem", "failure", "correction", "change", "outcome"]
    assert record["steps"][2]["text"] == "No, keep the currency from the invoice."
    cut = {**status, 6: {**status[6], "truncated": True}}
    (trace,) = extract_traces("c", turns, cut, {"episodes": [[0, 6]]})
    assert trace.outcome == "unverified"  # a truncated result never confirms anything
    rerun = render(_scope(turns, cut), trace)["steps"][-1]
    assert rerun["role"] == "rerun_result" and rerun["text_withheld"] == "truncated"
    assert "span_ref" not in rerun and "text" not in rerun
    with pytest.raises(Withheld):  # a personal turn needs a private reader
        render(_scope(turns, status, personal=True), trace)
