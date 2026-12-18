"""``aitopsy lessons``: a change is credited only to the failed check it evidently targets.

Generated Claude Code and Codex sessions (fictional content, every location under
``tmp_path``) where two checks fail in one episode. A change whose own edit path or report
names one failing check and contradicts the other is never credited to the other one; a
change with no contradicting evidence is kept. A re-run of the identical command behind a
status-masking output filter is an unverified re-run, never a pass or a failure. Every
cited step reopens through ``aitopsy show`` and no edit argument is shown.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import isolate, make_cli

from aitopsy.evidence.provenance import project_key_for_path

FORMATS = ("claude", "codex")
CHANGED = ("change", "attempt", "edit")


def _check(part: str) -> str:
    return f"pytest tests/test_{part}.py"


def _failure(part: str) -> str:
    return f"FAILED tests/test_{part}.py::test_ratio\nAssertionError in src/{part}.py\n1 failed"


# A step is (action, part). Actions: fail / pass (the plain check), edit (a typed edit of
# src/<part>.py), say (a report naming src/<part>.py), plain (a report naming no file),
# shared (a failure naming src/common.py too), filter/... (variants of a re-run).
VARIANTS = {
    "filter": "{check} | tail -1",
    "filter_fail": "{check} | tail -1",
    "pipefail": "set -o pipefail; {check} | tail -1",
    "quoted": "{check} -k 'ratio|rye'",
    "argument": "{check} -x | tail -1",
    "runner": "python -m pytest tests/test_{part}.py | tail -1",
    "echo": "{check}; echo done",
}
CASES: dict[str, list[tuple[str, str]]] = {
    # Two checks fail; the change names the other one.
    "overlap": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("pass", "rye")],
    "reverse": [("fail", "rye"), ("fail", "bun"), ("edit", "rye"), ("pass", "bun")],
    "report": [("fail", "rye"), ("fail", "bun"), ("say", "bun"), ("pass", "rye")],
    "stray": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("pass", "bun")],
    "both": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("pass", "bun"),
             ("edit", "rye"), ("pass", "rye")],
    "twoedits": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("edit", "rye"),
                 ("pass", "rye"), ("pass", "bun")],
    "attempt": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("fail", "rye"),
                ("edit", "rye"), ("pass", "rye")],
    # A single open check or a file evidenced in both failures.
    "single": [("fail", "rye"), ("edit", "bun"), ("pass", "rye")],
    "shared": [("shared", "rye"), ("shared", "bun"), ("edit", "common"), ("pass", "rye")],
    # With competing failures the most recent change may not belong to either.
    "pathless": [("fail", "rye"), ("fail", "bun"), ("plain", "-"), ("pass", "rye")],
    "unrelated": [("fail", "rye"), ("fail", "bun"), ("edit", "util"), ("pass", "rye")],
    "displaced": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("edit", "rye"),
                  ("edit", "util"), ("pass", "rye"), ("pass", "bun")],
    "closed": [("fail", "rye"), ("fail", "bun"), ("edit", "bun"), ("pass", "bun"),
               ("edit", "util"), ("pass", "rye")],
    "prior": [("shared", "rye"), ("edit", "rye"), ("pass", "rye"),
              ("fail", "rye"), ("fail", "bun"), ("edit", "common"), ("pass", "rye")],
    # Re-runs behind an output filter.
    "pipe": [("fail", "rye"), ("edit", "rye"), ("filter", "rye")],
    "pipe_failed": [("fail", "rye"), ("edit", "rye"), ("filter_fail", "rye")],
    "masked_same": [("fail", "rye"), ("edit", "rye"), ("filter", "rye"), ("pass", "rye")],
    "otherpipe": [("fail", "rye"), ("edit", "rye"), ("filter", "bun")],
    "pipefail": [("fail", "rye"), ("edit", "rye"), ("pipefail", "rye")],
    "quoted": [("fail", "rye"), ("edit", "rye"), ("quoted", "rye")],
    "argument": [("fail", "rye"), ("edit", "rye"), ("argument", "rye")],
    "runner": [("fail", "rye"), ("edit", "rye"), ("runner", "rye")],
    "echo": [("fail", "rye"), ("edit", "rye"), ("echo", "rye")],
}


def _events(case: str, steps: list[tuple[str, str]]) -> list[tuple[str, Any]]:
    """Format-neutral events: ("user"|"say", text), ("call", (id, tool, part, command)),
    ("result", (id, text, error))."""
    out: list[tuple[str, Any]] = [
        ("user", f"Please fix the ratio checks for the bakery ({case}).")]
    for seq, (action, part) in enumerate(steps, 1):
        cid = f"call-{case}-{seq}"
        if action == "say":
            out.append(("say", f"I fixed the handling of dry ingredients in src/{part}.py."))
            continue
        if action == "plain":
            out.append(("say", "I fixed the handling of dry ingredients."))
            continue
        if action == "edit":
            out.append(("call", (cid, "edit", part, None)))
            out.append(("result", (cid, f"The file src/{part}.py has been updated.", False)))
            continue
        if action in VARIANTS:
            command = VARIANTS[action].format(check=_check(part), part=part)
        else:
            command = _check(part)
        out.append(("call", (cid, "shell", part, command)))
        if action == "fail":
            out.append(("result", (cid, _failure(part), True)))
        elif action == "shared":
            out.append(("result", (cid, _failure(part) + "\nfrom src/common.py:3", True)))
        elif action == "filter_fail":
            out.append(("result", (cid, "1 failed in 0.11s", True)))
        else:
            out.append(("result", (cid, "1 passed in 0.11s", False)))
    return out


def _claude(path: Path, sid: str, cwd: str, events: list[tuple[str, Any]]) -> None:
    rows = []
    for k, (kind, body) in enumerate(events):
        author = "user" if kind in ("user", "result") else "assistant"
        content: Any = body
        if kind == "call":
            cid, tool, part, command = body
            inp = ({"command": command} if tool == "shell" else
                   {"file_path": f"src/{part}.py", "old_string": "n=0", "new_string": "n=1"})
            content = [{"type": "tool_use", "id": cid,
                        "name": "Bash" if tool == "shell" else "Edit", "input": inp}]
        elif kind == "result":
            cid, text, error = body
            content = [{"type": "tool_result", "tool_use_id": cid, "content": text,
                        "is_error": error}]
        rows.append({"type": author, "uuid": f"{sid}-{k}", "sessionId": sid, "cwd": cwd,
                     "timestamp": f"2026-05-02T09:{k:02d}:00Z",
                     "message": {"role": author, "content": content}})
    _write(path, rows)


def _codex(path: Path, sid: str, cwd: str, events: list[tuple[str, Any]]) -> None:
    rows: list[dict[str, Any]] = [{"timestamp": "2026-05-02T09:00:00Z", "type": "session_meta",
                                   "payload": {"id": sid, "cwd": cwd, "instructions": ""}}]
    for k, (kind, body) in enumerate(events, 1):
        if kind == "call":
            cid, tool, part, command = body
            if tool == "shell":
                item: dict[str, Any] = {"type": "function_call", "name": "exec_command",
                                        "call_id": cid,
                                        "arguments": json.dumps({"cmd": command})}
            else:
                patch = (f"*** Begin Patch\n*** Update File: src/{part}.py\n@@\n-n=0\n+n=1\n"
                         "*** End Patch\n")
                item = {"type": "custom_tool_call", "name": "apply_patch", "call_id": cid,
                        "input": patch}
        elif kind == "result":
            cid, text, error = body
            output = json.dumps({"output": text, "metadata": {"exit_code": 1 if error else 0}})
            item = {"type": "function_call_output", "call_id": cid, "output": output}
        else:
            role, part_kind = ("user", "input_text") if kind == "user" else ("assistant",
                                                                              "output_text")
            item = {"type": "message", "role": role,
                    "content": [{"type": part_kind, "text": body}]}
        rows.append({"timestamp": f"2026-05-02T09:{k:02d}:00Z", "type": "response_item",
                     "payload": item})
    _write(path, rows)


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _part(command: str) -> str:
    return command.split("test_")[-1].split(".")[0]


@pytest.fixture(scope="module")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("attribution")
    with pytest.MonkeyPatch.context() as monkeypatch:
        root = isolate(monkeypatch, tmp_path)
        cli = make_cli(root, mode="none")
        home, work = root / "sources", root / "work" / "bakery"
        work.mkdir(parents=True)
        sids: dict[str, tuple[str, str]] = {}
        for fmt in FORMATS:
            for case, steps in CASES.items():
                sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-attribution/{fmt}/{case}"))
                events = _events(f"{fmt}-{case}", steps)
                if fmt == "claude":
                    _claude(home / ".claude" / "projects" / "-bakery" / f"{sid}.jsonl", sid,
                            str(work), events)
                else:
                    _codex(home / ".codex" / "sessions" / "2026" / "05" / "02"
                           / f"rollout-2026-05-02T09-00-00-{sid}.jsonl", sid, str(work),
                           events)
                sids[sid] = (fmt, case)
        plan = cli("plan-run", "--root", str(home))
        key = project_key_for_path(str(work))
        convs = {str(r["conv_id"]): sids[str(r["native_id"])]
                 for r in cli.query("SELECT conv_id, native_id FROM conversations")}
        lessons: list[dict[str, Any]] = []
        offset: int | None = 0
        while offset is not None:  # paged: at most 50 a page
            page = cli("lessons", "--project", key, "--run", plan["plan_id"], "--limit", "50",
                       "--offset", str(offset))
            lessons.extend(page["lessons"])
            offset = page.get("next_offset")
        data = {"lessons": lessons}
        found: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for lesson in sorted(lessons, key=lambda row: row["cycle"]):
            found.setdefault(convs[lesson["conversation"]], {})[
                _part(lesson["check"]["command"])] = lesson
        yield {"cli": cli, "key": key, "run": plan["plan_id"], "lessons": found, "raw": data}


def _changes(lesson: dict[str, Any]) -> list[int]:
    return [int(s["turn"]) for s in lesson["steps"] if s["role"] in CHANGED]


def _turn(lesson: dict[str, Any], role: str) -> int:
    return next(int(s["turn"]) for s in lesson["steps"] if s["role"] == role)


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_change_naming_another_failing_check_is_never_credited(seeded, fmt) -> None:
    found = seeded["lessons"]
    for case, passed, other in (("overlap", "rye", "bun"), ("reverse", "bun", "rye"),
                                ("report", "rye", "bun")):
        lesson = found[(fmt, case)][passed]
        assert lesson["status"] == "pass_without_change", (fmt, case, lesson["status"])
        assert not _changes(lesson), (fmt, case)
        assert "change_held_other_check" in lesson["uncertainty"], (fmt, case)
        held = [s for s in lesson["steps"] if s["role"] == "held_change"]
        assert [s["reason"] for s in held] == ["other_check"], (fmt, case)
        # The failing check that the change names keeps it (never re-run: unresolved).
        assert found[(fmt, case)][other]["status"] == "unresolved", (fmt, case)
    stray = found[(fmt, "stray")]
    assert stray["bun"]["status"] == "confirmed" and len(_changes(stray["bun"])) == 1
    assert stray["rye"]["status"] == "unresolved" and not _changes(stray["rye"])
    assert "change_held_other_check" in stray["rye"]["uncertainty"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_each_of_two_edits_is_bound_to_its_own_check(seeded, fmt) -> None:
    found = seeded["lessons"]
    both = found[(fmt, "both")]
    assert both["rye"]["status"] == both["bun"]["status"] == "confirmed"
    [rye], [bun] = _changes(both["rye"]), _changes(both["bun"])
    assert bun < _turn(both["bun"], "outcome") < rye < _turn(both["rye"], "outcome")
    two = found[(fmt, "twoedits")]
    assert two["rye"]["status"] == two["bun"]["status"] == "confirmed"
    [rye], [bun] = _changes(two["rye"]), _changes(two["bun"])
    assert bun < rye < _turn(two["rye"], "outcome") < _turn(two["bun"], "outcome")
    # The other check's edit before a repeated failure is never an attempt of this check.
    attempt = found[(fmt, "attempt")]
    assert attempt["rye"]["status"] == "confirmed", attempt["rye"]["status"]
    assert "attempt" not in {s["role"] for s in attempt["rye"]["steps"]}
    assert "repeated_without_change" in attempt["rye"]["uncertainty"]
    [rye] = _changes(attempt["rye"])
    assert attempt["bun"]["status"] == "unresolved"
    [bun] = _changes(attempt["bun"])
    assert bun < rye


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_single_open_check_or_an_explicitly_shared_change_is_kept(seeded, fmt) -> None:
    found = seeded["lessons"]
    for case in ("single", "shared", "closed"):
        lesson = found[(fmt, case)]["rye"]
        assert lesson["status"] == "confirmed", (fmt, case, lesson["status"])
        assert len(_changes(lesson)) == 1, (fmt, case)
        assert "change_held_other_check" not in lesson["uncertainty"], (fmt, case)
    # An edit named by both failures stays with both (bun was never re-run).
    shared = found[(fmt, "shared")]["bun"]
    assert shared["status"] == "unresolved" and len(_changes(shared)) == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_ambiguous_edit_cannot_confirm_or_displace_a_specific_fix(seeded, fmt) -> None:
    found = seeded["lessons"]
    for case in ("pathless", "unrelated", "prior"):
        lesson = found[(fmt, case)]["rye"]
        assert lesson["status"] == "pass_without_change", (fmt, case)
        assert not _changes(lesson)
        assert "change_held_ambiguous_check" in lesson["uncertainty"]
    assert found[(fmt, "prior")]["rye"]["cycle"] == 2
    pair = found[(fmt, "displaced")]
    assert _changes(pair["rye"]) == [7]
    assert _changes(pair["bun"]) == [5]
    assert pair["rye"]["status"] == pair["bun"]["status"] == "confirmed"


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_masked_rerun_of_the_same_command_is_unverified(seeded, fmt) -> None:
    found = seeded["lessons"]
    for case in ("pipe", "pipe_failed"):
        lesson = found[(fmt, case)]["rye"]
        assert lesson["status"] == "unverified", (fmt, case, lesson["status"])
        assert "status_masked" in lesson["uncertainty"], (fmt, case)
        assert lesson["check"]["command"] == VARIANTS["filter"].format(check=_check("rye"))
        rerun = [s for s in lesson["steps"] if s["role"] == "rerun_result"]
        assert [s["status"] for s in rerun] == ["status_masked"], (fmt, case)
        assert len(_changes(lesson)) == 1
    masked = found[(fmt, "masked_same")]["rye"]
    assert masked["status"] == "confirmed" and len(_changes(masked)) == 1
    assert masked["check"]["command"] == _check("rye")
    # A different check, pipefail, quoted metacharacters, arguments, runner or ; echo: no
    # re-run of this check.
    for case in ("otherpipe", "pipefail", "quoted", "argument", "runner", "echo"):
        lesson = found[(fmt, case)]["rye"]
        assert lesson["status"] == "unresolved", (fmt, case, lesson["status"])
        assert lesson["check"]["command"] == _check("rye"), (fmt, case)


def test_cited_steps_reopen_and_no_edit_argument_is_shown(seeded) -> None:
    cli, key = seeded["cli"], seeded["key"]
    text = json.dumps(seeded["raw"])
    for secret in ("old_string", "new_string", "n=0", "n=1", "Update File", "file_path"):
        assert secret not in text, secret
    for fmt in FORMATS:
        for case in ("overlap", "report", "twoedits", "pipe"):
            for lesson in seeded["lessons"][(fmt, case)].values():
                for step in lesson["steps"]:
                    if step["author"] == "tool_call":
                        assert "text" not in step and "span_ref" not in step
                    if "span_ref" not in step:
                        continue
                    shown = cli("show", step["span_ref"], "--project", key, "--run",
                                seeded["run"], "--lane", "local_only")
                    assert shown["verified"] and shown["text"] == step["text"], (fmt, case)
