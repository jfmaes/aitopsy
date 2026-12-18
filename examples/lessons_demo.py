"""Recover an observed fix from a local transcript with no model, no worker and no service.

Everything lives in a new temporary directory: two generated Claude Code sessions, the
state and the config. The demo plans a run, lists the lessons of the project through the
actual CLI, reopens the cited outcome with ``aitopsy show`` and prints a short summary.

* The first session fails a test, the assistant reports a change and the *same* test runs
  again and passes: a ``confirmed`` lesson with its problem, check, failure, change and
  outcome. The change is the assistant's own report, so the lesson also carries
  ``change_reported_only``: no edit result was observed.
* The second session fails, the assistant only *says* the tests pass: an ``unresolved``
  lesson that flags the unsupported claim.

Nothing from the transcripts is executed. Run it from a checkout with
``PYTHONPATH=src python3 -S examples/lessons_demo.py``.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any

from aitopsy.cli import run

CHECK = "pytest tests/test_prices.py"


def _session(home: Path, project: Path, sid: str, day: int, turns: list[tuple[str, Any]]) -> None:
    log = home / ".claude" / "projects" / "-shop" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"{sid}-{index}", "sessionId": sid, "cwd": str(project),
        "message": {"role": role, "content": content},
        "timestamp": f"2026-02-{day:02d}T09:{index:02d}:00Z",
    }) + "\n" for index, (role, content) in enumerate(turns)), encoding="utf-8")


def _check(call_id: str, output: str, *, failed: bool) -> list[tuple[str, Any]]:
    return [
        ("assistant", [{"type": "tool_use", "id": call_id, "name": "Bash",
                        "input": {"command": CHECK}}]),
        ("user", [{"type": "tool_result", "tool_use_id": call_id, "content": output,
                   "is_error": failed}]),
    ]


def demo(root: Path) -> dict[str, Any]:
    home, state, config = root / "home", root / "state", root / "config.toml"
    project = home / "shop"
    project.mkdir(parents=True)
    config.write_text('[inference]\nmode = "none"\n', encoding="utf-8")
    failure = ("ValueError: negative discount reached src/prices.py\n"
               "FAILED tests/test_prices.py::test_discount_floor")
    _session(home, project, "00000000-0000-4000-8000-00000000c001", 3, [
        ("user", "Find out why test_discount_floor fails in src/prices.py."),
        *_check("run-1", failure, failed=True),
        ("assistant", "I clamped the discount at zero before rounding in src/prices.py."),
        *_check("run-2", "12 passed in 0.84s", failed=False),
    ])
    _session(home, project, "00000000-0000-4000-8000-00000000c002", 4, [
        ("user", "The price export also fails, please check src/prices.py."),
        *_check("run-3", failure, failed=True),
        ("assistant", "All tests pass now."),
    ])

    def cli(*args: str) -> dict[str, Any]:
        out = io.StringIO()
        code = run(["--json", "--state-dir", str(state), "--config", str(config), *args],
                   out=out, err=io.StringIO())
        reply = json.loads(out.getvalue())
        if code:
            raise RuntimeError(f"{args[0]} failed: {reply['error']['message']}")
        return reply["data"]

    plan = cli("plan-run", "--root", str(home))
    (key,) = [p["project_key"] for p in cli("lessons", "--list-projects")["projects"]]
    found = cli("lessons", "discount", "--project", key)
    confirmed = [lesson for lesson in found["lessons"] if lesson["status"] == "confirmed"]
    if len(confirmed) != 1 or found["counts"]["unresolved"] != 1:
        raise RuntimeError("expected one confirmed and one unresolved lesson")
    lesson = confirmed[0]
    steps = {step["role"]: step for step in lesson["steps"]}
    reopened = cli("show", steps["outcome"]["span_ref"], "--project", key,
                   "--lane", "local_only")
    if not reopened["verified"] or reopened["text"] != steps["outcome"]["text"]:
        raise RuntimeError("the cited outcome did not reopen byte for byte")
    loss = cli("review-loss", "--run", plan["plan_id"], "--limit", "0")["counts"]
    return {
        "project_key": key,
        "lesson": {
            "status": lesson["status"], "check": lesson["check"].get("command"),
            "problem": steps["problem"]["text"], "failure": steps["failure"]["text"],
            "change": steps["change"]["text"], "outcome": steps["outcome"]["text"],
            "outcome_ref": steps["outcome"]["span_ref"], "reopened": reopened["verified"],
            "occurrences": lesson["occurrences"], "review_only": lesson["review_only"],
        },
        "other_outcomes": {k: found["counts"][k] for k in ("unresolved", "unsupported_claims")},
        "units_waiting_for_a_worker": loss["segments_pending"],
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="aitopsy-lessons-demo-") as directory:
        print(json.dumps(demo(Path(directory)), indent=2))
