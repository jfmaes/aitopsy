"""Golden: ``aitopsy show SPAN --run RUN --project KEY`` reopens a frozen version, read-only.

After the session is edited in place, the old citation no longer opens live, but the run
that froze it still proves it -- bound to that exact run, version, project, lane and digest.
The reader fails closed on reasoning, hidden or meta turns, tool commands, multi-turn tool
output, a missing or corrupt pin, a run that never froze the conversation, an unknown run,
a suppressed range (also a current turn holding the same text), a restricted workspace and
a lane that is stricter today; the single visible tool result an operator could already
open stays openable, exactly as for live evidence. Nothing it reads is written.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd

from aitopsy.commands._common import update_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.provenance import project_key_for_path

SESSION = "ffffffff-0000-4000-8000-00000000f006"
FIRST = ("Please fix the loader in src/demo/config.py, load_config moved out of demo.settings "
         "and imports break")
EDITED = "Please fix the importer in src/demo/settings.py, the module layout changed again"


def _rows(cwd: Path, first: str, prefix: str | None = None) -> list[dict[str, Any]]:
    bodies: list[tuple[str, Any, dict[str, Any]]] = [("user", prefix, {})] if prefix else []
    bodies += [
        ("user", first, {}),
        ("assistant", [{"type": "thinking", "thinking": "Check demo.settings before editing."},
                       {"type": "text", "text": "I will run the tests first to see it fail."}],
         {}),
        ("assistant", [{"type": "tool_use", "id": "toolu_01", "name": "Bash",
                        "input": {"command": "uv run pytest -q"}}], {}),
        ("user", [{"type": "tool_result", "tool_use_id": "toolu_01", "is_error": True,
                   "content": "ImportError: cannot import name load_config from demo.settings"}],
         {}),
        ("user", "internal reminder: keep this out of transcripts",
         {"isVisuallyHiddenFromConversation": True}),
        ("assistant", "I updated the imports in src/demo/config.py so load_config resolves "
                      "again.", {}),
    ]
    out = []
    for i, (role, content, extra) in enumerate(bodies):
        out.append({"type": role, "uuid": f"frozen-{i}", "sessionId": SESSION,
                    "timestamp": f"2026-01-02T10:{i:02d}:00Z", "cwd": str(cwd),
                    "message": {"role": role, "content": content}, **extra})
    return out


def _write(home: Path, cwd: Path, first: str, prefix: str | None = None) -> Path:
    path = home / ".claude" / "projects" / "-work-zephyr" / f"{SESSION}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in _rows(cwd, first, prefix)),
                    encoding="utf-8")
    return path


def _turns(cli: gd.Cli) -> dict[int, tuple[str, str, str]]:
    proj = sqlite3.connect(f"file:{cli.state_dir / 'projection.sqlite'}?mode=ro", uri=True)
    try:
        return {int(i): (str(r), str(a), str(k)) for i, r, a, k in proj.execute(
            "SELECT turn_index, span_ref, author_kind, message_kind FROM projection_turns "
            "ORDER BY turn_index")}
    finally:
        proj.close()


def _hashes(cli: gd.Cli) -> list[str]:
    return [hashlib.sha256((cli.state_dir / n).read_bytes()).hexdigest()
            for n in ("blackboard.sqlite", "projection.sqlite")]


def _setup(tmp_path: Path) -> tuple[gd.Cli, Path, Path, str, dict[str, Any]]:
    home, cwd = tmp_path / "home", tmp_path / "ws" / "zephyrwork"
    cwd.mkdir(parents=True)
    _write(home, cwd, FIRST)
    cli = gd.pull_cli(tmp_path)
    _plan, run = gd.mode_a(cli, home)
    assert run["status"] == "COMPLETED"
    key = project_key_for_path(str(cwd))
    assert key is not None
    return cli, home, cwd, key, run


def test_frozen_reader_matches_live_visibility_and_survives_an_edit(tmp_path: Path) -> None:
    cli, home, cwd, key, run = _setup(tmp_path)
    turns = _turns(cli)
    assert [a for _r, a, _k in turns.values()] == [
        "human_typed", "assistant", "assistant", "tool_call", "tool_result",
        "harness_injected", "assistant"]
    live = {i: cli.raw("show", ref, "--project", key)[0] for i, (ref, _a, _k) in turns.items()}
    frozen = {i: cli.raw("show", ref, "--project", key, "--run", run["run_id"])[0]
              for i, (ref, _a, _k) in turns.items()}
    assert frozen == live  # one visibility rule, live or frozen
    assert {i for i, code in frozen.items() if code == 0} == {0, 2, 4, 6}
    assert {frozen[i] for i in (1, 3, 5)} == {6}  # reasoning, a command, hidden meta
    out = cli("show", turns[4][0], "--project", key, "--run", run["run_id"])
    assert out["author_kinds"] == ["tool_result"] and "ImportError" in out["text"]

    _write(home, cwd, EDITED)  # the same session, edited in place
    later = cli("plan-run", "--root", str(home))["plan_id"]
    old = turns[0][0]
    assert cli.raw("show", old, "--project", key)[0] == 4  # current text changed
    before = _hashes(cli)
    shown = cli("show", old, "--project", key, "--run", run["run_id"], "--lane", "local_only")
    assert shown["verified"] and shown["text"] == FIRST and shown["evidence"] == "pinned"
    assert shown["run_id"] == run["run_id"] and shown["project_source"] == "explicit"
    code, payload = cli.raw("show", old, "--project", key, "--run", later)
    assert code == 4 and "text" not in json.dumps(payload.get("error", {}).get("details", {}))
    assert cli.raw("show", old, "--project", key, "--run", "run_missing")[0] == 2
    assert cli.raw("show", old, "--run", run["run_id"])[0] == 2  # --project is required
    assert cli.raw("show", old, "--project", "other-12345678", "--run", run["run_id"])[0] == 6
    assert cli.raw("show", "canonical:doc@abcdef12", "--run", run["run_id"],
                   "--project", key)[0] == 2
    first = SpanRef.parse(old)
    conv = first.conv_id
    wide = SpanRef(conv, 0, 1, 0, first.char_end, first.digest)  # turn 1 is reasoning
    assert cli.raw("show", wide.format(), "--project", key, "--run", run["run_id"])[0] == 6
    assert _hashes(cli) == before

    cli("suppress", "--evidence", f"{conv}:6-6", "--reason", "OPERATOR_RETRACT")
    assert cli.raw("show", turns[6][0], "--project", key, "--run", run["run_id"])[0] == 6
    assert cli("show", old, "--project", key, "--run", run["run_id"])["verified"]
    update_config(cli.config, {"privacy": {"restricted_terms": ["zephyrwork"]}})
    assert cli.raw("show", old, "--project", key, "--run", run["run_id"])[0] == 6


def test_a_stricter_lane_today_and_broken_pins_fail_closed(tmp_path: Path) -> None:
    cli, home, _cwd, key, run = _setup(tmp_path)
    old = _turns(cli)[0][0]
    update_config(cli.config, {"privacy": {"default_lane": "private"},
                               "inference": {"worker_lane": "private"}})
    cli("plan-run", "--root", str(home))  # re-ingested under the stricter policy
    assert cli("show", old, "--project", key, "--run", run["run_id"])["privacy_lane"] == "private"
    assert cli.raw("show", old, "--project", key, "--run", run["run_id"],
                   "--lane", "local_only")[0] == 6
    board = sqlite3.connect(f"file:{cli.state_dir / 'blackboard.sqlite'}?mode=ro", uri=True)
    (pin,) = board.execute("SELECT pin_hash FROM run_evidence_pins WHERE run_id = ?",
                           (run["run_id"],)).fetchone()
    board.close()
    proj = sqlite3.connect(cli.state_dir / "projection.sqlite")
    proj.execute("UPDATE projection_evidence_turns SET turn_json = replace(turn_json, "
                 "'load_config', 'load_secret') WHERE pin_hash = ?", (pin,))
    proj.commit()
    assert cli.raw("show", old, "--project", key, "--run", run["run_id"])[0] == 4
    proj.execute("DELETE FROM projection_evidence_turns WHERE pin_hash = ?", (pin,))
    proj.execute("DELETE FROM projection_evidence_versions WHERE pin_hash = ?", (pin,))
    proj.commit()
    proj.close()
    assert cli.raw("show", old, "--project", key, "--run", run["run_id"])[0] == 4


def test_a_current_suppression_of_the_same_text_withdraws_its_frozen_turn(
    tmp_path: Path,
) -> None:
    cli, home, cwd, key, run = _setup(tmp_path)
    frozen = _turns(cli)
    _write(home, cwd, FIRST, prefix="Before anything else, note the CI runner is busy today.")
    cli("plan-run", "--root", str(home))  # every turn moved one position down
    current = _turns(cli)
    assert current[7][0].split("#", 1)[1] == frozen[6][0].split("#", 1)[1]  # same text
    conv = SpanRef.parse(frozen[6][0]).conv_id
    assert cli("show", frozen[6][0], "--project", key, "--run", run["run_id"])["verified"]
    cli("suppress", "--evidence", f"{conv}:7-7", "--reason", "OPERATOR_RETRACT")
    code, _payload = cli.raw("show", frozen[6][0], "--project", key, "--run", run["run_id"])
    assert code == 6  # the frozen turn 6 is not in 7-7, but it holds the withdrawn text
    assert cli("show", frozen[0][0], "--project", key, "--run", run["run_id"])["verified"]
