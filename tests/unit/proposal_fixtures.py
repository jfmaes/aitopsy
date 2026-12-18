"""Generated sessions and a real-CLI driver for proposal, skill and withdrawal tests.

Test helpers only. :func:`isolate` points every home, profile, XDG and app-data location at
fresh directories under the test's ``tmp_path`` (``HOME`` alone does not isolate Windows
on WSL), clears ``AITOPSY_*`` overrides and runs from a synthetic working directory; every
CLI call names its own ``--state-dir`` and ``--config``, and every ``plan-run`` an explicit
synthetic ``--root``. The pull worker answers with exact quotes of the unit's typed turn.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing, redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import run as cli_run
from aitopsy.pipeline.prompts import parse_data_block

CHECK = "pytest tests/test_catalog.py"
WORKFLOW = ("Validate the schema in src/catalog.py and run pytest tests/test_catalog.py "
            "after each change.")


def isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Synthetic HOME/profile/XDG/app-data dirs, no ``AITOPSY_*`` overrides, synthetic cwd."""
    for key in ("AITOPSY_STATE_DIR", "AITOPSY_CONFIG", "AITOPSY_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    env = {
        "HOME": "home", "USERPROFILE": "profile", "AITOPSY_WINDOWS_HOME": "profile",
        "XDG_CONFIG_HOME": "xdg/config", "XDG_STATE_HOME": "xdg/state",
        "XDG_DATA_HOME": "xdg/data", "XDG_CACHE_HOME": "xdg/cache",
        "APPDATA": "profile/AppData/Roaming", "LOCALAPPDATA": "profile/AppData/Local",
    }
    for key, rel in env.items():
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(key, str(tmp_path / rel))
    monkeypatch.setenv("USER", "fixture")
    monkeypatch.setenv("LOGNAME", "fixture")
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)
    return tmp_path


@dataclass(slots=True)
class Cli:
    """The real CLI with an isolated state dir and an explicit config file."""

    root: Path

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def board(self) -> Path:
        return self.state / "blackboard.sqlite"

    def raw(self, *argv: str) -> tuple[int, dict[str, Any]]:
        out = io.StringIO()
        full = ["--json", "--state-dir", str(self.state), "--config",
                str(self.root / "config.toml"), *argv]
        with redirect_stderr(io.StringIO()):
            code = cli_run(full, out=out)
        return code, json.loads(out.getvalue())

    def __call__(self, *argv: str) -> dict[str, Any]:
        code, payload = self.raw(*argv)
        assert code == 0, (argv, code, json.dumps(payload, default=str)[:1500])
        return payload["data"]

    def refused(self, *argv: str) -> dict[str, Any]:
        code, payload = self.raw(*argv)
        assert code != 0, (argv, json.dumps(payload, default=str)[:1500])
        return payload.get("error", {})

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with closing(sqlite3.connect(self.board.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, params).fetchall()


def make_cli(root: Path, *, mode: str = "work_pull", worker_lane: str = "local_only") -> Cli:
    sink = json.dumps(str(root / "knowledge.sqlite"))
    lane = f'\nworker_lane="{worker_lane}"' if mode == "work_pull" else ""
    (root / "config.toml").write_text(
        f'[inference]\nmode="{mode}"{lane}\n[sink]\nkind="sqlite"\ndestination={sink}\n'
        "[sink.options]\naccept_private=true\n", encoding="utf-8")
    return Cli(root)


Turn = tuple[str, Any]


def tool_round(call_id: str, command: str, result: str, *, error: bool | None) -> list[Turn]:
    """One typed tool call and its own typed result (Claude Code transport)."""
    part: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": result}
    if error is not None:
        part["is_error"] = error
    return [
        ("assistant", [{"type": "tool_use", "id": call_id, "name": "Bash",
                        "input": {"command": command}}]),
        ("user", [part]),
    ]


def workflow_turns(i: int, prompt: str = WORKFLOW, *, check: str = CHECK,
                   final: str = "pass", opener: bool = False) -> list[Turn]:
    """A typed request, a failing check, a change, the same check again, a closing note.

    ``opener`` starts the session with its own distinct exchange, so sessions share no
    leading turns (no fork lineage between them at all).
    """
    tail = {"pass": (f"{20 + i} passed in 1.23s", False),
            "fail": (f"FAILED tests/test_catalog.py::test_{i} - AssertionError", True)}[final]
    lead: list[Turn] = [("user", f"Morning {i}: we are on catalog ticket {100 + i} today."),
                        ("assistant", f"Ready for ticket {100 + i}.")] if opener else []
    return [
        *lead,
        ("user", prompt),
        *tool_round(f"run-{i}", check, f"ValueError: expected a normalized title in entry {i}",
                    error=True),
        ("assistant", f"I normalized entry {i} before validation in src/catalog.py."),
        *tool_round(f"again-{i}", check, tail[0], error=tail[1]),
        ("assistant", f"Finished reviewing the notes attached to issue {i}."),
    ]


def write_claude(home: Path, sid: str, cwd: Path, turns: Sequence[Turn], *, day: int,
                 uuids: Sequence[str] | None = None, stamps: Sequence[str] | None = None
                 ) -> Path:
    """One Claude Code JSONL session (``uuids``/``stamps`` override per-turn identity)."""
    cwd.mkdir(parents=True, exist_ok=True)
    log = home / ".claude" / "projects" / f"-{cwd.name}" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, (role, content) in enumerate(turns):
        rows.append({
            "type": role, "uuid": uuids[j] if uuids else f"{sid}-{j}", "sessionId": sid,
            "timestamp": stamps[j] if stamps else f"2026-03-{day:02d}T12:{j:02d}:00Z",
            "cwd": str(cwd), "message": {"role": role, "content": content},
        })
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return log


Candidates = Callable[[dict[str, Any]], list[dict[str, Any]]]


def quoting(sentence: str, kind: str = "workflow", *, bucket: str = "general_dev",
            anchors: Sequence[str] = ("src/catalog.py", "tests/test_catalog.py", "pytest"),
            ) -> Candidates:
    """A mapper that quotes ``sentence`` verbatim wherever a unit contains it."""
    def answer(unit: dict[str, Any]) -> list[dict[str, Any]]:
        if not any(sentence in str(r["text"]) for r in unit["turns"]):
            return []
        return [{"kind": kind, "claim": sentence, "quote": sentence, "bucket": bucket,
                 "anchors": list(anchors)}]
    return answer


workflow_candidates = quoting(WORKFLOW)


def _fallback(unit: dict[str, Any]) -> list[dict[str, Any]]:
    """A SIGNAL unit needs a candidate: quote its first typed turn as a plain note."""
    typed = next((r["text"] for r in unit["turns"] if str(r["text"]).strip()), "")
    return [{"kind": "knowledge_doc", "claim": typed, "quote": typed,
             "bucket": "general_dev", "anchors": ["catalog"]}] if typed else []


def drain(cli: Cli, candidates: Candidates, *, bucket: str = "general_dev") -> int:
    """Answer every pack: one episode per unit plus ``candidates(unit)``."""
    for packs in range(50):
        lease = cli("work", "claim", "--worker", "fixture-worker")["lease"]
        if not lease:
            return packs
        replies = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            found = candidates(unit) or _fallback(unit)
            replies.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "Review catalog", "outcome": "resolved",
                              "bucket": bucket}],
                "candidates": found,
            })
        answer = cli.root / f"answer-{packs}.json"
        answer.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                      "dispositions": replies}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(answer))["accepted"]
    raise AssertionError("the pull queue never drained")


def full_run(cli: Cli, home: Path, candidates: Candidates = workflow_candidates,
             *, bucket: str = "general_dev") -> dict[str, Any]:
    """``plan-run --root <synthetic home>`` -> pull worker -> ``run`` -> ``sync``."""
    plan = cli("plan-run", "--root", str(home))
    drain(cli, candidates, bucket=bucket)
    result = cli("run", "--plan", plan["plan_id"])
    assert result["status"] == "COMPLETED", str(result)[:1500]
    cli("sync")
    return result


def tree(path: Path) -> dict[str, bytes]:
    """Every file below ``path`` with its bytes (to prove a preview wrote nothing)."""
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*"))
            if p.is_file()}


__all__ = [
    "CHECK",
    "WORKFLOW",
    "Cli",
    "drain",
    "full_run",
    "isolate",
    "make_cli",
    "quoting",
    "tool_round",
    "tree",
    "workflow_candidates",
    "workflow_turns",
    "write_claude",
]
