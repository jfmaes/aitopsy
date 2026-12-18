"""Synthetic sessions, a real-CLI driver and a deterministic ``map.v1`` pull worker.

Test helpers only: every session, state directory and config lives under the test's
temporary directory; the worker answers with the exact typed sentence it was given.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from contextlib import redirect_stderr
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.cli import run as cli_run
from aitopsy.pipeline.prompts import parse_data_block


def write_session(home: Path, n: int, workspace: Path, user: str, assistant: str) -> Path:
    """One Claude-Code-style JSONL session under ``home`` for ``workspace``."""
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = home / ".claude" / "projects" / f"-ws-{n}" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [("user", user), ("assistant", assistant)]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-02-{n:02d}T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")
    return log


Bucket = str | Callable[[str], str]


def answer_pack(pack: dict[str, Any], *, bucket: Bucket = "general_dev") -> dict[str, Any]:
    """``map.v1`` answer quoting each unit's first typed turn verbatim (no inference).

    ``bucket`` is a bucket name, or a function of the quoted sentence returning one.
    """
    units = parse_data_block(pack["messages"][1]["content"])["units"]
    dispositions = []
    for unit in units:
        turn = unit["tail_challenge"]["turn"]
        tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
        typed = next(r["text"] for r in unit["turns"] if r["turn"] == unit["turn_start"])
        anchor = next((w.strip(".,") for w in typed.split() if w.startswith("src/")), "src")
        dispositions.append({
            "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "record the module setting", "outcome": "resolved"}],
            "candidates": [{"kind": "knowledge_doc", "claim": typed, "quote": typed,
                            "anchors": [anchor],
                            "bucket": bucket(typed) if callable(bucket) else bucket}],
        })
    return {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": dispositions}


@dataclass(slots=True)
class Cli:
    """The real CLI spine with an isolated state dir (and optional explicit config)."""

    state_dir: Path
    config: Path | None = None
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def raw(self, *argv: str) -> tuple[int, dict[str, Any]]:
        out = io.StringIO()
        full = ["--json", "--state-dir", str(self.state_dir)]
        if self.config is not None:
            full += ["--config", str(self.config)]
        self.calls.append(tuple(argv))
        with redirect_stderr(io.StringIO()):
            code = cli_run([*full, *argv], out=out)
        return code, json.loads(out.getvalue())

    def __call__(self, *argv: str) -> dict[str, Any]:
        code, payload = self.raw(*argv)
        assert code == 0, (argv, code, json.dumps(payload, default=str)[:2000])
        return payload["data"]


def drain(cli: Cli, run_id: str, work_dir: Path, *, bucket: Bucket = "general_dev") -> int:
    """Claim and submit every pack of ``run_id`` with one fresh pack file each."""
    work_dir.mkdir(parents=True, exist_ok=True)
    submitted = 0
    while True:
        pack_file = work_dir / f"{submitted}.json"
        lease = cli("work", "claim", "--run", run_id, "--worker", "test-worker",
                    "--out", str(pack_file))["lease"]
        if lease is None:
            return submitted
        pack = json.loads(pack_file.read_text(encoding="utf-8"))
        result = work_dir / f"{submitted}.result.json"
        result.write_text(json.dumps(answer_pack(pack, bucket=bucket)), encoding="utf-8")
        reply = cli("work", "submit", lease["lease_id"], str(result))
        assert reply.get("accepted", True), reply
        submitted += 1


def finish(cli: Cli, run_id: str, work_dir: Path, *, bucket: Bucket = "general_dev") -> dict:
    """Finalize a pull run: drain, ``run --plan`` until it is no longer awaiting workers."""
    for _ in range(4):
        drain(cli, run_id, work_dir, bucket=bucket)
        result = cli("run", "--plan", run_id)
        if result["status"] != "AWAITING_WORKERS":
            return result
    raise AssertionError(f"run {run_id} still awaits workers")


__all__ = ["Cli", "answer_pack", "drain", "finish", "write_session"]
