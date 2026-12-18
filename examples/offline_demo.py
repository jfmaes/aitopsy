"""Run a synthetic, fully local extraction through the actual CLI and Markdown sink."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any

from aitopsy.cli import run
from aitopsy.pipeline.prompts import parse_data_block

QUOTE = "Keep the cache in src/cache.py bounded to 128 entries per process."


def demo(root: Path) -> dict[str, Any]:
    """Everything, including the input session, lives under a new temporary directory."""
    home, state, config = root / "home", root / "state", root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    project = home / "example"
    project.mkdir(parents=True)
    sid = "00000000-0000-4000-8000-000000000001"
    log = home / ".claude" / "projects" / "-example" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    messages = [("user", QUOTE), ("assistant", "I will use a bounded cache in src/cache.py.")]
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"example-{index}", "sessionId": sid, "cwd": str(project),
        "message": {"role": role, "content": content},
        "timestamp": f"2026-01-02T10:0{index}:00Z",
    }) + "\n" for index, (role, content) in enumerate(messages)), encoding="utf-8")

    def cli(*args: str) -> dict[str, Any]:
        out = io.StringIO()
        code = run(["--json", "--state-dir", str(state), "--config", str(config), *args], out=out)
        reply = json.loads(out.getvalue())
        if code:
            raise RuntimeError(f"{args[0]} failed: {reply['error']['message']}")
        return reply["data"]

    plan = cli("plan-run", "--root", str(home))
    lease = cli("work", "claim", "--worker", "synthetic-demo")["lease"]
    if not lease:
        raise RuntimeError("no synthetic session discovered")
    unit, = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(row["text"] for row in unit["turns"] if row["turn"] == turn)
    # This one known answer takes the place of an inference provider.
    response = {
        "schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
            "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "bound the cache", "outcome": "resolved"}],
            "candidates": [{"kind": "knowledge_doc", "claim": QUOTE, "quote": QUOTE,
                            "anchors": ["src/cache.py"], "bucket": "general_dev"}],
        }],
    }
    submission = root / "submission.json"
    submission.write_text(json.dumps(response), encoding="utf-8")
    cli("work", "submit", lease["lease_id"], str(submission))
    result = cli("run", "--plan", plan["plan_id"])
    checks = cli("verify", "--level", "all")
    synced = cli("sync")
    replay = cli("replay", "--verify")
    documents = list((state / "vault").rglob("*.md"))
    if (result["status"] != "COMPLETED" or not checks["ok"] or not replay["ok"]
            or not synced["ok"] or len(documents) != 1
            or QUOTE not in documents[0].read_text(encoding="utf-8")):
        raise RuntimeError("expected one verified Markdown document")
    return {"claim": QUOTE, "documents": len(documents), "checks": len(checks["invariants"]),
            "unaccounted": checks["accounting"]["UNACCOUNTED"], "replayed": replay["ok"]}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="aitopsy-demo-") as directory:
        print(json.dumps(demo(Path(directory)), indent=2))
