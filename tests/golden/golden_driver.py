"""Real-CLI driver plus honest/adversarial pull worker for the golden suite."""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Sequence
from contextlib import redirect_stderr
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.cli import run as cli_run
from aitopsy.commands._common import update_config
from aitopsy.pipeline import first_words, parse_data_block, top_terms
from aitopsy.pipeline.triage import UnitView


# -- CLI driver -----------------------------------------------------------------------
@dataclass(slots=True)
class Cli:
    """Drives the real ``aitopsy`` CLI spine with an isolated state dir and config."""

    state_dir: Path
    config: Path
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.config.parent.mkdir(parents=True, exist_ok=True)
        if not self.config.exists():
            self.config.write_text("", encoding="utf-8")

    def raw(self, *argv: str) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        full = [*argv, "--json", "--state-dir", str(self.state_dir), "--config", str(self.config)]
        self.calls.append(tuple(argv))
        with redirect_stderr(err):
            code = cli_run(full, out=out, err=err)
        return code, json.loads(out.getvalue())

    def __call__(self, *argv: str, expect: int = 0) -> dict[str, Any]:
        code, payload = self.raw(*argv)
        assert code == expect, (argv, code, json.dumps(payload, default=str)[:3000])
        return payload.get("data", payload) if expect == 0 else payload

    def write_json(self, name: str, data: Any) -> str:
        path = self.state_dir.parent / "submissions" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)


# Local subscription pull workers: Mythos C1 blocks a default cloud-lane worker while
# ``privacy.allow_cloud_egress = false``, so hermetic pull-queue runs opt into local_only.
LOCAL_PULL = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}


def pull_cli(tmp_path: Path, **sections: dict[str, Any]) -> Cli:
    """A ``work_pull`` CLI whose workers are local-only (plus any extra config sections)."""
    cli = Cli(tmp_path / "state", tmp_path / "config.toml")
    update_config(cli.config, {**LOCAL_PULL, **sections})
    return cli


# -- honest / adversarial pull worker -------------------------------------------------
@dataclass(frozen=True, slots=True)
class Recipe:
    needle: str
    kind: str
    claim: str
    anchor: str
    correction: str | None = None
    lane: str | None = None  # Tier-1 ``recommended_lane`` (C9)
    bucket: str | None = None  # Tier-1 sensitivity bucket (C9)


RECIPES = (
    Recipe("load_config moved", "knowledge_doc",
           "`load_config` moved out of demo.settings; fix imports in src/demo/config.py",
           "load_config"),
    Recipe("--maxfail=1 before saying", "rule",
           "Always run `uv run pytest -q --maxfail=1` before saying the loader is fixed",
           "--maxfail=1", correction="user had to repeat the maxfail rule"),
    Recipe("Authorization:", "knowledge_doc",
           "Send the `Authorization` bearer header and export `DATABASE_URL` before `make deploy`",
           "DATABASE_URL"),
    Recipe("Deploy fails with 401", "knowledge_doc",
           "`make deploy` 401 errors trace back to the `GH_TOKEN` and `DATABASE_URL` settings",
           "GH_TOKEN"),
    Recipe("added retry_with_backoff", "knowledge_doc",
           "`retry_with_backoff` lives in src/net/fetch.py with three attempts",
           "retry_with_backoff"),
)


def quote_window(text: str, needle: str, size: int = 14) -> str:
    words = text.split()
    if len(words) <= 20:
        return text
    first = needle.split()[0]
    idx = next((i for i, w in enumerate(words) if first in w), 0)
    start = max(0, min(idx, len(words) - size))
    return " ".join(words[start : start + size])


def unit_disposition(unit: dict[str, Any], *, lazy: bool = False,
                     recipes: Sequence[Recipe] = RECIPES) -> dict[str, Any]:
    texts = {t["turn"]: t["text"] for t in unit["turns"]}
    turn = unit["tail_challenge"]["turn"]
    disp: dict[str, Any] = {
        "unit": unit["unit"],
        "tail_receipt": {"turn": turn, "first_words": first_words(texts[turn])} if turn >= 0
        else {},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "work on the request", "outcome": "resolved"}],
    }
    cands = []
    for recipe in recipes:
        hit = next((t for t in sorted(texts) if recipe.needle in texts[t]), None)
        if hit is None or (lazy and recipe.kind == "rule"):
            continue
        cand = {"kind": recipe.kind, "claim": recipe.claim, "anchors": [recipe.anchor],
                "quote": quote_window(texts[hit], recipe.needle),
                "span_ref": "x:0-0#0-1@00000000"}
        if recipe.correction:
            cand["correction"] = recipe.correction
        if recipe.lane:
            cand["recommended_lane"] = recipe.lane
        if recipe.bucket:
            cand["bucket"] = recipe.bucket
        cands.append(cand)
    if cands:
        return {**disp, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "candidates": cands}
    live = [t for t in unit["turns"] if t.get("quotable", True)] or unit["turns"]
    rows = tuple((t["turn"], t["author"], t["text"]) for t in live)
    view = UnitView(unit["conv_id"], unit["segment_idx"], unit["turn_start"],
                    unit["turn_end"] + 1, rows)
    return {**disp, "state": "MAPPED_NO_SIGNAL", "knowledge_verdict": "NO_SIGNAL",
            "gist_terms": top_terms(view, 3)}


def submission_for(lease: dict[str, Any], *, lazy: bool = False,
                   recipes: Sequence[Recipe] = RECIPES) -> dict[str, Any]:
    data = parse_data_block(lease["messages"][1]["content"])
    return {"schema": "map.v1", "pack_id": lease["pack_id"],
            "dispositions": [unit_disposition(u, lazy=lazy, recipes=recipes)
                             for u in data["units"]]}


def drain_queue(cli: Cli, *, worker: str = "golden-worker", limit: int = 50,
                recipes: Sequence[Recipe] = RECIPES) -> list[dict]:
    """Claim + honestly submit every pack until the pull queue is empty."""
    results = []
    for n in range(limit):
        claim = cli("work", "claim", "--worker", worker)
        lease = claim["lease"]
        if lease is None:
            return results
        sub = cli.write_json(f"{worker}-{n}.json", submission_for(lease, recipes=recipes))
        results.append(cli("work", "submit", lease["lease_id"], sub))
    raise AssertionError("pull queue did not drain")


def sqlite_text_dump(path: Path, tables: Sequence[str] | None = None) -> str:
    """Every text/blob cell of every (or selected) table, for canary leak scans."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        names = tables or [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")]
        chunks = []
        for name in names:
            for row in conn.execute(f'SELECT * FROM "{name}"'):
                for cell in row:
                    if isinstance(cell, bytes):
                        chunks.append(cell.decode("utf-8", errors="replace"))
                    elif cell is not None:
                        chunks.append(str(cell))
        return "\n".join(chunks)
    finally:
        conn.close()


def finish_run(cli: Cli, plan_id: str, *, resume: bool = False,
               recipes: Sequence[Recipe] = RECIPES) -> dict[str, Any]:
    """``run --plan`` until it leaves AWAITING_WORKERS, draining audit-requeued work."""
    for _ in range(4):
        out = cli("run", "--plan", plan_id, *(("--resume",) if resume else ()))
        if out["status"] != "AWAITING_WORKERS":
            return out
        drain_queue(cli, worker="golden-requeue", recipes=recipes)
    raise AssertionError("run never completed")


def mode_a(cli: Cli, *roots: Path, recipes: Sequence[Recipe] = RECIPES
           ) -> tuple[dict[str, Any], dict[str, Any]]:
    """``plan-run`` -> drain the pull queue -> ``run --plan``; returns (plan, run)."""
    plan = cli("plan-run", *(a for r in roots for a in ("--root", str(r))))
    drain_queue(cli, recipes=recipes)
    return plan, finish_run(cli, plan["plan_id"], recipes=recipes)
