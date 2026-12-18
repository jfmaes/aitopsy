"""Synthetic notes of several kinds and buckets for the ``search --browse`` tests (helpers only).

Every session, state directory and config lives under the test's temporary directory. A
deterministic ``map.v1`` worker answers each unit with its own typed sentence as the claim
and the quote, with the kind and bucket the test assigned to that sentence. Two runs
(``older`` and ``newer``) give the browse order something to prove.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pull_session_fixtures import Cli, write_session

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block


@dataclass(frozen=True, slots=True)
class Note:
    kind: str  # the Map candidate kind (``preference`` is compiled as ``memory_map``)
    bucket: str
    slug: str
    text: str

    @property
    def compiled(self) -> str:
        return {"preference": "memory_map"}.get(self.kind, self.kind)


OLDER = (
    Note("knowledge_doc", "general_dev", "importer",
         "The invoice importer in src/importer.py uses a timeout of 75 seconds."),
    Note("skill", "general_dev", "rounding",
         "For reliable rounding in src/rounding.py preserve the original decimal scale "
         "before arithmetic."),
    Note("workflow", "infra_ops", "warehouse",
         "Run src/warehouse.py before exporting daily reports and then verify the archive "
         "contents."),
    Note("rule", "general_dev", "balance",
         "Always run the balance checks in src/balance.py before publishing a "
         "reconciliation."),
    Note("memory_map", "general_dev", "calendar",
         "The ledger calendar in src/calendar.py defines all invoice periods for "
         "subscribers."),
)
NEWER = (
    Note("preference", "general_dev", "render",
         "I prefer plain tables in src/render.py for the quarterly report."),
    Note("prompt_template", "general_dev", "digest",
         "Use the digest prompt template in src/digest.py to summarize each customer issue."),
    Note("knowledge_doc", "infra_ops", "journal",
         "Keep the journal file in src/journal.py open until the transaction has committed."),
    Note("knowledge_doc", "work_confidential", "payroll",  # private by its bucket floor
         "The payroll export in src/payroll.py rounds amounts to whole cents."),
)
NOTES = OLDER + NEWER
PRIVATE = frozenset({"payroll"})
BY_TEXT = {note.text: note for note in NOTES}


def answer(pack: dict[str, Any], spec: dict[str, Note] | None = None) -> dict[str, Any]:
    """``map.v1`` answer quoting each unit's first typed turn with its assigned kind/bucket."""
    spec = spec or BY_TEXT
    dispositions = []
    for unit in parse_data_block(pack["messages"][1]["content"])["units"]:
        turn = unit["tail_challenge"]["turn"]
        tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
        typed = next(r["text"] for r in unit["turns"] if r["turn"] == unit["turn_start"])
        note = spec[typed]
        dispositions.append({
            "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "record the module setting", "outcome": "resolved"}],
            "candidates": [{"kind": note.kind, "claim": typed, "quote": typed,
                            "anchors": [f"src/{note.slug}.py"], "bucket": note.bucket}],
        })
    return {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": dispositions}


def finish(cli: Cli, plan: str, work: Path, spec: dict[str, Note] | None = None
           ) -> dict[str, Any]:
    """Claim and answer every pack of ``plan``, then finalize the run."""
    work.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        n = 0
        while True:
            pack_file = work / f"{attempt}-{n}.json"
            lease = cli("work", "claim", "--run", plan, "--worker", "browse-worker",
                        "--out", str(pack_file))["lease"]
            if lease is None:
                break
            result = work / f"{attempt}-{n}.result.json"
            result.write_text(json.dumps(answer(json.loads(pack_file.read_text("utf-8")),
                                                spec)), encoding="utf-8")
            assert cli("work", "submit", lease["lease_id"], str(result)).get("accepted", True)
            n += 1
        outcome = cli("run", "--plan", plan)
        if outcome["status"] != "AWAITING_WORKERS":
            return outcome
    raise AssertionError(f"run {plan} still awaits workers")


def config_text(store: str) -> str:
    text = ('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n')
    if store == "sqlite":  # the default path under the state directory, private allowed
        text += '[sink]\nkind = "sqlite"\n[sink.options]\naccept_private = true\n'
    return text


def ingest(cli: Cli, root: Path, label: str, notes: tuple[Note, ...], first: int,
           workspace: Path, *, sync: bool = True) -> str:
    """One run over one new session per note; returns the run id."""
    home = root / f"home-{label}"
    for n, note in enumerate(notes, first):
        write_session(home, n, workspace, note.text, "Noted.")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    spec = {**BY_TEXT, **{note.text: note for note in notes}}
    assert finish(cli, plan, root / f"work-{label}", spec)["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    if sync:
        assert cli("sync")["ok"]
    return plan


def build(root: Path, store: str) -> dict[str, Any]:
    """A real board with an older and a newer run, synced to ``store``."""
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text(config_text(store), encoding="utf-8")
    cli = Cli(root / "state", config)
    workspace = root / "alpha"
    older = ingest(cli, root, "older", OLDER, 1, workspace)
    newer = ingest(cli, root, "newer", NEWER, len(OLDER) + 1, workspace)
    meta = {"store": store, "key": project_key_for_path(str(workspace)),
            "runs": [older, newer]}
    (root / "fixture.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def copy(env: Path, target: Path) -> Path:
    """A private copy of an environment (its stores live under the state directory)."""
    shutil.copytree(env, target)
    return target


def fingerprint(root: Path) -> dict[str, str]:
    """Digests of every database, note and index under the state directory."""
    state = root / "state"
    return {p.relative_to(state).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(state.rglob("*"))
            if p.is_file() and p.suffix in (".sqlite", ".md", ".json")}


__all__ = ["BY_TEXT", "NEWER", "NOTES", "OLDER", "PRIVATE", "Note", "answer", "build",
           "config_text", "copy", "fingerprint", "finish", "ingest"]
