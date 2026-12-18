"""Generated sessions, exports and a fixture Map worker for the ``review-signals`` tests.

Test helpers only: fictional content, every location under the test's ``tmp_path``. Claude
Code sessions are bound to a workspace through ``cwd``; Antigravity transcripts written
without ``cwd`` carry no project at all; ChatGPT exports are imported archives. The fixture
worker answers a run's leases with verbatim quotes only, so every candidate it submits
passes the real validators.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block

CORRECTION = "No, use 45 seconds for the invoice timeout in src/ledger.py instead of 20 seconds."
DECISION = "We decided to use one invoice export per day in src/ledger.py."
FAILURE = "The invoice tests failed because an empty row reached src/ledger.py."
QUESTION = "How should an invoice be sorted in src/ledger.py?"
PERSONAL = "I worked at Brightquill on the invoice import for src/ledger.py."
REASONING = "HIDDEN_SIGNAL_CANARY invoice private reasoning."
FILLER = "ordinary cache maintenance. "
TAIL = " preparing test output."

Turn = tuple[str, Any]  # (role, content): content is text or a Claude Code block list


def long_turn(sentence: str, before: int = 400, after: int = 514) -> str:
    """``sentence`` deep inside a long message (far past any rendered slice)."""
    return FILLER * before + sentence + TAIL * after


def claude(home: Path, n: int, turns: Sequence[Turn], workspace: Path | None,
           *, day: int = 1) -> Path:
    """One Claude Code session ``n`` (``workspace`` binds it to that project)."""
    sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-signal-fixture/{n}"))
    rows = []
    for k, (role, content) in enumerate(turns):
        row: dict[str, Any] = {"type": role, "sessionId": sid, "uuid": f"{sid}-{k}",
                               "message": {"role": role, "content": content},
                               "timestamp": f"2026-04-{day:02d}T10:{k:02d}:00Z"}
        if workspace is not None:
            row["cwd"] = str(workspace)
        rows.append(row)
    path = home / ".claude" / "projects" / f"-session-{n}" / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def antigravity(home: Path, n: int, records: Sequence[tuple[str, str]],
                workspace: Path | None = None) -> Path:
    """One Antigravity transcript; without ``workspace`` it records no project."""
    sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"aitopsy-signal-antigravity/{n}"))
    logs = home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (kind, text) in enumerate(records):
        row: dict[str, Any] = {"step_index": k, "ts": f"2026-04-{5 + n:02d}T11:{k:02d}:00Z",
                               "type": kind}
        row["text" if kind == "USER_INPUT" else "content"] = text
        if workspace is not None:
            row["cwd"] = str(workspace)
        rows.append(row)
    for name in ("transcript.jsonl", "transcript_full.jsonl"):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return logs


def chatgpt_export(path: Path, conversations: Iterable[tuple[str, Sequence[Turn]]]) -> Path:
    """A ChatGPT ``conversations.json`` archive: one linear thread per (title, turns)."""
    items = []
    for num, (title, turns) in enumerate(conversations, 1):
        mapping: dict[str, Any] = {"p0": {"id": "p0", "parent": None, "children": ["p1"],
                                          "message": None}}
        for k, (role, text) in enumerate(turns, 1):
            mapping[f"p{k}"] = {
                "id": f"p{k}", "parent": f"p{k - 1}",
                "children": [f"p{k + 1}"] if k < len(turns) else [],
                "message": {"author": {"role": role}, "create_time": float(num * 100 + k),
                            "content": {"content_type": "text", "parts": [text]}},
            }
        items.append({"id": f"signal-export-{num}", "title": title, "mapping": mapping,
                      "current_node": f"p{len(turns)}", "create_time": float(num * 100)})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("conversations.json", json.dumps(items))
    return path


class Profile:
    """One synthetic profile: sessions under ``home``, a workspace and the real CLI."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
                 mode: str = "none", worker_lane: str = "local_only",
                 privacy: str = "") -> None:
        self.tmp = tmp_path
        self.root = isolate(monkeypatch, tmp_path)
        self.cli: Cli = make_cli(self.root, mode=mode, worker_lane=worker_lane)
        if privacy:
            config = self.root / "config.toml"
            config.write_text(config.read_text(encoding="utf-8") + f"[privacy]\n{privacy}\n",
                              encoding="utf-8")
        self.home = self.root / "sources"
        self.home.mkdir(exist_ok=True)
        self.work = self.root / "work" / "ledger"
        self.work.mkdir(parents=True, exist_ok=True)
        self.key = str(project_key_for_path(str(self.work)))

    def plan(self) -> str:
        return str(self.cli("plan-run", "--root", str(self.home))["plan_id"])

    def signals(self, *args: str) -> dict[str, Any]:
        return self.cli("review-signals", *args)

    def state_digest(self) -> dict[str, str]:
        """Every state file except SQLite's WAL companions (a reader changes none)."""
        return {str(p.relative_to(self.cli.state)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.cli.state.rglob("*")) if p.is_file()
                and not p.name.endswith(("-wal", "-shm"))}

    def conv(self, marker: str) -> str:
        """The conversation whose events hold the turn digest of ``marker`` exactly."""
        digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
        rows = self.cli.query("SELECT DISTINCT conv_id FROM events WHERE text_hash = ?",
                              (digest,))
        assert len(rows) == 1, (marker[:40], len(rows))
        return str(rows[0][0])


def map_run(profile: Profile, run_id: str, quotes: Sequence[str]) -> int:
    """Answer every lease of ``run_id``: one candidate per quote found verbatim in a unit.

    Returns the number of candidates submitted. Units without a quote are mapped with no
    candidate (``NO_SIGNAL``), so the run can complete.
    """
    submitted = 0
    for attempt in range(50):
        lease = profile.cli("work", "claim", "--worker", "signal-fixture", "--run",
                            run_id)["lease"]
        if not lease:
            break
        dispositions = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            candidates = []
            for quote in quotes:
                row = next((r for r in unit["turns"] if quote in r.get("text", "")), None)
                if row is None:
                    continue
                candidates.append({"kind": "knowledge_doc", "claim": quote, "quote": quote,
                                   "quote_turn": row["turn"],
                                   "anchors": [w.strip(".,") for w in quote.split() if "/" in w],
                                   "bucket": "general_dev"})
            submitted += len(candidates)
            disposition: dict[str, Any] = {
                "unit": unit["unit"],
                "state": "MAPPED_SIGNAL" if candidates else "MAPPED_NO_SIGNAL",
                "knowledge_verdict": "SIGNAL" if candidates else "NO_SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "Review invoices", "outcome": "unknown"}],
                "candidates": candidates,
            }
            if not candidates:  # NO_SIGNAL names content words drawn verbatim from the unit
                words = re.findall(r"[A-Za-z]{5,}", " ".join(
                    str(r.get("text") or "") for r in unit["turns"]))
                disposition["gist_terms"] = list(dict.fromkeys(words))[:3]
            dispositions.append(disposition)
        path = profile.tmp / f"signal-submit-{attempt}.json"
        path.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                    "dispositions": dispositions}), encoding="utf-8")
        profile.cli("work", "submit", lease["lease_id"], str(path))
    return submitted


__all__ = [
    "CORRECTION",
    "DECISION",
    "FAILURE",
    "FILLER",
    "PERSONAL",
    "QUESTION",
    "REASONING",
    "TAIL",
    "Profile",
    "antigravity",
    "chatgpt_export",
    "claude",
    "long_turn",
    "map_run",
]
