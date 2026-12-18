"""Golden: a pull worker's claims cost what the claimed project's copies cost.

Real CLI on synthetic profiles. A ChatGPT export whose three branches share their opening
request and reply is planned; the shared request is withdrawn on one branch only. Another
project of the same board then holds 0 or 300 withdrawn conversations of its own. Every
``work claim`` re-renders its pack under the withdrawals recorded now: the shared request
stays withheld on every branch while each branch's own ending and the shared reply are
offered, and no claim reads the other project's withdrawals or does more work because of
them (SQLite's own operation counter, not a clock).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import run as cli_run
from aitopsy.pipeline import parse_data_block

REQUEST = "Keep the heron ledger exports in src/heron.py as plain UTF-8 text for the auditors."
REPLY = "The quarry schedule lists each blasting window in data/quarry.csv for the season."
ENDINGS = {
    "left": "The lantern survey stores every reading in data/lantern.csv by street number.",
    "middle": "The meadow census keeps one row per hive in data/meadow.csv for the beekeepers.",
    "right": "The orchard plan names each graft in src/orchard.py with its rootstock and year.",
}


def _archive(path: Path) -> None:
    """One exported conversation tree: request -> reply -> three endings (one per branch)."""
    def node(name: str, parent: str | None, children: list[str], text: str, role: str,
             second: int) -> dict[str, Any]:
        return {"id": name, "parent": parent, "children": children,
                "message": {"id": name, "author": {"role": role},
                            "create_time": 1704110400 + second,
                            "content": {"content_type": "text", "parts": [text]}}}

    mapping = {"request": node("request", None, ["reply"], REQUEST, "user", 0),
               "reply": node("reply", "request", list(ENDINGS), REPLY, "assistant", 2)}
    for i, (name, text) in enumerate(ENDINGS.items()):
        mapping[name] = node(name, "reply", [], text, "assistant", 3 + i)
    tree = [{"id": "heron-trial", "title": "Heron trial", "create_time": 1704110400,
             "mapping": mapping, "current_node": "middle"}]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("conversations.json", json.dumps(tree))


class Profile:
    def __init__(self, root: Path) -> None:
        self.root, self.state, self.config = root, root / "state", root / "config.toml"
        root.mkdir(parents=True)
        self.config.write_text(
            '[inference]\nmode="work_pull"\nworker_lane="private"\n'
            '[sink]\nkind="sqlite"\ndestination=' + json.dumps(str(root / "knowledge.sqlite"))
            + "\n[sink.options]\naccept_private=true\n", encoding="utf-8")

    def cli(self, *args: str) -> dict[str, Any]:
        out = io.StringIO()
        argv = ["--json", "--state-dir", str(self.state), "--config", str(self.config), *args]
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli_run(argv, out=out)
        reply = json.loads(out.getvalue())
        assert code == 0, (args[0], reply)
        return reply["data"]

    @property
    def board(self) -> Path:
        return self.state / "blackboard.sqlite"


def _elsewhere(board: Path, count: int) -> None:
    """``count`` withdrawn conversations in another project, written as a board holds them."""
    with contextlib.closing(sqlite3.connect(board)) as db, db:
        db.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                   "discovered_at) VALUES ('elsewhere', 'claude_code', 'fixture', 'jsonl', "
                   "'READY', '2026-01-01T00:00:00Z')")
        for i in range(count):
            cid = f"elsewhere-{i}"
            db.execute("INSERT INTO conversations (conv_id, store_id, native_id, project_key, "
                       "turn_count) VALUES (?, 'elsewhere', ?, 'elsewhere-project', 3)",
                       (cid, cid))
            for turn in range(3):
                text = f"elsewhere {i} turn {turn}"
                db.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, ts, "
                           "text_hash) VALUES (?, ?, ?, 'human_typed', ?, ?)",
                           (f"{cid}-{turn}", cid, turn, f"2026-01-01T00:{i // 60 % 60:02d}:"
                            f"{i % 60:02d}Z", hashlib.sha256(text.encode()).hexdigest()))
            db.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                       "reason, suppressed_at) VALUES (?, ?, ?, 'OPERATOR_RETRACT', "
                       "'2026-01-01T00:00:00Z')", (cid, i % 3, i % 3))


@contextlib.contextmanager
def metered(board: Path) -> Iterator[dict[str, Any]]:
    """Count the operations and statements of every connection opened on ``board``."""
    real = sqlite3.connect
    seen: dict[str, Any] = {"steps": 0, "statements": []}

    def tick() -> int:
        seen["steps"] += 1
        return 0

    def opened(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real(*args, **kwargs)
        target = str(args[0] if args else kwargs.get("database", ""))
        if Path(target.split("?", 1)[0].removeprefix("file:")).name == board.name:
            conn.set_progress_handler(tick, 1)
            conn.set_trace_callback(seen["statements"].append)
        return conn

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", opened)
        yield seen


def _unscoped(statements: list[str]) -> list[str]:
    """Reads of ``evidence_suppressions`` naming no conversation (aggregates and a first-row
    existence probe excepted)."""
    out = []
    for sql in statements:
        text = " ".join(sql.lower().split())
        if "from evidence_suppressions" in text and not any(k in text for k in (
                "where conv_id", "count(*)", "max(rowid)",
                "exists (select 1 from evidence_suppressions)")):
            out.append(text)
    return out


def _claims(profile: Profile, unrelated: int) -> tuple[set[str], dict[str, Any]]:
    _archive(profile.root / "heron.zip")
    profile.cli("import-export", str(profile.root / "heron.zip"))
    (profile.root / "sources").mkdir()
    run_id = profile.cli("plan-run", "--root", str(profile.root / "sources"))["plan_id"]
    with contextlib.closing(sqlite3.connect(profile.board.as_uri() + "?mode=ro", uri=True)) as db:
        branches = sorted(str(r[0]) for r in db.execute(
            "SELECT conv_id FROM conversations WHERE turn_count = 3"))
    assert len(branches) == 3
    profile.cli("suppress", "--evidence", f"{branches[0]}:0-0", "--reason", "BIO_CORRECTION")
    _elsewhere(profile.board, unrelated)
    offered: set[str] = set()
    with metered(profile.board) as seen:
        for _ in range(20):
            lease = profile.cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
            if not lease:
                break
            for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
                offered |= {str(row.get("text") or "") for row in unit["turns"]}
        else:
            raise AssertionError("work never drained")
    return offered, seen


def test_claims_withhold_every_copy_and_never_read_another_projects_withdrawals(
        tmp_path: Path) -> None:
    steps: dict[int, int] = {}
    for unrelated in (0, 300):
        offered, seen = _claims(Profile(tmp_path / f"profile-{unrelated}"), unrelated)
        assert not any(REQUEST in text for text in offered)  # withheld on all three copies
        assert any(REPLY in text for text in offered)
        assert all(any(end in text for text in offered) for end in ENDINGS.values())
        assert _unscoped(seen["statements"]) == []
        assert not [s for s in seen["statements"] if "elsewhere" in s]
        steps[unrelated] = int(seen["steps"])
    assert steps[300] <= steps[0] * 1.05 + 200, steps
