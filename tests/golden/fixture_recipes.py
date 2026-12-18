"""Recipe-generated synthetic fixtures for the golden end-to-end suite.

Every store, export, repo, and secret here is fabricated at runtime inside a pytest
``tmp_path``. Secret canaries are assembled from fragments so no credential-shaped
literal ever exists in source. Nothing touches the real host profile.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SESSION_MAIN = "aaaaaaaa-0000-4000-8000-00000000a001"
SESSION_SHORT = "bbbbbbbb-0000-4000-8000-00000000b002"
SESSION_CODEX = "cccccccc-0000-4000-8000-00000000c003"
SESSION_SECRET = "dddddddd-0000-4000-8000-00000000d004"
RULE_TEXT = "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."
HEAD_TEXT = (
    "The function load_config moved; I updated the import in src/demo/config.py accordingly."
)
LONG = [
    ("user", "The test suite fails on import, please fix the loader in src/demo/config.py"),
    ("assistant", "I will run uv run pytest -q to reproduce the failure first."),
    ("tool", "ImportError: cannot import name load_config from demo.settings"),
    ("assistant", HEAD_TEXT),
    ("user", "ok, also keep the retries setting in pyproject.toml unchanged please"),
    ("assistant", "Understood, retries stays at three in pyproject.toml."),
    ("tool", "collected 12 items, 12 passed in 0.4s"),
    ("assistant", "All tests pass now with uv run pytest -q."),
    ("user", "no, that is wrong, the ImportError still fails when I run uv run pytest -q "
             "--maxfail=1"),
    ("assistant", "You are right, the cache module also imports load_config from demo.settings."),
    ("tool", "ImportError: cannot import name load_config from demo.settings"),
    ("user", RULE_TEXT),
]
SHORT = [
    ("user", "What does the acronym YAML stand for again"),
    ("assistant", "YAML stands for YAML Ain't Markup Language, a recursive acronym."),
    ("user", "Cool, and is indentation significant in YAML documents"),
    ("assistant", "Yes, indentation defines structure in YAML documents."),
]
CODEX_DIALOG = [
    ("user", "Add a retry decorator to src/net/fetch.py with exponential backoff please"),
    ("assistant", "I added retry_with_backoff to src/net/fetch.py using three attempts."),
    ("user", "Great, now document the retry_with_backoff decorator in the README file"),
    ("assistant", "Documented retry_with_backoff in README.md under the networking section."),
]
AGENTS_MD = (
    "# Demo repo agent rules\n\n"
    "- Keep diffs small and focused.\n"
    f"- {RULE_TEXT}\n"
)


@dataclass(frozen=True, slots=True)
class Canaries:
    """Synthetic credentials built at runtime (never stored as literals in source)."""

    github: str = "ghp_" + "Q" * 36
    openai: str = "sk-" + "proj-" + "Z" * 32
    dsn: str = "postgres://app:" + "pw99" + "@db.internal/prod"

    def all(self) -> tuple[str, ...]:
        return (self.github, self.openai, self.dsn, "db.internal")


def secret_dialog(c: Canaries) -> list[tuple[str, str]]:
    return [
        ("user", f"Deploy fails with 401; my GH_TOKEN is {c.github} and DATABASE_URL is {c.dsn}"),
        ("assistant", "Call the deploy API with curl -H \"Authorization: Bearer "
                      f"{c.openai}\" and export DATABASE_URL={c.dsn} before make deploy."),
        ("user", "That worked, the make deploy target now succeeds against staging"),
        ("assistant", "Great, the DATABASE_URL export plus the bearer header fixed make deploy."),
    ]


# -- source store writers -------------------------------------------------------------
def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def claude_session(home: Path, session: str, dialog: Sequence[tuple[str, str]], *,
                   project: str = "-work-demo", cwd: str = "/work/demo") -> Path:
    rows = []
    for i, (role, text) in enumerate(dialog):
        content: Any = [{"type": "tool_result", "content": text}] if role == "tool" else text
        kind = "assistant" if role == "assistant" else "user"
        rows.append({
            "type": kind, "uuid": f"{session[:8]}-{i}", "sessionId": session,
            "timestamp": f"2026-01-02T10:{i:02d}:00Z", "cwd": cwd,
            "message": {"role": kind, "content": content},
        })
    path = home / ".claude" / "projects" / project / f"{session}.jsonl"
    _write_jsonl(path, rows)
    return path


def codex_rollout(home: Path, session: str, dialog: Sequence[tuple[str, str]]) -> Path:
    rows: list[dict[str, Any]] = [{
        "timestamp": "2026-01-03T09:00:00Z", "type": "session_meta",
        "payload": {"id": session, "cwd": "/work/net", "instructions": ""},
    }]
    for i, (role, text) in enumerate(dialog):
        part = "input_text" if role == "user" else "output_text"
        rows.append({
            "timestamp": f"2026-01-03T09:{i + 1:02d}:00Z", "type": "response_item",
            "payload": {"type": "message", "role": role, "content": [{"type": part, "text": text}]},
        })
    path = home / ".codex" / "sessions" / "2026" / "01" / "03"
    out = path / f"rollout-2026-01-03T09-00-00-{session}.jsonl"
    _write_jsonl(out, rows)
    return out


T3_SCHEMA = (
    "CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, "
    "project_id TEXT, title TEXT, created_at TEXT, deleted_at TEXT)",
    "CREATE TABLE orchestration_v2_projection_messages (message_id TEXT PRIMARY KEY, "
    "thread_id TEXT, run_id TEXT, node_id TEXT, role TEXT, streaming INTEGER, "
    "created_at TEXT, updated_at TEXT, payload_json TEXT, search_text TEXT)",
    "CREATE TABLE orchestration_v2_projection_provider_sessions (thread_id TEXT, "
    "provider_name TEXT, provider_session_id TEXT, provider_thread_id TEXT)",
)


def t3_insert(db: sqlite3.Connection, thread: str, msg_id: str, role: str, text: str,
              ts: str) -> None:
    db.execute(
        "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, 'r1', 'n1', ?, 0, ?, ?, "
        "?, ?)", (msg_id, thread, role, ts, ts, json.dumps({"parts": [{"type": "text",
                                                                        "text": text}]}), text),
    )


def t3_statev2(home: Path, wrapper_thread: str, provider_session: str,
               dialog: Sequence[tuple[str, str]]) -> Path:
    """T3 Code ``statev2.sqlite`` whose thread wraps the given provider (Codex) session."""
    path = home / ".t3" / "userdata" / "statev2.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    for ddl in T3_SCHEMA:
        db.execute(ddl)
    db.execute("INSERT INTO orchestration_v2_projection_threads VALUES (?, 'p', 'Retry work', "
               "'2026-01-03', NULL)", (wrapper_thread,))
    db.execute("INSERT INTO orchestration_v2_projection_provider_sessions VALUES "
               "(?, 'codex', ?, 'pt-1')", (wrapper_thread, provider_session))
    for i, (role, text) in enumerate(dialog):
        t3_insert(db, wrapper_thread, f"{wrapper_thread}-m{i}", role, text,
                  f"2026-01-03T09:{i + 1:02d}:00Z")
    db.commit()
    db.close()
    return path


class WalWriter(threading.Thread):
    """Concurrent writer appending committed rows to a live WAL-mode T3 store."""

    def __init__(self, path: Path, thread_id: str, *, rows: int = 40) -> None:
        super().__init__(daemon=True)
        self.path, self.thread_id, self.rows = path, thread_id, rows
        self.committed: list[str] = []
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA wal_autocheckpoint=0")  # keep committed rows in the -wal file

    def write_one(self, n: int) -> None:
        role = "user" if n % 2 == 0 else "assistant"
        text = f"live wal heartbeat row {n:03d} streaming telemetry sample"
        self.db.execute("BEGIN IMMEDIATE")
        t3_insert(self.db, self.thread_id, f"wal-{n:03d}", role, text,
                  f"2026-01-04T08:{n // 60:02d}:{n % 60:02d}Z")
        self.db.execute("COMMIT")
        self.committed.append(text)

    def run(self) -> None:
        try:
            n = len(self.committed)
            while n < self.rows and not self.stop_event.is_set():
                self.write_one(n)
                n += 1
                self.stop_event.wait(0.002)
        except BaseException as exc:  # surfaced by the test
            self.error = exc

    def close(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=10)
        self.db.close()


def chatgpt_export_zip(dest: Path) -> Path:
    """Branching ChatGPT ``conversations.json`` (edit fork) packed as an official zip."""
    def node(nid: str, parent: str | None, children: list[str], role: str | None,
             text: str = "", ts: float = 0.0) -> dict[str, Any]:
        msg = None if role is None else {"author": {"role": role}, "create_time": ts,
                                         "content": {"content_type": "text", "parts": [text]}}
        return {"id": nid, "parent": parent, "children": children, "message": msg}

    mapping = {
        "n0": node("n0", None, ["n1"], None),
        "n1": node("n1", "n0", ["n2"], "user", "How do I pin a dependency version in uv", 1.0),
        "n2": node("n2", "n1", ["n3a", "n3b"], "assistant",
                   "Use uv add requests==2.32.3 to pin the requests dependency.", 2.0),
        "n3a": node("n3a", "n2", ["n4a"], "user", "And how do I upgrade it later on", 3.0),
        "n4a": node("n4a", "n3a", [], "assistant", "Run uv lock --upgrade-package requests.", 4.0),
        "n3b": node("n3b", "n2", ["n4b"], "user", "Can I pin it in pyproject.toml directly", 5.0),
        "n4b": node("n4b", "n3b", [], "assistant",
                    "Yes, write requests==2.32.3 under project dependencies then uv sync.", 6.0),
    }
    convs = [{"id": "gpt-conv-1", "title": "Pinning deps", "mapping": mapping,
              "current_node": "n4b", "create_time": 1.0}]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("conversations.json", json.dumps(convs))
        zf.writestr("chat.html", "<html><body>export</body></html>")
    return dest


def demo_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_bytes(AGENTS_MD.encode("utf-8"))
    return root


def violation_dialog(topic: str, module: str) -> list[tuple[str, str]]:
    """A distinct session where the user must restate the repo's AGENTS.md rule."""
    return [
        ("user", f"Please fix the {topic} loader regression in src/demo/{module}.py today"),
        ("assistant", f"I patched src/demo/{module}.py and the {topic} loader is fixed now."),
        ("user", RULE_TEXT),
        ("assistant", f"Understood, rerunning the {topic} checks with that exact command."),
    ]
