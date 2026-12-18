"""Synthetic Codex and T3 stores for the thread-history tests.

Every id, path, prompt and answer here is invented. The builders write the smallest store
layouts the shipped adapters accept: a thread-history database, a state index, rollout
files, the prompt log and a T3 ``projection-v1`` database. :class:`Env` runs the real
ingest and freeze over them on a disposable board.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from aitopsy.board import ledger
from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig
from aitopsy.domain.source import NativeChatRef
from aitopsy.errors import PolicyBlockedError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import delta, freeze_and_seed, ingest
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.triage import load_view
from aitopsy.pipeline.verify import verify_invariants
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.t3_code import T3CodeAdapter

T = "aaaaaaaa-0000-4000-8000-00000000000a"
U = "bbbbbbbb-0000-4000-8000-00000000000b"
V = "cccccccc-0000-4000-8000-00000000000c"
ASK = "Rotate the signing key for the staging build."
ANSWER = "Rotated, and the old key is revoked."
LATER = "Also update the deployment checklist."
ASK_U = "List the stale branches older than ninety days."
ANSWER_U = "Four branches are stale."
HISTORY_DB = "thread_history_1.sqlite"
INDEX_DB = "state_5.sqlite"
T3_DB = "state.sqlite"


def user(item_id: str, text: str) -> dict[str, Any]:
    return {"type": "userMessage", "id": item_id, "clientId": None,
            "content": [{"type": "text", "text": text, "text_elements": []}]}


def agent(item_id: str, text: str) -> dict[str, Any]:
    return {"type": "agentMessage", "id": item_id, "text": text, "phase": "final_answer"}


def talk(*texts: str) -> list[tuple[int, dict[str, Any]]]:
    """Alternating prompt and answer items, numbered from one."""
    return [(n, (user if n % 2 else agent)(f"i-{n}", text))
            for n, text in enumerate(texts, start=1)]


ITEM_COLUMNS = ("thread_id TEXT", "turn_id TEXT", "item_id TEXT", "rollout_ordinal INTEGER",
                "created_at_ms INTEGER", "item_json TEXT", "item_type TEXT")


def _insert_items(db: sqlite3.Connection, thread_id: str, items: Iterable[tuple[int, Any]],
                  names: Sequence[str], step: int = 1) -> None:
    for ordinal, item in items:
        broken = isinstance(item, str)
        row = {"thread_id": thread_id, "turn_id": "turn-1",
               "item_id": f"raw-{ordinal}" if broken else item.get("id", f"i-{ordinal}"),
               "rollout_ordinal": ordinal, "created_at_ms": 1767348000000 + ordinal * step,
               "item_json": item if broken else json.dumps(item),
               "item_type": "broken" if broken else str(item.get("type"))}
        db.execute(f"INSERT INTO thread_items ({', '.join(names)}) VALUES "
                   f"({', '.join('?' for _ in names)})", [row[n] for n in names])


def history_db(path: Path, threads: dict[str, list[tuple[int, Any]]], *,
               turn_only: Sequence[str] = (), item_only: Sequence[str] = (),
               drop_column: str | None = None, drop_table: str | None = None,
               step: int = 1) -> None:
    """A thread-history database. ``item_only`` threads have items but no turn row;
    ``step`` is the milliseconds between two ordinals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    turn_cols = [c for c in ("thread_id TEXT", "turn_id TEXT", "rollout_ordinal INTEGER",
                             "status TEXT") if c.split()[0] != drop_column]
    if drop_table != "thread_turns":
        db.execute(f"CREATE TABLE thread_turns ({', '.join(turn_cols)})")
    kept = [c for c in ITEM_COLUMNS if c.split()[0] != drop_column]
    names = [c.split()[0] for c in kept]
    if drop_table != "thread_items":
        db.execute(f"CREATE TABLE thread_items ({', '.join(kept)})")
    turn_row = {"thread_id": None, "turn_id": "turn-1", "rollout_ordinal": 0,
                "status": "completed"}
    turn_names = [c.split()[0] for c in turn_cols]
    for thread_id, items in threads.items():
        if drop_table != "thread_turns" and thread_id not in item_only:
            db.execute(f"INSERT INTO thread_turns ({', '.join(turn_names)}) VALUES "
                       f"({', '.join('?' for _ in turn_names)})",
                       [{**turn_row, "thread_id": thread_id}[n] for n in turn_names])
        if drop_table != "thread_items":
            _insert_items(db, thread_id, items, names, step)
    for thread_id in turn_only:
        db.execute(f"INSERT INTO thread_turns ({', '.join(turn_names)}) VALUES "
                   f"({', '.join('?' for _ in turn_names)})",
                   [{**turn_row, "thread_id": thread_id}[n] for n in turn_names])
    db.commit()
    db.close()


def add_items(path: Path, thread_id: str, items: Iterable[tuple[int, Any]]) -> None:
    db = sqlite3.connect(path)
    _insert_items(db, thread_id, items, [c.split()[0] for c in ITEM_COLUMNS])
    db.commit()
    db.close()


def index_db(path: Path, rows: Iterable[tuple[str, str | None, str | None, str | None]]) -> None:
    """A state index with ``(thread id, title, cwd, source)`` rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE threads (id TEXT, rollout_path TEXT, title TEXT, "
               "cwd TEXT, source TEXT, created_at INTEGER)")
    for thread_id, title, cwd, source in rows:
        db.execute("INSERT INTO threads VALUES (?, NULL, ?, ?, ?, 1767348000)",
                   (thread_id, title, cwd, source))
    db.commit()
    db.close()


def rollout(home: Path, thread: str, repo: Path, *texts: str, hour: int = 10,
            sessions: str = "sessions", originator: str = "codex_cli_rs") -> Path:
    """A rollout file of alternating prompts and answers for one session."""
    day = home / ".codex" / sessions / "2026" / "01" / "02"
    day.mkdir(parents=True, exist_ok=True)
    lines: list[dict[str, Any]] = [
        {"timestamp": f"2026-01-02T{hour}:00:00Z", "type": "session_meta",
         "payload": {"id": thread, "cwd": str(repo), "originator": originator}}]
    for n, text in enumerate(texts, start=1):
        role, kind = ("user", "input_text") if n % 2 else ("assistant", "output_text")
        lines.append({"timestamp": f"2026-01-02T{hour}:00:{n:02d}Z", "type": "response_item",
                      "payload": {"type": "message", "role": role,
                                  "content": [{"type": kind, "text": text}]}})
    path = day / f"rollout-2026-01-02T{hour}-00-00-{thread}.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def prompt_log(home: Path, entries: Iterable[tuple[str, str]]) -> Path:
    """``history.jsonl`` with ``(session id, prompt)`` lines."""
    path = home / ".codex" / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        json.dumps({"session_id": session, "ts": 1767348000 + n, "text": text}) + "\n"
        for n, (session, text) in enumerate(entries)), encoding="utf-8")
    return path


T3_LAYOUTS = ("v1", "v2_bindings", "v2_threads", "event")
_V2_BINDINGS = "orchestration_v2_projection_provider_session_bindings"
_V2_THREADS = "orchestration_v2_projection_provider_threads"


def t3_db(path: Path, thread: str, bindings: Iterable[tuple[str | None, str | None]],
          messages: Sequence[tuple[str, str]], workspace: Path, *, layout: str = "v1",
          listed: bool = True, beside: Sequence[tuple[str, Sequence[tuple[str, str]]]] = ()
          ) -> None:
    """A T3 ``projection-v1`` store: one thread with ``(provider session id, provider
    thread id)`` bindings to Codex sessions.

    ``layout`` says where the bindings are written: the v1 sessions table, one of the two
    v2 tables, or the payload of the thread's event. ``listed=False`` leaves only the
    bindings of the thread (no thread row, message or event). ``beside`` adds unbound
    threads as ``(thread id, messages)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    bindings = list(bindings)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE orchestration_events (sequence INTEGER PRIMARY KEY, event_id TEXT, "
               "aggregate_kind TEXT, stream_id TEXT, stream_version INTEGER, event_type TEXT, "
               "occurred_at TEXT, payload_json TEXT, metadata_json TEXT)")
    db.execute("CREATE TABLE projection_threads (thread_id TEXT, project_id TEXT, title TEXT, "
               "created_at TEXT, deleted_at TEXT)")
    db.execute("CREATE TABLE projection_thread_messages (message_id TEXT, thread_id TEXT, "
               "turn_id TEXT, role TEXT, text TEXT, created_at TEXT)")
    db.execute("CREATE TABLE projection_thread_sessions (thread_id TEXT, provider_name TEXT, "
               "provider_session_id TEXT, provider_thread_id TEXT)")
    chats = [*([(thread, messages)] if listed else []), *beside]
    for seq, (name, said) in enumerate(chats, start=1):
        payload: dict[str, Any] = {"title": "Key rotation", "worktreePath": str(workspace)}
        if layout == "event" and name == thread:
            payload["bindings"] = [{"providerSessionId": s} for s, _t in bindings if s]
        db.execute("INSERT INTO orchestration_events VALUES (?, ?, 'thread', ?, 1, "
                   "'thread.created', '2026-01-02T10:00:00Z', ?, '{}')",
                   (seq, f"e{seq}", name, json.dumps(payload)))
        db.execute("INSERT INTO projection_threads VALUES (?, 'p', 'Key rotation', 't', NULL)",
                   (name,))
        for n, (role, text) in enumerate(said, start=1):
            db.execute("INSERT INTO projection_thread_messages VALUES (?, ?, 't', ?, ?, ?)",
                       (f"{name}-m{n}", name, role, text, f"2026-01-02T10:00:{n:02d}Z"))
    if layout == "v1":
        for session, provider_thread in bindings:
            db.execute("INSERT INTO projection_thread_sessions VALUES (?, 'codex', ?, ?)",
                       (thread, session, provider_thread))
    elif layout == "v2_bindings":
        db.execute(f"CREATE TABLE {_V2_BINDINGS} (thread_id TEXT, provider TEXT, "
                   "provider_session_id TEXT)")
        for session, _provider_thread in bindings:
            db.execute(f"INSERT INTO {_V2_BINDINGS} VALUES (?, 'codex', ?)", (thread, session))
    elif layout == "v2_threads":
        db.execute(f"CREATE TABLE {_V2_THREADS} (thread_id TEXT, provider TEXT, "
                   "provider_thread_id TEXT)")
        for session, provider_thread in bindings:
            db.execute(f"INSERT INTO {_V2_THREADS} VALUES (?, 'codex', ?)",
                       (thread, provider_thread or session))
    db.commit()
    db.close()


def config(lane: str = "local_only", terms: Sequence[str] = ("clientco",)) -> AitopsyConfig:
    cfg = AitopsyConfig()
    cfg.privacy.restricted_terms = list(terms)
    cfg.privacy.default_lane = lane
    cfg.privacy.allow_cloud_egress = lane == "cloud"
    cfg.inference.mode = "work_pull"
    return cfg


def fixture_adapters(home: Path) -> dict[str, Any]:
    """The shipped adapters, discovering only the fixture whatever roots a runner resolves."""
    codex, base = CodexAdapter(), home / ".codex"
    names = ("sessions", "archived_sessions", "history.jsonl", "state_5.sqlite", "state_4.sqlite",
             HISTORY_DB, "thread_history_2.sqlite")
    codex.candidate_paths = lambda roots: [base / n for n in names if (base / n).exists()]
    t3, store = T3CodeAdapter(), home / ".t3" / "userdata" / T3_DB
    t3.candidate_paths = lambda roots: [store] if store.exists() else []
    return {"codex": codex, "t3_code": t3}


class Env:
    """A disposable board, state directory and synthetic home."""

    def __init__(self, tmp_path: Path, cfg: AitopsyConfig | None = None, *,
                 home: Path | None = None) -> None:
        self.paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml",
                                   env={})
        # ``home`` lets two boards read one synthetic home (same store and chat ids)
        self.home = home or tmp_path / "home"
        work = self.home.parent / "w"
        self.repo, self.other, self.client = (work / "repo-a", work / "repo-b",
                                              work / "clientco-portal")
        self.codex = self.home / ".codex"
        self.config = cfg or config()
        self.conn = open_board(self.paths.board_path)
        self.runs = 0
        self.run_id: str | None = None

    def close(self) -> None:
        self.conn.close()

    # -- stores --------------------------------------------------------------------------
    def history(self, threads: dict[str, list[tuple[int, Any]]], name: str = HISTORY_DB,
                **kw: Any) -> Path:
        path = self.codex / name
        if path.exists():
            for suffix in ("", "-wal", "-shm"):
                Path(str(path) + suffix).unlink(missing_ok=True)
        history_db(path, threads, **kw)
        return path

    def index(self, rows: Iterable[tuple[str, str | None, str | None, str | None]],
              name: str = INDEX_DB) -> Path:
        index_db(self.codex / name, rows)
        return self.codex / name

    def indexed(self, *threads: str, source: str = '"cli"', title: str = "") -> Path:
        """Index every thread to the main repository."""
        return self.index([(t, title, str(self.repo), source) for t in threads])

    def t3(self, thread: str, bindings: Iterable[tuple[str | None, str | None]],
           messages: Sequence[tuple[str, str]], **kw: Any) -> Path:
        path = self.home / ".t3" / "userdata" / T3_DB
        t3_db(path, thread, bindings, messages, self.repo, **kw)
        return path

    def store_id(self, name: str) -> str:
        rows = [
            str(r[0])
            for r in self.conn.execute(
                "SELECT store_id FROM source_stores WHERE root_path LIKE ? OR root_path LIKE ?",
                (f"%/{name}", f"%\\{name}"),
            )
        ]
        assert len(rows) == 1, (name, rows)
        return rows[0]

    def chat(self, native: str, store: str, locator: str = "x") -> str:
        """The raw conversation id of one chat of a Codex store (by file or folder name)."""
        return str(CodexAdapter().conv_id(
            NativeChatRef(self.store_id(store), "snap", native, locator)))

    # -- runs ----------------------------------------------------------------------------
    def ingest(self, **kw: Any) -> Any:
        """One real ingest over the synthetic home, frozen as its own run."""
        self.runs += 1
        self.run_id = f"r{self.runs}"
        result = ingest(self.conn, self.paths, self.config, roots=[self.home],
                        run_id=self.run_id, **kw)
        ledger.create_run(self.conn, self.run_id, segment_turns=self.config.sources.segment_turns)
        freeze_and_seed(self.conn, self.run_id, result, self.config)
        report = ledger.accounting(self.conn, self.run_id)
        assert not report.dangling_lineage and not report.inconsistent_chats, report
        return result

    def delta(self, **kw: Any) -> dict[str, Any]:
        """One incremental run to completion (its work accounted for as excluded)."""
        def run() -> dict[str, Any]:
            return delta.execute_incremental(self.conn, self.paths, self.config,
                                             adapters=fixture_adapters(self.home), **kw)

        out = run()
        if out["status"] == "NO_CHANGES":
            return out
        self.run_id = out["run_id"]
        if out["cursor_committed"]:
            return out
        with immediate(self.conn):
            for table in ("segment_ledger", "chat_ledger"):
                self.conn.execute(
                    f"UPDATE {table} SET state = 'EXCLUDED_USER' WHERE run_id = ? AND "
                    "state IN ('PENDING', 'LEASED', 'RETRY_PENDING')", (out["run_id"],))
        done = run()
        assert done["cursor_committed"] is True, done
        return out

    def finish(self, run_id: str | None = None) -> None:
        """Account for the work a frozen run still owes (as excluded), so it is complete."""
        with immediate(self.conn):
            for table in ("segment_ledger", "chat_ledger"):
                self.conn.execute(
                    f"UPDATE {table} SET state = 'EXCLUDED_USER', reason = 'not mapped here' "
                    "WHERE run_id = ? AND state IN ('PENDING', 'LEASED', 'RETRY_PENDING')",
                    (run_id or self.run_id,))

    def verify(self, run_id: str | None = None, level: str = "all") -> dict[str, Any]:
        """The invariant report of a frozen run."""
        proj = open_run_projection(self.paths)
        try:
            return verify_invariants(
                self.conn, proj, str(run_id or self.run_id), level=level, config=self.config,
                objects=ObjectStore(self.conn, self.paths.objects_dir), paths=self.paths)
        finally:
            proj.close()

    def states(self, run_id: str | None = None) -> dict[str, tuple[str, str | None, str]]:
        """``conv id -> (state, lineage_of, reason)`` of a frozen run's chats."""
        return {str(r[0]): (str(r[1]), r[2], str(r[3] or "")) for r in self.conn.execute(
            "SELECT conv_id, state, lineage_of, reason FROM chat_ledger WHERE run_id = ?",
            (run_id or self.run_id,))}

    # -- what can be read ----------------------------------------------------------------
    def projected(self) -> list[tuple[str, str]]:
        """``(conv id, text)`` of every projected turn."""
        db = sqlite3.connect(self.paths.state_dir / "projection.sqlite")
        try:
            return [(str(r[0]), str(r[1])) for r in db.execute(
                "SELECT conv_id, text FROM projection_turns ORDER BY conv_id, turn_index")]
        finally:
            db.close()

    def offered(self) -> list[tuple[str, str]]:
        """``(conv id, text)`` of the projected turns a reader may still be given: the
        ones no withdrawal, carried copy or block covers (the readers' suppression index)."""
        ranges = sup.SuppressionIndex.load(self.conn).ranges
        db = sqlite3.connect(self.paths.state_dir / "projection.sqlite")
        try:
            rows = db.execute("SELECT conv_id, turn_index, text FROM projection_turns "
                              "ORDER BY conv_id, turn_index").fetchall()
        finally:
            db.close()
        return [(str(c), str(text)) for c, turn, text in rows
                if not any(a == sup.WHOLE_CONVERSATION or a <= int(turn) <= b
                           for a, b in ranges.get(str(c), ()))]

    def worker_texts(self, run_id: str | None = None, **kw: Any) -> list[str]:
        """Every turn text a worker view of the run renders (blocked units render none)."""
        run = run_id or self.run_id
        out: list[str] = []
        proj = open_run_projection(self.paths)
        try:
            for conv_id, idx in self.conn.execute(
                    "SELECT conv_id, segment_idx FROM segment_ledger WHERE run_id = ? "
                    "ORDER BY conv_id, segment_idx", (run,)).fetchall():
                try:
                    view = load_view(self.conn, proj, str(run), str(conv_id), int(idx), **kw)
                except PolicyBlockedError:
                    continue
                out.extend(str(t[2]) for t in view.turns)
        finally:
            proj.close()
        return out

    def readable(self, text: str) -> list[str]:
        """The conversations that still offer ``text`` to a reader."""
        return sorted({c for c, found in self.offered() if found == text})

    def unread(self, *texts: str) -> bool:
        """None of ``texts`` reaches a reader or a worker view of the last run."""
        offered = {found for _c, found in self.offered()}
        rendered = "\n".join(self.worker_texts())
        return not any(t in offered or t in rendered for t in texts)

    def withdraw(self, text: str) -> tuple[str, int]:
        """Withdraw the one recorded turn holding ``text``; ``(conv id, turn index)``."""
        db = sqlite3.connect(self.paths.state_dir / "projection.sqlite")
        try:
            rows = db.execute("SELECT conv_id, turn_index FROM projection_turns WHERE text = ?",
                              (text,)).fetchall()
        finally:
            db.close()
        assert len(rows) == 1, (text, rows)
        conv_id, turn = str(rows[0][0]), int(rows[0][1])
        with immediate(self.conn):
            sup.record_evidence(self.conn, conv_id, turn, turn, reason="OPERATOR_RETRACT")
        return conv_id, turn

    # -- the ownership records -----------------------------------------------------------
    def claims(self) -> dict[str, tuple[str, str | None]]:
        return {str(r[0]): (str(r[1]), r[2]) for r in self.conn.execute(
            "SELECT thread_id, owner, owner_conv_id FROM codex_thread_claims")}

    def blocks(self) -> dict[str, str]:
        return {str(r[0]): str(r[1]) for r in self.conn.execute(
            "SELECT conv_id, reason FROM codex_thread_blocks")}

    def receipts(self) -> dict[str, tuple[str, str, str]]:
        return {str(r[0]): (str(r[1]), str(r[2]), str(r[3])) for r in self.conn.execute(
            "SELECT r.conv_id, r.settlement, r.outcome, r.chat_digest FROM "
            "codex_thread_receipts r JOIN runs u ON u.run_id = r.run_id WHERE u.status IN "
            "('FROZEN', 'RUNNING', 'COMPLETED') ORDER BY r.rowid")}

    def evidence(self, conv_id: str) -> tuple[Any, ...]:
        """Project, lane, events, withdrawals and pins recorded for one conversation."""
        row = self.conn.execute("SELECT project_key, privacy_lane, turn_count FROM "
                                "conversations WHERE conv_id = ?", (conv_id,)).fetchone()
        events = self.conn.execute("SELECT turn_index, author_kind, text_hash FROM events WHERE "
                                   "conv_id = ? ORDER BY turn_index", (conv_id,)).fetchall()
        blocks = self.conn.execute("SELECT turn_start, turn_end, reason FROM "
                                   "evidence_suppressions WHERE conv_id = ? ORDER BY 1, 2",
                                   (conv_id,)).fetchall()
        pins = self.conn.execute("SELECT COUNT(*) FROM run_evidence_pins WHERE conv_id = ?",
                                 (conv_id,)).fetchone()[0]
        return (None if row is None else tuple(row), tuple(map(tuple, events)),
                tuple(map(tuple, blocks)), pins)

    def authors(self, text: str) -> list[tuple[str, str]]:
        """``(conv id, author)`` of every recorded turn projected with ``text``."""
        db = sqlite3.connect(self.paths.state_dir / "projection.sqlite")
        try:
            return [(str(r[0]), str(r[1])) for r in db.execute(
                "SELECT conv_id, author_kind FROM projection_turns WHERE text = ? "
                "ORDER BY conv_id", (text,))]
        finally:
            db.close()


def withheld(result: Any) -> dict[str, str]:
    return dict(result.withheld)


def texts(result: Any) -> list[str]:
    return [e.text for c in result.conversations for e in c.events]


def conversation(result: Any, text: str) -> Any:
    found = [c for c in result.conversations if any(e.text == text for e in c.events)]
    assert len(found) == 1, (text, len(found))
    return found[0]
