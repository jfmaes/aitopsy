"""Withdrawals an older build may have left on shifted turns: migration 013.

0.1.0 (schema 008/009) and the 0.2.0 candidates before migration 013 (schema 010-012)
replaced a re-imported conversation's events in place and never moved a recorded range. Once
such a build re-read a transcript that inserted a turn ahead of a withdrawn one, the range
names the inserted turn and the withdrawn text sits one position later, readable again.

The older profiles here are real: the current CLI plans synthetic sessions in a disposable
profile (explicit ``--root``, ``--state-dir`` and ``--config``), the owner withdraws a turn
with ``aitopsy suppress``, the transcript changes and is planned again, and the board is then
returned to what the older build leaves behind (the owner's rows exactly as recorded, no 013
index; for 0.1.0 also none of the 010-012 objects). Synthetic boards cover explicit ranges,
tombstones, recorded and unreadable histories, rollback, races and the sealed carry source.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import shutil
import sqlite3
import stat
import threading
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import carry_source as cs
from aitopsy.board import withdrawal_upgrade as wu
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import Migration, load_migrations, migrate, schema_version
from aitopsy.board.suppressions import SuppressionIndex
from aitopsy.cli import run as cli_run
from aitopsy.domain.evidence import SpanRef
from aitopsy.sources._util import conv_id_for

mig = importlib.import_module("aitopsy.board.migrate")  # the package re-exports migrate()
SUN ="Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
NEW = "Retain basic records in src/ledger.py after the invoice was dispatched to the client."
PULL = '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'

Turn = tuple[str, str, str]  # (native message id, timestamp, text)
FIRST: Turn = ("a0", "2026-03-19T13:03:00Z", SUN)
SECOND: Turn = ("a1", "2026-03-19T13:03:01Z", NUT)
INTRO: Turn = ("intro", "2026-03-18T12:15:00Z", NEW)  # sorts ahead of every recorded turn
LATER: Turn = ("later", "2026-03-19T16:15:00Z", NEW)  # sorts after them: an append
CHANGES: dict[str, tuple[Turn, ...]] = {
    "insert": (INTRO, FIRST, SECOND),
    "append": (FIRST, SECOND, LATER),
    "none": (FIRST, SECOND),
}
# What migrations 010-012 added; the 0.1.0 layout has none of it.
UNDO_0_2_0 = (
    "DROP TABLE decision_outcomes",
    "DROP TABLE outbox_successors",
    "DROP INDEX idx_decisions_superseded_by",
    "DROP INDEX ix_canonical_docs_project",
    *(f"ALTER TABLE canonical_docs DROP COLUMN {column}" for column in (
        "project_key", "workspace", "route_id", "sink_kind", "destination", "destination_fp",
        "content_hash")),
    "DROP TABLE map_unit_receipts",
    "DROP TABLE map_candidate_omissions",
    "DROP TABLE map_turn_omissions",
)
OLDER = ("0.1.0", "0.2.0-candidate")
LATEST = len(load_migrations())


# -- real profiles through the CLI ---------------------------------------------------------
def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-upgrade-{name}"))


def _write(home: Path, name: str, turns: Sequence[Turn], cwd: Path) -> None:
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"uuid": mid, "sessionId": _sid(name), "cwd": str(cwd), "type": "user",
             "timestamp": stamp, "message": {"role": "user", "content": text}}
            for mid, stamp, text in turns]
    (folder / f"{_sid(name)}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _cli(root: Path, *args: str, code: int = 0) -> dict[str, Any]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        got = cli_run(argv, out=out)
    reply = json.loads(out.getvalue())
    assert got == code, reply
    return reply["data"] if code == 0 else reply


def _rows(state: Path, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    path = state / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        return [tuple(r) for r in db.execute(sql, params)]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint(state: Path) -> None:
    for name in ("blackboard.sqlite", "projection.sqlite"):
        with contextlib.closing(sqlite3.connect(state / name)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


def _as_older(state: Path, recorded: list[tuple[Any, ...]], layout: str) -> None:
    """The board an older build leaves after re-reading the changed transcript.

    The withdrawal rows exactly as the owner recorded them (no range was moved), no 013
    index, no 014 restriction table and, for 0.1.0, no objects of migrations 010-012.
    """
    conn = sqlite3.connect(state / "blackboard.sqlite", isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM evidence_suppressions")
        conn.executemany("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, ?, ?, ?, ?, ?)", recorded)
        conn.execute("DROP TABLE outbox_privacy_retracts")
        conn.execute("DROP TABLE evidence_restrictions")
        conn.execute(f'DROP INDEX "{cs.UPGRADE_INDEX}"')
        conn.execute("DELETE FROM schema_migrations WHERE version >= 13")
        if layout == "0.1.0":
            for statement in UNDO_0_2_0:
                conn.execute(statement)
            conn.execute("DELETE FROM schema_migrations WHERE version > 9")
        conn.execute("COMMIT")
    finally:
        conn.close()
    _checkpoint(state)


@dataclass(slots=True)
class Profile:
    root: Path
    home: Path
    alpha: str  # sunflower then nutshell; the owner withdrew turn 0
    beta: str  # mariner, never withdrawn
    project: str

    @property
    def state(self) -> Path:
        return self.root / "state"

    def __call__(self, *args: str, code: int = 0) -> dict[str, Any]:
        return _cli(self.root, *args, code=code)

    def visible(self, word: str) -> bool:
        found = self("search", word, "--project", self.project, "--max-lane", "private")
        return word in json.dumps(found.get("results", [])).lower()

    def blocks(self) -> set[tuple[Any, ...]]:
        return set(_rows(self.state, "SELECT conv_id, turn_start, turn_end, cohort, reason "
                                     "FROM evidence_suppressions"))

    def plan(self) -> str:
        return str(self("plan-run", "--root", str(self.home))["plan_id"])

    def claims(self, run_id: str) -> str:
        return _claims(self.root, run_id)


def _claims(root: Path, run_id: str) -> str:
    """Every pack a worker can claim now for ``run_id``, lowercased (nothing is answered)."""
    leases = []
    for _ in range(8):
        lease = _cli(root, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
        if not lease:
            break
        leases.append(json.dumps(lease))
    return "".join(leases).lower()


def _profile(tmp_path: Path, change: str, layout: str) -> Profile:
    """Plan, withdraw turn 0 of alpha, change the transcript, plan again, then as ``layout``."""
    root = tmp_path / "older"
    root.mkdir(parents=True)
    (root / "config.toml").write_text(PULL, encoding="utf-8")
    home, cwd = root / "home", root / "fixture-repo"
    cwd.mkdir()
    _write(home, "alpha", (FIRST, SECOND), cwd)
    _write(home, "beta", [("b0", "2026-03-19T13:04:00Z", MAR)], cwd)
    _cli(root, "plan-run", "--root", str(home))
    state = root / "state"
    ids = dict(_rows(state, "SELECT native_id, conv_id FROM conversations"))
    alpha, beta = ids[_sid("alpha")], ids[_sid("beta")]
    project = _rows(state, "SELECT project_key FROM conversations WHERE conv_id = ?", alpha)[0][0]
    _cli(root, "suppress", "--evidence", f"{alpha}:0-0", "--reason", "PROJECT_STOPPED")
    recorded = _rows(state, "SELECT conv_id, turn_start, turn_end, cohort, reason, "
                            "suppressed_at FROM evidence_suppressions")
    _write(home, "alpha", CHANGES[change], cwd)
    _cli(root, "plan-run", "--root", str(home))
    if layout != "current":
        _as_older(state, recorded, layout)
    return Profile(root, home, alpha, beta, str(project))


def _ref(conv: str, turn: int, text: str) -> str:
    return SpanRef.from_text(conv, turn, turn, text, 0, len(text)).format()


def _index_wholes(state: Path) -> set[str]:
    """Conversations the read-only index withholds whole (opened as every reader opens it)."""
    conn = connect(state / "blackboard.sqlite", readonly=True)
    try:
        index = SuppressionIndex.load(conn)
    finally:
        conn.close()
    return {conv for conv, spans in index.ranges.items() if (-1, -1) in spans}


needs_drop_column = pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 35),
                                       reason="the 0.1.0 layout needs ALTER TABLE DROP COLUMN")


@needs_drop_column
@pytest.mark.parametrize("layout", OLDER)
def test_an_older_shift_stays_withheld_before_and_after_the_upgrade(tmp_path: Path,
                                                                    layout: str) -> None:
    p = _profile(tmp_path, "insert", layout)
    board, projection = p.state / "blackboard.sqlite", p.state / "projection.sqlite"
    before = (_digest(board), _digest(projection))
    version = _rows(p.state, "SELECT MAX(version) FROM schema_migrations")[0][0]
    assert version == (9 if layout == "0.1.0" else 12)
    # Read-only commands never migrate: the restriction is applied in memory.
    assert not p.visible("sunflower") and p.visible("mariner")
    refused = p("show", _ref(p.alpha, 1, SUN), code=6)  # where the older build left the text
    assert refused["error"]["details"]["rule"] == "evidence.withdrawn"
    assert p("show", _ref(p.beta, 0, MAR))["text"] == MAR  # an unrelated chat still reopens
    assert _index_wholes(p.state) == {p.alpha}
    assert (_digest(board), _digest(projection)) == before
    assert not _rows(p.state, "SELECT 1 FROM sqlite_master WHERE name = ?", cs.UPGRADE_INDEX)
    assert max(v for (v,) in _rows(p.state, "SELECT version FROM schema_migrations")) == version

    # The first write command applies 013: the same hold, now durable, before anything else.
    run_id = p.plan()
    assert p.blocks() == {(p.alpha, 0, 0, "", "PROJECT_STOPPED"),  # the owner's row, as is
                          (p.alpha, -1, -1, wu.COHORT, "PROJECT_STOPPED")}
    assert _rows(p.state, "SELECT type, tbl_name FROM sqlite_master WHERE name = ?",
                 cs.UPGRADE_INDEX) == [("index", "run_evidence_pins")]
    assert not p.visible("sunflower") and p.visible("mariner")
    seen = p.claims(run_id)
    assert "sunflower" not in seen and "mariner" in seen
    with contextlib.closing(sqlite3.connect(board)) as db:
        assert wu.upgraded(db) and wu.pending(db) == {}  # upgraded: never judged again
    again = p.plan()
    assert p.blocks() == {(p.alpha, 0, 0, "", "PROJECT_STOPPED"),
                          (p.alpha, -1, -1, wu.COHORT, "PROJECT_STOPPED")}
    assert "sunflower" not in p.claims(again)

    # Carry from the upgraded profile into a fresh one that plans the changed transcript.
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.toml").write_text(PULL, encoding="utf-8")
    inbox = target / "inbox"
    shutil.copytree(p.home, inbox)
    fresh = str(_cli(target, "plan-run", "--root", str(inbox))["plan_id"])
    sealed = _digest(board)
    report = _cli(target, "carry-withdrawals", "--from-state", str(p.state), "--commit")
    assert _digest(board) == sealed  # the source is only read
    assert report["target"]["whole_blocks"] == 1 and report["target"]["range_blocks"] == 0
    carried = _claims(target, fresh)
    assert "sunflower" not in carried and "mariner" in carried


@needs_drop_column
@pytest.mark.parametrize("layout", OLDER)
def test_an_unchanged_transcript_keeps_its_exact_withdrawal(tmp_path: Path, layout: str) -> None:
    p = _profile(tmp_path, "none", layout)
    assert not p.visible("sunflower") and p.visible("nutshell") and p.visible("mariner")
    assert _index_wholes(p.state) == set()
    run_id = p.plan()
    assert p.blocks() == {(p.alpha, 0, 0, "", "PROJECT_STOPPED")}  # nothing added
    seen = p.claims(run_id)
    assert "sunflower" not in seen and "nutshell" in seen and "mariner" in seen
    # Upgraded: an ordinary append now keeps its neighbours (no whole hold, ever).
    _write(p.home, "alpha", CHANGES["append"], p.root / "fixture-repo")
    appended = p.plan()
    assert not [b for b in p.blocks() if b[1] == -1]
    seen = p.claims(appended)
    assert "sunflower" not in seen and "nutshell" in seen and "basic records" in seen


@needs_drop_column
@pytest.mark.parametrize("layout", OLDER)
def test_an_older_append_is_held_conservatively(tmp_path: Path, layout: str) -> None:
    """An older build's append cannot be told from a shift: the chat is withheld whole."""
    p = _profile(tmp_path, "append", layout)
    assert not p.visible("sunflower") and not p.visible("nutshell") and p.visible("mariner")
    run_id = p.plan()
    assert (p.alpha, -1, -1, wu.COHORT, "PROJECT_STOPPED") in p.blocks()
    seen = p.claims(run_id)
    assert "sunflower" not in seen and "nutshell" not in seen and "mariner" in seen


def test_an_append_by_this_build_never_holds_the_chat(tmp_path: Path) -> None:
    p = _profile(tmp_path, "append", "current")
    assert _index_wholes(p.state) == set()
    assert not p.visible("sunflower") and p.visible("nutshell")
    run_id = p.plan()
    assert p.blocks() == {(p.alpha, 0, 0, "", "PROJECT_STOPPED")}
    seen = p.claims(run_id)
    assert "sunflower" not in seen and "nutshell" in seen and "basic records" in seen


@needs_drop_column
@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX permissions that bind this user")
def test_a_sealed_older_profile_is_read_without_any_write(tmp_path: Path) -> None:
    p = _profile(tmp_path, "insert", "0.1.0")
    modes: dict[Path, int] = {}
    for path in [*p.root.rglob("*"), p.root]:
        modes[path] = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0o500 if path.is_dir() else 0o400)
    try:
        assert not os.access(p.state, os.W_OK)
        before = {f: _digest(f) for f in p.root.rglob("*") if f.is_file()}
        assert not p.visible("sunflower") and p.visible("mariner")
        assert p("show", _ref(p.beta, 0, MAR))["text"] == MAR
        assert p("show", _ref(p.alpha, 1, SUN), code=6)["error"]["details"]["rule"] == (
            "evidence.withdrawn")
        assert _index_wholes(p.state) == {p.alpha}
        assert {f: _digest(f) for f in p.root.rglob("*") if f.is_file()} == before
    finally:
        for path, mode in reversed(list(modes.items())):
            path.chmod(mode)


# -- synthetic boards --------------------------------------------------------------------
CANARY = "CANARY-upgrade-6c1d"
TEXTS = [f"turn {i} keeps the synthetic flag --keep-{i} in src/demo/mod{i}.py" for i in range(6)]
STORE = "claude_code:aaaaaaaaaaaa"


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_board(path: Path, upto: int | None = 12) -> sqlite3.Connection:
    """A board migrated through ``upto`` whose synthetic rows keep every foreign key (the
    migration runner checks the whole board before it records a version)."""
    conn = connect(path)
    migrations = load_migrations()
    migrate(conn, migrations[:upto] if upto else migrations)
    return conn


def add_chat(conn: sqlite3.Connection, native: str, revision: str | None = "snap-1") -> str:
    conv = conv_id_for("claude_code", native, STORE)
    conn.execute(
        "INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, kind, status, "
        "discovered_at) VALUES (?, 'claude_code', ?, 'jsonl_dir', 'READY', 'now')",
        (STORE, f"/{CANARY}/root"))
    if revision is not None:
        conn.execute(
            "INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, digest, "
            "created_at) VALUES (?, ?, 'file_copy', ?, ?, 'now')",
            (revision, STORE, f"/{CANARY}/{revision}", h(revision)))
    conn.execute(
        "INSERT INTO conversations (conv_id, store_id, snapshot_id, native_id, title, "
        "project_key, turn_count, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, '{}')",
        (conv, STORE, revision, native, CANARY, CANARY, len(TEXTS)))
    for i, text in enumerate(TEXTS):
        conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                     "text_hash) VALUES (?, ?, ?, 'human_typed', ?)", (f"{conv}-{i}", conv, i,
                                                                       h(text)))
    return conv


def froze(conn: sqlite3.Connection, run: str, conv: str, revision: str | None, *,
          pin: bool = True, segments: int = 1) -> None:
    """What ``plan-run`` records when it freezes ``conv`` at source ``revision``."""
    conn.execute("INSERT OR IGNORE INTO runs (run_id, status, created_at) "
                 "VALUES (?, 'COMPLETED', 'now')", (run,))
    conn.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, segment_count, "
                 "updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, ?, 'now')",
                 (run, conv, 50 * max(segments, 1), segments))
    for i in range(segments):
        conn.execute(
            "INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, turn_end, "
            "state, updated_at, pinned_project, source_rev) "
            "VALUES (?, ?, ?, ?, ?, 'MAPPED_SIGNAL', 'now', ?, ?)",
            (run, conv, i, 50 * i, 50 * i + 50, CANARY, revision))
    if pin and revision is not None:
        conn.execute(
            "INSERT INTO run_evidence_pins (run_id, conv_id, pin_hash, source_revision, "
            "project_key, privacy_lane, turn_count) VALUES (?, ?, ?, ?, ?, 'local_only', 6)",
            (run, conv, h(f"{run}/{conv}/{revision}"), revision, CANARY))


def shifted(conn: sqlite3.Connection, native: str) -> str:
    """Frozen at snap-1, then re-imported at snap-2 by a build that kept every range."""
    conv = add_chat(conn, native, revision="snap-2")
    froze(conn, "run_1", conv, "snap-1")
    froze(conn, "run_2", conv, "snap-2")
    return conv


def steady(conn: sqlite3.Connection, native: str) -> str:
    conv = add_chat(conn, native, revision="snap-1")
    froze(conn, "run_1", conv, "snap-1")
    froze(conn, "run_2", conv, "snap-1")  # an unchanged rescan keeps the revision
    return conv


def block(conn: sqlite3.Connection, conv: str, start: int = -1, end: int = -1,
          reason: str = "PROJECT_STOPPED") -> None:
    conn.execute(
        "INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, cohort, reason, "
        "suppressed_at) VALUES (?, ?, ?, ?, ?, 'now')", (conv, start, end, CANARY, reason))


def ref(conv: str, start: int, end: int | None = None) -> str:
    return f"{conv}:{start}-{start if end is None else end}#0-4@0a1b2c3d"


def tomb_decision(conn: sqlite3.Connection, decision: str, refs: list[str], *,
                  project: str = CANARY, reason: str = "BIO_CORRECTION") -> None:
    conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                 "span_refs_json, created_at) VALUES (?, ?, ?, ?, 'now')",
                 (decision, CANARY, CANARY, json.dumps(refs)))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, suppressed_at) VALUES (?, 'decision', ?, ?, ?, 'ACTIVE', 'now')",
        (project, decision, CANARY, reason))


def tomb_artifact(conn: sqlite3.Connection, artifact: str, refs: list[str], *,
                  verified: int = 1, reason: str = "NOISE_COHORT") -> None:
    kind = "memory_map" if artifact.startswith("ar_mm_") else "knowledge_doc"
    conn.execute("INSERT OR IGNORE INTO objects (hash, kind, size_bytes, body, created_at) "
                 "VALUES (?, 'text', 0, x'', 'now')", (h(CANARY),))
    conn.execute(
        "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
        "created_at, updated_at) VALUES (?, ?, ?, ?, 'local_only', 'RETRACTED', 'now', 'now')",
        (artifact, kind, CANARY, h(CANARY)))
    for one in refs:
        conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, role, verified) "
                     "VALUES (?, ?, 'pullback', ?)", (artifact, one, verified))
    conn.execute(
        "INSERT INTO artifact_suppressions (project_key, target_kind, target_id, cohort, "
        "reason, prior_status, artifact_version, body_hash, evidence_hash, suppressed_at) "
        "VALUES (?, 'artifact', ?, ?, ?, 'VERIFIED', 1, ?, ?, 'now')",
        (CANARY, artifact, CANARY, reason, h(CANARY), h(artifact)))


def table(conn: sqlite3.Connection, name: str) -> list[tuple[Any, ...]]:
    return sorted(tuple(r) for r in conn.execute(f'SELECT * FROM "{name}"'))


def upgrade_rows(conn: sqlite3.Connection) -> dict[str, str]:
    return {str(c): str(r) for c, a, b, r in conn.execute(
        "SELECT conv_id, turn_start, turn_end, reason FROM evidence_suppressions "
        "WHERE cohort = ?", (wu.COHORT,)) if (a, b) == (-1, -1)}


def wholes(conn: sqlite3.Connection) -> set[str]:
    index = SuppressionIndex.load(conn)
    return {conv for conv, spans in index.ranges.items() if (-1, -1) in spans}


def mixed_board(conn: sqlite3.Connection) -> tuple[dict[str, str], set[str]]:
    """Every kind of withdrawal on revised and steady chats; returns (in doubt, whole)."""
    with immediate(conn):
        ranged = shifted(conn, "s-range")
        block(conn, ranged, 2, 3)
        decided = shifted(conn, "s-decision")
        tomb_decision(conn, "dr_1", [ref(decided, 4)])
        pulled = shifted(conn, "s-artifact")
        tomb_artifact(conn, "ar_kd_1", [ref(pulled, 1)])
        both = shifted(conn, "s-both")
        block(conn, both, 0, 0, reason="TIER0_COMPLIANCE")
        tomb_decision(conn, "dr_2", [ref(both, 5)], reason="BIO_CORRECTION")
        # Not in doubt: one revision, an owner's whole block, a memory map's other
        # citations, a decision of another project, unverified evidence, a malformed ref and
        # a revised chat that nobody withdrew from.
        kept = steady(conn, "s-steady")
        block(conn, kept, 1, 1)
        whole = shifted(conn, "s-whole")
        block(conn, whole)
        block(conn, whole, 2, 2)
        mapped = shifted(conn, "s-map")
        tomb_artifact(conn, "ar_mm_1", [ref(mapped, 2)])
        other = shifted(conn, "s-other-project")
        tomb_decision(conn, "dr_3", [ref(other, 1)], project="another-project")
        loose = shifted(conn, "s-unverified")
        tomb_artifact(conn, "ar_kd_2", [ref(loose, 1)], verified=0)
        broken = shifted(conn, "s-broken")
        tomb_decision(conn, "dr_4", [f"{broken}:1-1#0-4", "not a ref"])
        shifted(conn, "s-untouched")
    doubt = {ranged: "PROJECT_STOPPED", decided: "BIO_CORRECTION", pulled: "NOISE_COHORT",
             both: "BIO_CORRECTION"}  # several reasons: the first in sort order
    return doubt, {whole}


@pytest.mark.parametrize("upto", [8, 9, 10, 11, 12])
def test_013_records_exactly_what_readers_withhold_before_it(tmp_path: Path, upto: int) -> None:
    conn = make_board(tmp_path / "b.sqlite", upto)
    doubt, whole = mixed_board(conn)
    assert wu.pending(conn) == wu.in_doubt(conn) == doubt
    assert wholes(conn) == set(doubt) | whole  # in memory, nothing written
    assert upgrade_rows(conn) == {}
    before = {t: table(conn, t) for t in ("evidence_suppressions", "artifact_suppressions",
                                          "decision_records", "artifact_evidence", "events",
                                          "run_evidence_pins", "segment_ledger", "runs",
                                          "conversations")}
    assert migrate(conn) == list(range(upto + 1, LATEST + 1))
    assert upgrade_rows(conn) == doubt
    for name, rows in before.items():  # earlier rows are never changed or removed
        after = table(conn, name)
        assert set(rows) <= set(after), name
        if name != "evidence_suppressions":
            assert after == rows, name
    added = set(table(conn, "evidence_suppressions")) - set(before["evidence_suppressions"])
    assert {(r[0], r[1], r[2], r[3], r[4]) for r in added} == {
        (conv, -1, -1, wu.COHORT, reason) for conv, reason in doubt.items()}
    assert wu.pending(conn) == {} and wholes(conn) == set(doubt) | whole
    assert migrate(conn) == [] and upgrade_rows(conn) == doubt


def test_after_013_a_new_revision_is_never_held(tmp_path: Path) -> None:
    conn = make_board(tmp_path / "b.sqlite", None)
    assert wu.upgraded(conn)
    with immediate(conn):  # an append by this build: a second revision, the range kept
        conv = shifted(conn, "s-append")
        block(conn, conv, 2, 2)
        tomb_decision(conn, "dr_1", [ref(conv, 4)])
    assert wu.in_doubt(conn) == {conv: "BIO_CORRECTION"}  # what 013 would have recorded
    assert wu.pending(conn) == {} and wholes(conn) == set()
    conn.execute(f'DROP INDEX "{cs.UPGRADE_INDEX}"')  # without the marker: fail closed
    assert wu.pending(conn) == {conv: "BIO_CORRECTION"} and wholes(conn) == {conv}


@pytest.mark.parametrize("table_name", cs.CURRENT_TABLES)
def test_the_marker_needs_every_current_table(tmp_path: Path, table_name: str) -> None:
    conn = make_board(tmp_path / "b.sqlite", None)
    with immediate(conn):
        conv = shifted(conn, "s-shift")
        block(conn, conv, 1, 1)
        conn.execute(f'DROP TABLE "{table_name}"')
    assert not wu.upgraded(conn) and wholes(conn) == {conv}


HISTORIES: dict[str, tuple[str | None, list[tuple[str, str | None, bool, int]]]] = {
    # current revision, then (run, revision, pinned, segments) per frozen run
    "pins_only": ("snap-2", [("run_1", "snap-1", True, 0), ("run_2", "snap-2", True, 0)]),
    "segments_only": ("snap-2", [("run_1", "snap-1", False, 1), ("run_2", "snap-2", False, 2)]),
    "after_last_run": ("snap-2", [("run_1", "snap-1", True, 1)]),
    "no_current_revision": (None, [("run_1", "snap-1", True, 1)]),
    "reverted": ("snap-1", [("run_1", "snap-1", True, 1), ("run_2", "snap-2", True, 1),
                            ("run_3", "snap-1", True, 1)]),
}
EXACT: dict[str, tuple[str | None, list[tuple[str, str | None, bool, int]]]] = {
    "one_revision": ("snap-1", [("run_1", "snap-1", True, 1), ("run_2", "snap-1", True, 2)]),
    "unparseable_run": ("snap-1", [("run_1", "snap-1", True, 1), ("run_2", None, False, 1)]),
    "never_frozen": ("snap-1", []),
}


@pytest.mark.parametrize("history", sorted(HISTORIES) + sorted(EXACT))
def test_recorded_history_decides_the_doubt(tmp_path: Path, history: str) -> None:
    current, runs = {**HISTORIES, **EXACT}[history]
    conn = make_board(tmp_path / "state" / "blackboard.sqlite", 9)
    with immediate(conn):
        conv = add_chat(conn, "s-history", revision=current)
        for run, revision, pinned, segments in runs:
            froze(conn, run, conv, revision, pin=pinned, segments=segments)
        block(conn, conv, 4, 5)
    expected = {conv: "PROJECT_STOPPED"} if history in HISTORIES else {}
    assert wu.pending(conn) == expected
    conn.close()
    # The sealed carry source reaches the same verdict with its allowlisted reads.
    assert cs.read_source(tmp_path / "state").revised == set(expected)


UNREADABLE = {
    "pins_view": "DROP TABLE run_evidence_pins; CREATE VIEW run_evidence_pins AS SELECT "
                 "conv_id, snapshot_id AS source_revision FROM conversations",
    "segments_view": "DROP TABLE segment_ledger; CREATE VIEW segment_ledger AS SELECT "
                     "conv_id, snapshot_id AS source_rev FROM conversations",
    "no_pins": "DROP TABLE run_evidence_pins",
    "no_source_rev": "DROP TABLE segment_ledger; CREATE TABLE segment_ledger (run_id, conv_id, "
                     "segment_idx, turn_start, turn_end, state, updated_at)",
}


@pytest.mark.parametrize("case", sorted(UNREADABLE))
def test_unreadable_history_holds_every_ranged_chat(tmp_path: Path, case: str) -> None:
    conn = make_board(tmp_path / "b.sqlite", 9)
    with immediate(conn):
        kept = steady(conn, "s-steady")  # one revision: exact if it could be read
        block(conn, kept, 2, 2)
        whole = steady(conn, "s-whole")
        block(conn, whole)
        steady(conn, "s-untouched")
    conn.executescript(UNREADABLE[case])
    assert wu.pending(conn) == {kept: "PROJECT_STOPPED"}
    assert wholes(conn) == {kept, whole}


def test_reads_cover_every_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wu, "BATCH", 2)
    conn = make_board(tmp_path / "b.sqlite", 9)
    expected = {}
    with immediate(conn):
        for i in range(5):
            conv = shifted(conn, f"s-shift-{i}")
            block(conn, conv, 1, 1)
            expected[conv] = "PROJECT_STOPPED"
        for i in range(3):
            block(conn, steady(conn, f"s-steady-{i}"), 1, 1)
    assert wu.pending(conn) == expected


def test_a_failing_revision_read_is_never_ignored(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    conn = make_board(tmp_path / "b.sqlite", 9)
    with immediate(conn):
        block(conn, shifted(conn, "s-shift"), 1, 1)
    broken = cs.SOURCE_SQL["pin_revisions"].replace("c.snapshot_id", "c.no_such_column")
    monkeypatch.setitem(cs.SOURCE_SQL, "pin_revisions", broken)
    with pytest.raises(sqlite3.OperationalError):
        SuppressionIndex.load(conn)


# -- the migration: atomic, first, once ----------------------------------------------------
def _older_board(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    path = tmp_path / "b.sqlite"
    conn = make_board(path, 12)
    with immediate(conn):
        conv = shifted(conn, "s-shift")
        block(conn, conv, 1, 1)
    conn.close()
    return path, {conv: "PROJECT_STOPPED"}


def test_013_holds_come_first_in_its_own_writer_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, doubt = _older_board(tmp_path)
    seen: list[str] = []
    real = wu.record

    def step(conn: sqlite3.Connection) -> int:
        assert conn.in_transaction
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                                (cs.UPGRADE_INDEX,)).fetchone()  # before 013's statements
        seen.append("step")
        return real(conn)

    monkeypatch.setitem(mig.STEPS, (13, "withdrawal_upgrade_holds"), step)
    conn = connect(path)
    assert migrate(conn) == [13, 14, 15, 16, 17] and seen == ["step"]
    assert upgrade_rows(conn) == doubt and not conn.in_transaction


@pytest.mark.parametrize("fault", ["step", "statement"])
def test_a_failed_013_leaves_no_hold_and_retries_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    path, doubt = _older_board(tmp_path)
    conn = connect(path)
    migrations = load_migrations()
    thirteen = migrations[12]
    if fault == "step":
        def step(c: sqlite3.Connection) -> int:
            wu.record(c)
            raise RuntimeError("interrupted after recording")

        monkeypatch.setitem(mig.STEPS, (13, thirteen.name), step)
        with pytest.raises(RuntimeError):
            migrate(conn)
        monkeypatch.undo()
    else:
        bad = Migration(13, thirteen.name, thirteen.sql + "\nSELECT no_such_function();\n")
        with pytest.raises(sqlite3.OperationalError):
            migrate(conn, [*migrations[:12], bad])
    assert not conn.in_transaction and schema_version(conn) == 12
    assert upgrade_rows(conn) == {} and not wu.upgraded(conn)
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert migrate(conn) == [13, 14, 15, 16, 17] and upgrade_rows(conn) == doubt


def test_the_loser_of_a_migration_race_records_nothing(tmp_path: Path) -> None:
    path, doubt = _older_board(tmp_path)
    winner, loser = connect(path), connect(path)
    assert 13 not in mig.applied_versions(loser)  # the loser decided 013 was pending ...
    assert migrate(winner) == [13, 14, 15, 16, 17]
    assert mig._apply(loser, load_migrations()[12]) is False  # recheck inside BEGIN IMMEDIATE
    assert not loser.in_transaction and upgrade_rows(loser) == doubt
    assert loser.execute("SELECT COUNT(*) FROM evidence_suppressions WHERE cohort = ?",
                         (wu.COHORT,)).fetchone()[0] == 1


def test_concurrent_upgrades_record_each_hold_once(tmp_path: Path) -> None:
    path, doubt = _older_board(tmp_path)
    errors: list[BaseException] = []
    applied: list[list[int]] = []
    barrier = threading.Barrier(4, timeout=30)

    def worker() -> None:
        try:
            conn = connect(path)
            barrier.wait()
            applied.append(migrate(conn))
            conn.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors and sorted(v for got in applied for v in got) == [13, 14, 15, 16, 17]
    conn = connect(path)
    assert upgrade_rows(conn) == doubt
    assert conn.execute("SELECT COUNT(*) FROM evidence_suppressions WHERE cohort = ?",
                        (wu.COHORT,)).fetchone()[0] == 1


def test_holds_recorded_inside_a_nested_savepoint_roll_back_with_it(tmp_path: Path) -> None:
    path, doubt = _older_board(tmp_path)
    conn = connect(path)
    with pytest.raises(RuntimeError), immediate(conn), immediate(conn):
        assert wu.in_doubt(conn) == doubt
        assert wu.record(conn) == 1 and upgrade_rows(conn) == doubt
        assert wu.record(conn) == 0  # idempotent within the same transaction
        raise RuntimeError("caller rolled back")
    assert upgrade_rows(conn) == {} and not conn.in_transaction
    assert sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_temp_master")) == []


def test_the_013_index_is_the_documented_marker() -> None:
    sql = load_migrations()[12]
    assert (sql.version, sql.name) == (13, "withdrawal_upgrade_holds")
    assert (13, sql.name) in mig.STEPS
    assert f"CREATE INDEX IF NOT EXISTS {cs.UPGRADE_INDEX}" in sql.sql
    assert "ON run_evidence_pins (conv_id, source_revision)" in sql.sql


# -- read-only use of an older board -------------------------------------------------------
@pytest.fixture()
def sealed_dir(tmp_path: Path) -> Iterator[Path]:
    folder = tmp_path / "sealed"
    folder.mkdir()
    yield folder
    for path in [folder, *folder.iterdir()]:
        path.chmod(0o700 if path.is_dir() else 0o600)


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX permissions that bind this user")
def test_a_sealed_board_is_restricted_in_memory_only(sealed_dir: Path) -> None:
    path = sealed_dir / "blackboard.sqlite"
    conn = make_board(path, 9)
    with immediate(conn):
        conv = shifted(conn, "s-shift")
        block(conn, conv, 1, 1)
        other = steady(conn, "s-steady")
        block(conn, other, 1, 1)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    path.chmod(0o400)
    sealed_dir.chmod(0o500)
    before = _digest(path)
    reader = connect(path, readonly=True)
    try:
        index = SuppressionIndex.load(reader)
        assert set(index.ranges[conv]) == {(1, 1), (-1, -1)} and index.ranges[other] == [(1, 1)]
        assert index.blocks_ref(ref(conv, 0)) and not index.blocks_ref(ref(other, 0))
        assert not reader.execute("SELECT name FROM sqlite_temp_master").fetchall()
    finally:
        reader.close()
    assert _digest(path) == before and sorted(p.name for p in sealed_dir.iterdir()) == [
        "blackboard.sqlite"]


# -- the sealed carry source ---------------------------------------------------------------
def _carry_boards(tmp_path: Path, upto: int | None) -> str:
    old = make_board(tmp_path / "old" / "blackboard.sqlite", upto)
    with immediate(old):
        conv = shifted(old, "s-shift")
        block(old, conv, 1, 1)
    old.close()
    return conv


@pytest.mark.parametrize(("upto", "revised"), [(9, True), (12, True), (None, False)])
def test_carry_reads_a_board_without_013_like_an_older_build(tmp_path: Path,
                                                             upto: int | None,
                                                             revised: bool) -> None:
    conv = _carry_boards(tmp_path, upto)
    source = cs.read_source(tmp_path / "old")
    assert source.revised == ({conv} if revised else set())


def test_carry_from_a_pre_013_board_stays_on_the_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _carry_boards(tmp_path, 12)
    seen: list[str] = []
    real_connect = sqlite3.connect

    def traced(target: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(target, *args, **kwargs)
        if "/old/" in str(target).replace("\\", "/"):
            assert str(target).endswith("?" + cs.SOURCE_URI_FLAGS) and kwargs.get("uri")
            conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(cs.sqlite3, "connect", traced)
    cs.read_source(tmp_path / "old")
    allowed = [s.split("?")[0] for s in cs.SOURCE_SQL.values()] + list(cs.SOURCE_PRAGMAS)
    allowed.append("-- PRAGMA table_info=")  # the nested body of pragma_table_info()
    assert seen
    for statement in seen:
        flat = " ".join(statement.split())
        assert any(flat.startswith(" ".join(p.split())) for p in allowed), statement
    revision_reads = [s for s in seen for name in ("pin_revisions", "segment_revisions")
                      if " ".join(s.split()).startswith(
                          " ".join(cs.SOURCE_SQL[name].split("?")[0].split()))]
    assert len(revision_reads) == 2
