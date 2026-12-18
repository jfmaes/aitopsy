"""Golden ``carry-withdrawals``: real older and fresh profiles through the real CLI.

The older profile is a completed Mode A run whose owner withdrew a whole chat, a turn
range, a decision and a compiled artifact with ``aitopsy suppress``. The fresh private
``work_pull`` profile plans the same chats from a different root, with one turn inserted
ahead of the withdrawn text, the withdrawn words repeated later, one withdrawn turn
edited, an older-only chat and a new-only chat that reuses the withdrawn words.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
from contextlib import redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.board import suppressions as sup
from aitopsy.board.carry_source import ERROR_CODES, CarryError
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.cli import build_parser
from aitopsy.cli import run as cli_run
from aitopsy.pipeline import carry_withdrawals as cw
from aitopsy.sources._util import conv_id_for, store_id_for

OLD_ONLY = "eeeeeeee-0000-4000-8000-00000000e005"
CHANGED = "ffffffff-0000-4000-8000-00000000f006"
NEW_ONLY = "99999999-0000-4000-8000-000000009007"
COHORT_CANARY = "cohort-canary-41c9"
OPENING = ("user", "Before anything else, which Python version does the demo repo target")
CHANGED_DIALOG = [
    ("user", "Please rename the cache flag to --cache-dir in src/demo/cli.py today"),
    ("assistant", "Renamed the cache flag to --cache-dir in src/demo/cli.py and its help."),
    ("user", "Thanks, now mention --cache-dir in the README usage section"),
    ("assistant", "Documented --cache-dir in the README usage section."),
]
EDITED = ("assistant", "Renamed the cache flag to --cache-path in src/demo/cli.py instead.")
OLD_ONLY_DIALOG = [
    ("user", "Draft a changelog entry for the 2.3 release of the demo package"),
    ("assistant", "Added a 2.3 changelog entry covering the loader and retry fixes."),
]
UNRELATED = [
    ("user", "Unrelated: how do I list installed packages with uv pip"),
    ("assistant", "Run uv pip list to print the installed packages."),
    fr.LONG[4],
    fr.LONG[5],
]
WITHDRAWN_CLAIMS = ("retry_with_backoff", "--maxfail=1")


@dataclass(slots=True)
class Profiles:
    old: gd.Cli
    new: gd.Cli
    old_ids: dict[str, str]
    plan_id: str
    secrets: tuple[str, ...]


def _board_rows(state: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{state / 'blackboard.sqlite'}?mode=ro&immutable=1", uri=True)
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _tree(root: Path) -> dict[str, str]:
    """Every file (sidecars included) with its SHA-256: a dry run must not change one."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _profiles(tmp_path: Path) -> Profiles:
    old_home = tmp_path / "old-root" / "home"
    fr.claude_session(old_home, fr.SESSION_MAIN, fr.LONG)
    fr.claude_session(old_home, fr.SESSION_SHORT, fr.SHORT)
    fr.claude_session(old_home, OLD_ONLY, OLD_ONLY_DIALOG)
    fr.claude_session(old_home, CHANGED, CHANGED_DIALOG)
    fr.codex_rollout(old_home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    old = gd.pull_cli(tmp_path / "old")
    _plan, run = gd.mode_a(old, old_home)
    assert run["status"] == "COMPLETED", run
    ids = dict(_board_rows(old.state_dir, "SELECT native_id, conv_id FROM conversations"))
    decisions = _board_rows(old.state_dir, "SELECT decision_id, statement, span_refs_json "
                                           "FROM decision_records")
    codex_decision = next(d for d, s, r in decisions if ids[fr.SESSION_CODEX] in r)
    rule_artifact = next(a for (a,) in _board_rows(
        old.state_dir, "SELECT artifact_id FROM artifacts WHERE kind = 'rule'"))
    assert any(c in s for _d, s, _r in decisions for c in WITHDRAWN_CLAIMS)
    old("suppress", "--conv-ids", ids[fr.SESSION_SHORT], "--cohort", COHORT_CANARY)
    old("suppress", "--conv-ids", ids[OLD_ONLY])
    old("suppress", "--evidence", f"{ids[fr.SESSION_MAIN]}:4-5")
    old("suppress", "--evidence", f"{ids[CHANGED]}:1-1", "--reason", "BIO_CORRECTION")
    assert old("suppress", "--ids", codex_decision)["applied"]["decisions_suppressed"] == 1
    assert old("suppress", "--ids", rule_artifact)["applied"]["artifacts_suppressed"] == 1

    new_home = tmp_path / "new-root" / "moved" / "profile"
    fr.claude_session(new_home, fr.SESSION_MAIN, [OPENING, *fr.LONG, fr.LONG[4], fr.LONG[5]])
    fr.claude_session(new_home, fr.SESSION_SHORT, fr.SHORT)
    fr.claude_session(new_home, CHANGED, [CHANGED_DIALOG[0], EDITED, *CHANGED_DIALOG[2:]])
    fr.claude_session(new_home, NEW_ONLY, UNRELATED)
    fr.codex_rollout(new_home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    new = gd.pull_cli(tmp_path / "new")
    plan = new("plan-run", "--root", str(new_home))
    assert plan["status"] == "FROZEN", plan
    new_ids = [c for (c,) in _board_rows(new.state_dir, "SELECT conv_id FROM conversations")]
    secrets = (str(tmp_path), COHORT_CANARY, codex_decision, rule_artifact, *ids.values(),
               *ids, NEW_ONLY, *new_ids, "OPERATOR_RETRACT", "BIO_CORRECTION", "claude_code",
               "codex", "pytest", "blackboard")
    return Profiles(old, new, ids, plan["plan_id"], secrets)


def carry(state: Path | None, config: Path, from_state: Path, *extra: str,
          as_json: bool = True) -> tuple[int, str, str]:
    argv = ["carry-withdrawals", "--from-state", str(from_state), *extra, "--config",
            str(config)]
    if state is not None:
        argv += ["--state-dir", str(state)]
    if as_json:
        argv.append("--json")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stderr(err):
        code = cli_run(argv, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _clean(p: Profiles, *texts: str) -> None:
    for text in texts:
        for secret in p.secrets:
            assert secret not in text, secret


def _ok(p: Profiles, *extra: str) -> dict[str, Any]:
    code, out, err = carry(p.new.state_dir, p.new.config, p.old.state_dir, *extra)
    _clean(p, out, err)
    payload = json.loads(out)
    assert code == 0 and payload["ok"] and payload["command"] == "carry-withdrawals", payload
    assert set(payload) == {"ok", "command", "data"}
    return payload["data"]


def _refused(p: Profiles, code: str, *argv_extra: str, state: Path | None = None,
             from_state: Path | None = None) -> None:
    rc, out, err = carry(state, p.new.config, from_state or p.old.state_dir, *argv_extra)
    _clean(p, out, err)
    payload = json.loads(out)
    assert not payload["ok"] and payload["error"]["code"] == code, payload
    assert payload["error"]["details"] == {} and rc == payload["error"]["exit_code"]
    assert payload["error"]["message"] == CarryError(code).message


def _blocks(p: Profiles) -> list[tuple[Any, ...]]:
    return _board_rows(p.new.state_dir,
                       "SELECT c.native_id, e.turn_start, e.turn_end, e.reason, e.cohort "
                       "FROM evidence_suppressions e JOIN conversations c "
                       "ON c.conv_id = e.conv_id ORDER BY 1, 2, 3")


EXPECTED_BLOCKS = [
    (fr.SESSION_MAIN, 5, 6, "OPERATOR_RETRACT", cw.COHORT),  # moved by the opening turn
    (fr.SESSION_MAIN, 12, 12, "OPERATOR_RETRACT", cw.COHORT),  # withdrawn rule artifact
    (fr.SESSION_SHORT, -1, -1, "OPERATOR_RETRACT", cw.COHORT),
    (fr.SESSION_CODEX, 1, 1, "OPERATOR_RETRACT", cw.COHORT),  # withdrawn decision, same turn
    (CHANGED, -1, -1, "BIO_CORRECTION", cw.CONSERVATIVE_COHORT),  # edited: withheld whole
]


def test_preview_commit_and_noop_preview_on_real_profiles(tmp_path: Path) -> None:
    p = _profiles(tmp_path)
    old_tree, new_tree = _tree(p.old.state_dir), _tree(p.new.state_dir)
    config = p.new.config.read_bytes()

    preview = _ok(p)
    assert _tree(p.old.state_dir) == old_tree and _tree(p.new.state_dir) == new_tree
    assert p.new.config.read_bytes() == config
    assert preview["dry_run"] is True and preview["commit"] is False
    assert preview["source"] == {
        "evidence_blocks": 4, "whole_blocks": 2, "range_blocks": 2, "tombstones": 4,
        "decision_tombstones": 2, "artifact_tombstones": 2, "map_tombstones": 0,
        "tombstone_refs": 4, "conversations": 5}
    assert preview["matched"] == {
        "conversations": 4, "whole_blocks": 1, "ranges": 6, "ranges_exact": 5,
        "ranges_moved": 3, "ranges_repeated": 0, "ranges_withheld": 1,
        "ranges_unanchored": 0, "tombstones": 4}
    assert preview["absent"] == {"conversations": 1, "whole_blocks": 1, "ranges": 0,
                                 "tombstones": 0}
    assert preview["ambiguous"] == {"conversations": 0}
    assert set(preview["unresolved"].values()) == {0}
    assert preview["target"] == {
        "conversations": 4, "whole_blocks": 1, "range_blocks": 3, "conservative_blocks": 1,
        "planned": 5, "existing": 0, "additions": 5, "added": 0}
    assert preview["review"] == 1 and preview["next"] == cw.NEXT_PREVIEW

    # Text mode prints the same closed counters and nothing else.
    code, out, err = carry(p.new.state_dir, p.new.config, p.old.state_dir, as_json=False)
    assert code == 0
    _clean(p, out, err)
    assert _tree(p.new.state_dir) == new_tree

    done = _ok(p, "--commit")
    assert done["commit"] is True and done["dry_run"] is False
    assert done["target"]["added"] == 5 and done["next"] == cw.NEXT_COMMIT
    assert _blocks(p) == EXPECTED_BLOCKS
    assert _tree(p.old.state_dir) == old_tree  # the older profile is never written
    changed = {k for k, v in _tree(p.new.state_dir).items() if new_tree.get(k) != v}
    assert changed == {"blackboard.sqlite"}, changed
    # Neither the older cohort label nor any older id reaches the new board.
    blob = (p.new.state_dir / "blackboard.sqlite").read_bytes()
    assert COHORT_CANARY.encode() not in blob
    assert not any(old_id.encode() in blob for old_id in p.old_ids.values())

    again = _ok(p)
    assert again["target"] == {**preview["target"], "existing": 5, "additions": 0}
    assert again["next"] == cw.NEXT_NOOP and again["review"] == 1
    assert _ok(p, "--commit")["target"]["added"] == 0  # idempotent
    assert _blocks(p) == EXPECTED_BLOCKS


def test_fresh_run_does_not_reintroduce_withdrawn_knowledge(tmp_path: Path) -> None:
    p = _profiles(tmp_path)
    assert _ok(p, "--commit")["target"]["added"] == 5
    gd.drain_queue(p.new)
    assert gd.finish_run(p.new, p.plan_id)["status"] == "COMPLETED"
    statements = [s for (s,) in _board_rows(p.new.state_dir,
                                            "SELECT statement FROM decision_records")]
    assert not [s for s in statements for c in WITHDRAWN_CLAIMS if c in s], statements
    blocks = {}
    for conv, start, end in _board_rows(p.new.state_dir, "SELECT conv_id, turn_start, "
                                                         "turn_end FROM evidence_suppressions"):
        blocks.setdefault(conv, []).append((start, end))
    cited = [r for (raw,) in _board_rows(p.new.state_dir,
                                         "SELECT span_refs_json FROM active_decisions")
             for r in json.loads(raw)]
    cited += [r for (r,) in _board_rows(p.new.state_dir, "SELECT e.span_ref FROM "
                                        "artifact_evidence e JOIN artifacts a USING "
                                        "(artifact_id) WHERE a.status <> 'RETRACTED'")]
    assert not [r for r in cited if sup.covered(blocks, r)], cited


def test_real_older_board_is_read_through_the_allowlist_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.board import carry_source

    p = _profiles(tmp_path)
    old_uri = (p.old.state_dir / "blackboard.sqlite").resolve().as_uri()
    seen: list[str] = []
    real_connect = sqlite3.connect

    def traced(target: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(target, *args, **kwargs)
        if str(target).startswith(old_uri):
            assert str(target) == f"{old_uri}?{carry_source.SOURCE_URI_FLAGS}"
            conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced)
    _ok(p, "--commit")
    allowed = [s.split("?")[0] for s in carry_source.SOURCE_SQL.values()]
    allowed += [*carry_source.SOURCE_PRAGMAS, "-- PRAGMA table_info="]
    assert len(seen) > len(carry_source.SOURCE_SQL)
    for statement in seen:
        assert any(" ".join(statement.split()).startswith(" ".join(a.split()))
                   for a in allowed), statement
    # The real board holds candidates, objects, statements and titles; none were selected.
    assert not [s for s in seen for table in ("candidates", "objects", "projection",
                                              "episodes", "occurrences", "sink_outbox")
                if f" {table}" in s]


def test_schema_009_board_from_an_older_build(tmp_path: Path) -> None:
    new_home = tmp_path / "new-root" / "home"
    fr.claude_session(new_home, fr.SESSION_MAIN, [OPENING, *fr.LONG])
    fr.codex_rollout(new_home, fr.SESSION_CODEX, fr.CODEX_DIALOG)
    new = gd.pull_cli(tmp_path / "new")
    assert new("plan-run", "--root", str(new_home))["status"] == "FROZEN"
    chats = {native: (adapter, [h for (h,) in _board_rows(
        new.state_dir, "SELECT text_hash FROM events WHERE conv_id = ? ORDER BY turn_index",
        (conv,))]) for conv, native, adapter in _board_rows(
        new.state_dir, "SELECT c.conv_id, c.native_id, s.adapter_id FROM conversations c "
                       "JOIN source_stores s USING (store_id)")}

    old_state = tmp_path / "old-0.1.0"
    conn = connect(old_state / "blackboard.sqlite")
    migrate(conn, load_migrations()[:9])  # the 0.1.0 layout: migrations 001-009
    conn.execute("PRAGMA foreign_keys = OFF")
    old_ids: dict[str, str] = {}
    with immediate(conn):
        for native, (adapter, hashes) in chats.items():
            store = store_id_for(adapter, tmp_path / "old-root" / adapter)
            conn.execute("INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, "
                         "kind, status, discovered_at) VALUES (?, ?, 'r', 'k', 'READY', 'now')",
                         (store, adapter))
            conv = old_ids[native] = conv_id_for(adapter, native, store)
            older = hashes[1:] if native == fr.SESSION_MAIN else hashes  # no opening turn
            conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, title) "
                         "VALUES (?, ?, ?, ?)", (conv, store, native, COHORT_CANARY))
            for i, digest in enumerate(older):
                conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                             "text_hash) VALUES (?, ?, ?, 'assistant', ?)",
                             (f"{conv}-{i}", conv, i, digest))
        codex_store = store_id_for("codex", tmp_path / "old-root" / "codex")
        wrapper = conv_id_for("t3_code", "thread-wrapper", "t3_code:000000000000")
        conn.execute("INSERT INTO source_chat_members (store_id, native_hash, conv_id, "
                     "snapshot_id) VALUES (?, ?, ?, 's')",
                     (codex_store, hashlib.sha256(fr.SESSION_CODEX.encode()).hexdigest(),
                      wrapper))
        for conv, start, end in ((old_ids[fr.SESSION_MAIN], 3, 4), (wrapper, -1, -1),
                                 ("claude_code-00000000000000aa", -1, -1)):
            conn.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, ?, ?, ?, "
                         "'PROJECT_STOPPED', 'now')", (conv, start, end, COHORT_CANARY))
        conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                     "span_refs_json, created_at) VALUES ('dr_old', 'p', ?, ?, 'now')",
                     (COHORT_CANARY, json.dumps([f"{old_ids[fr.SESSION_MAIN]}:10-10#0-9@"
                                                 "0a1b2c3d"])))
        conn.execute("INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
                     "reason, prior_status, suppressed_at) VALUES ('p', 'decision', 'dr_old', "
                     "'NOISE_COHORT', 'ACTIVE', 'now')")
    conn.close()
    assert max(v for (v,) in _board_rows(old_state, "SELECT version FROM schema_migrations")) == 9
    assert not _board_rows(old_state, "SELECT 1 FROM sqlite_master "
                                      "WHERE name = 'decision_outcomes'")

    p = Profiles(gd.Cli(old_state, tmp_path / "unused.toml"), new, old_ids, "", (
        str(tmp_path), COHORT_CANARY, "dr_old", "thread-wrapper", *old_ids.values()))
    preview = _ok(p)
    assert preview["source"]["conversations"] == 3 and preview["absent"]["conversations"] == 1
    assert preview["matched"]["ranges_moved"] == 2 and preview["matched"]["tombstones"] == 1
    assert _ok(p, "--commit")["target"]["added"] == 3
    assert [b[:4] for b in _blocks(p)] == [
        (fr.SESSION_MAIN, 4, 5, "PROJECT_STOPPED"),  # shifted by the new opening turn
        (fr.SESSION_MAIN, 11, 11, "NOISE_COHORT"),  # the withdrawn decision's evidence
        (fr.SESSION_CODEX, -1, -1, "PROJECT_STOPPED"),  # linked by recorded membership
    ]
    assert _ok(p)["target"]["additions"] == 0


def test_failed_commit_rolls_back_and_says_nothing(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    p = _profiles(tmp_path)
    board = p.new.state_dir / "blackboard.sqlite"
    before = board.read_bytes()
    real = sup.record_evidence
    calls: list[int] = []

    def failing(*args: Any, **kwargs: Any) -> bool:
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError(f"boom {p.old_ids[fr.SESSION_MAIN]} {tmp_path}")
        return real(*args, **kwargs)

    monkeypatch.setattr(sup, "record_evidence", failing)
    _refused(p, "carry_failed", "--commit", state=p.new.state_dir)
    assert len(calls) == 3 and _blocks(p) == [] and board.read_bytes() == before
    monkeypatch.setattr(sup, "record_evidence", real)
    assert _ok(p, "--commit")["target"]["added"] == 5


def test_refusals_are_fixed_and_write_nothing(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    p = _profiles(tmp_path)
    old_tree, new_tree = _tree(p.old.state_dir), _tree(p.new.state_dir)
    monkeypatch.setenv("AITOPSY_STATE_DIR", str(p.new.state_dir))
    _refused(p, "carry_commit_needs_state_dir", "--commit")  # env is never a commit target
    monkeypatch.delenv("AITOPSY_STATE_DIR")
    _refused(p, "carry_same_board", state=p.new.state_dir, from_state=p.new.state_dir)
    _refused(p, "carry_same_board", "--commit", state=p.old.state_dir / "nested")
    if os.name == "posix":
        alias = tmp_path / "alias"
        alias.symlink_to(p.new.state_dir, target_is_directory=True)
        _refused(p, "carry_same_board", "--commit", state=p.new.state_dir, from_state=alias)
    missing = tmp_path / "never-created"
    _refused(p, "carry_target_missing", state=missing)
    _refused(p, "carry_target_missing", "--commit", state=missing)
    assert not missing.exists() and not (p.old.state_dir / "nested").exists()
    _refused(p, "carry_source_missing", state=p.new.state_dir, from_state=tmp_path / "nope")
    assert _tree(p.old.state_dir) == old_tree and _tree(p.new.state_dir) == new_tree

    writer = sqlite3.connect(p.old.state_dir / "blackboard.sqlite", isolation_level=None)
    try:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                       "cohort, reason, suppressed_at) VALUES ('late', -1, -1, '', "
                       "'OPERATOR_RETRACT', 'now')")
        _refused(p, "carry_source_pending", "--commit", state=p.new.state_dir)
    finally:
        writer.close()
    assert _tree(p.new.state_dir) == new_tree

    claim = p.new("work", "claim", "--worker", "w1")
    assert claim["lease"] is not None
    claimed = _tree(p.new.state_dir)
    _refused(p, "carry_target_not_fresh", state=p.new.state_dir)
    _refused(p, "carry_target_not_fresh", "--commit", state=p.new.state_dir)
    assert _tree(p.new.state_dir) == claimed and _blocks(p) == []
    assert set(ERROR_CODES) >= {"carry_target_not_fresh", "carry_source_pending"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_sealed_read_only_older_profile(tmp_path: Path) -> None:
    p = _profiles(tmp_path)
    if os.geteuid() == 0:  # pragma: no cover - root ignores permission bits
        pytest.skip("permission bits do not bind root")
    before = _tree(p.old.state_dir)
    paths = sorted(p.old.state_dir.rglob("*"), reverse=True)
    for path in paths:
        path.chmod(0o500 if path.is_dir() else 0o400)
    p.old.state_dir.chmod(0o500)
    try:
        assert _ok(p)["target"]["additions"] == 5
        assert _ok(p, "--commit")["target"]["added"] == 5
        assert _tree(p.old.state_dir) == before
    finally:
        p.old.state_dir.chmod(0o700)
        for path in reversed(paths):
            path.chmod(0o700 if path.is_dir() else 0o600)


def test_help_is_fixed_text(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["carry-withdrawals", "--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--from-state DIR" in text and "--commit" in text and "--state-dir" in text
