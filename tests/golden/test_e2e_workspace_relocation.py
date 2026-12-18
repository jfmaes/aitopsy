"""Golden: one native session re-imported under other workspaces, through the real CLI.

A session first recorded in workspace ``alpha`` keeps that identity, its pins, its approved
answer and its receipts when the same session file later names ``beta`` (and back again):
``beta`` gets its own stable ``<id>~<digest>`` identity whose legitimate data is mapped
and served in ``beta`` only. Covered: historical ``verify``/``replay``, scoped CLI search
with ``citation_runs``, project-bound MCP servers, ``show --run``, incremental no-ops and
``A -> B -> A`` reuse, inherited suppressions, unknown provenance gaining a workspace, a
late native owner from a second named root, removals, Git-HEAD liveness per project, and a
visible refusal instead of an overwrite when an identity cannot be kept.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.commands.mcp_cmd import serve_stdio
from aitopsy.config import load_config
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import incremental as inc

SESSION = "eeeeeeee-0000-4000-8000-00000000e005"
DIALOG = [
    ("user", "Please fix the loader in src/demo/config.py, load_config moved out of "
             "demo.settings and imports break"),
    ("assistant", "I updated the imports in src/demo/config.py so load_config resolves again."),
]


# -- helpers ------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
                   cwd=repo, env=env, capture_output=True, check=True)


def _workspace(path: Path) -> str:
    """A committed checkout holding the anchor the golden worker cites (``load_config``)."""
    (path / "src" / "demo").mkdir(parents=True)
    (path / "src" / "demo" / "config.py").write_text("def load_config():\n    return {}\n",
                                                     encoding="utf-8")
    _git(path, "init", "-q")
    _git(path, "add", "src/demo/config.py")
    _git(path, "commit", "-q", "-m", "c1")
    key = project_key_for_path(str(path))
    assert key is not None
    return key


def _session(home: Path, cwd: Path, dialog: list[tuple[str, str]] = DIALOG) -> Path:
    return fr.claude_session(home, SESSION, dialog, project="-work-shared", cwd=str(cwd))


def _rows(cli: gd.Cli, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{cli.state_dir / 'blackboard.sqlite'}?mode=ro", uri=True)
    try:
        return [tuple(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()


def _projects(cli: gd.Cli) -> dict[str, str]:
    return {str(c): str(p) for c, p in _rows(cli, "SELECT conv_id, project_key FROM "
                                                  "conversations WHERE turn_count > 0")}


def _events(cli: gd.Cli, conv: str) -> list[tuple[Any, ...]]:
    return _rows(cli, "SELECT event_id, turn_index, text_hash FROM events WHERE conv_id = ? "
                      "ORDER BY turn_index", conv)


def _incremental(cli: gd.Cli) -> dict[str, Any]:
    for _ in range(5):
        out = cli("run", "--incremental")
        if out["status"] != "AWAITING_WORKERS":
            return out
        gd.drain_queue(cli, worker="relocation-worker")
    raise AssertionError("incremental run never completed")


def _answer(cli: gd.Cli, project: str) -> dict[str, Any] | None:
    hits = cli("search", "load_config moved", "--project", project)["results"]
    return next((h for h in hits if h["source"] == "kb"), None)


def _mcp(cli: gd.Cli, project: str, calls: list[tuple[str, dict[str, Any]]]
         ) -> list[dict[str, Any]]:
    frames = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "golden", "version": "1"}}},
              {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    frames += [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": name, "arguments": args}}
               for i, (name, args) in enumerate(calls, start=1)]
    stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
    stdout, stderr = io.BytesIO(), io.StringIO()
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    args = SimpleNamespace(project=project, max_lane="local_only", workspace=None)
    assert serve_stdio(args, ctx, stdin=stdin, stdout=stdout, stderr=stderr) == 0
    return [json.loads(line)["result"].get("structuredContent", {})
            for line in stdout.getvalue().splitlines()[1:]]


def _hashes(cli: gd.Cli) -> list[str]:
    return [hashlib.sha256((cli.state_dir / name).read_bytes()).hexdigest()
            for name in ("blackboard.sqlite", "projection.sqlite")]


def _baseline(tmp_path: Path) -> tuple[gd.Cli, Path, Path, Path, str, str, dict[str, Any]]:
    home, alpha, beta = tmp_path / "home", tmp_path / "ws" / "alpha", tmp_path / "ws" / "beta"
    key_a, key_b = _workspace(alpha), _workspace(beta)
    _session(home, alpha)
    cli = gd.pull_cli(tmp_path)
    _plan, full = gd.mode_a(cli, home)
    assert full["status"] == "COMPLETED"
    cli("sync")
    assert cli("run", "--incremental")["frozen_chats"] == 0  # cursor baseline, all proven
    return cli, home, alpha, beta, key_a, key_b, full


# -- A -> B -> A ----------------------------------------------------------------------------
def test_moved_session_keeps_each_project_its_identity_and_old_receipts(tmp_path: Path) -> None:
    cli, home, alpha, beta, key_a, key_b, full = _baseline(tmp_path)
    (conv,) = _projects(cli)
    answer = _answer(cli, key_a)
    assert answer is not None
    ref = answer["citations"][0]
    assert answer["citation_runs"] == {r: full["run_id"] for r in answer["citations"]}
    recorded = _events(cli, conv)

    _session(home, beta)  # the very same session file now names another workspace
    moved = _incremental(cli)
    assert moved["status"] == "COMPLETED" and moved["changed"] == 1
    assert moved["frozen_chats"] == 1
    projects = _projects(cli)
    derived = next(c for c in projects if c != conv)
    assert projects == {conv: key_a, derived: key_b} and derived.startswith(f"{conv}~")
    assert _events(cli, conv) == recorded  # never rebound, never re-keyed, never erased
    for run in (full["run_id"], moved["run_id"]):
        assert cli("verify", "--level", "all", "--run", run)["ok"] is True
    assert cli("replay", "--verify", "--run", full["run_id"])["ok"] is True
    cli("sync")

    again = _answer(cli, key_a)  # the original project keeps its approved answer
    assert again is not None and again["id"] == answer["id"]
    assert again["citation_runs"] == answer["citation_runs"]
    theirs = _answer(cli, key_b)  # legitimate data of the new workspace, its own identity
    assert theirs is not None and theirs["id"] != answer["id"]
    assert all(c.startswith(f"{derived}:") for c in theirs["citations"])
    assert set(theirs["citation_runs"].values()) == {moved["run_id"]}

    before = _hashes(cli)
    assert cli("show", ref, "--project", key_a)["verified"] is True
    frozen = cli("show", ref, "--project", key_a, "--run", full["run_id"])
    assert frozen["verified"] and frozen["evidence"] == "pinned"
    assert frozen["run_id"] == full["run_id"] and "load_config" in frozen["text"]
    assert cli.raw("show", ref, "--project", key_b)[0] == 6  # never under another project
    assert cli.raw("show", ref, "--project", key_b, "--run", full["run_id"])[0] == 6
    assert cli.raw("show", ref, "--project", key_a, "--run", moved["run_id"])[0] == 6
    theirs_ref = theirs["citations"][0]
    assert cli("show", theirs_ref, "--project", key_b, "--run", moved["run_id"])["verified"]
    assert cli.raw("show", theirs_ref, "--project", key_a, "--run", moved["run_id"])[0] == 6
    assert _hashes(cli) == before  # every reader above is read-only

    open_a = [("aitopsy_search_local", {"query": "load_config moved", "limit": 10}),
              ("aitopsy_open_span", {"span_ref": ref, "context_turns": 0})]
    mine, other = _mcp(cli, key_a, open_a), _mcp(cli, key_b, open_a)
    assert any(h["id"] == answer["id"] for h in mine[0]["results"]) and mine[1]["verified"]
    assert not any(ref in h["citations"] for h in other[0]["results"])
    assert not other[1].get("verified")

    for name, key in (("alpha", key_a), ("beta", key_b)):  # each project's own subjects only
        live = cli("liveness", "--workspace", str(tmp_path / "ws" / name))
        owned = {str(r[0]) for r in _rows(
            cli, "SELECT decision_id FROM decision_records WHERE project_key = ? UNION "
                 "SELECT artifact_id FROM artifacts WHERE project_key = ?", key, key)}
        assert live["project_key"] == key and live["items"]
        assert {i["id"] for i in live["items"]} <= owned
        assert live["counts"]["STALE_DRIFT"] == 0

    assert cli("run", "--incremental")["status"] == "NO_CHANGES"  # a no-op stays a no-op
    _session(home, alpha)  # A -> B -> A: the recorded identity and its coverage are reused
    back = _incremental(cli)
    assert back["changed"] == 1 and back["frozen_chats"] == 0 and back["proven_unchanged"] == 1
    _session(home, beta)  # ... and B's own identity is reused as well
    there = _incremental(cli)
    assert there["frozen_chats"] == 0 and there["proven_unchanged"] == 1
    assert _projects(cli) == {conv: key_a, derived: key_b}
    assert cli("verify", "--level", "all", "--run", full["run_id"])["ok"] is True

    _session(home, beta).unlink()  # removal: nothing recorded is erased
    gone = cli("plan-run", "--root", str(home))
    assert gone["accounting"]["chats_total"] == 0
    assert _projects(cli) == {conv: key_a, derived: key_b}
    assert _events(cli, conv) == recorded
    assert _answer(cli, key_a)["id"] == answer["id"]
    for run in (full["run_id"], moved["run_id"]):
        assert cli("verify", "--level", "all", "--run", run)["ok"] is True


def test_suppressed_evidence_stays_withdrawn_in_the_relocated_identity(tmp_path: Path) -> None:
    cli, home, _alpha, beta, _key_a, key_b, _full = _baseline(tmp_path)
    (conv,) = _projects(cli)
    cli("suppress", "--evidence", f"{conv}:0-0", "--reason", "TIER0_COMPLIANCE")
    _session(home, beta)
    moved = _incremental(cli)
    derived = next(c for c in _projects(cli) if c != conv)
    blocks = _rows(cli, "SELECT turn_start, turn_end, reason, cohort FROM "
                        "evidence_suppressions WHERE conv_id = ?", derived)
    assert (0, 0, "TIER0_COMPLIANCE", f"identity:{conv}") in blocks
    hits = cli("search", "load_config moved", "--project", key_b)["results"]
    assert not any(c.startswith(f"{derived}:0-") for h in hits for c in h["citations"])
    pinned = _rows(cli, "SELECT conv_id FROM run_evidence_pins WHERE run_id = ?",
                   moved["run_id"])
    assert pinned == [(derived,)]
    proj = sqlite3.connect(f"file:{cli.state_dir / 'projection.sqlite'}?mode=ro", uri=True)
    (first,) = proj.execute("SELECT span_ref FROM projection_turns WHERE conv_id = ? "
                            "AND turn_index = 0", (derived,)).fetchone()
    proj.close()
    assert cli.raw("show", first, "--project", key_b)[0] == 6
    assert cli.raw("show", first, "--project", key_b, "--run", moved["run_id"])[0] == 6


@pytest.mark.parametrize("from_derived", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_withdraw_after_relocation_reaches_both_recorded_identities(
    tmp_path: Path, from_derived: bool, whole: bool,
) -> None:
    cli, home, _alpha, beta, key_a, key_b, full = _baseline(tmp_path)
    (base,) = _projects(cli)
    _session(home, beta)
    moved = _incremental(cli)
    assert cli("sync")["ok"]
    derived = next(c for c in _projects(cli) if c != base)
    target = derived if from_derived else base
    selector = ["--conv-ids", target] if whole else ["--evidence", f"{target}:0-0"]
    args = ["suppress", *selector, "--reason", "OPERATOR_RETRACT"]
    before = _hashes(cli)
    preview = cli(*args, "--dry-run")
    assert _hashes(cli) == before
    citations = {}
    for key in (key_a, key_b):
        answer = _answer(cli, key)
        assert answer is not None
        citations[key] = answer["citations"][0]
    outcome = cli(*args)
    assert preview["evidence_blocks"] == outcome["evidence_blocks"] == 2
    assert preview["targets"] == outcome["targets"]
    assert outcome["applied"]["evidence_blocks_recorded"] == 2
    for key, run in ((key_a, full), (key_b, moved)):
        assert cli.raw("show", citations[key], "--project", key, "--run", run["run_id"])[0] == 6
        assert _answer(cli, key) is None
    assert cli("sync")["retracted"] >= 2
    assert cli(*args)["applied"]["evidence_blocks_recorded"] == 0
    for run in (full, moved):
        assert cli("verify", "--level", "all", "--run", run["run_id"])["ok"]
        assert cli("replay", "--verify", "--run", run["run_id"])["ok"]


def test_unknown_provenance_gaining_a_workspace_is_never_adopted(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws" / "net"
    key = _workspace(ws)

    def rollout(cwd: str | None) -> None:
        header: dict[str, Any] = {"id": fr.SESSION_CODEX, "instructions": ""}
        if cwd:
            header["cwd"] = cwd
        rows: list[dict[str, Any]] = [{"timestamp": "2026-01-03T09:00:00Z",
                                       "type": "session_meta", "payload": header}]
        for i, (role, text) in enumerate(fr.CODEX_DIALOG):
            part = "input_text" if role == "user" else "output_text"
            rows.append({"timestamp": f"2026-01-03T09:{i + 1:02d}:00Z",
                         "type": "response_item",
                         "payload": {"type": "message", "role": role,
                                     "content": [{"type": part, "text": text}]}})
        out = home / ".codex" / "sessions" / "2026" / "01" / "03"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"rollout-2026-01-03T09-00-00-{fr.SESSION_CODEX}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    rollout(None)
    cli = gd.pull_cli(tmp_path)
    first, _done = gd.mode_a(cli, home)
    (conv,) = _projects(cli)
    assert _projects(cli)[conv].startswith("__unknown__")
    recorded = _events(cli, conv)
    rollout(str(ws))
    second, done = gd.mode_a(cli, home)
    assert done["status"] == "COMPLETED"
    projects = _projects(cli)
    assert projects[conv].startswith("__unknown__")  # the unknown identity is kept as is
    assert _events(cli, conv) == recorded
    named = next(c for c, p in projects.items() if p == key)
    assert named.startswith(f"{conv}~")
    assert _rows(cli, "SELECT state FROM chat_ledger WHERE run_id = ? AND conv_id = ?",
                 second["run_id"], named) == [("MAPPED_SIGNAL",)]
    for run in (first["run_id"], second["run_id"]):
        assert cli("verify", "--level", "all", "--run", run)["ok"] is True


def test_late_native_owner_from_a_second_named_root_never_takes_the_recorded_chat(
    tmp_path: Path,
) -> None:
    alpha, beta = tmp_path / "ws" / "alpha", tmp_path / "ws" / "beta"
    key_a, key_b = _workspace(alpha), _workspace(beta)

    def t3(home: Path, thread: str, ws: Path) -> None:
        path = fr.t3_statev2(home, thread, fr.SESSION_CODEX, fr.CODEX_DIALOG)
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, "
                   "workspace_root TEXT)")
        db.execute("INSERT INTO projection_projects VALUES ('p', ?)", (str(ws),))
        db.commit()
        db.close()

    first_root, second_root = tmp_path / "root1", tmp_path / "root2"
    t3(first_root, "t3-alpha", alpha)  # a wrapper whose native session is not on disk yet
    cli = gd.pull_cli(tmp_path)
    _plan, full = gd.mode_a(cli, first_root)
    assert full["status"] == "COMPLETED"
    (conv,) = _projects(cli)
    recorded = _events(cli, conv)
    t3(second_root, "t3-beta", beta)
    rows: list[dict[str, Any]] = [{"timestamp": "2026-01-03T09:00:00Z", "type": "session_meta",
                                   "payload": {"id": fr.SESSION_CODEX, "cwd": str(beta),
                                               "instructions": ""}}]
    for i, (role, text) in enumerate(fr.CODEX_DIALOG):
        part = "input_text" if role == "user" else "output_text"
        rows.append({"timestamp": f"2026-01-03T09:{i + 1:02d}:00Z", "type": "response_item",
                     "payload": {"type": "message", "role": role,
                                 "content": [{"type": part, "text": text}]}})
    out = second_root / ".codex" / "sessions" / "2026" / "01" / "03"
    out.mkdir(parents=True)
    (out / f"rollout-2026-01-03T09-00-00-{fr.SESSION_CODEX}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    plan = cli("plan-run", "--root", str(first_root), "--root", str(second_root))
    assert plan["accounting"]["chats_total"] == 2
    projects = _projects(cli)
    assert projects[conv] == key_a and _events(cli, conv) == recorded
    assert sorted(projects.values()) == sorted([key_a, key_b])
    assert cli("verify", "--level", "all", "--run", full["run_id"])["ok"] is True


def test_an_identity_that_cannot_be_kept_is_refused_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli, home, _alpha, beta, _key_a, _key_b, full = _baseline(tmp_path)
    (conv,) = _projects(cli)
    recorded = _events(cli, conv)
    before = _projects(cli)
    monkeypatch.setattr(inc, "identity_bindings", lambda conn, raws: {})  # a caller without
    _session(home, beta)
    code, payload = cli.raw("plan-run", "--root", str(home))
    assert code == 6 and payload["error"]["details"]["rule"] == "identity.rebinding_refused"
    assert _projects(cli) == before and _events(cli, conv) == recorded
    assert cli("verify", "--level", "all", "--run", full["run_id"])["ok"] is True
