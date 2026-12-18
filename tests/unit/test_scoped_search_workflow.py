"""Genuine CLI workflow: transcripts -> pull run -> sync -> scoped search -> open citations.

Everything runs through the real ``aitopsy`` CLI on synthetic sessions under the test's
temporary directory, for the default Markdown vault (no ``[sink]`` configured) and for a
SQLite knowledge base: reviewed canonical docs federated from a real local Git checkout
(with an uncommitted edit), a checkout of the same name elsewhere, a correction that is
prepared but not yet synced, a user-edited copy, private knowledge, an expired
(liveness-retracted) answer and an operator suppression.
"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy.commands.mcp_cmd import serve_stdio
from aitopsy.config import load_config
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths

OLD = "Set the database pool timeout in src/cache.py to 30 seconds for staging deployments."
NEW = OLD.replace("30 seconds", "60 seconds")
ELSEWHERE = OLD.replace("30 seconds", "45 seconds")
PERSONAL = "Keep my personal pool timeout notes for src/cache.py at 15 seconds on this laptop."
GUIDE = ("# Current timeout guidance\n\nThe database pool timeout in src/cache.py is 75 seconds "
         "for staging requests.\n")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.test", "-c", "commit.gpgSign=false", *args],
                   check=True, capture_output=True)


def _checkout(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    for rel, text in files.items():
        (path / rel).write_text(text, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "fixture")
    return path


def _setup(tmp_path: Path, kind: str) -> tuple[Cli, Path, Path]:
    config = tmp_path / "config.toml"
    text = ('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
            '[privacy]\nbucket_floors = { personal = "private" }\n')
    if kind == "sqlite":
        text += ('[sink]\nkind = "sqlite"\ndestination = '
                 f'{json.dumps(str(tmp_path / "kb.sqlite"))}\n'
                 '[sink.options]\naccept_private = true\n')
    config.write_text(text, encoding="utf-8")
    alpha = _checkout(tmp_path / "projects" / "alpha", {"GUIDE.md": GUIDE})
    (alpha / "GUIDE.md").write_text(GUIDE.replace("75", "89"), encoding="utf-8")  # uncommitted
    other = _checkout(tmp_path / "elsewhere" / "alpha", {"README.md": "# Other alpha\n"})
    return Cli(tmp_path / "state", config), alpha, other


def _ingest(cli: Cli, tmp_path: Path, n: int, workspace: Path, text: str, *,
            bucket: str = "general_dev", sync: bool = True) -> str:
    home = tmp_path / f"home{n}"
    write_session(home, n, workspace, text, "I will apply that setting.")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    assert finish(cli, plan, tmp_path / f"work{n}", bucket=bucket)["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    if sync:
        assert cli("sync")["ok"]
    return plan


def _search(cli: Cli, *args: str) -> dict[str, Any]:
    return cli("search", *args)


def _answers(out: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in out["results"] if r["source"] != "projection"]


def _mcp(cli: Cli, project: str, calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    frames = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "test", "version": "1"}}},
              {"jsonrpc": "2.0", "method": "notifications/initialized"}]
    frames += [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": name, "arguments": args}}
               for i, (name, args) in enumerate(calls, 1)]
    stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
    stdout = io.BytesIO()
    assert cli.config is not None
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    args = SimpleNamespace(project=project, max_lane="local_only", workspace=None)
    assert serve_stdio(args, ctx, stdin=stdin, stdout=stdout, stderr=io.StringIO()) == 0
    return [json.loads(line)["result"] for line in stdout.getvalue().splitlines()[1:]]


@pytest.mark.parametrize("kind", ["markdown_vault", "sqlite"])
def test_scoped_search_workflow(tmp_path: Path, kind: str) -> None:
    cli, alpha, other = _setup(tmp_path, kind)
    key, other_key = project_key_for_path(str(alpha)), project_key_for_path(str(other))
    assert key != other_key and key.startswith("alpha-") and other_key.startswith("alpha-")
    _ingest(cli, tmp_path, 1, alpha, OLD)
    _ingest(cli, tmp_path, 2, other, ELSEWHERE)

    # 1. chat knowledge with an openable citation, bound by --workspace like the MCP server
    first = _search(cli, "pool timeout", "--workspace", str(alpha))
    assert first["project_key"] == key and first["max_lane"] == "local_only"
    kb = [r for r in first["results"] if r["source"] == "kb"]
    assert len(kb) == 1 and "30 seconds" in kb[0]["snippet"] and kb[0]["status"] == "current"
    assert kb[0]["authority"] == "human_verified" and kb[0]["span_ref"]
    opened = cli("show", kb[0]["span_ref"])
    assert opened["verified"] and "30 seconds" in opened["text"] and opened["project_id"] == key
    raw = [r for r in first["results"] if r["source"] == "projection"]
    assert raw and raw[0]["status"] == "current" and raw[0]["authority"] == "raw_chat"
    assert not any("45 seconds" in json.dumps(r) for r in first["results"])
    # a bare repository slug or the same-name checkout never sees alpha's knowledge
    assert _search(cli, "pool timeout", "--project", "alpha")["count"] == 0
    elsewhere = _search(cli, "pool timeout", "--workspace", str(other))
    assert elsewhere["count"] and all("45 seconds" in r["snippet"] for r in elsewhere["results"])
    listed = cli("search", "--list-projects")["projects"]
    assert {p["project_key"] for p in listed} == {key, other_key}

    # 2. reviewed canonical docs from the sole default sink rank first, committed text only
    manifest = tmp_path / "federation.toml"
    manifest.write_text(
        f"[federation]\nprojects_root = {json.dumps(str(alpha.parent))}\n"
        '[[federation.sources]]\nrepo = "alpha"\npaths = ["GUIDE.md"]\n'
        'bucket = "general_dev"\n', encoding="utf-8")
    federated = cli("federate-specs", "--manifest", str(manifest))
    assert federated["ok"] and federated["counts"] == {"created": 1}
    found = _search(cli, "pool timeout", "--project", key)
    top = found["results"][0]
    assert top["source"] == "canonical" and "75 seconds" in top["snippet"]
    assert top["citation"]["path"] == "GUIDE.md" and top["citation"]["commit"]
    assert "89 seconds" not in json.dumps(found)
    doc = cli("show", top["citation"]["ref"])
    assert doc["verified"] and "75 seconds" in doc["text"] and "89" not in doc["text"]
    assert doc["project_id"] == key and doc["origin"] == "git"
    assert _search(cli, "pool timeout", "--workspace", str(other))["results"][0]["source"] \
        != "canonical"
    # the same MCP tool returns the same ranked answers (one engine)
    mcp = _mcp(cli, key, [("aitopsy_search_local", {"query": "pool timeout", "limit": 10})])
    via_mcp = mcp[0]["structuredContent"]["results"]
    assert [(r["source"], r["id"]) for r in via_mcp] == [
        (r["source"], r["id"]) for r in found["results"]]

    # 3. a correction prepared but not yet synced: neither copy is served as current
    _ingest(cli, tmp_path, 3, alpha, NEW, sync=False)
    pending = _search(cli, "pool timeout", "--project", key)
    assert not any("30 seconds" in r["snippet"] or "60 seconds" in r["snippet"]
                   for r in _answers(pending))
    raw = [r for r in pending["results"] if r["source"] == "projection"]
    assert [r["status"] for r in raw] == ["current", "historical"]
    assert "60 seconds" in raw[0]["snippet"] and "30 seconds" in raw[1]["snippet"]
    assert cli("sync")["ok"]
    synced = _search(cli, "pool timeout", "--project", key)
    answers = _answers(synced)
    assert [r["source"] for r in answers] == ["canonical", "kb"]
    assert "60 seconds" in answers[1]["snippet"]
    assert not any("30 seconds" in r["snippet"] for r in answers)
    assert synced["results"][-1]["status"] == "historical"

    # 4. private knowledge needs an explicit private reader (SQLite opts in to private)
    if kind == "sqlite":
        _ingest(cli, tmp_path, 4, alpha, PERSONAL, bucket="personal")
        assert "15 seconds" not in json.dumps(_search(cli, "laptop notes", "--project", key))
        private = _search(cli, "laptop notes", "--project", key, "--max-lane", "private")
        assert any(r["source"] == "kb" and r["privacy_lane"] == "private"
                   for r in private["results"])

    # 5. queries never write: every store is byte-identical afterwards
    before = _fingerprint(tmp_path)
    assert {"state/blackboard.sqlite", "state/projection.sqlite"} <= set(before)
    assert any(k.endswith((".md", "kb.sqlite")) and not k.startswith("projects")
               for k in before)
    _search(cli, "pool timeout", "--project", key, "--max-lane", "private")
    cli("search", "--list-projects")
    cli("show", top["citation"]["ref"])
    cli("show", synced["results"][-1]["span_ref"])
    _mcp(cli, key, [("aitopsy_search_local", {"query": "pool timeout"}),
                    ("aitopsy_repo_briefing", {})])
    assert _fingerprint(tmp_path) == before

    # 6. an edited or foreign copy is never served as the synced answer
    _tamper_current_copy(tmp_path, kind)
    assert not any(r["source"] == "kb" for r in
                   _search(cli, "pool timeout", "--project", key)["results"])


def _fingerprint(tmp_path: Path) -> dict[str, str]:
    """SHA-256 of every database and note (WAL side files excluded: readers may map them)."""
    import hashlib

    found = {}
    for path in sorted(tmp_path.rglob("*")):
        if path.is_file() and path.suffix in (".sqlite", ".md", ".json") and \
                "home" not in path.parts[len(tmp_path.parts)] and "work" not in str(path.name):
            found[path.relative_to(tmp_path).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return found


def _tamper_current_copy(tmp_path: Path, kind: str) -> None:
    if kind == "markdown_vault":
        (note,) = [p for p in (tmp_path / "state" / "vault").rglob("*.md")
                   if "60 seconds" in p.read_text(encoding="utf-8")
                   and "canonical" not in p.parent.name]
        note.write_text(note.read_text(encoding="utf-8") + "\nEdited by hand.\n",
                        encoding="utf-8")
        return
    conn = sqlite3.connect(tmp_path / "kb.sqlite")
    conn.execute("UPDATE documents SET body = replace(body, '60 seconds', '6 seconds') "
                 "WHERE kind = 'knowledge_doc'")
    conn.commit()
    conn.close()


def test_suppression_expiry_and_running_reader(tmp_path: Path) -> None:
    cli, alpha, _other = _setup(tmp_path, "markdown_vault")
    key = project_key_for_path(str(alpha))
    _ingest(cli, tmp_path, 1, alpha, OLD)
    _ingest(cli, tmp_path, 2, alpha, "Run the cache warmup job in src/warm.py before deploys.")
    found = _search(cli, "pool timeout", "--project", key)
    (kb,) = [r for r in found["results"] if r["source"] == "kb"]
    ref = kb["span_ref"]
    conv = ref.rsplit(":", 1)[0]
    # an MCP server that is already running keeps honoring later suppressions
    from aitopsy.config import load_config as _load
    from aitopsy.mcp.scope import bind
    from aitopsy.mcp.server import open_context
    from aitopsy.mcp.tools import ToolUnavailable, call_tool

    assert cli.config is not None
    paths = resolve_paths(cli.state_dir, cli.config)
    cfg = _load(cli.config)
    live = open_context(bind(cfg, project=key, max_lane="local_only", workspace=None),
                        paths, cfg)
    try:
        assert call_tool("aitopsy_open_span", {"span_ref": ref, "context_turns": 2},
                         live)["verified"]
        cli("suppress", "--evidence", f"{conv}:0-0", "--reason", "TIER0_COMPLIANCE")
        with pytest.raises(ToolUnavailable):
            call_tool("aitopsy_open_span", {"span_ref": ref, "context_turns": 0}, live)
        hits = call_tool("aitopsy_search_local", {"query": "pool timeout"}, live)
        assert "30 seconds" not in json.dumps(hits)
    finally:
        for conn in (live.board, live.projection):
            if conn is not None:
                conn.close()
    code, refused = cli.raw("show", ref)
    assert code == 6 and refused["error"]["details"]["rule"] == "evidence.withdrawn"
    assert "30 seconds" not in json.dumps(_search(cli, "pool timeout", "--project", key))
    # other evidence of the project stays available
    warm = _search(cli, "warmup", "--project", key)
    assert any(r["source"] == "kb" for r in warm["results"])
    # an expired answer (its code drifted away since: STALE_DRIFT) is not served either
    (warm_kb,) = [r for r in warm["results"] if r["source"] == "kb"]
    conn = sqlite3.connect(cli.state_dir / "blackboard.sqlite")
    conn.execute("INSERT INTO liveness_checks (project_key, target_kind, target_id, "
                 "subject_hash, git_head, privacy_lane, status, live_n, missing_n, unknown_n, "
                 "checked_at) VALUES (?, 'artifact', ?, ?, ?, 'local_only', 'STALE_DRIFT', 0, "
                 "1, 0, '2027-01-01T00:00:00Z')", (key, warm_kb["id"], "1" * 64, "2" * 40))
    conn.commit()
    conn.close()
    assert not any(r["source"] == "kb"
                   for r in _search(cli, "warmup", "--project", key)["results"])


def _rollup_run(cli: Cli, tmp_path: Path, tag: str, workspace: Path,
                statements: list[str]) -> str:
    """One run of several sessions answered with gists, so a memory map is compiled."""
    from aitopsy.pipeline.prompts import parse_data_block

    home = tmp_path / f"home-{tag}"
    for n, text in enumerate(statements, 1):
        write_session(home, n, workspace, text, "I will keep that in mind.")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    work = tmp_path / f"work-{tag}"
    work.mkdir()
    for i in range(len(statements) * 2):
        pack_file = work / f"{i}.json"
        lease = cli("work", "claim", "--run", plan, "--worker", "test-worker",
                    "--out", str(pack_file))["lease"]
        if lease is None:
            break
        pack = json.loads(pack_file.read_text(encoding="utf-8"))
        dispositions = []
        for unit in parse_data_block(pack["messages"][1]["content"])["units"]:
            turn = unit["tail_challenge"]["turn"]
            tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
            typed = next(r["text"] for r in unit["turns"] if r["turn"] == unit["turn_start"])
            anchor = next(w.strip(".,") for w in typed.split() if w.startswith("src/"))
            dispositions.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "record the setting", "outcome": "unknown",
                              "bucket": "general_dev", "gist": typed}],
                "candidates": [{"kind": "knowledge_doc", "claim": typed, "quote": typed,
                                "anchors": [anchor], "bucket": "general_dev"}]})
        answer = work / f"{i}.result.json"
        answer.write_text(json.dumps({"schema": "map.v1", "pack_id": pack["pack_id"],
                                      "dispositions": dispositions}), encoding="utf-8")
        cli("work", "submit", lease["lease_id"], str(answer))
    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    return plan


def test_superseded_rollup_never_reads_as_current(tmp_path: Path) -> None:
    """An older memory map repeating a corrected value is withheld, before and after sync;
    unrelated earlier decisions stay current."""
    cli, alpha, _other = _setup(tmp_path, "sqlite")
    key = project_key_for_path(str(alpha))
    warm = "Run the cache warmup job in src/warm.py before every staging deploy."
    pool = "Keep the queue depth limit in src/queue.py at 40 messages per worker."
    _rollup_run(cli, tmp_path, "first", alpha, [OLD, warm, pool])
    assert cli("sync")["ok"]
    kb = sqlite3.connect(tmp_path / "kb.sqlite")
    maps = kb.execute("SELECT body FROM documents WHERE kind = 'memory_map'").fetchall()
    kb.close()
    assert maps and any("30 seconds" in body for (body,) in maps)
    before = _answers(_search(cli, "pool timeout", "--project", key))
    assert any(r["kind"] == "memory_map" for r in before)  # current while nothing changed

    _ingest(cli, tmp_path, 9, alpha, NEW, sync=False)
    for synced in (False, True):
        if synced:
            assert cli("sync")["ok"]
        out = _search(cli, "pool timeout", "--project", key)
        answers = _answers(out)
        assert not any("30 seconds" in r["snippet"] for r in answers), answers
        assert not any(r["kind"] == "memory_map" and "30 seconds" in json.dumps(r)
                       for r in answers)
        assert out["results"][-1]["status"] == "historical"
        if synced:
            assert answers and "60 seconds" in answers[0]["snippet"]
    for term, value in (("warmup", "warmup job"), ("queue depth", "40 messages")):
        hits = _answers(_search(cli, term, "--project", key))
        assert any(r["kind"] == "knowledge_doc" and value in r["snippet"] for r in hits)
