"""``aitopsy search --list-projects --with-evidence``: only projects a reader can open.

Real CLI runs over synthetic stores: many title-only threads, ordinary sessions, a
withdrawn, a restricted, a personal, an assistant-only and a harness-injected one; then
projects whose only evidence is delivered knowledge or a reviewed canonical document; then
an empty board and an older (schema 009) board. The plain listing keeps its old behavior
and nothing is ever written.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import uuid
from pathlib import Path
from typing import Any

import loss_board_fixtures as lb
from browse_fixtures import NOTES, config_text, ingest
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path

COUNTED = {"project_key", "conversations", "knowledge", "canonical_docs"}


def _session(folder: Path, cwd: Path, rows: list[tuple[str, str, dict[str, Any]]]) -> None:
    sid = str(uuid.uuid4())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{sid}.jsonl").write_text("".join(json.dumps({
        "type": role, "uuid": f"{sid}-{i}", "sessionId": sid, "cwd": str(cwd),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-03-01T10:0{i}:00Z", **extra,
    }) + "\n" for i, (role, text, extra) in enumerate(rows)), encoding="utf-8")


def _digests(root: Path) -> dict[str, str]:
    state = root / "state"
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(state.glob("*.sqlite"))}


def _menu(cli: Cli, lane: str | None = None) -> dict[str, Any]:
    extra = ("--max-lane", lane) if lane else ()
    out = cli("search", "--list-projects", "--with-evidence", *extra)
    assert out["with_evidence"] is True and out["count"] == len(out["projects"])
    assert "conversations:" in out["counted"] and "knowledge:" in out["counted"]
    assert all(set(row) == COUNTED for row in out["projects"])
    return out


def _by_key(out: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    return {r["project_key"]: (r["conversations"], r["knowledge"], r["canonical_docs"])
            for r in out["projects"]}


def test_only_projects_with_a_visible_conversation_are_listed(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(config_text("sqlite") + '[privacy]\nrestricted_terms = ["secretproj"]\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home = tmp_path / "home"
    threads = home / ".codex" / "state_5.sqlite"
    threads.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(threads)) as db:
        db.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, title TEXT, cwd TEXT, "
                   "created_at INTEGER)")
        db.executemany("INSERT INTO threads VALUES (?, ?, ?, ?)", [
            (str(uuid.uuid4()), f"Background action {i}", str(tmp_path / f"trial{i}"),
             1900000000) for i in range(40)])
        db.commit()
    folder = home / ".claude" / "projects" / "-demo"
    rows = {
        "billing": ["Keep column 2 in the billing export for comparison with last month.",
                    "Round the billing totals in src/totals.py to two decimals."],
        "maps": ["Keep the maps tile cache in src/tiles.py for one week."],
        "stopped": ["Archive the stopped project reports in src/archive.py weekly."],
        "secretproj": ["Encrypt the exports in src/export.py before upload."],
        "personal": ["I live in Lisbon with my two daughters."],
    }
    for name, texts in rows.items():
        for text in texts:
            _session(folder, tmp_path / name, [("user", text, {})])
    _session(folder, tmp_path / "assistantonly",
             [("assistant", "I checked the workspace configuration for you.", {})])
    _session(folder, tmp_path / "injected", [("user", "Caveat: the messages below were "
                                              "generated while running local commands.",
                                              {"isMeta": True})])
    cli("plan-run", "--root", str(home))
    keys = {name: project_key_for_path(str(tmp_path / name))
            for name in (*rows, "assistantonly", "injected")}
    board = tmp_path / "state" / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(board.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as db:
        stopped, = db.execute("SELECT conv_id FROM conversations WHERE project_key = ?",
                              (keys["stopped"],)).fetchone()
        billing = sorted(str(r[0]) for r in db.execute(
            "SELECT conv_id FROM conversations WHERE project_key = ?", (keys["billing"],)))
    cli("suppress", "--conv-ids", stopped, "--reason", "PROJECT_STOPPED")
    before = _digests(tmp_path)

    plain = cli("search", "--list-projects")  # unchanged: every key the board knows
    assert plain["count"] >= 40 + 6 and keys["stopped"] in {r["project_key"]
                                                             for r in plain["projects"]}
    assert keys["secretproj"] not in json.dumps(plain)
    local = _menu(cli)
    assert local["max_lane"] == "local_only"
    assert _by_key(local) == {keys["billing"]: (2, 0, 0), keys["maps"]: (1, 0, 0)}
    private = _menu(cli, "private")
    assert _by_key(private) == {keys["billing"]: (2, 0, 0), keys["maps"]: (1, 0, 0),
                                keys["personal"]: (1, 0, 0)}
    text = json.dumps([local, private])
    for name in ("stopped", "secretproj", "assistantonly", "injected"):
        assert keys[name] not in text
    assert "trial" not in text  # title-only threads hold nothing to open
    code, payload = cli.raw("search", "--list-projects", "--with-evidence", "--max-lane",
                            "cloud")
    assert code == 6 and payload["error"]["details"]["max_lane"] == "cloud"
    assert _digests(tmp_path) == before  # listing writes nothing

    # a range withdrawal hides one billing conversation; the other still counts
    cli("suppress", "--evidence", f"{billing[0]}:0-0")
    assert _by_key(_menu(cli))[keys["billing"]] == (1, 0, 0)
    cli("suppress", "--conv-ids", billing[1])
    assert keys["billing"] not in _by_key(_menu(cli))
    # today's restricted terms apply at once
    config.write_text(config_text("sqlite")
                      + '[privacy]\nrestricted_terms = ["secretproj", "maps"]\n',
                      encoding="utf-8")
    assert _by_key(_menu(cli)) == {}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.test", "-c", "commit.gpgSign=false", *args],
                   check=True, capture_output=True)


def test_delivered_notes_and_canonical_documents_qualify_on_their_own(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(config_text("sqlite"), encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    workspace = tmp_path / "alpha"
    ingest(cli, tmp_path, "one", NOTES[:3], 1, workspace)
    alpha = project_key_for_path(str(workspace))
    assert _by_key(_menu(cli)) == {alpha: (3, 3, 0)}
    # the live chat is gone: the frozen run still proves the notes, so they still count
    with contextlib.closing(sqlite3.connect(tmp_path / "state" / "projection.sqlite")) as proj:
        proj.execute("DELETE FROM projection_turns WHERE project_id = ?", (alpha,))
        proj.commit()
    assert _by_key(_menu(cli)) == {alpha: (0, 3, 0)}
    browse = cli("search", "--browse", "--project", alpha, "--limit", "25")
    assert len(browse["results"]) == 3  # what the menu counts is what browse can show
    # a reviewed canonical document is enough on its own
    repo = tmp_path / "projects" / "guides"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "GUIDE.md").write_text("# Guide\n\nRotate the logs in src/logs.py daily.\n",
                                   encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture")
    manifest = tmp_path / "federation.toml"
    manifest.write_text(f"[federation]\nprojects_root = {json.dumps(str(repo.parent))}\n"
                        '[[federation.sources]]\nrepo = "guides"\npaths = ["GUIDE.md"]\n'
                        'bucket = "general_dev"\n', encoding="utf-8")
    assert cli("federate-specs", "--manifest", str(manifest))["counts"] == {"created": 1}
    guides = project_key_for_path(str(repo))
    before = _digests(tmp_path)
    assert _by_key(_menu(cli)) == {alpha: (0, 3, 0), guides: (0, 0, 1)}
    assert _by_key(_menu(cli, "private")) == {alpha: (0, 3, 0), guides: (0, 0, 1)}
    # a withdrawn note leaves the count at once
    first = browse["results"][0]["id"]
    after = _digests(tmp_path)
    assert after == before
    cli("suppress", "--ids", first)
    assert _by_key(_menu(cli))[alpha] == (0, 2, 0)
    # a restricted path removes the canonical document, and with it the project
    config.write_text(config_text("sqlite") + '[privacy]\nrestricted_terms = ["guides"]\n',
                      encoding="utf-8")
    assert guides not in _by_key(_menu(cli))


def test_missing_empty_and_older_boards_fail_closed_read_only(tmp_path: Path) -> None:
    from aitopsy.board.connection import connect
    from aitopsy.board.migrate import migrate

    config = tmp_path / "config.toml"
    config.write_text(config_text("sqlite"), encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    code, payload = cli.raw("search", "--list-projects", "--with-evidence")
    assert code == 2 and "no board" in payload["error"]["message"]
    with contextlib.closing(connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        migrate(db)
    assert _menu(cli)["projects"] == []  # no projection: no conversation can be proven
    old = tmp_path / "old"
    lb.seed(old, {
        "bound": lb.Case("Keep the cache warm in src/cache.py before tests.",
                         [("human_typed", "text", "Keep the cache warm in src/cache.py "
                           "before tests."), ("assistant", "text", "Noted.")], cite=0),
        "unbound": lb.Case("Keep the queue short in src/queue.py.",
                           [("human_typed", "text", "Keep the queue short in src/queue.py.")],
                           cite=0, project="__unknown__:chatgpt_export:0123456789ab"),
        "hidden": lb.Case("Plan the release in src/release.py.",
                          [("human_typed", "thinking", "Plan the release in src/release.py.")],
                          cite=0, project="hidden-0000aaaa"),
    })
    before = lb.files(old)
    old_cli = Cli(old / "state", config)
    assert _by_key(_menu(old_cli)) == {lb.PROJECT: (1, 0, 0)}
    assert _by_key(_menu(old_cli, "private")) == {lb.PROJECT: (1, 0, 0)}
    assert lb.files(old) == before
    with contextlib.closing(sqlite3.connect(
            (old / "state" / "blackboard.sqlite").resolve().as_uri() + "?mode=ro",
            uri=True)) as db:
        assert db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 9
