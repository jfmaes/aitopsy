"""Wave 9 W9-2 golden: Git-HEAD liveness over a synthetic two-commit repo + board."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from aitopsy.board import ledger
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.liveness_cmd import run_liveness
from aitopsy.config import AitopsyConfig
from aitopsy.errors import UsageError
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.evidence.subject_scope import subject_label
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.compile import artifact_id_for
from aitopsy.pipeline.fold_checks import apply_op
from aitopsy.pipeline.liveness import check_liveness

APP = "class Svc:\n    def run(self):\n        return 1\n\n\ndef helper():\n    return 2\n"


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
        cwd=repo, env=env, capture_output=True, check=True,
    )
    return out.stdout.decode().strip()


def _commit(repo: Path, files: dict[str, str | None], msg: str) -> str:
    for rel, text in files.items():  # stage only these paths (keeps the gitlink entry)
        if text is None:
            _git(repo, "rm", "-q", rel)
            continue
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
        _git(repo, "add", rel)
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def world(tmp_path: Path):
    repo = tmp_path / "work" / "atlas"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    c1 = _commit(repo, {"src/app.py": APP, "scripts/run.sh": "echo run\n",
                        "docs/guide.md": "# guide\n"}, "c1")
    # Construct a genuine Git symlink entry even without Windows symlink privileges.
    (repo / "link.py").write_bytes(b"src/app.py")
    blob = _git(repo, "hash-object", "-w", "link.py")
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},link.py")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{c1},vendor/sub")
    _git(repo, "commit", "-q", "-m", "links")
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    project = project_key_for_path(str(repo.absolute()))
    with immediate(conn):
        conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                     "discovered_at) VALUES ('st', 'synthetic', 'fixture', 'jsonl_dir', 'READY', "
                     "'now')")
        for conv in ("ca", "cb"):
            conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                         "project_key) VALUES (?, 'st', ?, 10, ?)", (conv, conv, project))
    for run in ("r1", "r2"):
        ledger.create_run(conn, run)
        ledger.freeze_run(conn, run, [("ca", 10), ("cb", 10)])
    yield conn, paths, repo, project
    conn.close()


def _decision(conn, run: str, project: str, did: str, anchors: list[str], seq: int,
              text: str | None = None) -> str:
    span = f"ca:0-0#0-{seq + 3}@{seq:08x}"
    with immediate(conn):
        conn.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at) "
            "VALUES (?, ?, 'ca', 0, 'rule', ?, 'q', ?, ?, ?, ?, 'now')",
            (f"k_{did}", run, text or did, span, json.dumps(anchors), project, f"t{seq:03d}"))
        apply_op(conn, run, project, seq, {
            "kind": "ADD_DECISION", "candidate_ids": [f"k_{did}"], "span_refs": [span],
            "text": text or did, "new_id": did, "floor_lane": "local_only"})
    return span


SUBJECTS = {
    "dr_live": ["src/app.py:3", "src/app.py#Svc.run", "python3 src/app.py", "--verbose"],
    "dr_stale": ["scripts/run.sh", "docs/guide.md"],
    "dr_partial": ["src/app.py::helper", "docs/guide.md"],
    "dr_missing_unknown": ["docs/guide.md", "../outside.py", "/etc/hosts"],
    "dr_unbound": ["--force", "v1.2.3", "git", "ca:0-0#0-3@00000000"],
    "dr_links": ["link.py", "vendor/sub/x.py"],
    "dr_case": ["SRC/app.py"],
}


def _seed(conn, project: str) -> None:
    for seq, (did, anchors) in enumerate(SUBJECTS.items()):
        _decision(conn, "r1", project, did, anchors, seq)
    _decision(conn, "r2", project, "dr_prose", [], len(SUBJECTS),
              text="Deploy with `scripts/run.sh` after editing docs/guide.md")


def _statuses(out: dict) -> dict[str, str]:
    return {i["id"]: i["status"] for i in out["items"]}


def test_two_commit_drift_classification_and_idempotent_checks(world) -> None:
    conn, paths, repo, project = world
    _seed(conn, project)
    cfg = AitopsyConfig()
    first = check_liveness(conn, paths, cfg, workspace=repo)
    st = _statuses(first)
    assert st["dr_live"] == "LIVE" and st["dr_stale"] == "LIVE" and st["dr_prose"] == "LIVE"
    assert st["dr_unbound"] == "UNBOUND" and st["dr_links"] == "UNBOUND"
    assert st["dr_case"] == "STALE_DRIFT"  # case-only mismatch is missing, not live
    assert st["dr_missing_unknown"] == "PARTIAL_DRIFT"  # live + rejected (unknown) anchors
    c2 = _commit(repo, {"scripts/run.sh": None, "docs/guide.md": None,
                        "docs/manual.md": "# manual\n"}, "c2")
    second = check_liveness(conn, paths, cfg, workspace=repo)
    st = _statuses(second)
    assert second["git_head"] == c2 and second["project_key"] == project
    assert st["dr_live"] == "LIVE" and st["dr_stale"] == "STALE_DRIFT"
    assert st["dr_partial"] == "PARTIAL_DRIFT" and st["dr_prose"] == "STALE_DRIFT"
    assert st["dr_missing_unknown"] == "PARTIAL_DRIFT"  # missing + unknown is partial
    assert second["counts"] == {"LIVE": 1, "PARTIAL_DRIFT": 2, "STALE_DRIFT": 3, "UNBOUND": 2}
    live = next(i for i in second["items"] if i["id"] == "dr_live")
    assert (live["live"], live["missing"], live["unknown"]) == (2, 0, 0)  # deduped anchors
    assert [i["id"] for i in second["items"]] == sorted(_statuses(second))
    assert second["retracted"] == 0 and second["retractions_enqueued"] == 0
    n = conn.execute("SELECT COUNT(*) FROM liveness_checks").fetchone()[0]
    check_liveness(conn, paths, cfg, workspace=repo)
    assert conn.execute("SELECT COUNT(*) FROM liveness_checks").fetchone()[0] == n
    heads = {r[0] for r in conn.execute("SELECT DISTINCT git_head FROM liveness_checks")}
    assert c2 in heads and len(heads) == 2


def test_run_scope_artifacts_and_unknown_run(world) -> None:
    conn, paths, repo, project = world
    _seed(conn, project)
    body = ObjectStore(conn, paths.objects_dir).put_text("# a", kind="artifact")
    aid = artifact_id_for(project, "dr_prose")
    with immediate(conn):
        conn.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "run_id, created_at, updated_at, project_key) VALUES (?, 'rule', 't', ?, "
            "'local_only', 'PUBLISHED', 'r2', 'now', 'now', ?)", (aid, body, project))
        conn.execute("INSERT INTO artifact_evidence VALUES (?, 'ca:0-0#0-10@00000007', "
                     "'pullback', 1)", (aid,))
    out = check_liveness(conn, paths, AitopsyConfig(), workspace=repo, run_id="r2")
    assert [(i["kind"], i["id"]) for i in out["items"]] == [
        ("artifact", aid), ("decision", "dr_prose")]
    assert out["run_id"] == "r2" and out["items"][0]["status"] == "LIVE"
    with pytest.raises(UsageError):
        check_liveness(conn, paths, AitopsyConfig(), workspace=repo, run_id="nope")
    label = subject_label(conn, None, AitopsyConfig(), "decision", "dr_prose")
    assert label is not None and label.project_id == project
    assert subject_label(conn, None, AitopsyConfig(), "decision", "missing") is None


def test_missing_repo_is_a_clean_diagnostic(world, tmp_path: Path) -> None:
    conn, paths, _repo, _project = world
    plain = tmp_path / "work" / "plain"
    plain.mkdir(parents=True)
    out = check_liveness(conn, paths, AitopsyConfig(), workspace=plain, retract_stale=True)
    assert out["git_head"] is None and out["items"] == [] and out["retracted"] == 0
    assert out["diagnostic"] and conn.execute(
        "SELECT COUNT(*) FROM liveness_retractions").fetchone()[0] == 0


def test_caller_git_env_cannot_redirect_the_repository(world, monkeypatch, tmp_path) -> None:
    conn, paths, repo, project = world
    _seed(conn, project)
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    _git(decoy, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    out = check_liveness(conn, paths, AitopsyConfig(), workspace=repo)
    assert out["git_head"] == _git(repo, "--git-dir", str(repo / ".git"), "rev-parse", "HEAD")
    assert _statuses(out)["dr_live"] == "LIVE"


def test_liveness_command_handler(world) -> None:
    conn, paths, repo, project = world
    _seed(conn, project)
    _commit(repo, {"scripts/run.sh": None}, "c2")
    ctx = SimpleNamespace(paths=paths, config=AitopsyConfig(), json=True)
    args = argparse.Namespace(workspace=str(repo), run=None, retract_stale=True)
    out = run_liveness(args, ctx)  # type: ignore[arg-type]
    assert out["retracted"] >= 1 and _statuses(out)["dr_stale"] == "PARTIAL_DRIFT"
    tomb = {r[0] for r in conn.execute("SELECT target_id FROM liveness_retractions")}
    assert tomb == {d for d, s in _statuses(out).items() if s == "STALE_DRIFT"}
    with pytest.raises(UsageError):
        run_liveness(argparse.Namespace(workspace=str(repo), run="ghost"), ctx)  # type: ignore[arg-type]
    assert isinstance(conn, sqlite3.Connection)
