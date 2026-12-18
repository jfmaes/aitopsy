"""Release integration: authority across re-imports, stale summaries, new-run verification.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit, run,
verify, replay, sync) into a local SQLite knowledge base. Covers:

* a typed instruction keeps its authority after a re-import rewrites the session's roles
  (an assistant-only contradiction stays reviewable history), while a typed correction
  and same-author updates still supersede;
* an earlier memory map that summarizes a superseded value is withdrawn with full and
  scoped sync (I16 accepts the withdrawal on its exact proof and rejects a tampered one),
  and a map compiled in the same run as the supersession never republishes the old value;
* ``I18`` on new runs detects an edited candidate claim and a fabricated, rehashed summary.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest
from fake_sink_server import FakeRemote, FakeSinkServer

from aitopsy.board.connection import connect
from aitopsy.board.objects import ObjectStore
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block

SHORT = ("Set the database connection pool timeout in src/cache.py to {} seconds before "
         "retrying failed requests during staging deployments.")
QUOTA = ("Set the Quota00 database connection pool timeout in src/cache.py to {} seconds before "
         "retrying failed requests during staging deployments.")
OTHERS = (
    "Use the Quota01 parser in src/quota_01.py when importing the regional tax report.",
    "Use the Quota02 parser in src/quota_02.py when importing the regional tax report.",
)


def _cli(root: Path) -> gd.Cli:
    return gd.pull_cli(root, sink={"kind": "sqlite", "destination": str(root / "kb.sqlite"),
                                   "options": {"accept_private": True}})


def _write_session(root: Path, folder: str, n: int, turns: list[tuple[str, str]], *,
                   project: str = "alpha", day: int | None = None) -> Path:
    workspace = root / project
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = root / folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
             "message": {"role": role, "content": text},
             "timestamp": f"2026-03-{day or n:02d}T12:{i:02d}:00Z"}
            for i, (role, text) in enumerate(turns)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root / folder


def _submit_all(cli: gd.Cli, plan_id: str, picks: dict[str, str], *,
                gists: dict[str, str] | None = None) -> None:
    """Honest pull worker: each unit cites the turn holding its key, verbatim."""
    while True:
        lease = cli("work", "claim", "--worker", "integration", "--run", plan_id)["lease"]
        if not lease:
            return
        disps = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            texts = {t["turn"]: t["text"] for t in unit["turns"]}
            key = next(k for k in picks if any(k in t for t in texts.values()))
            quote = next(t for t in texts.values() if key in t)
            tail = texts[unit["tail_challenge"]["turn"]]
            episode: dict[str, Any] = {"turn_start": unit["turn_start"],
                                       "turn_end": unit["turn_end"],
                                       "intent": "Review configuration", "outcome": "unknown",
                                       "bucket": "general_dev"}
            if gists and key in gists:
                episode["gist"] = gists[key]
            disps.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": unit["tail_challenge"]["turn"],
                                 "first_words": " ".join(tail.split()[:8])},
                "episodes": [episode],
                "candidates": [{"kind": "knowledge_doc", "claim": quote, "quote": quote,
                                "anchors": [picks[key]], "bucket": "general_dev"}],
            })
        sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": disps}
        name = f"{lease['pack_id']}.json"
        assert cli("work", "submit", lease["lease_id"], cli.write_json(name, sub))["accepted"]


def _run(cli: gd.Cli, folder: Path, picks: dict[str, str], *,
         gists: dict[str, str] | None = None) -> dict[str, Any]:
    plan = cli("plan-run", "--root", str(folder))
    _submit_all(cli, plan["plan_id"], picks, gists=gists)
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    return {"run_id": plan["plan_id"], **run}


def _docs(root: Path, kind: str | None = None) -> list[tuple[str, str, str]]:
    path = root / "kb.sqlite"
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return [(str(k), str(t), str(b)) for k, t, b in kb.execute(
            "SELECT kind, title, body FROM documents ORDER BY kind, title")
            if kind is None or k == kind]


def _board(cli: gd.Cli) -> sqlite3.Connection:
    return connect(resolve_paths(state_dir=cli.state_dir, config=cli.config).board_path)


def _verify(cli: gd.Cli, run_id: str) -> dict[str, Any]:
    code, payload = cli.raw("verify", "--run", run_id, "--level", "all")
    return {"code": code, **(payload.get("data") or payload.get("error", {}).get("details")
                             or {})}


# -- authority across re-imports ------------------------------------------------------------
def _typed_then_reimported(cli: gd.Cli, root: Path) -> str:
    first = _run(cli, _write_session(root, "feed1", 1, [
        ("user", SHORT.format(30)),
        ("assistant", "I will check the configuration for component 1.")]), {"30 seconds":
                                                                             "src/cache.py"})
    assert cli("sync")["ok"]
    # A later re-import of the same session tags the typed instruction as assistant text.
    _write_session(root, "feed1", 1, [
        ("assistant", SHORT.format(30)),
        ("user", "Review the history of the on-disk database configuration for the task.")])
    cli("plan-run", "--root", str(root / "feed1"))
    with contextlib.closing(_board(cli)) as conn:
        assert {r[0] for r in conn.execute("SELECT author_kind FROM events "
                                           "WHERE turn_index = 0")} == {"assistant"}
    return str(first["run_id"])


def test_typed_instruction_keeps_authority_after_reimport(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    first = _typed_then_reimported(cli, tmp_path)
    second = _run(cli, _write_session(tmp_path, "feed2", 2, [
        ("user", "Investigate the configuration for component 2."),
        ("assistant", SHORT.format(60))]), {"60 seconds": "src/cache.py"})
    assert second["fold"]["ops"] == {"NOOP": 1}
    with contextlib.closing(_board(cli)) as conn:
        (reason,) = conn.execute("SELECT json_extract(payload_json, '$.reason') FROM project_folds "
                                 "WHERE run_id = ?", (second["run_id"],)).fetchone()
        active = [r[0] for r in conn.execute("SELECT statement FROM decision_records "
                                             "WHERE status = 'ACTIVE'")]
    assert reason == "unconfirmed_contradiction"  # kept as reviewable history
    assert active == [SHORT.format(30)]
    assert cli("sync")["ok"]
    titles = [t for k, t, _b in _docs(tmp_path, "knowledge_doc")]
    assert len(titles) == 1 and "30 seconds" in titles[0] and "human_verified" in titles[0]
    assert _verify(cli, first)["code"] == 0
    assert cli("replay", "--verify", "--run", first)["ok"]


@pytest.mark.parametrize("speaker", ["user", "assistant-after-assistant"])
def test_reimport_never_blocks_typed_corrections_or_same_author_updates(
        tmp_path: Path, speaker: str) -> None:
    cli = _cli(tmp_path)
    if speaker == "user":
        _typed_then_reimported(cli, tmp_path)
        turns = [("user", SHORT.format(60)),
                 ("assistant", "I will check the configuration for component 2.")]
    else:
        _run(cli, _write_session(tmp_path, "feed1", 1, [
            ("user", "Investigate the configuration for component 1."),
            ("assistant", SHORT.format(30))]), {"30 seconds": "src/cache.py"})
        turns = [("user", "Investigate the configuration for component 2."),
                 ("assistant", SHORT.format(60))]
    second = _run(cli, _write_session(tmp_path, "feed2", 2, turns),
                  {"60 seconds": "src/cache.py"})
    assert second["fold"]["ops"] == {"SUPERSEDE": 1}
    assert cli("sync")["ok"]
    bodies = [b for _k, _t, b in _docs(tmp_path, "knowledge_doc")]
    assert len(bodies) == 1 and "60 seconds" in bodies[0] and "30 seconds" not in bodies[0]


def test_unclassifiable_authority_is_conservative_without_frozen_evidence(
        tmp_path: Path) -> None:
    from aitopsy.pipeline.fold_checks import (
        HUMAN_KEY,
        UNCLASSIFIED_REASON,
        AuthorityReader,
        authority_hold,
        decision_meta_map,
    )
    from aitopsy.pipeline.ingest import open_run_projection

    cli = _cli(tmp_path)
    _typed_then_reimported(cli, tmp_path)
    paths = resolve_paths(state_dir=cli.state_dir, config=cli.config)
    with contextlib.closing(_board(cli)) as conn:
        (project, did) = conn.execute("SELECT project_key, decision_id FROM decision_records"
                                      ).fetchone()
        blind = decision_meta_map(conn, project)[did]  # no projection: the source changed
        assert blind.human is None and blind.drift
        assert authority_hold({HUMAN_KEY: False}, blind) == UNCLASSIFIED_REASON
        assert authority_hold({HUMAN_KEY: True}, blind) is None
        proj = open_run_projection(paths)
        try:
            pinned = decision_meta_map(conn, project, reader=AuthorityReader(conn, proj))[did]
        finally:
            proj.close()
        assert pinned.human is True and not pinned.drift  # the run's frozen pin decides


# -- stale summaries -------------------------------------------------------------------------
def _quota_sessions(root: Path, folder: str, values: list[int], *, start: int = 1) -> Path:
    for i, value in enumerate(values):
        _write_session(root, folder, start + i, [
            ("user", QUOTA.format(value)),
            ("assistant", f"I will read the import instructions for step {start + i}.")])
    for j, text in enumerate(OTHERS, start + len(values)):
        _write_session(root, folder, j, [
            ("user", text), ("assistant", f"I will read the import instructions for step {j}.")])
    return root / folder


_PICKS = {"30 seconds": "src/cache.py", "60 seconds": "src/cache.py",
          "Quota01": "src/quota_01.py", "Quota02": "src/quota_02.py"}
_GISTS = {"30 seconds": QUOTA.format(30), "60 seconds": QUOTA.format(60),
          "Quota01": OTHERS[0], "Quota02": OTHERS[1]}


@pytest.mark.parametrize("scoped", [False, True])
def test_earlier_summary_of_a_superseded_value_is_withdrawn(tmp_path: Path,
                                                             scoped: bool) -> None:
    cli = _cli(tmp_path)
    first = _run(cli, _quota_sessions(tmp_path, "fixture", [30]), _PICKS, gists=_GISTS)
    assert cli("sync", "--run", first["run_id"])["ok"]
    assert any("30 seconds" in b for k, _t, b in _docs(tmp_path) if k == "memory_map")
    second = _run(cli, _write_session(tmp_path, "feed9", 9, [
        ("user", QUOTA.format(60)),
        ("assistant", "I will read the import instructions for step 9.")]), _PICKS)
    assert second["fold"]["ops"] == {"SUPERSEDE": 1}
    assert second["compile"]["artifacts"]["stale_maps_withdrawn"] == 1
    sync = cli("sync", *(["--run", second["run_id"]] if scoped else []))
    assert sync["ok"]
    docs = _docs(tmp_path)
    assert not [k for k, _t, b in docs if "30 seconds" in b]
    assert any(QUOTA.format(60) in b for _k, _t, b in docs)
    assert all(any(o in b for _k, _t, b in docs) for o in OTHERS)  # unrelated facts stay
    with contextlib.closing(_board(cli)) as conn:
        (status,) = conn.execute("SELECT status FROM artifacts WHERE kind = 'memory_map' "
                                 "AND run_id = ?", (first["run_id"],)).fetchone()
        links = conn.execute("SELECT s.run_id, d.status FROM outbox_successors s "
                             "JOIN sink_outbox o ON o.outbox_id = s.outbox_id "
                             "JOIN artifacts a ON a.artifact_id = o.artifact_id "
                             "JOIN decision_records d ON d.decision_id = s.decision_id "
                             "WHERE a.kind = 'memory_map'").fetchall()
    assert status == "RETRACTED" and [tuple(r) for r in links] == [
        (second["run_id"], "SUPERSEDED")]
    old = _verify(cli, first["run_id"])
    assert old["code"] == 0, old  # I16 accepts the withdrawal on its exact proof
    assert cli("replay", "--verify", "--run", first["run_id"])["ok"]
    assert cli("sync", "--retry")["ok"]
    assert not [k for k, _t, b in _docs(tmp_path) if "30 seconds" in b]


def test_remote_summary_is_withdrawn_only_after_its_replacement_lands(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = gd.pull_cli(tmp_path, sink={"kind": "external_http", "destination": server.url})
        first = _run(cli, _quota_sessions(tmp_path, "fixture", [30]), _PICKS, gists=_GISTS)
        assert cli("sync")["ok"]

        def texts() -> list[str]:
            with server.remote.lock:
                return [str(d["document"].get("body") or "") for d in server.remote.docs.values()]

        assert sum("30 seconds" in t for t in texts()) == 2  # the decision and the summary
        second = _run(cli, _write_session(tmp_path, "feed9", 9, [
            ("user", QUOTA.format(60)),
            ("assistant", "I will read the import instructions for step 9.")]), _PICKS)
        server.remote.fail_puts = 1  # the replacement's first delivery fails
        _code, payload = cli.raw("sync", "--run", second["run_id"])
        assert payload.get("data", payload).get("ok") is False
        assert sum("30 seconds" in t for t in texts()) == 2  # nothing withdrawn without it
        assert cli("sync", "--retry")["ok"]
        assert not [t for t in texts() if "30 seconds" in t]
        assert any(QUOTA.format(60) in t for t in texts())
        assert _verify(cli, first["run_id"])["code"] == 0


def test_withdrawn_summary_proof_rejects_a_tampered_map(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    first = _run(cli, _quota_sessions(tmp_path, "fixture", [30]), _PICKS, gists=_GISTS)
    assert cli("sync")["ok"]
    _run(cli, _write_session(tmp_path, "feed9", 9, [
        ("user", QUOTA.format(60)),
        ("assistant", "I will read the import instructions for step 9.")]), _PICKS)
    assert _verify(cli, first["run_id"])["code"] == 0
    paths = resolve_paths(state_dir=cli.state_dir, config=cli.config)
    with contextlib.closing(connect(paths.board_path)) as conn:
        store = ObjectStore(conn, paths.objects_dir)
        aid, body_hash = conn.execute("SELECT artifact_id, body_hash FROM artifacts "
                                      "WHERE kind = 'memory_map'").fetchone()
        forged = store.get_text(body_hash).replace("Quota01", "Quota07", 1)
        conn.execute("UPDATE artifacts SET body_hash = ? WHERE artifact_id = ?",
                     (store.put_text(forged, kind="artifact"), aid))
        conn.commit()
    report = _verify(cli, first["run_id"])
    assert report["code"] == 4
    assert any(v["invariant"] == "I16" for v in report["violations"])


def test_summary_in_the_superseding_run_omits_the_replaced_value(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    run = _run(cli, _quota_sessions(tmp_path, "fixture", [30, 60]), _PICKS, gists=_GISTS)
    assert run["fold"]["ops"] == {"ADD_DECISION": 3, "SUPERSEDE": 1}
    assert cli("sync")["ok"]
    maps = [b for k, _t, b in _docs(tmp_path) if k == "memory_map"]
    assert len(maps) == 1
    assert "30 seconds" not in maps[0] and QUOTA.format(60) in maps[0]
    assert all(o in maps[0] for o in OTHERS)
    assert _verify(cli, run["run_id"])["code"] == 0


# -- I18 on new runs ----------------------------------------------------------------------
def test_new_run_verification_detects_an_edited_claim_and_a_fabricated_summary(
        tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    run = _run(cli, _quota_sessions(tmp_path, "fixture", [30]), _PICKS, gists=_GISTS)
    assert _verify(cli, run["run_id"])["code"] == 0
    paths = resolve_paths(state_dir=cli.state_dir, config=cli.config)
    with contextlib.closing(connect(paths.board_path)) as conn:
        conn.execute("UPDATE candidates SET claim = replace(claim, '30 seconds', '60 seconds')")
        conn.commit()
    report = _verify(cli, run["run_id"])
    assert report["code"] == 4
    assert any(v["invariant"] == "I18" and "candidate" in v["message"]
               for v in report["violations"])
    with contextlib.closing(connect(paths.board_path)) as conn:
        conn.execute("UPDATE candidates SET claim = replace(claim, '60 seconds', '30 seconds')")
        store = ObjectStore(conn, paths.objects_dir)
        aid, body_hash = conn.execute("SELECT artifact_id, body_hash FROM artifacts "
                                      "WHERE kind = 'memory_map'").fetchone()
        body = store.get_text(body_hash)
        target = next(ln for ln in body.splitlines() if re.match(r"- \[\w+/\w+\] ", ln))
        forged = body.replace(
            target, "- [resolved/work] The customer invoice export was verified on all systems.")
        conn.execute("UPDATE artifacts SET body_hash = ? WHERE artifact_id = ?",
                     (store.put_text(forged, kind="artifact"), aid))
        conn.commit()
    report = _verify(cli, run["run_id"])
    assert report["code"] == 4
    assert [v["invariant"] for v in report["violations"]] == ["I18"]
