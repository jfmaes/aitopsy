"""Golden curation lifecycle: suppress + re-envelope + sync on a real Mode A run.

Every mutation is followed by BOTH ``verify --level all`` and ``replay --verify``
(evidence pins, spans, objects, fold logs, outbox envelope/idempotency/RETRACT reuse).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fixture_recipes as fr
import golden_driver as gd
import pytest

from aitopsy.board.connection import connect
from aitopsy.board.objects import ObjectStore
from aitopsy.commands.replay_cmd import run_replay
from aitopsy.config import load_config
from aitopsy.paths import resolve_paths
from aitopsy.pipeline.compile import compile_run
from aitopsy.pipeline.provenance import bare_title


def _completed(tmp_path: Path) -> tuple[gd.Cli, Any, str, Path]:
    home, vault = tmp_path / "home", tmp_path / "vault"
    fr.claude_session(home, fr.SESSION_MAIN, fr.LONG)
    fr.claude_session(home, fr.SESSION_SHORT, fr.SHORT)
    cli = gd.pull_cli(tmp_path, sink={"kind": "markdown_vault", "destination": str(vault)})
    plan, run = gd.mode_a(cli, home)
    assert run["status"] == "COMPLETED", run
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    synced = cli("sync")
    assert synced["ok"] and synced["committed"] >= 1, synced
    return cli, ctx, plan["plan_id"], vault


def _assert_clean(cli: gd.Cli, ctx: Any) -> None:
    verify = cli("verify", "--level", "all")
    bad = {k: v["violations"] for k, v in verify["invariants"].items() if not v["ok"]}
    assert verify["ok"] and not bad, bad
    replay = run_replay(SimpleNamespace(verify=True, refold=False, run_id=None), ctx)
    assert replay["ok"] and replay["failures"] == [], replay["failures"]


def _rows(ctx: Any, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    conn = connect(ctx.paths.board_path, readonly=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _legacyize(ctx: Any, aid: str) -> None:
    """Rewrite one artifact into the pre-provenance layout (no stamps), as old runs left it."""
    conn = connect(ctx.paths.board_path)
    try:
        store = ObjectStore(conn, ctx.paths.objects_dir)
        row = conn.execute("SELECT title, body_hash FROM artifacts WHERE artifact_id = ?",
                           (aid,)).fetchone()
        lines, out, skip = store.get_text(row["body_hash"]).splitlines(), [], False
        for line in lines:
            if skip and not line.strip():
                skip = False
                continue
            skip = False
            if line.startswith("[Provenance: "):
                skip = True
                continue
            out.append(f"# {bare_title(line[2:])}" if line.startswith("# ") else line)
        body_hash = store.put_text("\n".join(out), kind="artifact")
        conn.execute("UPDATE artifacts SET title = ?, body_hash = ? WHERE artifact_id = ?",
                     (bare_title(row["title"]), body_hash, aid))
    finally:
        conn.close()


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith("-shm")
            and not (p.name.endswith("-wal") and p.stat().st_size == 0)}


@pytest.mark.parametrize("legacy_policy", [True, False])
def test_suppress_reenvelope_sync_keep_verify_and_replay_green(
    tmp_path: Path, legacy_policy: bool,
) -> None:
    cli, ctx, run_id, vault = _completed(tmp_path)
    _assert_clean(cli, ctx)
    arts = _rows(ctx, "SELECT artifact_id, kind, status FROM artifacts "
                      "WHERE status = 'VERIFIED' ORDER BY artifact_id")
    assert len(arts) >= 2
    victim = next(a["artifact_id"] for a in arts if not a["artifact_id"].startswith("ar_mm_"))
    survivors = [a["artifact_id"] for a in arts if a["artifact_id"] != victim]

    before = _tree(ctx.paths.state_dir)
    dry = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE", "--dry-run")
    assert dry["dry_run"] and dry["targets"]["artifact"] >= 1 and dry["applied"] == {}
    assert _tree(ctx.paths.state_dir) == before  # a dry run writes nothing

    out = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE", "--cohort", "golden")
    applied = out["applied"]
    assert applied["artifacts_suppressed"] >= 1 and applied["retracts_enqueued"] >= 1, out
    status = {r[0]: r[1] for r in _rows(ctx, "SELECT artifact_id, status FROM artifacts")}
    assert status[victim] == "RETRACTED"
    tomb = _rows(ctx, "SELECT * FROM artifact_suppressions WHERE target_id = ?", (victim,))
    assert tomb and tomb[0]["reason"] == "TIER0_COMPLIANCE" and tomb[0]["evidence_digest"]
    _assert_clean(cli, ctx)

    # idempotent: a second identical suppression changes nothing
    again = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    assert again["applied"].get("artifacts_suppressed", 0) == 0

    # a recompile of the same run can never resurrect the tombstone
    conn = connect(ctx.paths.board_path)
    try:
        upserts = conn.execute("SELECT COUNT(*) FROM sink_outbox WHERE artifact_id = ? "
                               "AND op = 'UPSERT'", (victim,)).fetchone()[0]
        compile_run(conn, ctx.paths, ctx.config, run_id, {"verdicts": {}})
        assert conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                            (victim,)).fetchone()[0] == "RETRACTED"
        assert conn.execute("SELECT COUNT(*) FROM sink_outbox WHERE artifact_id = ? "
                            "AND op = 'UPSERT'", (victim,)).fetchone()[0] == upserts
        # Owner is hidden before compile sees it. Verify the durable decision tombstone.
        assert applied["decisions_suppressed"] == 1
        assert not conn.execute(
            "SELECT 1 FROM active_decisions d JOIN artifact_suppressions s "
            "ON s.target_id=d.decision_id AND s.target_kind='decision'"
        ).fetchone()
    finally:
        conn.close()
    _assert_clean(cli, ctx)

    assert cli("re-envelope")["stats"].get("restamped", 0) == 0  # compile already stamps
    if legacy_policy:
        # A pre-ledger plan has no delivery proof requirement.
        conn = connect(ctx.paths.board_path)
        try:
            plan = json.loads(conn.execute("SELECT plan_json FROM runs WHERE run_id=?",
                                           (run_id,)).fetchone()[0])
            assert plan.pop("outcome_policy")
            conn.execute("UPDATE runs SET plan_json=? WHERE run_id=?", (json.dumps(plan), run_id))
        finally:
            conn.close()
    for aid in survivors:
        _legacyize(ctx, aid)  # simulate artifacts compiled before provenance stamping
    if legacy_policy:
        _assert_clean(cli, ctx)
    else:
        # Rewriting a modern artifact without updating the immutable delivery
        # leaves an observable mismatch until a sanctioned restamp creates it.
        details = cli("verify", "--level", "all", expect=4)["error"]["details"]
        assert {v["invariant"] for v in details["violations"]} == {"I17"}
        assert all("version and body" in v["message"] for v in details["violations"])
        replay = run_replay(SimpleNamespace(verify=True, refold=False, run_id=None), ctx)
        assert replay["ok"] and not replay["failures"]
    restamp = cli("re-envelope", "--rekind")
    assert restamp["stats"].get("restamped", 0) == len(survivors), restamp
    titles = {r[0]: r[1] for r in _rows(ctx, "SELECT artifact_id, title FROM artifacts")}
    assert all(titles[a].startswith("[") for a in survivors)
    _assert_clean(cli, ctx)
    assert cli("re-envelope")["stats"].get("restamped", 0) == 0  # idempotent

    synced = cli("sync")
    assert synced["ok"] and synced["retracted"] >= 1 and synced["committed"] >= 1, synced
    texts = [p.read_text(encoding="utf-8") for p in vault.rglob("*.md")]
    assert texts and all("[Provenance: source_type=" in t for t in texts)
    assert all("source_type:" in t.split("---", 2)[1] for t in texts)
    assert not any(victim in t for t in texts)  # the suppressed document left the vault
    _assert_clean(cli, ctx)


def test_evidence_and_decision_suppression_plus_backfill(tmp_path: Path) -> None:
    cli, ctx, _run_id, _vault = _completed(tmp_path)
    dec = _rows(ctx, "SELECT decision_id, span_refs_json FROM decision_records "
                     "WHERE status = 'ACTIVE' ORDER BY decision_id")[0]
    out = cli("suppress", "--ids", dec["decision_id"], "--reason", "BIO_CORRECTION")
    assert out["applied"]["decisions_suppressed"] == 1
    active = {r[0] for r in _rows(ctx, "SELECT decision_id FROM active_decisions")}
    assert dec["decision_id"] not in active  # hidden by the view; the record is untouched
    assert _rows(ctx, "SELECT status FROM decision_records WHERE decision_id = ?",
                 (dec["decision_id"],))[0][0] == "ACTIVE"
    _assert_clean(cli, ctx)

    conv = _rows(ctx, "SELECT conv_id FROM conversations ORDER BY turn_count DESC")[0][0]
    out = cli("suppress", "--evidence", f"{conv}:0-3", "--reason", "NOISE_COHORT")
    assert out["evidence_blocks"] == 1 and out["applied"]["evidence_blocks_recorded"] == 1
    _assert_clean(cli, ctx)

    # an ad-hoc retraction without a tombstone is backfilled with proof
    conn = connect(ctx.paths.board_path)
    try:
        live = conn.execute("SELECT artifact_id FROM artifacts WHERE status = 'VERIFIED' "
                            "ORDER BY artifact_id").fetchall()
        target = str(live[0][0]) if live else None
        if target is not None:
            conn.execute("UPDATE artifacts SET status = 'RETRACTED' WHERE artifact_id = ?",
                         (target,))
    finally:
        conn.close()
    if target is not None:
        out = cli("suppress", "--backfill-retracted", "--reason", "OPERATOR_RETRACT")
        assert out["applied"]["artifacts_backfilled"] >= 1
        tomb = _rows(ctx, "SELECT prior_status FROM artifact_suppressions "
                          "WHERE target_id = ?", (target,))
        assert tomb and tomb[0][0] == "VERIFIED"
    _assert_clean(cli, ctx)
    assert cli("sync")["ok"]
    _assert_clean(cli, ctx)


def test_sql_conv_ids_is_read_only_and_suppresses_whole_conversations(tmp_path: Path) -> None:
    cli, ctx, _run_id, _vault = _completed(tmp_path)
    bad = cli("suppress", "--sql-conv-ids", "DELETE FROM conversations", expect=2)
    assert bad["ok"] is False
    out = cli("suppress", "--sql-conv-ids",
              "SELECT conv_id FROM conversations ORDER BY turn_count DESC LIMIT 1",
              "--reason", "PROJECT_STOPPED")
    assert out["evidence_blocks"] == 1 and out["targets"]["artifact"] >= 1
    whole = _rows(ctx, "SELECT turn_start, turn_end FROM evidence_suppressions")
    assert [tuple(r) for r in whole] == [(-1, -1)]
    assert _rows(ctx, "SELECT COUNT(*) FROM conversations")[0][0] >= 1
    _assert_clean(cli, ctx)


def test_cli_pin_runs_compact_and_federate_dry_run(tmp_path: Path) -> None:
    cli, ctx, run_id, _vault = _completed(tmp_path)
    assert cli("pin-runs")["candidates"] == 0  # a completed run already pinned itself
    conn = sqlite3.connect(ctx.paths.board_path)
    conn.execute("DELETE FROM run_evidence_pins")  # a pre-v7 history: nothing pinned yet
    conn.commit()
    conn.close()
    dry = cli("pin-runs", "--run", run_id, "--dry-run")
    assert dry["candidates"] >= 1 and dry["pinned"] == dry["candidates"]
    assert _rows(ctx, "SELECT COUNT(*) FROM run_evidence_pins")[0][0] == 0
    assert cli("pin-runs", "--run", run_id)["pinned"] == dry["pinned"]
    _assert_clean(cli, ctx)
    assert cli("pin-runs", "--run", "nope", expect=2)["ok"] is False

    before = _tree(ctx.paths.state_dir)
    compact = cli("proposals", "compact", "--dry-run", "--no-preview-check")
    assert compact["dry_run"] and compact["open_after"] == compact["open_before"]
    assert _tree(ctx.paths.state_dir) == before
    assert cli("suppress", expect=2)["ok"] is False  # nothing to suppress

    projects = tmp_path / "projects"
    projects.mkdir()
    (projects / "CLAUDE.md").write_text("# Workspace rules\n\n## Tools\n\nUse uv.\n",
                                        encoding="utf-8")
    manifest = tmp_path / "federation.toml"
    manifest.write_text(f'[federation]\nprojects_root = "{projects.as_posix()}"\n\n'
                        '[[federation.sources]]\nfile = "CLAUDE.md"\nbucket = "general_dev"\n',
                        encoding="utf-8")
    assert cli("federate-specs", "--manifest", str(tmp_path / "none.toml"), expect=2)["ok"] is False
    planned = cli("federate-specs", "--manifest", str(manifest), "--dry-run")
    assert [d["doc_key"] for d in planned["documents"]] == ["files/CLAUDE.md"]
    assert _tree(ctx.paths.state_dir) == before  # the dry run never writes the board
