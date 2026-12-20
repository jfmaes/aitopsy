"""Unit & integration tests for Slice 1: HTTP delta sync + offline hook retry."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from aitopsy import cli
from aitopsy.commands.hook_cmd import read_hook_sync_state
from aitopsy.config import AitopsyConfig, PrivacyConfig, TranscriptsConfig
from aitopsy.inference.openai_compat import BackendTransientError
from aitopsy.remote.client import pull_lane, push_lane
from aitopsy.remote.server import make_remote_server
from aitopsy.remote.store import ServerLaneStore
from aitopsy.telemetry import query_telemetry_events, validate_machine_telemetry_dir
from aitopsy.transcripts import export_transcripts


def _write_claude_chat(home: Path, project: str, sid: str, user_text: str, asst_text: str) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-home-dev-{project}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    path = proj_dir / f"{sid}.jsonl"
    rows = [
        {
            "type": "user",
            "uuid": f"{sid}-u1",
            "sessionId": sid,
            "timestamp": "2026-12-10T10:00:00Z",
            "cwd": f"/home/dev/{project}",
            "message": {"role": "user", "content": user_text},
        },
        {
            "type": "assistant",
            "uuid": f"{sid}-a1",
            "parentUuid": f"{sid}-u1",
            "sessionId": sid,
            "timestamp": "2026-12-10T10:00:05Z",
            "cwd": f"/home/dev/{project}",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4",
                "content": [{"type": "text", "text": asst_text}],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _start_server(root: Path, *, lane: str = "open", token: str = "tok-delta-1") -> tuple[Any, str]:
    store = ServerLaneStore(root, lane=lane)
    srv = make_remote_server(store, "127.0.0.1", 0, lane_token=token)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def test_http_delta_sync_skips_unchanged_and_reconstructs_verified_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second push after adding 1 new chat uses delta mode and transfers far fewer bytes."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    # Seed 8 fairly hefty conversations so full bundle is significantly larger than 1-chat delta
    filler = "Detailed architecture discussion about caching and telemetry verification. " * 40
    for i in range(8):
        _write_claude_chat(
            home,
            "alpha",
            f"sess-{i:02d}",
            f"Question {i}: explain alpha component {i}. {filler}",
            f"Answer {i}: component {i} verified with pytest. {filler}",
        )

    out_dir = tmp_path / "mirror"
    cfg = AitopsyConfig(
        privacy=PrivacyConfig(allow_cloud_egress=True),
        transcripts=TranscriptsConfig(
            isolated="hidden", unknown_workspace="hidden", tool_paths="hidden"
        ),
    )
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",))

    srv_root = tmp_path / "srv-open"
    srv, endpoint = _start_server(srv_root, lane="open", token="tok-delta-1")
    try:
        # First push -> full bootstrap
        res1 = push_lane(cfg, out_dir, lane="open", endpoint=endpoint, token="tok-delta-1")
        m1 = res1["machines"][0]
        assert m1["action"] == "pushed" and m1["mode"] == "full"
        full_bytes = m1["bytes"]

        # Re-push unchanged -> noop (0 upload)
        res_noop = push_lane(cfg, out_dir, lane="open", endpoint=endpoint, token="tok-delta-1")
        assert res_noop["machines"][0]["action"] == "noop"

        # Add 1 brand-new chat and re-export
        _write_claude_chat(
            home,
            "alpha",
            "sess-new-99",
            "Unique delta canary zebra_quantum_99",
            "Resolved zebra_quantum_99 with exit code 0.",
        )
        export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",))

        # Second push -> delta mode, skips the 8 unchanged conversations!
        res2 = push_lane(cfg, out_dir, lane="open", endpoint=endpoint, token="tok-delta-1")
        m2 = res2["machines"][0]
        assert m2["action"] == "pushed"
        assert m2["mode"] == "delta"
        assert m2["unchanged_convs"] == 8
        assert m2["upserted_convs"] == 1
        assert m2["bytes"] < full_bytes

        # Pull onto a second machine cache and verify full DB + FTS5 + markdown_digest!
        pull_cache = tmp_path / "pull-cache"
        pulled = pull_lane(cfg, pull_cache, lane="open", endpoint=endpoint, token="tok-delta-1")
        assert pulled["machines"][0]["action"] == "pulled"
        ok, reason = validate_machine_telemetry_dir(
            pull_cache / "open",
            pull_cache / "open" / "box1",
            expected_lane="open",
            machine_name="box1",
            verify_markdown_digest=True,
        )
        assert ok, reason

        hits = query_telemetry_events(pull_cache / "open", query="zebra_quantum_99")
        assert len(hits["events"]) >= 1
        hits_old = query_telemetry_events(pull_cache / "open", query="component 3")
        assert len(hits_old["events"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_delta_sync_handles_deletions_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting a chat locally removes both its .md and SQLite rows via delta commit."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    p_keep = _write_claude_chat(home, "alpha", "keep-1", "keep_canary_one", "kept reply")
    p_drop = _write_claude_chat(home, "alpha", "drop-2", "drop_canary_two", "dropped reply")
    assert p_keep.is_file() and p_drop.is_file()

    out_dir = tmp_path / "mirror"
    cfg = AitopsyConfig(
        privacy=PrivacyConfig(allow_cloud_egress=True),
        transcripts=TranscriptsConfig(
            isolated="hidden", unknown_workspace="hidden", tool_paths="hidden"
        ),
    )
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",))

    srv_root = tmp_path / "srv-open"
    srv, endpoint = _start_server(srv_root, lane="open", token="tok-del")
    try:
        push_lane(cfg, out_dir, lane="open", endpoint=endpoint, token="tok-del")
        # Remove second chat locally and re-export
        p_drop.unlink()
        export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",), force=True)

        res = push_lane(cfg, out_dir, lane="open", endpoint=endpoint, token="tok-del")
        m = res["machines"][0]
        assert m["action"] == "pushed" and m["mode"] == "delta"

        pull_cache = tmp_path / "pull-cache"
        pull_lane(cfg, pull_cache, lane="open", endpoint=endpoint, token="tok-del")
        assert len(query_telemetry_events(pull_cache / "open", query="keep_canary_one")[
            "events"
        ]) >= 1
        assert len(query_telemetry_events(pull_cache / "open", query="drop_canary_two")[
            "events"
        ]) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_hook_mirror_retries_failed_push_on_next_noop_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed push (e.g. offline flight) records pending_generation and retries next turn."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    _write_claude_chat(home, "alpha", "s1", "hello offline retry", "world")

    state_dir = tmp_path / "state"
    out_dir = tmp_path / "mirror"
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[transcripts]\nisolated = "hidden"\nunknown_workspace = "hidden"\n'
        'tool_paths = "hidden"\n[sync]\nendpoint = "http://127.0.0.1:9"\n',
        encoding="utf-8",
    )
    # Warm the cache using the real CLI so rules_fp matches hook mirror exactly
    warm_code = cli.main([
        "--config", str(cfg_file), "--state-dir", str(state_dir),
        "transcripts", "--out", str(out_dir), "--machine", "box1",
        "--source", "claude_code", "--json",
    ])
    assert warm_code == 0
    capsys.readouterr()

    # Add a 2nd chat so generation changes, then first hook mirror --push fails (airplane mode)
    _write_claude_chat(home, "alpha", "s2", "second chat while flying", "reply two")
    calls: list[str] = []

    def _fail_once(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("fail")
        raise BackendTransientError("offline airplane")

    monkeypatch.setattr("aitopsy.remote.client.push_lane", _fail_once)
    code1 = cli.main([
        "--config", str(cfg_file), "--state-dir", str(state_dir),
        "hook", "mirror", "--out", str(out_dir), "--machine", "box1",
        "--harness", "claude_code", "--push", "--json",
    ])
    out1 = json.loads(capsys.readouterr().out)
    assert code1 == 0
    assert out1["data"]["generation_changed"] is True
    assert "offline airplane" in out1["data"]["push_error"]
    assert len(calls) == 1

    st = read_hook_sync_state(state_dir / "cache")
    entry = next(iter(st["entries"].values()))
    assert entry["pending_generation"] == out1["data"]["generation"]
    assert entry.get("last_acked_generation") is None

    # Second hook mirror --push with ZERO local changes retries and clears pending_generation!
    def _succeed(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("ok")
        return {"machines": [{"machine": "box1", "action": "pushed", "mode": "delta", "bytes": 99}]}

    monkeypatch.setattr("aitopsy.remote.client.push_lane", _succeed)
    code2 = cli.main([
        "--config", str(cfg_file), "--state-dir", str(state_dir),
        "hook", "mirror", "--out", str(out_dir), "--machine", "box1",
        "--harness", "claude_code", "--push", "--json",
    ])
    out2 = json.loads(capsys.readouterr().out)
    assert code2 == 0
    assert out2["data"]["generation_changed"] is False
    assert out2["data"]["retry_pending"] is True
    assert out2["data"]["pushed"]["machines"][0]["mode"] == "delta"
    assert len(calls) == 2

    # Third hook mirror --push with ZERO local changes is now acked -> skips push!
    code3 = cli.main([
        "--config", str(cfg_file), "--state-dir", str(state_dir),
        "hook", "mirror", "--out", str(out_dir), "--machine", "box1",
        "--harness", "claude_code", "--push", "--json",
    ])
    out3 = json.loads(capsys.readouterr().out)
    assert code3 == 0
    assert out3["data"]["retry_pending"] is False
    assert out3["data"]["pushed"] is None
    assert len(calls) == 2


def test_overlapping_hook_mirror_preserves_newer_pending_generation(tmp_path: Path) -> None:
    """Astra P1 #3: an older push completing must never clear a newer pending generation."""
    from aitopsy.commands.hook_cmd import (
        _record_hook_push_outcome,
        _sync_state_key,
        read_hook_sync_state,
    )
    from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "mirror"
    mdir = out_dir / "open" / "box1"
    mdir.mkdir(parents=True)

    def _set_disk_gen(gen: str) -> None:
        (mdir / TELEMETRY_MANIFEST_NAME).write_text(
            json.dumps({"generation": gen, "lane": "open", "machine": "box1"}),
            encoding="utf-8",
        )

    skey = _sync_state_key(out_dir, "open", "box1")

    # Scenario A: Hook 1 started pushing G1; disk advances to G2 and Hook 2 fails pushing G2.
    # Then Hook 1 finishes pushing G1 -> MUST keep pending_generation == G2!
    _set_disk_gen("gen-2")
    _record_hook_push_outcome(
        cache_dir, out_dir, "open", "box1", "gen-2", push_error="BackendTransientError: offline"
    )
    _record_hook_push_outcome(
        cache_dir,
        out_dir,
        "open",
        "box1",
        "gen-1",
        push_result={"machines": [{"mode": "delta", "bytes": 123}]},
    )
    st = read_hook_sync_state(cache_dir)["entries"][skey]
    assert st["pending_generation"] == "gen-2"
    assert st["last_acked_generation"] == "gen-1"

    # Scenario B: Hook 2 retries G2 and succeeds -> pending clears cleanly.
    _record_hook_push_outcome(
        cache_dir,
        out_dir,
        "open",
        "box1",
        "gen-2",
        push_result={"machines": [{"mode": "delta", "bytes": 456}]},
    )
    st2 = read_hook_sync_state(cache_dir)["entries"][skey]
    assert st2["pending_generation"] is None
    assert st2["last_acked_generation"] == "gen-2"

    # Scenario C: A stale Hook 1 failure for gen-1 arriving AFTER gen-2 is acked
    # must NOT overwrite last_acked_generation or resurrect pending_generation.
    _record_hook_push_outcome(
        cache_dir, out_dir, "open", "box1", "gen-1", push_error="BackendTransientError: late"
    )
    st3 = read_hook_sync_state(cache_dir)["entries"][skey]
    assert st3["pending_generation"] is None
    assert st3["last_acked_generation"] == "gen-2"


def test_change_feed_upgrade_backfill_sqlite_lock_recovery_and_revision_correspondence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra P1 #1 & P1 #2: backfill after upgrade/SQLite lock + no stale-digest text pairing."""
    import sqlite3

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    p1 = _write_claude_chat(home, "proj", "rev-conv", "Revision ONE marker alpha_rev_1", "Ans 1")
    out_dir = tmp_path / "mirror"
    cfg = AitopsyConfig(
        privacy=PrivacyConfig(allow_cloud_egress=True),
        transcripts=TranscriptsConfig(
            isolated="hidden", unknown_workspace="hidden", tool_paths="hidden"
        ),
    )
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",))

    # 1. Pre-v0.4.0 upgrade simulation: commit gen1, then delete change_log.sqlite
    srv_root = tmp_path / "srv-open"
    store1 = ServerLaneStore(srv_root, lane="open")
    from aitopsy.remote.bundle import pack_machine_dir

    gen1_dir = out_dir / "open" / "box1"
    from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

    g1 = json.loads((gen1_dir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))["generation"]
    b1, _sha1 = pack_machine_dir(gen1_dir, expected_lane="open")
    store1.commit_bundle("box1", g1, b1)
    cl_db = srv_root / "change_log.sqlite"
    assert cl_db.is_file()
    cl_db.unlink()

    # Reopen store (simulating upgrade from 0.3.3) -> change feed backfills existing generation!
    store2 = ServerLaneStore(srv_root, lane="open")
    feed_up = store2.read_changes(since=0, include_text=True)
    assert feed_up["count"] == 1
    assert feed_up["changes"][0]["op"] == "upsert"
    assert "alpha_rev_1" in feed_up["changes"][0]["text"]
    assert "superseded" not in feed_up["changes"][0]

    # 2. Simulate transient SQLite lock during commit of gen2 -> commit succeeds,
    #    and read_changes() reconciles the missed event cleanly!
    with p1.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({
                "type": "user",
                "uuid": "rev-conv-u2",
                "timestamp": "2026-12-20T10:05:00Z",
                "cwd": "/home/dev/proj",
                "sessionId": "rev-conv",
                "message": {"role": "user", "content": "Revision TWO marker beta_rev_2"},
            })
            + "\n"
        )
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",), force=True)
    g2 = json.loads((gen1_dir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))["generation"]
    b2, _sha2 = pack_machine_dir(gen1_dir, expected_lane="open")
    assert g2 != g1

    orig_record_diff = store2.change_log.record_diff

    def _fail_locked(*_a: object, **_kw: object) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store2.change_log, "record_diff", _fail_locked)
    commit_res = store2.commit_bundle("box1", g2, b2)
    assert commit_res["committed"] is True

    # Restore SQLite write access -> next read_changes() MUST reconcile gen2 automatically!
    monkeypatch.setattr(store2.change_log, "record_diff", orig_record_diff)
    feed_all = store2.read_changes(since=0, include_text=True)
    assert feed_all["count"] == 2
    ev1, ev2 = feed_all["changes"][0], feed_all["changes"][1]
    assert ev1["conv_id"] == ev2["conv_id"]
    assert ev1["digest"] != ev2["digest"]
    # Astra P1 #2: historical digest MUST be marked superseded and NEVER paired with rev2 text!
    assert ev1.get("superseded") is True
    assert "text" not in ev1
    assert "superseded" not in ev2
    assert "beta_rev_2" in ev2["text"]


def test_transient_index_failure_does_not_corrupt_change_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra re-check P1-1: transient delta-index OSError must not record empty inventory."""
    from aitopsy.remote import store as store_mod
    from aitopsy.remote.bundle import pack_machine_dir
    from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    _write_claude_chat(home, "proj", "idx-1", "First indexed conversation alpha", "Ans 1")
    out_dir = tmp_path / "mirror"
    cfg = AitopsyConfig(
        privacy=PrivacyConfig(allow_cloud_egress=True),
        transcripts=TranscriptsConfig(
            isolated="hidden", unknown_workspace="hidden", tool_paths="hidden"
        ),
    )
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",))

    srv_root = tmp_path / "srv-open"
    store = ServerLaneStore(srv_root, lane="open")
    mdir = out_dir / "open" / "box1"
    g1 = json.loads((mdir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))["generation"]
    b1, _ = pack_machine_dir(mdir, expected_lane="open")
    store.commit_bundle("box1", g1, b1)

    _write_claude_chat(home, "proj", "idx-2", "Second indexed conversation beta", "Ans 2")
    export_transcripts(cfg, out_dir, machine="box1", sources=("claude_code",), force=True)
    g2 = json.loads((mdir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))["generation"]
    b2, _ = pack_machine_dir(mdir, expected_lane="open")

    orig_idx = store_mod.compute_machine_delta_index

    def _boom_once(*_a: object, **_kw: object) -> dict[str, Any]:
        raise OSError("transient disk hiccup")

    monkeypatch.setattr(store_mod, "compute_machine_delta_index", _boom_once)
    res = store.commit_bundle("box1", g2, b2)
    assert res["committed"] is True

    # Restore indexing; reconcile MUST repair G2 cleanly with ZERO false withdrawals!
    monkeypatch.setattr(store_mod, "compute_machine_delta_index", orig_idx)
    feed = store.read_changes(since=0, include_text=True)
    assert all(ch["op"] == "upsert" for ch in feed["changes"])
    assert feed["count"] == 2
    texts = [ch.get("text", "") for ch in feed["changes"]]
    assert any("First indexed conversation alpha" in t for t in texts)
    assert any("Second indexed conversation beta" in t for t in texts)


def test_overlapping_successful_hook_pushes_never_rollback_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra re-check P1-2: two overlapping hook mirror --push runs serialize monotonically."""
    from aitopsy.commands import hook_cmd
    from aitopsy.remote import client as remote_client
    from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    _write_claude_chat(home, "proj", "race-1", "First push generation alpha", "Ans 1")
    out_dir = tmp_path / "mirror"
    state_dir = tmp_path / "state"
    cfg = AitopsyConfig(
        privacy=PrivacyConfig(allow_cloud_egress=True),
        transcripts=TranscriptsConfig(
            isolated="hidden", unknown_workspace="hidden", tool_paths="hidden"
        ),
    )
    export_transcripts(
        cfg, out_dir, machine="box1", sources=("claude_code",), cache_dir=state_dir / "cache"
    )

    srv_root = tmp_path / "srv-open"
    srv, endpoint = _start_server(srv_root, lane="open", token="tok-race-1")
    monkeypatch.setenv("AITOPSY_RACE_TOK", "tok-race-1")
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[sync]\nendpoint = "{endpoint}"\ntoken_env = "AITOPSY_RACE_TOK"\n'
        '[transcripts]\nisolated = "hidden"\nunknown_workspace = "hidden"\ntool_paths = "hidden"\n',
        encoding="utf-8",
    )

    try:
        # Advance local mirror to G1 via hook 1, pause inside push_lane while G2 is written
        _write_claude_chat(home, "proj", "race-2", "Second push generation beta", "Ans 2")

        orig_push = remote_client.push_lane
        in_push1 = threading.Event()
        release_push1 = threading.Event()
        pushed_gens: list[str] = []
        mdir = out_dir / "open" / "box1"

        def _wrapped_push(*args: Any, **kwargs: Any) -> dict[str, Any]:
            gen_now = json.loads((mdir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))[
                "generation"
            ]
            if not in_push1.is_set():
                in_push1.set()
                release_push1.wait(timeout=10.0)
            res = orig_push(*args, **kwargs)
            pushed_gens.append(gen_now)
            return res

        monkeypatch.setattr(remote_client, "push_lane", _wrapped_push)

        t1_err: list[BaseException] = []
        t2_err: list[BaseException] = []

        def _run_hook(err_box: list[BaseException]) -> None:
            try:
                cli.main([
                    "--config", str(cfg_file), "--state-dir", str(state_dir),
                    "hook", "mirror", "--out", str(out_dir), "--machine", "box1",
                    "--harness", "claude_code", "--push", "--json",
                ])
            except BaseException as exc:
                err_box.append(exc)

        t1 = threading.Thread(target=_run_hook, args=(t1_err,))
        t1.start()
        assert in_push1.wait(timeout=10.0)

        # While Hook 1 is mid-push (holding push lock), export G2 and start Hook 2
        _write_claude_chat(home, "proj", "race-3", "Third push generation gamma", "Ans 3")
        t2 = threading.Thread(target=_run_hook, args=(t2_err,))
        t2.start()

        # Let Hook 1 complete -> Hook 2 runs strictly after it and pushes G2
        release_push1.set()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not t1_err and not t2_err

        final_local_gen = json.loads((mdir / TELEMETRY_MANIFEST_NAME).read_text(encoding="utf-8"))[
            "generation"
        ]
        store = ServerLaneStore(srv_root, lane="open")
        remote_ptr = store.get_pointer("box1")
        assert remote_ptr is not None
        assert remote_ptr["generation"] == final_local_gen
        skey = hook_cmd._sync_state_key(out_dir, "open", "box1")
        st = read_hook_sync_state(state_dir / "cache")["entries"][skey]
        assert st["last_acked_generation"] == final_local_gen
        assert st["pending_generation"] is None
    finally:
        srv.shutdown()
        srv.server_close()
