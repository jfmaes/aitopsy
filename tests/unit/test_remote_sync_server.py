"""Hermetic tests for Slice 1: single-lane central ``aitopsy server`` + ``push`` / ``pull``."""

from __future__ import annotations

import io
import json
import tarfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import main as cli_main
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.errors import ConfigError, PolicyBlockedError, UsageError
from aitopsy.remote.bundle import pack_machine_dir, unpack_machine_bundle
from aitopsy.remote.client import authorize_sync_endpoint, pull_lane, push_lane
from aitopsy.remote.server import make_remote_server
from aitopsy.remote.store import ServerLaneStore
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_mcp import TranscriptStore


def _make_claude_fixture(home: Path, *, project: str, text: str, conv_id: str) -> None:
    proj_dir = home / ".claude" / "projects" / f"-home-user-projects-{project}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": f"/home/user/projects/{project}",
            "timestamp": "2026-12-18T10:00:00Z",
            "message": {"role": "user", "content": f"Please inspect {text}"},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": f"/home/user/projects/{project}",
            "timestamp": "2026-12-18T10:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "text", "text": f"Confirmed {text} works cleanly."},
                ],
            },
        }),
    ]
    (proj_dir / f"{conv_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_both_lanes(tmp_path: Path, machine: str = "laptop-a") -> Path:
    home = tmp_path / f"home-{machine}"
    _make_claude_fixture(home, project="alpha-app", text="OPEN_ALPHA_MARKER", conv_id="conv-open-1")
    _make_claude_fixture(
        home, project="secret-client", text="PRIVATE_SECRET_MARKER", conv_id="conv-priv-1"
    )
    cfg = config_from_mapping({
        "sources": {"exclude": ["*secret-client*"]},
        "transcripts": {"isolated": "hidden", "detail": "prose"},
    })
    mirror = tmp_path / f"mirror-{machine}"
    export_transcripts(
        cfg,
        mirror,
        roots=[home],
        machine=machine,
        sources=("claude_code",),
    )
    return mirror


def _start_server(
    root: Path,
    *,
    lane: str,
    lane_token: str | None = None,
    machine_tokens: dict[str, str] | None = None,
    allow_unauth: bool = False,
) -> tuple[Any, str, ServerLaneStore]:
    store = ServerLaneStore(root, lane=lane)
    srv = make_remote_server(
        store,
        "127.0.0.1",
        0,
        lane_token=lane_token,
        machine_tokens=machine_tokens,
        allow_unauthenticated_loopback=allow_unauth,
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}", store


def _mcp_call(
    endpoint: str, token: str | None, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    body = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{endpoint}/mcp", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        reply = json.loads(resp.read().decode("utf-8"))
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def test_open_and_private_end_to_end_push_mcp_pull_and_noop(tmp_path: Path) -> None:
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    assert (mirror / "open" / "laptop-a" / ".telemetry.manifest.json").is_file()
    assert (mirror / "hidden" / "laptop-a" / ".telemetry.manifest.json").is_file()

    cfg = AitopsyConfig()

    # 1) --lane open server end-to-end
    open_srv, open_ep, _ = _start_server(
        tmp_path / "srv-open", lane="open", lane_token="open-secret-tok"
    )
    try:
        res1 = push_lane(cfg, mirror, lane="open", endpoint=open_ep, token="open-secret-tok")
        assert res1["machines"][0]["action"] == "pushed"

        # Idempotent re-push is a noop
        res2 = push_lane(cfg, mirror, lane="open", endpoint=open_ep, token="open-secret-tok")
        assert res2["machines"][0]["action"] == "noop"

        # MCP queries over committed open generation
        days = _mcp_call(open_ep, "open-secret-tok", "list_days", {})
        assert days["total"] >= 1
        hits = _mcp_call(
            open_ep, "open-secret-tok", "search_transcripts", {"query": "OPEN_ALPHA_MARKER"}
        )
        assert hits["total_matches"] == 1
        assert hits["matches"][0]["machine"] == "laptop-a"
        doc = _mcp_call(
            open_ep, "open-secret-tok", "read_transcript", {"path": hits["matches"][0]["path"]}
        )
        assert "OPEN_ALPHA_MARKER" in doc["content"]

        ev = _mcp_call(open_ep, "open-secret-tok", "query_events", {"query": "OPEN_ALPHA_MARKER"})
        assert ev["total_matches"] >= 1
        assert ev["events"][0]["machine"] == "laptop-a"

        summ = _mcp_call(open_ep, "open-secret-tok", "summarize_telemetry", {})
        assert summ["events_matched"] >= 2

        # Pull onto a second laptop cache + noop re-pull
        cache = tmp_path / "laptop-b-cache"
        p1 = pull_lane(cfg, cache, lane="open", endpoint=open_ep, token="open-secret-tok")
        assert p1["machines"][0]["action"] == "pulled"
        assert (cache / "open" / "laptop-a" / "telemetry.sqlite").is_file()
        p2 = pull_lane(cfg, cache, lane="open", endpoint=open_ep, token="open-secret-tok")
        assert p2["machines"][0]["action"] == "noop"
    finally:
        open_srv.shutdown()
        open_srv.server_close()

    # 2) --lane private server end-to-end (isolated root & process!)
    priv_srv, priv_ep, _ = _start_server(
        tmp_path / "srv-private", lane="private", lane_token="priv-secret-tok"
    )
    try:
        res_p = push_lane(cfg, mirror, lane="private", endpoint=priv_ep, token="priv-secret-tok")
        assert res_p["machines"][0]["action"] == "pushed"

        hits = _mcp_call(
            priv_ep, "priv-secret-tok", "search_transcripts", {"query": "PRIVATE_SECRET_MARKER"}
        )
        assert hits["total_matches"] == 1
        ev = _mcp_call(
            priv_ep, "priv-secret-tok", "query_events", {"query": "PRIVATE_SECRET_MARKER"}
        )
        assert ev["total_matches"] >= 1

        # Pull private lane into cache/hidden/
        cache_p = tmp_path / "laptop-b-priv-cache"
        pulled = pull_lane(cfg, cache_p, lane="private", endpoint=priv_ep, token="priv-secret-tok")
        assert pulled["machines"][0]["action"] == "pulled"
        assert (cache_p / "hidden" / "laptop-a" / "telemetry.sqlite").is_file()
    finally:
        priv_srv.shutdown()
        priv_srv.server_close()


def test_fault_injection_staging_invisibility_and_withdrawal_propagation(tmp_path: Path) -> None:
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    cfg = AitopsyConfig()
    srv, ep, store = _start_server(
        tmp_path / "srv-open", lane="open", lane_token="tok-1"
    )
    try:
        push_lane(cfg, mirror, lane="open", endpoint=ep, token="tok-1")
        before_ptr = store.get_pointer("laptop-a")
        assert before_ptr is not None

        # Place stray Markdown in staging/ and uncommitted generations/ — MUST be invisible to MCP!
        stray_staging = store.staging_dir / "uncommitted" / "leak.md"
        stray_staging.parent.mkdir(parents=True, exist_ok=True)
        stray_staging.write_text("# Stray\nSTAGING_LEAK_TOKEN\n", encoding="utf-8")

        uncommitted_gen = store.generations_dir / "laptop-a" / ("f" * 64) / "leak2.md"
        uncommitted_gen.parent.mkdir(parents=True, exist_ok=True)
        uncommitted_gen.write_text("# Uncommitted\nUNCOMMITTED_GEN_TOKEN\n", encoding="utf-8")

        for marker in ("STAGING_LEAK_TOKEN", "UNCOMMITTED_GEN_TOKEN"):
            hits = _mcp_call(ep, "tok-1", "search_transcripts", {"query": marker})
            assert hits["total_matches"] == 0

        # Fault-injection: corrupt upload fails with HTTP 400 and preserves prior generation
        fake_gen = "a" * 64
        req = urllib.request.Request(
            f"{ep}/v1/machines/laptop-a/generations/{fake_gen}",
            data=b"not-a-valid-gzip-archive",
            headers={"Authorization": "Bearer tok-1", "Content-Type": "application/gzip"},
            method="PUT",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400
        assert store.get_pointer("laptop-a") == before_ptr

        # Pull onto laptop-b first
        cache = tmp_path / "laptop-b-cache"
        pull_lane(cfg, cache, lane="open", endpoint=ep, token="tok-1")
        assert (cache / "open" / "laptop-a" / "telemetry.sqlite").is_file()

        # Withdraw locally (remove laptop-a open dir) and re-push with --machine laptop-a
        import shutil
        shutil.rmtree(mirror / "open" / "laptop-a")
        w_res = push_lane(
            cfg, mirror, lane="open", endpoint=ep, token="tok-1", machine="laptop-a", withdraw=True
        )
        assert w_res["machines"] == [{"machine": "laptop-a", "action": "withdrawn"}]

        # Server MCP immediately stops returning laptop-a
        hits_after = _mcp_call(
            ep, "tok-1", "search_transcripts", {"query": "OPEN_ALPHA_MARKER"}
        )
        assert hits_after["total_matches"] == 0
        ev_after = _mcp_call(ep, "tok-1", "query_events", {"query": "OPEN_ALPHA_MARKER"})
        assert ev_after["total_matches"] == 0

        # Laptop-b pull immediately purges its local cache for laptop-a
        p_after = pull_lane(cfg, cache, lane="open", endpoint=ep, token="tok-1")
        assert p_after["machines"] == [{"machine": "laptop-a", "action": "purged"}]
        assert not (cache / "open" / "laptop-a").exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_machine_token_isolation_and_cross_lane_rejection(tmp_path: Path) -> None:
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    open_dir = mirror / "open" / "laptop-a"
    hidden_dir = mirror / "hidden" / "laptop-a"
    open_gen = json.loads((open_dir / ".telemetry.manifest.json").read_text())["generation"]
    hidden_gen = json.loads((hidden_dir / ".telemetry.manifest.json").read_text())["generation"]
    open_bundle, _ = pack_machine_dir(open_dir, expected_lane="open")
    hidden_bundle, _ = pack_machine_dir(hidden_dir, expected_lane="hidden")

    # Machine-bound writer tokens: laptop-b's token MUST get 403 on laptop-a
    srv_open, ep_open, _ = _start_server(
        tmp_path / "srv-open",
        lane="open",
        machine_tokens={"laptop-a": "tok-a", "laptop-b": "tok-b"},
    )
    try:
        req_403 = urllib.request.Request(
            f"{ep_open}/v1/machines/laptop-a/generations/{open_gen}",
            data=open_bundle,
            headers={"Authorization": "Bearer tok-b", "Content-Type": "application/gzip"},
            method="PUT",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_403, timeout=10)
        assert exc_info.value.code == 403

        # Uploading a hidden manifest bundle to --lane open server MUST fail with 400
        req_wrong_lane = urllib.request.Request(
            f"{ep_open}/v1/machines/laptop-a/generations/{hidden_gen}",
            data=hidden_bundle,
            headers={"Authorization": "Bearer tok-a", "Content-Type": "application/gzip"},
            method="PUT",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_lane:
            urllib.request.urlopen(req_wrong_lane, timeout=10)
        assert exc_lane.value.code == 400
    finally:
        srv_open.shutdown()
        srv_open.server_close()

    # Uploading an open manifest bundle to --lane private server MUST fail with 400
    srv_priv, ep_priv, _ = _start_server(
        tmp_path / "srv-priv", lane="private", lane_token="priv-tok"
    )
    try:
        req_open_to_priv = urllib.request.Request(
            f"{ep_priv}/v1/machines/laptop-a/generations/{open_gen}",
            data=open_bundle,
            headers={"Authorization": "Bearer priv-tok", "Content-Type": "application/gzip"},
            method="PUT",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_priv:
            urllib.request.urlopen(req_open_to_priv, timeout=10)
        assert exc_priv.value.code == 400
    finally:
        srv_priv.shutdown()
        srv_priv.server_close()


def test_egress_authorization_and_transcripts_mcp_lock(tmp_path: Path) -> None:
    # Bare-host privacy.private_backend MUST NOT authorize private transcript replication
    cfg_bare = config_from_mapping({"privacy": {"private_backend": "gpu.lan"}})
    with pytest.raises(PolicyBlockedError):
        authorize_sync_endpoint("https://gpu.lan:8121", lane="private", cfg=cfg_bare)

    # Exact-origin [sync].private_endpoint authorizes exact origin, rejects different port
    priv_url = "https://private-sync.example.test:8121"
    cfg_priv = config_from_mapping({"sync": {"private_endpoint": priv_url}})
    assert authorize_sync_endpoint(priv_url, lane="private", cfg=cfg_priv) == priv_url
    with pytest.raises(PolicyBlockedError):
        authorize_sync_endpoint(
            "https://private-sync.example.test:9999", lane="private", cfg=cfg_priv
        )

    # Non-loopback open lane requires allow_cloud_egress = true
    cfg_default = AitopsyConfig()
    with pytest.raises(PolicyBlockedError):
        authorize_sync_endpoint("https://sync.example.com", lane="open", cfg=cfg_default)

    cfg_cloud = config_from_mapping({"privacy": {"allow_cloud_egress": True}})
    assert (
        authorize_sync_endpoint("https://sync.example.com", lane="open", cfg=cfg_cloud)
        == "https://sync.example.com"
    )

    # Default TranscriptStore (used by aitopsy transcripts-mcp) STILL hard-refuses hidden/
    hidden_root = tmp_path / "hidden"
    hidden_root.mkdir()
    with pytest.raises(UsageError):
        TranscriptStore(hidden_root)


def test_bundle_unpacker_rejects_symlink_traversal_extension_and_bomb(tmp_path: Path) -> None:
    def _tar_bytes(builder: Any) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            builder(tf)
        return buf.getvalue()

    # 1) Symlink rejected
    def _add_symlink(tf: tarfile.TarFile) -> None:
        ti = tarfile.TarInfo("evil.md")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)

    with pytest.raises(UsageError, match="non-regular"):
        unpack_machine_bundle(_tar_bytes(_add_symlink), tmp_path / "u1")

    # 2) Path traversal rejected
    def _add_traversal(tf: tarfile.TarFile) -> None:
        ti = tarfile.TarInfo("../escape.md")
        data = b"nope"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(UsageError, match="unsafe member path"):
        unpack_machine_bundle(_tar_bytes(_add_traversal), tmp_path / "u2")

    # 3) Disallowed extension rejected
    def _add_bad_ext(tf: tarfile.TarFile) -> None:
        ti = tarfile.TarInfo("payload.py")
        data = b"print('hi')"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(UsageError, match="disallowed file"):
        unpack_machine_bundle(_tar_bytes(_add_bad_ext), tmp_path / "u3")

    # 4) Expanded byte cap (gzip bomb protection)
    def _add_big(tf: tarfile.TarFile) -> None:
        ti = tarfile.TarInfo("days/2026-12-18.md")
        data = b"A" * 100_000
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(UsageError, match="max_expanded_bytes"):
        unpack_machine_bundle(_tar_bytes(_add_big), tmp_path / "u4", max_expanded_bytes=10_000)


def test_config_validation_and_server_rejects_json() -> None:
    with pytest.raises(ConfigError):
        config_from_mapping({"sync": {"private_endpoint": "gpu.lan"}})
    with pytest.raises(ConfigError):
        config_from_mapping({"sync": {"lanes": ["bogus"]}})
    with pytest.raises(ConfigError):
        config_from_mapping({"server": {"unknown_key": 1}})

    # Protocol command `aitopsy server` rejects --json with exit 2
    code = cli_main(["server", "--json", "--root", "/tmp/unused"])
    assert code == 2


def test_p0_1_proxy_bypass_for_private_and_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1: http_proxy must NEVER intercept private or loopback sync traffic."""
    import socket

    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    srv, ep, _ = _start_server(tmp_path / "srv-priv", lane="private", lane_token="PRIV-TOK")

    trap_hits: list[bytes] = []
    trap = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    trap.bind(("127.0.0.1", 0))
    trap.listen(5)
    trap.settimeout(0.2)
    trap_port = trap.getsockname()[1]
    stop = threading.Event()

    def _trap_loop() -> None:
        while not stop.is_set():
            try:
                conn, _ = trap.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                trap_hits.append(conn.recv(4096))

    t = threading.Thread(target=_trap_loop, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{trap_port}")
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{trap_port}")
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)

        res = push_lane(AitopsyConfig(), mirror, lane="private", endpoint=ep, token="PRIV-TOK")
        assert res["machines"][0]["action"] == "pushed"
        assert trap_hits == []
    finally:
        stop.set()
        trap.close()
        srv.shutdown()
        srv.server_close()


def test_p0_2_server_root_lane_lock_refuses_cross_lane_reuse(tmp_path: Path) -> None:
    """P0-2: A root initialized for --lane private MUST refuse --lane open."""
    shared_root = tmp_path / "srv-root"
    ServerLaneStore(shared_root, lane="private")
    with pytest.raises(UsageError, match="bound to lane 'private'"):
        ServerLaneStore(shared_root, lane="open")


def test_p1_1_tar_header_bomb_dir_bomb_and_case_collision(tmp_path: Path) -> None:
    """P1-1 & P2-6: Defeat GNU longname bombs, dir bombs, and NTFS case collisions."""

    def _tar_bytes(builder: Any) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            builder(tf)
        return buf.getvalue()

    # 1) Giant GNU longname header bomb (> max_stream_bytes)
    def _add_longname_bomb(tf: tarfile.TarFile) -> None:
        ti = tarfile.TarInfo("a" * 200_000 + ".md")
        data = b"hi"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(UsageError):
        unpack_machine_bundle(
            _tar_bytes(_add_longname_bomb), tmp_path / "b1", max_expanded_bytes=10_000
        )

    # 2) Directory count bomb exceeds max_files
    def _add_dir_bomb(tf: tarfile.TarFile) -> None:
        for i in range(60):
            ti = tarfile.TarInfo(f"d{i}")
            ti.type = tarfile.DIRTYPE
            tf.addfile(ti)

    with pytest.raises(UsageError, match="max_files"):
        unpack_machine_bundle(_tar_bytes(_add_dir_bomb), tmp_path / "b2", max_files=20)

    # 3) Case-colliding member paths rejected
    def _add_case_collision(tf: tarfile.TarFile) -> None:
        for name in ("days/2026-12-18.md", "days/2026-12-18.MD"):
            ti = tarfile.TarInfo(name)
            data = b"# hi\n"
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    with pytest.raises(UsageError, match="case-colliding"):
        unpack_machine_bundle(_tar_bytes(_add_case_collision), tmp_path / "b3")


def test_p1_2_p1_3_p1_4_markdown_digest_pull_guard_and_physical_erasure(tmp_path: Path) -> None:
    """P1-2 tampered .md rejected; P1-3 pull refuses live mirror; P1-4 withdrawal erases disk."""
    mirror = _export_both_lanes(tmp_path, machine="laptop-a")
    cfg = AitopsyConfig()
    srv, ep, store = _start_server(tmp_path / "srv-open", lane="open", lane_token="tok-1")
    try:
        # Valid push first
        push_lane(cfg, mirror, lane="open", endpoint=ep, token="tok-1")
        assert (store.generations_dir / "laptop-a").is_dir()

        # P1-3: pull_lane MUST refuse overwriting the live mirror (no .aitopsy-pull-cache)
        with pytest.raises(UsageError, match="aitopsy-pull-cache"):
            pull_lane(cfg, mirror, lane="open", endpoint=ep, token="tok-1")
        assert (mirror / "open" / "laptop-a" / "telemetry.sqlite").is_file()

        # P1-4: withdrawal MUST physically erase stored generation directories on server
        store.withdraw_machine("laptop-a")
        assert not (store.generations_dir / "laptop-a").exists()

        # P1-2: injecting an extra .md file breaks markdown_digest -> server rejects with 400
        open_dir = mirror / "open" / "laptop-a"
        (open_dir / "days" / "injected-stale.md").write_text("# Fake\n", encoding="utf-8")
        gen = json.loads((open_dir / ".telemetry.manifest.json").read_text())["generation"]
        tampered_bundle, _ = pack_machine_dir(open_dir, expected_lane="open")
        req = urllib.request.Request(
            f"{ep}/v1/machines/laptop-a/generations/{gen}",
            data=tampered_bundle,
            headers={"Authorization": "Bearer tok-1", "Content-Type": "application/gzip"},
            method="PUT",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400

        # P2-3: dot-prefixed staging dirs are invisible to local TranscriptStore
        staging_leak = mirror / "open" / ".staging-laptop-a-abc" / "leak.md"
        staging_leak.parent.mkdir(parents=True, exist_ok=True)
        staging_leak.write_text("# Leak\nDOT_STAGING_LEAK\n", encoding="utf-8")
        ts = TranscriptStore(mirror / "open")
        assert ts.search_transcripts(query="DOT_STAGING_LEAK")["total_matches"] == 0
    finally:
        srv.shutdown()
        srv.server_close()

