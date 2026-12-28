"""Unit, security, privacy, and concurrency tests for opt-in MCP write ingestion."""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.remote.mcp_ingest import MAX_CALL_TEXT_CHARS, MAX_TURNS_PER_CALL
from aitopsy.remote.server import make_remote_server
from aitopsy.remote.store import ServerLaneStore


def _start_server(
    tmp_path: Path,
    *,
    lane: str = "open",
    allow_mcp_ingest: bool = True,
    allow_cf_mcp_ingest: bool = False,
    lane_token: str | None = "lane-secret-tok",
    machine_tokens: dict[str, str] | None = None,
    cf_access: Any = None,
    config: AitopsyConfig | None = None,
):
    store = ServerLaneStore(tmp_path / f"srv-{lane}", lane=lane)
    srv = make_remote_server(
        store,
        "127.0.0.1",
        0,
        lane_token=lane_token,
        machine_tokens=machine_tokens,
        cf_access=cf_access,
        allow_mcp_ingest=allow_mcp_ingest,
        allow_cf_mcp_ingest=allow_cf_mcp_ingest,
        config=config,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return store, srv, f"http://127.0.0.1:{port}"


def _rpc(
    base_url: str,
    payload: dict[str, Any],
    *,
    token: str | None = "lane-secret-tok",
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base_url}/mcp",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_tool(
    base_url: str,
    name: str,
    arguments: dict[str, Any],
    *,
    token: str | None = "lane-secret-tok",
    extra_headers: dict[str, str] | None = None,
) -> tuple[bool, Any]:
    res = _rpc(
        base_url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
        token=token,
        extra_headers=extra_headers,
    )
    assert "result" in res, res
    result = res["result"]
    text = result["content"][0]["text"]
    is_err = bool(result.get("isError"))
    if is_err:
        return True, text
    return False, json.loads(text)


def test_mcp_ingest_disabled_by_default(tmp_path: Path) -> None:
    _store, srv, url = _start_server(tmp_path, allow_mcp_ingest=False)
    try:
        listed = _rpc(url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        assert "log_conversation" not in names

        call_res = _rpc(
            url,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "log_conversation",
                    "arguments": {"source": "grok-bot", "title": "Hi", "summary": "Test"},
                },
            },
        )
        assert call_res["error"]["code"] == -32601
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_end_to_end_and_all_read_tools(tmp_path: Path) -> None:
    store, srv, url = _start_server(tmp_path, allow_mcp_ingest=True)
    try:
        listed = _rpc(url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        assert "log_conversation" in names

        err, out = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "day": "2026-12-20",
                "slug": "quantum-routing",
                "project": "research",
                "model": "grok-4",
                "title": "Quantum routing brainstorming",
                "summary": "Explored photonic mesh interconnects for local inference clusters.",
                "turns": [
                    {"role": "user", "text": "How fast are photonic waveguides for NVLink?"},
                    {
                        "role": "assistant",
                        "text": "Silicon photonics cuts inter-rack latency dramatically.",
                    },
                ],
            },
        )
        assert not err, out
        assert out["action"] == "created"
        assert out["machine"] == "mcp-grok-bot"
        assert out["path"] == "mcp-grok-bot/research/2026-12-20__quantum-routing.md"

        # Immediately visible across list_days, search, read, query_events, summarize, recall
        err, days = _call_tool(url, "list_days", {"machine": "mcp-grok-bot"})
        assert not err
        assert any(d["day"] == "2026-12-20" for d in days["days"])

        err, hits = _call_tool(url, "search_transcripts", {"query": "photonic waveguides"})
        assert not err
        assert hits["total_matches"] == 1
        assert hits["matches"][0]["machine"] == "mcp-grok-bot"

        err, read = _call_tool(url, "read_transcript", {"path": out["path"]})
        assert not err
        assert "Silicon photonics cuts inter-rack latency" in read["content"]

        err, ev = _call_tool(url, "query_events", {"query": "photonic"})
        assert not err
        assert len(ev["events"]) >= 1

        err, summ = _call_tool(url, "summarize_telemetry", {"machine": "mcp-grok-bot"})
        assert not err
        assert summ["conversations_matched"] == 1

        err, rec = _call_tool(
            url, "recall_transcripts", {"query": "photonic waveguides NVLink", "limit": 2}
        )
        assert not err
        assert len(rec["hits"]) == 1
        assert rec["hits"][0]["machine"] == "mcp-grok-bot"

        # Change feed + bundle packing for `aitopsy pull` work cleanly
        feed = store.read_changes(since=0, limit=10, include_text=True)
        assert len(feed["changes"]) == 1
        assert feed["changes"][0]["op"] == "upsert"
        packed = store.pack_committed_generation("mcp-grok-bot", out["generation"])
        assert packed is not None
        assert len(packed[0]) > 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_upsert_and_append_idempotency(tmp_path: Path) -> None:
    _store, srv, url = _start_server(tmp_path, allow_mcp_ingest=True)
    try:
        err, first = _call_tool(
            url,
            "log_conversation",
            {
                "source": "claude-duet",
                "day": "2026-12-20",
                "slug": "daily-thread",
                "project": "strategy",
                "title": "Daily continuous thread",
                "turns": [{"role": "user", "text": "Morning check-in on Q1 goals."}],
            },
        )
        assert not err
        assert first["action"] == "created"
        assert first["turns"] == 1

        # Append without specifying project -> preserves 'strategy' and adds turn
        err, app = _call_tool(
            url,
            "log_conversation",
            {
                "source": "claude-duet",
                "day": "2026-12-20",
                "slug": "daily-thread",
                "title": "Daily continuous thread",
                "mode": "append",
                "turns": [{"role": "assistant", "text": "Afternoon update: shipped milestone 2."}],
            },
        )
        assert not err
        assert app["action"] == "appended"
        assert app["turns"] == 2
        assert app["total_episodes"] == 1
        assert app["path"] == "mcp-claude-duet/strategy/2026-12-20__daily-thread.md"

        err, read = _call_tool(url, "read_transcript", {"path": app["path"]})
        assert not err
        assert "Morning check-in" in read["content"]
        assert "shipped milestone 2" in read["content"]

        # Upsert replaces cleanly
        err, up = _call_tool(
            url,
            "log_conversation",
            {
                "source": "claude-duet",
                "day": "2026-12-20",
                "slug": "daily-thread",
                "project": "strategy",
                "title": "Daily continuous thread (final)",
                "mode": "upsert",
                "summary": "Consolidated evening summary.",
            },
        )
        assert not err
        assert up["action"] == "updated"
        assert up["turns"] == 0
        assert up["total_episodes"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_open_lane_privacy_and_secret_scrubbing(tmp_path: Path) -> None:
    cfg = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=["acme"]))
    _store, srv, url = _start_server(tmp_path, lane="open", allow_mcp_ingest=True, config=cfg)
    try:
        # 1. Restricted term in turn text -> REFUSED
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "openai-dots",
                "title": "Client call",
                "turns": [{"role": "user", "text": "Reviewed acme merger roadmap today."}],
            },
        )
        assert err and "restricted" in msg.lower()

        # 2. Restricted path -> REFUSED
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "openai-dots",
                "title": "Repo check",
                "turns": [{"role": "user", "text": "Edited /home/user/clients/acme/app.py"}],
            },
        )
        assert err and "restricted" in msg.lower()

        # 3. Explicit /private command -> REFUSED
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "openai-dots",
                "title": "Personal note",
                "turns": [{"role": "user", "text": "/private keep this off public lane"}],
            },
        )
        assert err and "/private" in msg

        # 4. Reserved project/slug -> REFUSED
        for bad_proj in ("hidden", "private", "days"):
            err, _ = _call_tool(
                url,
                "log_conversation",
                {"source": "openai-dots", "title": "Ok", "project": bad_proj, "summary": "Hi"},
            )
            assert err

        # 5. Secret inside allowed text -> scrubbed cleanly (never stored raw)
        fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        err, out = _call_tool(
            url,
            "log_conversation",
            {
                "source": "openai-dots",
                "day": "2026-12-20",
                "slug": "token-test",
                "title": "Token check",
                "turns": [{"role": "user", "text": f"Rotated key {fake_gh} successfully."}],
            },
        )
        assert not err, out
        err, read = _call_tool(url, "read_transcript", {"path": out["path"]})
        assert not err
        assert fake_gh not in read["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_machine_token_scoping_and_cf_access(tmp_path: Path) -> None:
    class _FakeCf:
        class cfg:
            hostname = ""

        def verify(self, token: str) -> dict[str, Any] | None:
            return {"sub": "user@example.com"} if token == "valid-cf-jwt" else None

    _store, srv, url = _start_server(
        tmp_path,
        lane="open",
        allow_mcp_ingest=True,
        allow_cf_mcp_ingest=False,
        lane_token=None,
        machine_tokens={"mcp-grok-bot": "grok-only-tok"},
        cf_access=_FakeCf(),
    )
    try:
        # Scoped machine token CAN write to its own virtual machine
        err, out = _call_tool(
            url,
            "log_conversation",
            {"source": "grok-bot", "title": "Allowed", "summary": "Scoped write."},
            token="grok-only-tok",
        )
        assert not err, out

        # Scoped machine token CANNOT write to another bot's namespace
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "claude-duet", "title": "Spoof", "summary": "Should fail."},
            token="grok-only-tok",
        )
        assert err and "not authorized" in msg.lower()

        # P1-1: CF Access JWT is read-only when allow_cf_mcp_ingest=False
        err, days = _call_tool(
            url,
            "list_days",
            {},
            token=None,
            extra_headers={"Cf-Access-Jwt-Assertion": "valid-cf-jwt"},
        )
        assert not err, days
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "meta-muse", "title": "CF write denied", "summary": "Should fail."},
            token=None,
            extra_headers={"Cf-Access-Jwt-Assertion": "valid-cf-jwt"},
        )
        assert err and "unauthorized" in msg.lower()
    finally:
        srv.shutdown()
        srv.server_close()

    # With explicit allow_cf_mcp_ingest=True on open lane, verified CF JWT CAN write
    _store2, srv2, url2 = _start_server(
        tmp_path / "cf-enabled",
        lane="open",
        allow_mcp_ingest=True,
        allow_cf_mcp_ingest=True,
        lane_token=None,
        cf_access=_FakeCf(),
    )
    try:
        err, out2 = _call_tool(
            url2,
            "log_conversation",
            {"source": "meta-muse", "title": "CF OAuth write", "summary": "From cloud agent."},
            token=None,
            extra_headers={"Cf-Access-Jwt-Assertion": "valid-cf-jwt"},
        )
        assert not err, out2
        assert out2["machine"] == "mcp-meta-muse"
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_mcp_ingest_bounds_and_concurrency(tmp_path: Path) -> None:
    _store, srv, url = _start_server(tmp_path, allow_mcp_ingest=True)
    try:
        # Oversized text rejected
        err, _ = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "title": "Big",
                "turns": [{"role": "user", "text": "x" * (MAX_CALL_TEXT_CHARS + 10)}],
            },
        )
        assert err

        # Too many turns rejected
        err, _ = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "title": "Many",
                "turns": [{"role": "user", "text": "hi"} for _ in range(MAX_TURNS_PER_CALL + 1)],
            },
        )
        assert err

        # Invalid date rejected
        err, _ = _call_tool(
            url,
            "log_conversation",
            {"source": "grok-bot", "day": "2026-02-30", "title": "Bad date", "summary": "Nope"},
        )
        assert err

        # Concurrent writes to same virtual machine preserve all episodes
        def _worker(idx: int) -> tuple[bool, Any]:
            return _call_tool(
                url,
                "log_conversation",
                {
                    "source": "grok-bot",
                    "day": "2026-12-20",
                    "slug": f"ep-{idx}",
                    "title": f"Concurrent episode {idx}",
                    "summary": f"Summary for concurrent episode {idx}",
                },
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(8)))
        assert all(not e for e, _ in results), results

        err, summ = _call_tool(url, "summarize_telemetry", {"machine": "mcp-grok-bot"})
        assert not err
        assert summ["conversations_matched"] == 8
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_refuses_clobbering_cli_pushed_machine(tmp_path: Path) -> None:
    store, srv, url = _start_server(tmp_path, allow_mcp_ingest=True)
    try:
        # First ingest via MCP so state file exists, then replace pointer with a CLI-owned one
        err, _ = _call_tool(
            url,
            "log_conversation",
            {"source": "grok-bot", "title": "Initial", "summary": "Created by MCP"},
        )
        assert not err
        assert store.mcp_state_path("mcp-grok-bot").is_file()

        ptr = {
            "machine": "mcp-grok-bot",
            "lane": "open",
            "generation": "a" * 64,
            "status": "active",
            "epoch": 2,
            "updated_at": "2026-12-20T00:00:00Z",
            "bundle_sha256": "b" * 64,
        }
        (store.pointers_dir / "mcp-grok-bot.json").write_text(json.dumps(ptr), encoding="utf-8")
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "grok-bot", "title": "Attempt clobber", "summary": "Should fail"},
        )
        assert err and "cli push" in msg.lower()
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_p0_slug_secrets_and_withdraw_erasure(tmp_path: Path) -> None:
    cfg = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=["zorblax"]))
    store, srv, url = _start_server(tmp_path, lane="open", allow_mcp_ingest=True, config=cfg)
    try:
        # P0-1a: Auto-slug derived from screened title (never leaks AWS key or personal email)
        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        fake_mail = "alice.smith" + "@" + "gmail.com"
        err, out = _call_tool(
            url,
            "log_conversation",
            {
                "source": "bot",
                "day": "2026-12-21",
                "title": f"key {fake_aws} mail {fake_mail}",
                "summary": "Safe note.",
            },
        )
        assert not err, out
        assert fake_aws.lower() not in out["path"].lower()
        assert "alice" not in out["path"].lower()
        assert fake_aws.lower() not in out["conv_id"].lower()

        # P0-1b: Explicit slug carrying secret token -> REFUSED
        fake_slug_tok = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "bot",
                "slug": fake_slug_tok,
                "title": "Normal title",
                "summary": "Safe",
            },
        )
        assert err and "secrets or pii" in msg.lower()

        # P0-1c: Uppercase/lowercased AWS key in slug/source/project + email in project -> REFUSED
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "bot", "slug": fake_aws, "title": "Normal", "summary": "Safe"},
        )
        assert err and "secrets or pii" in msg.lower()
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": fake_aws.lower(), "title": "Normal", "summary": "Safe"},
        )
        assert err and "secrets or pii" in msg.lower()
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "bot", "project": fake_aws, "title": "Normal", "summary": "Safe"},
        )
        assert err and "secrets or pii" in msg.lower()
        err, msg = _call_tool(
            url,
            "log_conversation",
            {"source": "bot", "project": fake_mail, "title": "Normal", "summary": "Safe"},
        )
        assert err and "secrets or pii" in msg.lower()

        # P0-2: withdraw_machine erases mcp_state and next write does NOT resurrect withdrawn data
        err, leak = _call_tool(
            url,
            "log_conversation",
            {
                "source": "wd",
                "day": "2026-12-21",
                "slug": "leaked-thing",
                "title": "Leaked thing",
                "summary": "oopsleak canary text",
            },
        )
        assert not err, leak
        assert store.mcp_state_path("mcp-wd").is_file()

        store.withdraw_machine("mcp-wd")
        assert not store.mcp_state_path("mcp-wd").exists()

        err, fresh = _call_tool(
            url,
            "log_conversation",
            {
                "source": "wd",
                "day": "2026-12-21",
                "slug": "clean-new",
                "title": "Clean new",
                "summary": "Fresh start.",
            },
        )
        assert not err, fresh
        assert fresh["total_episodes"] == 1
        err, hits = _call_tool(url, "search_transcripts", {"query": "oopsleak"})
        assert not err
        assert hits["total_matches"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_ingest_p1_p2_hardening(tmp_path: Path) -> None:
    cfg = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=["zorblax"]))
    store, srv, url = _start_server(tmp_path, lane="open", allow_mcp_ingest=True, config=cfg)
    try:
        # P2-1: Normal absolute paths allowed on open lane
        err, ok_path = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "day": "2026-12-21",
                "slug": "normal-path",
                "title": "Check python path",
                "turns": [{"role": "user", "text": "Inspect /usr/lib/python3/foo.py please"}],
            },
        )
        assert not err, ok_path

        # P2-2: XML <command-name>/private</command-name> marker refused
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "title": "Hidden tag",
                "turns": [{"role": "user", "text": "<command-name>/private</command-name> secret"}],
            },
        )
        assert err and "/private" in msg

        # P2-3: Zero-width character and combining-accent bypasses refused
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "title": "ZWSP test",
                "turns": [{"role": "user", "text": "Discussed zor\u200bblax architecture."}],
            },
        )
        assert err and "restricted" in msg.lower()
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "title": "Combining accent test",
                "turns": [{"role": "user", "text": "Discussed zor\u0301blax architecture."}],
            },
        )
        assert err and "restricted" in msg.lower()

        # P2-4 & P2-5: Frontmatter/model injection refused + Markdown link injection escaped
        err, _ = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "model": "m\u2028conv_id: evil",
                "title": "Model inject",
                "summary": "x",
            },
        )
        assert err
        err, link_out = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "day": "2026-12-21",
                "slug": "md-link",
                "title": "x](javascript:alert(1)) [y",
                "summary": "Safe",
            },
        )
        assert not err, link_out
        err, day_read = _call_tool(url, "read_transcript", {"path": link_out["day_path"]})
        assert not err
        assert "](javascript:alert(1))" not in day_read["content"]

        # P1-4: Batch with 2 log_conversation calls allows 1st, rejects 2nd
        batch = _rpc(
            url,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "log_conversation",
                        "arguments": {
                            "source": "grok-bot",
                            "day": "2026-12-21",
                            "slug": "b1",
                            "title": "Batch 1",
                            "summary": "First",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "log_conversation",
                        "arguments": {
                            "source": "grok-bot",
                            "day": "2026-12-21",
                            "slug": "b2",
                            "title": "Batch 2",
                            "summary": "Second",
                        },
                    },
                },
            ],
        )
        assert isinstance(batch, list) and len(batch) == 2
        assert batch[0]["result"]["isError"] is False
        assert batch[1]["result"]["isError"] is True
        assert "at most one" in batch[1]["result"]["content"][0]["text"].lower()

        # P1-3: Generation drift in mcp_state refused rather than silently dropping data
        sp = store.mcp_state_path("mcp-grok-bot")
        st = json.loads(sp.read_text(encoding="utf-8"))
        st["generation"] = "0" * 64
        sp.write_text(json.dumps(st), encoding="utf-8")
        err, msg = _call_tool(
            url,
            "log_conversation",
            {
                "source": "grok-bot",
                "day": "2026-12-21",
                "slug": "b3",
                "title": "Drift",
                "summary": "x",
            },
        )
        assert err and "mismatch" in msg.lower()
    finally:
        srv.shutdown()
        srv.server_close()
