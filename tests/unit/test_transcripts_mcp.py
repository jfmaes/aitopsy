"""Unit tests for the read-only Transcript MCP server + Cloudflare Access RS256 JWT."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from aitopsy.cf_access import _SHA256_DER_PREFIX, CfAccessConfig, CfAccessVerifier
from aitopsy.errors import UsageError
from aitopsy.transcripts_mcp import (
    TranscriptStore,
    handle_rpc,
    make_http_server,
    serve_stdio,
)

# Small deterministic test-only RSA-1024 pair (p, q primes; NEVER used outside unit tests)
_P = (
    0xD3B7F6A5E91C42A9B1E748D5F2369A1B3C5D7E8F90A1B2C3D4E5F60718293A4B
    * (1 << 256)
    + 0x1A2B3C4D5E6F708192A3B4C5D6E7F809102132435465768798A9BACBDCEDFE07
)


def _next_prime(n: int) -> int:
    n |= 1
    while True:
        if _is_probable_prime(n):
            return n
        n += 2


def _is_probable_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _make_test_rsa() -> tuple[int, int, int, dict[str, str]]:
    p = _next_prime((1 << 511) + 1234567)
    q = _next_prime((1 << 511) + 7654321)
    n = p * q
    e = 65537
    d = pow(e, -1, (p - 1) * (q - 1))
    n_bytes = n.to_bytes((n.bit_length() + 7) // 8, "big")
    e_bytes = e.to_bytes((e.bit_length() + 7) // 8, "big")
    jwk = {"kty": "RSA", "kid": "test-kid-1", "n": _b64u(n_bytes), "e": _b64u(e_bytes)}
    return n, e, d, jwk


def _sign_rs256(header: dict[str, object], payload: dict[str, object], n: int, d: int) -> str:
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    k = (n.bit_length() + 7) // 8
    t = _SHA256_DER_PREFIX + hashlib.sha256(signing_input).digest()
    em = b"\x00\x01" + (b"\xff" * (k - len(t) - 3)) + b"\x00" + t
    sig = pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")
    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


def _seed_open_lane(root: Path) -> None:
    day_file = root / "host-a" / "days" / "2026-12-14.md"
    day_file.parent.mkdir(parents=True)
    day_file.write_text(
        "# 2026-12-14\n\n"
        "| 10:00 | demo | claude_code | 2 | [Hello](../2026/12/2026-12-14_demo_1.md) |\n",
        encoding="utf-8",
    )
    conv = root / "host-a" / "2026" / "12" / "2026-12-14_demo_1.md"
    conv.parent.mkdir(parents=True)
    conv.write_text(
        "---\n"
        "conversation: conv-1\n"
        "harness: claude_code\n"
        "project: demo-proj\n"
        "workspace: /work/demo-proj\n"
        "machine: host-a\n"
        "first_activity: 2026-12-14T10:00+00:00\n"
        "last_activity: 2026-12-14T10:15+00:00\n"
        "time_zone: UTC\n"
        "days: [2026-12-14]\n"
        "turns: 1 You, 1 Assistant\n"
        "---\n\n"
        "# Fix the Cloudflare tunnel\n\n"
        "## You · 10:00\n\n"
        "How do I expose the MCP over Cloudflare Tunnel?\n\n"
        "## Assistant · 10:01\n\n"
        "Use Cloudflare Zero Trust Access.\n",
        encoding="utf-8",
    )


def test_list_days_search_and_read_transcript(tmp_path: Path) -> None:
    open_dir = tmp_path / "open"
    _seed_open_lane(open_dir)
    store = TranscriptStore(open_dir)

    days = store.list_days()
    assert days["total"] == 1
    assert days["days"][0]["day"] == "2026-12-14"

    res = store.search_transcripts(query="Cloudflare Zero Trust")
    assert res["total_matches"] == 1
    hit = res["matches"][0]
    page = store.read_transcript(path=hit["path"], start_line=15, num_lines=6)
    assert "Cloudflare Tunnel" in page["content"]


def test_path_traversal_symlink_and_hidden_root_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_dir = tmp_path / "open"
    _seed_open_lane(open_dir)
    secret = tmp_path / "secret.md"
    secret.write_text("TOP SECRET", encoding="utf-8")
    link = open_dir / "host-a" / "escape.md"
    symlink_created = False
    try:
        link.symlink_to(secret)
        symlink_created = True
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        link.write_text("placeholder", encoding="utf-8")
        real_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda p: True if p == link else real_is_symlink(p),
        )
    store = TranscriptStore(open_dir)

    with pytest.raises(UsageError):
        store.read_transcript(path="../secret.md")
    with pytest.raises(UsageError):
        store.read_transcript(path="host-a/escape.md")
    if symlink_created:
        assert all("escape.md" not in str(p) for p in store._iter_md())
    hidden_dir = tmp_path / "hidden"
    hidden_dir.mkdir()
    with pytest.raises(UsageError):
        TranscriptStore(hidden_dir)


def test_http_cloudflare_access_jwt_verification(tmp_path: Path) -> None:
    open_dir = tmp_path / "open"
    _seed_open_lane(open_dir)
    store = TranscriptStore(open_dir)

    with pytest.raises(UsageError):
        make_http_server(store, "127.0.0.1", 0, cf_access=None)

    n, _e, d, jwk = _make_test_rsa()
    cfg = CfAccessConfig(
        team_domain="https://demo-team.cloudflareaccess.com",
        audience="aud-tag-123",
        email="owner@example.test",
        hostname="aitopsy.example.test",
    )
    verifier = CfAccessVerifier(cfg, static_jwks=[jwk])
    srv = make_http_server(store, "127.0.0.1", 0, cf_access=verifier)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
        now = int(time.time())
        hdr = {"alg": "RS256", "kid": "test-kid-1", "typ": "JWT"}
        good_payload = {
            "iss": "https://demo-team.cloudflareaccess.com",
            "aud": ["aud-tag-123"],
            "exp": now + 300,
            "nbf": now - 10,
            "type": "app",
            "email": "owner@example.test",
        }
        good_jwt = _sign_rs256(hdr, good_payload, n, d)
        wrong_email_jwt = _sign_rs256(hdr, {**good_payload, "email": "other@example.test"}, n, d)
        wrong_aud_jwt = _sign_rs256(hdr, {**good_payload, "aud": ["other-aud"]}, n, d)
        expired_jwt = _sign_rs256(hdr, {**good_payload, "exp": now - 120}, n, d)

        # Missing / invalid JWTs -> 401
        for bad_hdrs in (
            {"Content-Type": "application/json"},
            {"Cf-Access-Jwt-Assertion": wrong_email_jwt, "Content-Type": "application/json"},
            {"Cf-Access-Jwt-Assertion": wrong_aud_jwt, "Content-Type": "application/json"},
            {"Cf-Access-Jwt-Assertion": expired_jwt, "Content-Type": "application/json"},
            {"Cf-Access-Jwt-Assertion": good_jwt[:-2] + "AA", "Content-Type": "application/json"},
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(
                    urllib.request.Request(url, data=body, headers=bad_hdrs, method="POST")
                )
            assert exc.value.code == 401

        # Evil Origin -> 403
        with pytest.raises(urllib.error.HTTPError) as exc_orig:
            urllib.request.urlopen(
                urllib.request.Request(
                    url,
                    data=body,
                    headers={
                        "Cf-Access-Jwt-Assertion": good_jwt,
                        "Origin": "https://evil.example",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
            )
        assert exc_orig.value.code == 403

        # Valid RS256 CF Access JWT -> 200
        with urllib.request.urlopen(
            urllib.request.Request(
                url,
                data=body,
                headers={"Cf-Access-Jwt-Assertion": good_jwt, "Content-Type": "application/json"},
                method="POST",
            )
        ) as r:
            assert r.status == 200
            names = [tool["name"] for tool in json.loads(r.read().decode())["result"]["tools"]]
        assert names == [
            "list_days",
            "search_transcripts",
            "read_transcript",
            "query_events",
            "summarize_telemetry",
            "recall_transcripts",
            "recall_evidence",
        ]
    finally:
        srv.shutdown()
        srv.server_close()


def test_stdio_transport_initialize_and_call(tmp_path: Path) -> None:
    open_dir = tmp_path / "open"
    _seed_open_lane(open_dir)
    store = TranscriptStore(open_dir)
    call_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "list_days", "arguments": {}},
    }
    inp = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        + json.dumps(call_req) + "\n"
    )
    out = io.StringIO()
    assert serve_stdio(store, inp=inp, out=out) == 0
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["name"] == "aitopsy-transcripts"
    assert handle_rpc(store, {"jsonrpc": "2.0", "id": 3, "method": "ping"}) == {
        "jsonrpc": "2.0", "id": 3, "result": {}
    }


def test_macos_private_var_temp_prefix_and_lane_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.transcripts_mcp import _lane_check_parts

    # Simulated macOS /private/var/folders/... path permits open/ but refuses hidden/ and private/
    assert _lane_check_parts(Path("/private/var/folders/ab/cd/T/out/open")) == (
        "var", "folders", "ab", "cd", "T", "out", "open",
    )
    assert "hidden" in _lane_check_parts(Path("/private/var/folders/ab/cd/T/out/hidden"))
    assert "private" in _lane_check_parts(Path("/private/var/folders/ab/cd/T/out/private"))
    # Real OS temporary directory permits open/ and rejects hidden/ + private/
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    ok = tmp_path / "open"
    ok.mkdir()
    assert TranscriptStore(ok).root == ok.resolve()
    for bad_name in ("hidden", "private"):
        bad = tmp_path / bad_name
        bad.mkdir()
        with pytest.raises(UsageError, match="refusing to serve"):
            TranscriptStore(bad)


def test_batch_notifications_windows_paths_stdio_utf8_and_cf_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_dir = tmp_path / "open"
    _seed_open_lane(open_dir)
    # Add a Unicode file to verify binary UTF-8 LF stdio framing (Windows CP1252 regression)
    uni_file = open_dir / "BOX-A" / "2026" / "12" / "2026-12-10_alpha_unicode.md"
    uni_file.parent.mkdir(parents=True, exist_ok=True)
    uni_file.write_text(
        "---\nconversation: u1\nharness: codex\nproject: alpha\nmachine: BOX-A\n"
        "first_activity: 2026-12-10T10:00+00:00\nlast_activity: 2026-12-10T10:05+00:00\n"
        "days: [2026-12-10]\n---\n\n# Café — naïve Ωテスト\n\n## You\n\nCafé — naïve Ωテスト\n",
        encoding="utf-8",
    )
    store = TranscriptStore(open_dir)

    # JSON-RPC 2.0 batch (two pings + unrecognized notification)
    batch = [
        {"jsonrpc": "2.0", "id": 10, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}},
        {"jsonrpc": "2.0", "method": "custom/unrecognized_notice"},
        {"jsonrpc": "2.0", "id": 11, "method": "ping"},
    ]
    reply = handle_rpc(store, batch)
    assert reply == [
        {"jsonrpc": "2.0", "id": 10, "result": {}},
        {"jsonrpc": "2.0", "id": 11, "result": {}},
    ]
    # Pure notification batch returns None (HTTP 202 no body)
    assert handle_rpc(store, [{"jsonrpc": "2.0", "method": "custom/notice"}]) is None
    # Empty batch & non-dict params errors
    empty_err = handle_rpc(store, [])
    assert isinstance(empty_err, dict) and empty_err["error"]["code"] == -32600
    param_err = handle_rpc(store, {"jsonrpc": "2.0", "id": 12, "method": "ping", "params": [1]})
    assert isinstance(param_err, dict) and param_err["error"]["code"] == -32602

    # Windows drive-letter paths & boolean integer confusion rejected
    for win_bad in ("C:secret.md", "C:\\secret.md", "D:/open/file.md"):
        res = handle_rpc(store, {
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": {"name": "read_transcript", "arguments": {"path": win_bad}},
        })
        assert isinstance(res, dict) and res["result"]["isError"] is True
    bool_res = handle_rpc(store, {
        "jsonrpc": "2.0", "id": 14, "method": "tools/call",
        "params": {"name": "list_days", "arguments": {"limit": True}},
    })
    assert isinstance(bool_res, dict) and bool_res["result"]["isError"] is True

    # Binary sys.stdin / sys.stdout wrapper uses UTF-8 + LF even if TextIOWrapper default is cp1252
    req_bytes = (
        json.dumps({
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {"name": "search_transcripts", "arguments": {"query": "Café"}},
        }) + "\r\n"
    ).encode("utf-8")
    in_buf = io.BytesIO(req_bytes)
    out_buf = io.BytesIO()
    fake_in = io.TextIOWrapper(in_buf, encoding="cp1252")
    fake_out = io.TextIOWrapper(out_buf, encoding="cp1252", newline="\r\n")
    monkeypatch.setattr("sys.stdin", fake_in)
    monkeypatch.setattr("sys.stdout", fake_out)
    assert serve_stdio(store) == 0
    raw_out = out_buf.getvalue()
    assert b"\r\n" not in raw_out and raw_out.endswith(b"\n")
    parsed_out = json.loads(raw_out.decode("utf-8"))
    assert "Café" in parsed_out["result"]["content"][0]["text"]

    # CfAccessVerifier rejects bool exp/nbf and rate-limits unknown-kid refreshes
    n, _e, d, jwk = _make_test_rsa()
    cfg = CfAccessConfig(
        team_domain="https://demo-team.cloudflareaccess.com",
        audience="aud-tag-123",
        email="owner@example.test",
    )
    static_v = CfAccessVerifier(cfg, static_jwks=[jwk])
    bool_exp_jwt = _sign_rs256(
        {"alg": "RS256", "kid": "test-kid-1"},
        {
            "iss": "https://demo-team.cloudflareaccess.com",
            "aud": "aud-tag-123",
            "exp": True,
            "type": "app",
            "email": "owner@example.test",
        },
        n,
        d,
    )
    assert static_v.verify(bool_exp_jwt, now=100.0) is None

    calls = 0

    def fake_refresh(now: float) -> None:
        nonlocal calls
        calls += 1
        live_v._index_keys([jwk])
        live_v._fetched_at = now

    live_v = CfAccessVerifier(cfg)
    monkeypatch.setattr(live_v, "_refresh_jwks", fake_refresh)
    bad_kid_jwt = _sign_rs256(
        {"alg": "RS256", "kid": "unknown-kid"},
        {
            "iss": "https://demo-team.cloudflareaccess.com",
            "aud": "aud-tag-123",
            "exp": 500,
            "type": "app",
            "email": "owner@example.test",
        },
        n,
        d,
    )
    assert live_v.verify(bad_kid_jwt, now=100.0) is None
    assert live_v.verify(bad_kid_jwt, now=105.0) is None
    assert calls == 1  # second unknown-kid within 30s cooldown does not amplify JWKS fetches

    # Oversized (> MAX_RESPONSE_BYTES) HTTP batch preserves every individual request id,
    # and falls back to a bounded id=None error when huge IDs themselves exceed MAX_RESPONSE_BYTES
    monkeypatch.setattr("aitopsy.transcripts_mcp.MAX_RESPONSE_BYTES", 300)
    srv = make_http_server(
        store, "127.0.0.1", 0, cf_access=None, allow_unauthenticated_loopback=True
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        batch_req = json.dumps([
            {"jsonrpc": "2.0", "id": 101, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 102, "method": "tools/list"},
        ]).encode("utf-8")
        with urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=batch_req,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        ) as resp:
            raw_small = resp.read()
            err_items = json.loads(raw_small.decode("utf-8"))
        assert len(raw_small) <= 300
        assert isinstance(err_items, list) and [i["id"] for i in err_items] == [101, 102]
        assert all(i["error"]["code"] == -32000 for i in err_items)

        monkeypatch.setattr("aitopsy.transcripts_mcp.MAX_RESPONSE_BYTES", 262_144)
        huge_id_batch = json.dumps([
            {"jsonrpc": "2.0", "id": f"req-{idx}-" + ("x" * 8200), "method": "ping"}
            for idx in range(32)
        ]).encode("utf-8")
        with urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=huge_id_batch,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        ) as resp2:
            raw_huge = resp2.read()
            fallback_err = json.loads(raw_huge.decode("utf-8"))
        assert len(raw_huge) <= 262_144
        assert fallback_err["id"] is None and fallback_err["error"]["code"] == -32000
    finally:
        srv.shutdown()
        srv.server_close()
