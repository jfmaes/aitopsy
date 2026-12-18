"""Wave 9: newline-delimited JSON-RPC 2.0 / MCP 2025-06-18 wire behaviour."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import config_from_mapping
from aitopsy.domain.policy import PrivacyLane
from aitopsy.mcp import server as srv
from aitopsy.mcp import tools
from aitopsy.mcp.scope import Binding
from aitopsy.paths import AppPaths

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}}


def _ctx(tmp_path: Path, *, lane: PrivacyLane = PrivacyLane.LOCAL_ONLY,
         egress: bool = False) -> tools.ToolContext:
    cfg = config_from_mapping({"privacy": {"allow_cloud_egress": egress}})
    paths = AppPaths(tmp_path / "state", tmp_path / "config.toml", tmp_path / "cache")
    return tools.ToolContext(Binding("demo-0000abcd", lane), paths, cfg)


def _raw(ctx: tools.ToolContext, data: bytes) -> tuple[int, list[bytes]]:
    out = io.BytesIO()
    code = srv.serve(ctx.binding, ctx.paths, ctx.config, stdin=io.BytesIO(data), stdout=out,
                     stderr=io.StringIO(), context=ctx)
    return code, out.getvalue().splitlines()


def _run(ctx: tools.ToolContext, *frames: Any) -> list[dict[str, Any]]:
    data = b"".join((f if isinstance(f, bytes) else json.dumps(f).encode()) + b"\n"
                    for f in frames)
    code, lines = _raw(ctx, data)
    assert code == 0
    for line in lines:
        assert b"\n" not in line and line == line.strip()
    return [json.loads(line) for line in lines]


def _call(i: int, name: str, args: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
            "params": {"name": name, "arguments": args}}


def test_initialize_handshake_and_tools_list(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    pre, init, ping, listed = _run(
        ctx, {"jsonrpc": "2.0", "id": 0, "method": "tools/list"}, INIT,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": "p", "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert pre["error"]["code"] == srv.INVALID_REQUEST
    res = init["result"]
    assert res["protocolVersion"] == "2025-06-18"
    assert res["capabilities"] == {"tools": {"listChanged": False}}
    assert res["serverInfo"]["name"] == "aitopsy"
    assert ping == {"jsonrpc": "2.0", "id": "p", "result": {}}
    names = [t["name"] for t in listed["result"]["tools"]]
    assert names == ["aitopsy_open_span", "aitopsy_repo_briefing",
                     "aitopsy_record_feedback", "aitopsy_search_local"]
    for tool in listed["result"]["tools"]:
        assert tool["inputSchema"]["additionalProperties"] is False


def test_tool_call_requires_initialize(tmp_path: Path) -> None:
    (resp,) = _run(_ctx(tmp_path), _call(1, "aitopsy_repo_briefing", {}))
    assert resp["error"]["code"] == srv.INVALID_REQUEST


@pytest.mark.parametrize(("frame", "code"), [
    (b"{not json", srv.PARSE_ERROR),
    (b'{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}', srv.PARSE_ERROR),
    (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}', srv.PARSE_ERROR),
    (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":1e999}}', srv.PARSE_ERROR),
    (b'\xff\xfe{}', srv.PARSE_ERROR),
    (b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]', srv.INVALID_REQUEST),
    (b'{"jsonrpc":"1.0","id":1,"method":"ping"}', srv.INVALID_REQUEST),
    (b'{"jsonrpc":"2.0","id":true,"method":"ping"}', srv.INVALID_REQUEST),
    (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', srv.INVALID_REQUEST),
    (b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}', srv.INVALID_REQUEST),
    (b'{"jsonrpc":"2.0","id":1,"method":"nope"}', srv.METHOD_NOT_FOUND),
    (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":[1]}', srv.INVALID_PARAMS),
    (b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}', srv.INVALID_PARAMS),
])
def test_protocol_errors(tmp_path: Path, frame: bytes, code: int) -> None:
    (resp,) = _run(_ctx(tmp_path), frame)
    assert resp["error"]["code"] == code and "result" not in resp


def test_notifications_get_no_response_and_eof_exits_zero(tmp_path: Path) -> None:
    out = _run(_ctx(tmp_path), {"jsonrpc": "2.0", "method": "notifications/initialized"},
               {"jsonrpc": "2.0", "method": "notifications/whatever", "params": {}},
               {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "x"}}, b"")
    assert out == []
    assert _raw(_ctx(tmp_path), b"") == (0, [])


class _Spy(io.BytesIO):
    largest = 0

    def readline(self, size: int | None = -1) -> bytes:  # type: ignore[override]
        line = super().readline(size)
        _Spy.largest = max(_Spy.largest, len(line))
        return line


def test_oversized_frame_is_discarded_without_buffering(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    big = b'{"jsonrpc":"2.0","id":9,"method":"ping","params":{"pad":"' + b"a" * 300_000 + b'"}}'
    data = big + b"\n" + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}).encode()
    out = io.BytesIO()
    spy = _Spy(data + b"\n")
    assert srv.serve(ctx.binding, ctx.paths, ctx.config, stdin=spy, stdout=out,
                     stderr=io.StringIO(), context=ctx) == 0
    first, second = (json.loads(x) for x in out.getvalue().splitlines())
    assert first["error"]["code"] == srv.INVALID_REQUEST and first["id"] is None
    assert second == {"jsonrpc": "2.0", "id": 3, "result": {}}
    assert _Spy.largest <= srv.MAX_FRAME + 1


@pytest.mark.parametrize(("name", "args"), [
    ("aitopsy_open_span", {}),
    ("aitopsy_open_span", {"span_ref": "a:0-0#0-1@00000000", "context_turns": True}),
    ("aitopsy_open_span", {"span_ref": "a:0-0#0-1@00000000", "context_turns": 11}),
    ("aitopsy_open_span", {"span_ref": "x" * 513}),
    ("aitopsy_search_local", {"query": ""}),
    ("aitopsy_search_local", {"query": "q" * 257}),
    ("aitopsy_search_local", {"query": "q", "limit": 0}),
    ("aitopsy_search_local", {"query": "q", "limit": 26}),
    ("aitopsy_search_local", {"query": "q", "limit": 2.0}),
    ("aitopsy_search_local", {"query": "q", "extra": 1}),
    ("aitopsy_record_feedback", {"target_id": "t", "verdict": "meh"}),
    ("aitopsy_record_feedback", {"target_id": "t", "verdict": "stale", "note": "n" * 513}),
    ("aitopsy_repo_briefing", {"x": 1}),
    ("aitopsy_repo_briefing", []),
    ("aitopsy_unknown", {}),
])
def test_invalid_arguments_are_32602_without_echo(tmp_path: Path, name: str, args: Any) -> None:
    _init, resp = _run(_ctx(tmp_path), INIT, _call(2, name, args))
    assert resp["error"]["code"] == srv.INVALID_PARAMS
    assert "qqqq" not in json.dumps(resp) and "xxxx" not in json.dumps(resp)


def test_domain_failure_is_one_opaque_code(tmp_path: Path) -> None:
    _init, resp = _run(_ctx(tmp_path), INIT,
                       _call(2, "aitopsy_open_span", {"span_ref": "c1:0-0#0-3@deadbeef"}))
    res = resp["result"]
    assert res["isError"] is True
    assert res["structuredContent"] == {"error": {"code": "unavailable"}}
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    assert str(tmp_path) not in json.dumps(resp)


def test_success_is_structured_sanitized_and_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "ghp_" + "Q" * 36
    payload: dict[str, Any] = {"note": f"use {token} now"}
    monkeypatch.setattr(tools, "_dispatch",
                        lambda name, args, ctx: (payload, PrivacyLane.LOCAL_ONLY))
    _init, ok = _run(_ctx(tmp_path), INIT, _call(2, "aitopsy_repo_briefing", {}))
    res = ok["result"]
    assert "isError" not in res and token not in json.dumps(res)
    assert res["content"] == [{"type": "text", "text": json.dumps(
        res["structuredContent"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)}]
    payload["note"] = "z" * (70 * 1024)
    _init, big = _run(_ctx(tmp_path), INIT, _call(2, "aitopsy_repo_briefing", {}))
    assert big["result"]["isError"] is True


def test_search_can_fit_a_full_page_without_duplicating_the_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = "[original excerpt ref] Original words.\n[review aid] Interpretation."
    rows = [{"view": view, "authority": "chat_extract", "status": "current",
             "span_ref": f"ref-{i}", "snippet": view, "title": "a" * 1200}
            for i in range(25)]
    page = {"count": len(rows), "results": rows, "next_offset": 50}
    monkeypatch.setattr(tools, "_dispatch", lambda *args: (page, PrivacyLane.LOCAL_ONLY))
    call = _call(2, "aitopsy_search_local", {"query": "words", "limit": 25, "offset": 25})
    _, ok = _run(_ctx(tmp_path), INIT, call)
    assert len(srv.encode(ok)) <= srv.MAX_RESPONSE
    result = ok["result"]
    assert result["structuredContent"] == page
    compact = json.loads(result["content"][0]["text"])
    assert compact["next_offset"] == 50
    assert [r["view"] for r in compact["results"]] == [view] * 25
    assert [r["span_ref"] for r in compact["results"]] == [r["span_ref"] for r in rows]
    rows[0]["view"] = "x" * srv.MAX_RESPONSE
    _, too_big = _run(_ctx(tmp_path), INIT, call)
    assert too_big["result"]["isError"]


def test_lane_and_cloud_egress_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_dispatch", lambda n, a, c: ({"x": 1}, PrivacyLane.PRIVATE))
    _i, private = _run(_ctx(tmp_path), INIT, _call(2, "aitopsy_repo_briefing", {}))
    assert private["result"]["isError"] is True  # private data never reaches local_only
    monkeypatch.setattr(tools, "_dispatch", lambda n, a, c: ({"x": 1}, PrivacyLane.CLOUD))
    _i, blocked = _run(_ctx(tmp_path, lane=PrivacyLane.CLOUD), INIT,
                       _call(2, "aitopsy_repo_briefing", {}))
    assert blocked["result"]["isError"] is True  # allow_cloud_egress = false
    _i, allowed = _run(_ctx(tmp_path, lane=PrivacyLane.CLOUD, egress=True), INIT,
                       _call(2, "aitopsy_repo_briefing", {}))
    assert allowed["result"]["structuredContent"] == {"x": 1}


def test_validate_arguments_defaults() -> None:
    assert tools.validate_arguments("aitopsy_open_span", {"span_ref": "s"}) == {
        "span_ref": "s", "context_turns": 3}
    assert tools.validate_arguments("aitopsy_search_local", {"query": "q"})["limit"] == 10
    assert tools.validate_arguments("aitopsy_record_feedback",
                                    {"target_id": "t", "verdict": "harmful"})["note"] == ""
