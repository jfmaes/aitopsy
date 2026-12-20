"""Tests for v0.3.1 remote store locking, epoch CAS, upload caps, and MCP batch budgets."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from aitopsy import transcripts_mcp
from aitopsy.config import config_from_mapping
from aitopsy.errors import UsageError
from aitopsy.remote.bundle import pack_machine_dir
from aitopsy.remote.store import ServerLaneStore
from aitopsy.transcripts import export_transcripts
from aitopsy.transcripts_mcp import TranscriptStore, handle_rpc


def _make_claude_chat(home: Path, *, cwd: Path, text: str, conv_id: str) -> Path:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:00Z",
            "message": {"role": "user", "content": f"Ask {text}"},
        }),
        json.dumps({
            "type": "assistant",
            "sessionId": conv_id,
            "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": f"Reply {text}"}],
            },
        }),
    ]
    p = proj_dir / f"{conv_id}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _export_open_bundle(tmp_path: Path, machine: str = "box1") -> tuple[bytes, str]:
    home = tmp_path / "home"
    ws = tmp_path / "app"
    ws.mkdir(exist_ok=True)
    _make_claude_chat(home, cwd=ws, text="HELLO_SYNC", conv_id=f"c-{machine}")
    mirror = tmp_path / "mirror"
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}})
    export_transcripts(cfg, mirror, roots=[home], machine=machine, sources=("claude_code",))
    mdir = mirror / "open" / machine
    manifest = json.loads((mdir / ".telemetry.manifest.json").read_text(encoding="utf-8"))
    bundle_bytes, _sha = pack_machine_dir(mdir, expected_lane="open")
    return bundle_bytes, str(manifest["generation"])


def test_delete_during_inflight_put_is_rejected_with_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A withdrawal occurring while a PUT is staging must NOT be resurrected by commit_bundle."""
    import aitopsy.remote.store as store_mod

    bundle_bytes, gen = _export_open_bundle(tmp_path, "box1")
    srv = ServerLaneStore(tmp_path / "srv", lane="open")

    real_validate = store_mod.validate_machine_telemetry_dir
    withdrew = threading.Event()

    def _withdraw_mid_put(*args: object, **kwargs: object) -> tuple[bool, str | None]:
        res = real_validate(*args, **kwargs)
        if not withdrew.is_set():
            withdrew.set()
            srv.withdraw_machine("box1")
        return res

    monkeypatch.setattr(store_mod, "validate_machine_telemetry_dir", _withdraw_mid_put)

    with pytest.raises(UsageError) as exc_info:
        srv.commit_bundle("box1", gen, bundle_bytes)
    assert exc_info.value.details.get("http_status") == 409

    ptr = srv.get_pointer("box1")
    assert ptr is not None and ptr["status"] == "withdrawn"
    assert int(ptr.get("epoch", 0)) >= 1
    assert not (srv.generations_dir / "box1").exists()


def test_pack_committed_generation_holds_shared_lock_against_withdraw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """withdraw_machine must wait until an in-flight pack_committed_generation completes."""
    import aitopsy.remote.store as store_mod

    bundle_bytes, gen = _export_open_bundle(tmp_path, "box2")
    srv = ServerLaneStore(tmp_path / "srv", lane="open")
    srv.commit_bundle("box2", gen, bundle_bytes)

    real_pack = store_mod.pack_machine_dir
    pack_entered = threading.Event()
    release_pack = threading.Event()
    withdraw_finished = threading.Event()
    pack_result: list[object] = []

    def _slow_pack(*args: object, **kwargs: object) -> tuple[bytes, str]:
        pack_entered.set()
        release_pack.wait(timeout=5.0)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(store_mod, "pack_machine_dir", _slow_pack)

    def _run_pack() -> None:
        pack_result.append(srv.pack_committed_generation("box2", gen))

    def _run_withdraw() -> None:
        srv.withdraw_machine("box2")
        withdraw_finished.set()

    t_pack = threading.Thread(target=_run_pack)
    t_pack.start()
    assert pack_entered.wait(timeout=3.0)

    t_del = threading.Thread(target=_run_withdraw)
    t_del.start()
    # Withdrawal MUST block while pack is actively reading the generation directory.
    time.sleep(0.15)
    assert not withdraw_finished.is_set()

    release_pack.set()
    t_pack.join(timeout=5.0)
    t_del.join(timeout=5.0)
    assert withdraw_finished.is_set()
    assert len(pack_result) == 1 and pack_result[0] is not None
    assert srv.get_pointer("box2")["status"] == "withdrawn"


def test_mcp_batch_honors_shared_deadline_and_concurrency_semaphore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """handle_rpc must enforce an expired shared deadline and heavy-tool concurrency guard."""
    home = tmp_path / "home"
    ws = tmp_path / "app"
    ws.mkdir()
    _make_claude_chat(home, cwd=ws, text="MCP_BUDGET", conv_id="c-mcp")
    mirror = tmp_path / "mirror"
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "detail": "prose"}})
    export_transcripts(cfg, mirror, roots=[home], machine="box3", sources=("claude_code",))
    store = TranscriptStore(mirror / "open")

    # 1) Already-expired shared deadline cuts off a batch cleanly without running queries
    batch = [
        {"jsonrpc": "2.0", "id": i, "method": "tools/call",
         "params": {"name": "summarize_telemetry", "arguments": {}}}
        for i in range(1, 5)
    ]
    expired = time.monotonic() - 1.0
    resp = handle_rpc(store, batch, deadline=expired)
    assert isinstance(resp, list) and len(resp) == 4
    assert all("error" in item for item in resp)

    # 2) Exhausted concurrency semaphore returns a structured busy error cleanly
    sem = threading.BoundedSemaphore(1)
    sem.acquire()
    monkeypatch.setattr(transcripts_mcp, "_HEAVY_TOOL_SEM", sem)
    monkeypatch.setattr(transcripts_mcp, "_HEAVY_TOOL_ACQUIRE_TIMEOUT_S", 0.05)
    busy_resp = handle_rpc(
        store,
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "query_events", "arguments": {"query": "MCP_BUDGET"}},
        },
        deadline=time.monotonic() + 5.0,
    )
    assert isinstance(busy_resp, dict) and "error" in busy_resp
    assert "busy" in busy_resp["error"]["message"].lower()
