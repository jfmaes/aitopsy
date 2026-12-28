"""Archived Codex rollouts retain their native identity and frozen evidence."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import ModuleType

import pytest
from codex_thread_fixtures import ANSWER, ASK, Env, T, U, rollout, talk, texts
from test_transcripts_incremental import (
    _assert_same_as_full,
    _cfg,
    _codex,
    _inc,
    _md,
    _run,
    _settle,
    _sid,
    _talk,
)

from aitopsy.errors import MissingDependencyError
from aitopsy.pipeline.codex_binding import OTHER
from aitopsy.sources import _util
from aitopsy.sources.codex import CodexAdapter

_MODULE = "compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd"


@pytest.fixture
def zstd() -> ModuleType:
    return pytest.importorskip(_MODULE)


def _archive(home: Path, source: Path, data: bytes) -> Path:
    path = home / ".codex" / "archived_sessions" / (source.name + ".zst")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _settle(path)


def test_compressed_snapshot_evidence_and_links(tmp_path: Path, zstd: ModuleType) -> None:
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(1), _talk(1))
    # Even if the header differs, the filename UUID owns the rollout.
    raw = src.read_bytes().replace(_sid(1).encode(), _sid(2).encode()).replace(
        b'"instructions": ""', f'"parent_thread_id": "{_sid(3)}"'.encode()
    )
    compressed = zstd.compress(raw)
    path = _archive(tmp_path, src, compressed)
    adapter = CodexAdapter()
    assert adapter.file_schema(path.parent) == ("rollout-v2", True, ())
    assert adapter.list_members(path.parent) == [(path.name, path)]
    spec = adapter.snapshot_spec(adapter.make_candidate(path.parent), str(tmp_path / "snap"))
    snap = adapter.take_snapshot(spec)
    path.unlink()
    ((rel, frozen),) = adapter.files(snap)
    assert rel == path.name and frozen.read_bytes() == compressed
    (ref,) = adapter.manifest(snap).chats
    assert (ref.native_id, ref.locator) == (_sid(1), rel)
    user = next(r for r in adapter.read_chat(snap, ref) if r["role"] == "user")
    assert user["locator"] == f"{rel}#L3"
    assert user["object_hash"] == hashlib.sha256(raw.splitlines()[2]).hexdigest()
    assert user["byte_start"] is None and user["byte_end"] is None
    (edge,) = adapter.links(snap)
    assert adapter.member_links(snap, rel) == [edge]
    assert (edge["src_native_id"], edge["dst_native_id"], edge["kind"]) == (
        _sid(1), _sid(3), "derived_from"
    )


def test_compressed_member_export_and_rewrite(tmp_path: Path, zstd: ModuleType) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(1), _talk(1))
    _archive(home, src, zstd.compress(src.read_bytes()))
    first = _run(home, out, cache, _cfg())
    assert first["complete"] and first["conversations"] == {"open": 1, "hidden": 0}
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(1), _talk(1, "Archived update"))
    _archive(home, src, zstd.compress(src.read_bytes()))
    second = _run(home, out, cache, _cfg())
    assert second["complete"] and _inc(second)["warm"] and _inc(second)["members_read"] == 1
    assert b"Archived update" in b"".join(_md(out / "open").values())
    _assert_same_as_full(home, out, second, tmp_path, _cfg())


def test_plain_and_compressed_same_thread_count_once(tmp_path: Path, zstd: ModuleType) -> None:
    src = _codex(tmp_path, tmp_path / "app", _sid(1), _talk(1))
    src.with_suffix(".jsonl.zst").write_bytes(zstd.compress(src.read_bytes()))
    adapter = CodexAdapter()
    spec = adapter.snapshot_spec(adapter.make_candidate(src.parent), str(tmp_path / "snap"))
    snap = adapter.take_snapshot(spec)
    assert len(adapter.files(snap)) == 2
    (ref,) = adapter.manifest(snap).chats
    assert ref.native_id == _sid(1) and ref.locator == src.name
    rec = next(adapter.read_chat(snap, ref))
    assert (rec["byte_start"], rec["byte_end"]) == (0, src.read_bytes().index(b"\n") + 1)


def test_truncated_duplicate_cannot_hide_behind_plain_thread(
    tmp_path: Path, zstd: ModuleType,
) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    src = _codex(home, tmp_path / "app", _sid(1), _talk(1))
    assert _run(home, out, cache, _cfg())["complete"]
    frame = zstd.compress(src.read_bytes())
    src.with_suffix(".jsonl.zst").write_bytes(frame * 8 + frame[:-1])
    result = _run(home, out, cache, _cfg())
    assert not result["complete"] and result["open_frozen"]


def test_unreadable_json_still_claims_compressed_filename(
    tmp_path: Path, zstd: ModuleType,
) -> None:
    env = Env(tmp_path)
    try:
        env.indexed(T)
        env.history({T: talk(ASK, ANSWER)})
        first = rollout(env.home, U, env.repo, "First message.", "First reply.")
        (first.parent / f"rollout-later-{T}.jsonl.zst").write_bytes(zstd.compress(b"bad\n"))
        result = env.ingest()
        assert env.claims()[T] == (OTHER, None)
        assert ASK not in texts(result) and env.unread(ASK)
    finally:
        env.close()


def test_missing_decoder_blocks_mixed_store_warm_cache(
    tmp_path: Path, zstd: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    plain = _codex(home, tmp_path / "app", _sid(1), _talk(1))
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(2), _talk(2))
    compressed = plain.parent / (src.name + ".zst")
    compressed.write_bytes(zstd.compress(src.read_bytes()))
    _settle(compressed)
    assert _run(home, out, cache, _cfg())["conversations"]["open"] == 2
    monkeypatch.setitem(sys.modules, _MODULE, None)
    result = _run(home, out, cache, _cfg())
    assert not result["complete"] and result["open_frozen"] and not result.get("fast_path")


def test_compressed_needs_decoder_but_plain_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, _MODULE, None)
    src = _codex(tmp_path, tmp_path / "app", _sid(1), _talk(1))
    assert CodexAdapter().file_schema(src.parent) == ("rollout-v2", True, ())
    path = _archive(tmp_path, src, b"\x28\xb5\x2f\xfd")
    version, supported, diagnostics = CodexAdapter().file_schema(path.parent)
    assert not supported and version is None and "aitopsy[zstd]" in diagnostics[0]
    with pytest.raises(MissingDependencyError):
        list(_util.iter_jsonl(path))
    result = _run(tmp_path, tmp_path / "out", tmp_path / "cache", _cfg())
    assert not result["complete"] and result["open_frozen"]


@pytest.mark.parametrize("damage", ["invalid", "truncated", "trailing"])
def test_damaged_archive_freezes_previous_open(
    tmp_path: Path, zstd: ModuleType, damage: str,
) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(1), _talk(1))
    good = zstd.compress(src.read_bytes())
    _archive(home, src, good)
    assert _run(home, out, cache, _cfg())["complete"]
    before = _md(out / "open")
    # Corruption after a complete frame and beyond the header sample must fail too.
    prefix = good * 8
    damaged = {"invalid": b"junk", "truncated": prefix + good[:-1], "trailing": prefix + b"bad"}
    path = _archive(home, src, damaged[damage])
    with pytest.raises(ValueError, match="invalid or truncated"):
        list(_util.iter_jsonl(path))
    result = _run(home, out, cache, _cfg())
    assert not result["complete"] and result["open_frozen"]
    # A frozen lane can withdraw stale files. It cannot publish a partial prefix.
    assert before and not _md(out / "open") and result["written"]["open"] == 0
    _archive(home, src, good)
    assert _run(home, out, cache, _cfg())["complete"] and _md(out / "open") == before


def test_expansion_limit_covers_skipped_lines(
    tmp_path: Path, zstd: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b"0\n" + b"x" * 150 + b"\n1\n"
    path = tmp_path / "rollout-test.jsonl.zst"
    path.write_bytes(zstd.compress(raw))
    monkeypatch.setattr(_util, "MAX_ZSTD_BYTES", len(raw))
    _util.validate_zstd(path)
    assert [r[-1] for r in _util.iter_jsonl(path, max_line_bytes=8)] == [0, None, 1]
    monkeypatch.setattr(_util, "MAX_ZSTD_BYTES", 100)
    with pytest.raises(ValueError, match="exceeds size limit"):
        _util.validate_zstd(path)
    with pytest.raises(ValueError, match="exceeds size limit"):
        list(_util.iter_jsonl(path, max_line_bytes=8))


def _tool_output_line(size: int) -> bytes:
    start = (b'{"timestamp":"2026-01-01T10:00:00Z","type":"response_item","payload":'
             b'{"type":"custom_tool_call_output","call_id":"call-one","output":"LARGE-CANARY')
    end = b'"}}\n'
    return start + b'x' * (size - len(start) - len(end)) + end


def test_large_tool_output_in_archive_preserves_evidence_and_prose(
    tmp_path: Path, zstd: ModuleType,
) -> None:
    src = _codex(tmp_path / "writer", tmp_path / "app", _sid(1), _talk(1))
    row = _tool_output_line(21 * 1024**2)
    raw = src.read_bytes() + row + b'{"type":"event_msg","payload":{"type":"token_count"}}\n'
    home, out = tmp_path / "home", tmp_path / "mirror"
    path = _archive(home, src, zstd.compress(raw))
    result = _run(home, out, None, _cfg())
    assert result["complete"] and result["unreadable"] == 0, result["issues"]
    assert result["conversations"]["open"] == 1
    assert b"LARGE-CANARY" not in b"".join(_md(out / "open").values())
    tool = list(CodexAdapter()._read_rollout(path, path.name))[-1]
    assert tool["author"] == "tool_result"
    assert tool["object_hash"] == hashlib.sha256(row.rstrip()).hexdigest()


def test_large_tool_output_still_bounded_and_invalid_json_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.sources import codex

    home = tmp_path / "home"
    src = _codex(home, tmp_path / "app", _sid(1), _talk(1))
    base = src.read_bytes()
    monkeypatch.setattr(codex, "MAX_TOOL_OUTPUT_LINE_BYTES", 1024)
    for row in (_tool_output_line(2048), _tool_output_line(900)[:-5] + b"\n"):
        src.write_bytes(base + row)
        result = _run(home, tmp_path / "mirror", None, _cfg())
        assert not result["complete"] and result["open_frozen"] and result["unreadable"] == 1
