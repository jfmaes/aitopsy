"""Partial appends must not change the classification of other Codex rollouts."""

from pathlib import Path

import pytest
from test_transcripts_incremental import _cfg, _codex, _run, _sid, _talk

from aitopsy.sources.codex import CodexAdapter


def _appending(home: Path) -> Path:
    source = _codex(home, home / "app", _sid(1), _talk(1))
    with source.open("ab") as stream:
        stream.write(b'{"type":')
    source.with_name(source.name.replace(_sid(1), _sid(2))).touch()
    return source


def test_clipped_first_record_tracks_current_member_even_when_frozen_bytes_match(
    tmp_path: Path,
) -> None:
    source = _appending(tmp_path / "home")
    other = source.with_name(source.name.replace(_sid(1), _sid(3)))
    other.touch()
    adapter = CodexAdapter()
    spec = adapter.snapshot_spec(adapter.make_candidate(source.parent), str(tmp_path / "snaps"))
    ids = set()
    for data in (b"", b'{"incomplete":', b""):
        other.write_bytes(data)
        snap = adapter.take_snapshot(spec)
        ids.add(snap.snapshot_id)
        manifest = adapter.manifest(snap)
        assert manifest.unreadable == ((other.name,) if data else ())
        assert {ref.native_id for ref in manifest.chats} == (
            {_sid(1), _sid(2)} if data else {_sid(1), _sid(2), _sid(3)}
        )
    assert len(ids) == 1


@pytest.mark.parametrize("cached", [False, True])
def test_export_with_empty_rollout_and_an_unrelated_append(tmp_path: Path, cached: bool) -> None:
    home = tmp_path / "home"
    source = _appending(home)
    cache = tmp_path / "cache" if cached else None
    other = source.with_name(source.name.replace(_sid(1), _sid(2)))
    for data in (b"", b'{"type":', b""):
        other.write_bytes(data)
        result = _run(home, tmp_path / "out", cache, _cfg())
        assert result["complete"] is (not data)
        assert result["open_frozen"] is bool(data)
        if not data:
            assert result["conversations"]["open"] == 1


def test_resumed_write_after_torn_record_still_freezes_publication(tmp_path: Path) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    source = _codex(home, tmp_path / "app", _sid(1), _talk(1))
    source.with_name(source.name.replace(_sid(1), _sid(2))).touch()
    assert _run(home, out, cache, _cfg())["complete"]

    # A resumed append after a torn page is an interior parse error, not a trailing fragment.
    original = source.read_bytes()
    header, context, turns = original.split(b"\n", 2)
    prefix = b"\n".join((header, context, b'{"type":"response_item","payload":{"text":"'))
    source.write_bytes(prefix.ljust(4096, b"x") + turns)
    for cache_dir in (cache, None):
        result = _run(home, out, cache_dir, _cfg())
        assert not result["complete"] and result["open_frozen"] and result["unreadable"] == 1

    source.write_bytes(original)
    restored = _run(home, out, cache, _cfg())
    assert restored["complete"] and restored["conversations"]["open"] == 1
