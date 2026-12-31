"""Synthetic checks for the transcript mirror's cached file inventory."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from aitopsy import transcripts as tr


def test_lane_stats_order_and_root_only_exclusions(tmp_path: Path) -> None:
    root = tmp_path / "lane"
    assert tr._lane_md_stats(root) == []
    root.mkdir()
    for name in tr._TELEMETRY_INTERNAL:
        (root / name).touch()
    expected = []
    nested = [f"nested/{name}" for name in tr._TELEMETRY_INTERNAL]
    for rel in ("z.md", "a.txt", "a/b.md", *nested):
        path = root / rel
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"abc")
        expected.append([rel, 3, path.stat().st_mtime_ns])
    assert tr._lane_md_stats(root) == sorted(expected)


def test_one_lookup_per_lane_entry(tmp_path: Path) -> None:
    for i in range(12):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "chat.md").touch()
    with patch.object(os, "stat", wraps=os.stat) as stat, patch.object(
        os, "lstat", wraps=os.lstat
    ) as lstat:
        rows = tr._lane_md_stats(tmp_path)
    assert rows is not None and len(rows) == 12
    assert stat.call_count + lstat.call_count <= 25  # root, 12 folders, 12 files


@pytest.mark.parametrize("kind", ["file", "directory", "dangling"])
def test_lane_stats_reject_links(tmp_path: Path, kind: str) -> None:
    lane = tmp_path / "lane"
    lane.mkdir()
    target = tmp_path / "target"
    if kind == "file":
        target.touch()
    elif kind == "directory":
        target.mkdir()
    link = lane / "link"
    try:
        link.symlink_to(target, target_is_directory=kind == "directory")
    except OSError:
        pytest.skip("symlinks unavailable")
    assert tr._lane_md_stats(lane) is None
    assert tr._lane_md_stats(link) is None


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
@pytest.mark.parametrize("operation", ["lstat", "scandir"])
def test_lane_stats_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                operation: str, error: type[OSError]) -> None:
    folder = tmp_path / "day"
    folder.mkdir()
    file = folder / "chat.md"
    file.touch()
    original = getattr(os, operation)
    target = file if operation == "lstat" else folder

    def fail(path, *args, **kwargs):
        if path == str(target):
            raise error
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, operation, fail)
    assert tr._lane_md_stats(tmp_path) is None
