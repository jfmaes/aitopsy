"""A marker that appears or disappears mid-run must not poison the fast-path signature.

The signature records the marker/git state placement was decided on. When that state
changed before the run ended, no signature is written: the next run decides again
instead of trusting a mirror built on the old state.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import aitopsy.transcripts as tr
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts


def _chat(home: Path, *, cwd: Path, conv_id: str, tag: str) -> None:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"type": "user", "sessionId": conv_id, "cwd": str(cwd),
         "timestamp": "2026-12-19T08:00:00Z",
         "message": {"role": "user", "content": f"Check {tag}"}},
        {"type": "assistant", "sessionId": conv_id, "cwd": str(cwd),
         "timestamp": "2026-12-19T08:00:05Z",
         "message": {"role": "assistant", "model": "claude-sonnet-4-5",
                     "content": [{"type": "text", "text": f"Done {tag}"}]}},
    ]
    (proj_dir / f"{conv_id}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def _after_placement(monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    """Run ``action`` once, after every conversation was placed but before writing."""
    real = tr._spread
    fired: list[bool] = []

    def spread(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        if not fired:
            fired.append(True)
            action()
        return out

    monkeypatch.setattr(tr, "_spread", spread)


def _setup(tmp_path: Path, count: int) -> tuple[Path, Path]:
    ws = tmp_path / "app"
    ws.mkdir()
    home = tmp_path / "home"
    for i in range(count):
        _chat(home, cwd=ws, conv_id=f"c-{i:03d}", tag=f"WORK_{i:03d}")
    return ws, home


def _run(home: Path, out: Path, workers: int, *, force: bool = False) -> dict[str, Any]:
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "workers": workers}})
    return export_transcripts(
        cfg, out, roots=[home], time_zone="UTC", machine="box", sources=("claude_code",),
        force=force,
    )


@pytest.mark.parametrize(("workers", "count"), [(1, 3), (2, 52)], ids=["serial", "parallel"])
def test_marker_added_mid_run_writes_no_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int, count: int
) -> None:
    ws, home = _setup(tmp_path, count)
    out = tmp_path / "out"
    sig = out / ".transcripts-sig.box.json"

    _after_placement(
        monkeypatch, lambda: (ws / ".aitopsy-private").write_text("", encoding="utf-8")
    )
    r1 = _run(home, out, workers)
    # Placed on what it saw (no marker yet), but the state moved under it: no signature.
    assert r1["conversations"] == {"open": count, "hidden": 0}
    assert not sig.exists()

    monkeypatch.undo()
    r2 = _run(home, out, workers)
    assert r2.get("fast_path") is None
    assert r2["conversations"] == {"open": 0, "hidden": count}
    assert r2["hidden"] == {"marker": count}
    assert not list((out / "open").rglob("*.md"))

    # A stable run writes the state it placed on, and the next run trusts it.
    saved = json.loads(sig.read_text(encoding="utf-8"))
    assert saved["workspace_state"][str(ws)][0] is True
    assert _run(home, out, workers).get("fast_path") is True


def test_marker_removed_mid_run_writes_no_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, home = _setup(tmp_path, 2)
    marker = ws / ".aitopsy-private"
    marker.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    sig = out / ".transcripts-sig.box.json"
    assert _run(home, out, 1)["conversations"] == {"open": 0, "hidden": 2}
    assert sig.is_file()

    _after_placement(monkeypatch, marker.unlink)
    r1 = _run(home, out, 1, force=True)  # nothing changed yet at start: force a full run
    assert r1["conversations"] == {"open": 0, "hidden": 2}
    assert not sig.exists()

    monkeypatch.undo()
    r2 = _run(home, out, 1)
    assert r2.get("fast_path") is None
    assert r2["conversations"] == {"open": 2, "hidden": 0}
    assert sig.is_file()


def test_unrecorded_or_conflicting_workspace_state_blocks_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers that saw one workspace differently leave ``None``: never cached."""
    _ws, home = _setup(tmp_path, 2)
    out = tmp_path / "out"
    real_collect = tr._collect

    def collect(*args: Any, **kwargs: Any) -> Any:
        res = real_collect(*args, **kwargs)
        seen = kwargs["ws_seen"]
        for key in list(seen):
            seen[key] = None  # what the parent records when worker snapshots disagree
        return res

    monkeypatch.setattr(tr, "_collect", collect)
    r1 = _run(home, out, 1)
    assert r1["conversations"] == {"open": 2, "hidden": 0}
    assert not (out / ".transcripts-sig.box.json").exists()
