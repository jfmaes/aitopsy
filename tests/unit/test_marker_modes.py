"""``.aitopsy-private`` marks a project: always ``hidden/``, in every ``isolated`` mode.

The marker is no isolation reason (that would follow ``isolated``: ``skip`` drops the
conversation, ``open`` publishes it). It marks the conversation like ``/private`` does,
spreads to copies and forks, and lands it in ``hidden/`` as ``marker``.
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

import pytest

from aitopsy.config import config_from_mapping
from aitopsy.transcripts import (
    _workspaces_marked,
    export_transcripts,
    isolation_reason,
)

MODES = ("skip", "hidden", "open")


def _chat(home: Path, *, cwd: Path, conv_id: str, user: str, reply: str) -> None:
    proj_dir = home / ".claude" / "projects" / f"-proj-{conv_id}"
    proj_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "type": "user", "sessionId": conv_id, "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:00Z",
            "message": {"role": "user", "content": user},
        },
        {
            "type": "assistant", "sessionId": conv_id, "cwd": str(cwd),
            "timestamp": "2026-12-19T08:00:05Z",
            "message": {
                "role": "assistant", "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": reply}],
            },
        },
    ]
    (proj_dir / f"{conv_id}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def _cfg(mode: str, workers: int) -> Any:
    return config_from_mapping({"transcripts": {
        "isolated": mode, "unknown_workspace": mode, "tool_paths": mode,
        "workers": workers, "detail": "prose",
    }})


def _lane_text(out: Path, lane: str) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in (out / lane).rglob("*.md"))


@pytest.fixture
def pool_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the worker initializers of every process pool the export starts."""
    started: list[str] = []
    real = concurrent.futures.ProcessPoolExecutor

    class Spy(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            started.append(getattr(kwargs.get("initializer"), "__name__", ""))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Spy)
    return started


@pytest.mark.parametrize("workers", [1, 2], ids=["serial", "parallel"])
@pytest.mark.parametrize("mode", MODES)
def test_marker_always_hidden_in_every_isolated_mode(
    tmp_path: Path, mode: str, workers: int, pool_spy: list[str]
) -> None:
    pubs = [tmp_path / f"pub-{i}" for i in range(3)]
    priv = tmp_path / "priv-app"
    for ws in (*pubs, priv / "nested" / "pkg"):
        ws.mkdir(parents=True)
    (priv / ".aitopsy-private").write_text("", encoding="utf-8")

    home = tmp_path / "home"
    # 52 chats over 4 workspaces: enough for the parallel pass-1/pass-2 pools.
    for i in range(52):
        marked = i % 4 == 0
        cwd = priv / "nested" / "pkg" if marked else pubs[i % 3]
        tag = f"PRIVMARK_{i:03d}" if marked else f"PUBTXT_{i:03d}"
        _chat(home, cwd=cwd, conv_id=f"c-{i:03d}",
              user=f"Check {tag}", reply=f"Done {tag} for run {i}")

    out = tmp_path / "out"
    res = export_transcripts(
        _cfg(mode, workers), out, roots=[home], time_zone="UTC", machine="box",
        sources=("claude_code",),
    )
    assert res["conversations"] == {"open": 39, "hidden": 13}
    assert res["hidden"] == {"marker": 13}
    assert res["not_written"] == {}
    open_txt, hidden_txt = _lane_text(out, "open"), _lane_text(out, "hidden")
    assert "PRIVMARK_" not in open_txt
    assert hidden_txt.count("PRIVMARK_") >= 13
    if workers > 1:
        assert "_init_pass2_worker" in pool_spy, pool_spy
    else:
        assert pool_spy == []


@pytest.mark.parametrize("mode", MODES)
def test_marker_spreads_to_copies_and_worktrees(tmp_path: Path, mode: str) -> None:
    pub = tmp_path / "pub"
    priv = tmp_path / "priv"
    pub.mkdir()
    priv.mkdir()
    (priv / ".aitopsy-private").write_text("", encoding="utf-8")

    # A worktree outside the marked checkout: only its main checkout has the marker.
    main = tmp_path / "main-repo"
    pointed = main / ".git" / "worktrees" / "wt"
    pointed.mkdir(parents=True)
    (pointed / "commondir").write_text("../..\n", encoding="utf-8")
    (main / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (main / ".aitopsy-private").write_text("", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {pointed}\n", encoding="utf-8")

    home = tmp_path / "home"
    shared = "SHAREDREPLY " + "the long answer both copies share, " * 8  # > 200 chars
    _chat(home, cwd=priv, conv_id="c-orig", user="Original COPYSRC", reply=shared)
    _chat(home, cwd=pub, conv_id="c-copy", user="Pasted elsewhere COPYDST", reply=shared)
    _chat(home, cwd=worktree, conv_id="c-wt", user="Worktree WTTEXT", reply="Done WTTEXT")
    _chat(home, cwd=pub, conv_id="c-pub", user="Plain PUBONLY", reply="Done PUBONLY")

    out = tmp_path / "out"
    res = export_transcripts(
        _cfg(mode, 1), out, roots=[home], time_zone="UTC", machine="box",
        sources=("claude_code",),
    )
    assert res["not_written"] == {}
    assert set(res["hidden"]) == {"marker"}
    open_txt, hidden_txt = _lane_text(out, "open"), _lane_text(out, "hidden")
    for private in ("SHAREDREPLY", "COPYSRC", "COPYDST", "WTTEXT"):
        assert private not in open_txt, private
    for private in ("SHAREDREPLY", "WTTEXT"):
        assert private in hidden_txt, private
    assert "PUBONLY" in open_txt


def test_marker_is_no_isolation_reason_and_is_recorded(tmp_path: Path) -> None:
    from aitopsy.discovery.roots import PathFilter

    priv = tmp_path / "priv"
    sub = priv / "a" / "b"
    sub.mkdir(parents=True)
    (priv / ".aitopsy-private").write_text("", encoding="utf-8")
    pub = tmp_path / "pub"
    pub.mkdir()

    class _Matcher:
        def match_key(self, _key: Any) -> bool:
            return False

        def workspace_reason(self, _form: str) -> None:
            return None

        def match_path(self, _form: str) -> bool:
            return False

    class _Label:
        project_id = "p"

    class _Conv:
        label = _Label()
        events: tuple[Any, ...] = ()

    reason = isolation_reason(_Conv(), [str(sub)], _Matcher(), PathFilter(restricted=None))  # type: ignore[arg-type]
    assert reason is None

    seen: dict[str, Any] = {}
    assert _workspaces_marked([str(pub), str(sub)], {}, seen) is True
    # Every workspace is recorded (no early exit), with the state the decision used.
    assert set(seen) == {str(pub), str(sub)}
    assert seen[str(sub)][0] is True and seen[str(pub)][0] is False
    assert _workspaces_marked([str(pub)], {}, seen) is False
