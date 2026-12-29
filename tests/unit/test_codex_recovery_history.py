"""Recovered Codex turns and SQLite history retain their normal shared privacy rules."""

from pathlib import Path

import pytest
from codex_thread_fixtures import HISTORY_DB, INDEX_DB, agent, history_db, index_db
from test_transcripts_incremental import (
    _append,
    _cfg,
    _codex,
    _codex_rows,
    _md,
    _run,
    _settle,
    _sid,
    _talk,
)

from aitopsy.telemetry import query_telemetry_events
from aitopsy.transcripts import (
    _candidate_os_paths,
    _plain_drive_path,
    export_transcripts,
    path_forms,
)


def test_recovered_rollout_and_history_follow_the_same_marker(tmp_path: Path) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    sid, ws = _sid(7), tmp_path / "app"
    before, after, extra = "Orchid before.", "Orchid after.", "Orchid in history."
    path = _codex(home, ws, sid, [
        ("user", "Inspect the garden."), ("assistant", before),
        ("user", "Continue the inspection."), ("assistant", after),
    ])
    lines = path.read_bytes().splitlines(keepends=True)
    prefix = b"".join(lines[:4]) + (
        b'{"timestamp":"2026-12-15T09:01:30.000Z","ordinal":4,"type":"response_item","payload":'
        b'{"type":"custom_tool_call","input":"torn'
    )
    resume = (b'{"timestamp":"2026-12-15T09:01:40.000Z","ordinal":4,"type":"event_msg",'
              b'"payload":{"type":"task_started"}}\n')
    path.write_bytes(prefix.ljust(4096, b"x") + b"\n" + resume + b"".join(lines[4:]))
    _settle(path)
    history_db(home / ".codex" / HISTORY_DB, {sid: [(5, agent("extra", extra))]})

    def replies(lane: str, project: str | None = None) -> set[str]:
        found = query_telemetry_events(out / lane, query="orchid", expected_lane=lane,
                                       include_delegated=True, project=project)
        return {row["text"] for row in found["events"]}

    cfg = _cfg(unknown_workspace="open", unknown_model="open")
    frozen = _run(home, out, cache, cfg, explain=True)
    assert frozen["open_frozen"] and frozen["unreadable"] == 1
    assert len(frozen.get("codex_gap_candidates", [])) == 1
    cfg.transcripts.recover_codex_gaps = frozen["codex_gap_candidates"]
    assert _run(home, out, cache, cfg)["complete"]
    assert replies("open") == {before, after, extra}
    assert replies("open", "app") == {before, after, extra}

    # The marker is present only in the resumed rollout. The history DB stays unchanged.
    _append(path, _codex_rows(sid, ws, [("user", "/private")], start=4))
    marked = _run(home, out, cache, cfg)
    assert marked["complete"] and marked["conversations"]["open"] == 0
    assert not _md(out / "open") and not replies("open")
    assert replies("hidden") == {before, after, extra}


@pytest.mark.parametrize("workers", [1, 2])
def test_history_workspace_tracks_exact_session_on_warm_export(
    tmp_path: Path, workers: int,
) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    sid, ws = _sid(7), tmp_path / "garden"
    cfg = _cfg(workers, unknown_workspace="hidden", unknown_model="open")
    history = home / ".codex" / HISTORY_DB
    history_db(history, {sid: [(5, agent("extra", "Iris note."))]})
    _settle(history)
    for n in range(3):
        _codex(home, tmp_path / f"elsewhere{n}", _sid(n), _talk(n))

    def check(matches: int) -> None:
        result = _run(home, out, cache, cfg, explain=True)
        assert result["complete"]
        assert result["resolved_history_workspaces"] == matches
        assert result["hidden"].get("unknown_workspace", 0) == 1 - matches
        rows = query_telemetry_events(out / "open", query="Iris", project="garden",
                                      include_delegated=True)
        assert rows["total_matches"] == matches

    check(0)
    path = _codex(home, ws, sid, _talk(7))
    check(1)
    check(1)
    # A second workspace in the very same rollout invalidates the history binding.
    _append(path, [{"type": "turn_context", "payload": {"cwd": str(tmp_path / "lake")}},
                   *_codex_rows(sid, ws, [("user", "Moved to the next task.")], 2)])
    check(0)
    path.unlink()
    check(0)


def test_history_checks_index_even_without_title_and_rechecks_markers(tmp_path: Path) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    sid, ws = _sid(7), tmp_path / "garden"
    ws.mkdir()
    history_db(home / ".codex" / HISTORY_DB, {sid: [(5, agent("extra", "Iris note."))]})
    index = home / ".codex" / INDEX_DB
    index_db(index, [(sid, "", str(ws), "cli")])
    _settle(index)
    cfg = _cfg(unknown_workspace="open", unknown_model="open")
    assert _run(home, out, cache, cfg)["conversations"]["open"] == 1
    assert b"project: garden-" in b"".join(_md(out / "open").values())
    (ws / ".aitopsy-private").touch()
    assert _run(home, out, cache, cfg)["hidden"] == {"marker": 1}
    assert not _md(out / "open")


def test_history_rejects_conflicting_index_and_unrelated_profile(tmp_path: Path) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    sid, ws = _sid(7), tmp_path / "garden"
    history_db(home / ".codex" / HISTORY_DB, {sid: [(5, agent("extra", "Iris note."))]})
    index = home / ".codex" / INDEX_DB
    index_db(index, [(sid, "", str(ws), "cli"), (sid, "", str(tmp_path / "lake"), "cli")])
    cfg = _cfg(unknown_workspace="hidden", unknown_model="open")
    assert _run(home, out, cache, cfg)["hidden"] == {"unknown_workspace": 1}
    index.unlink()
    other = tmp_path / "other"
    _codex(other, ws, sid, _talk(7))
    r = export_transcripts(cfg, out, roots=[home, other], time_zone="UTC", machine="box",
                           sources=("codex",), cache_dir=cache)
    assert r["hidden"] == {"unknown_workspace": 1}
    assert r["conversations"] == {"open": 1, "hidden": 1}


@pytest.mark.parametrize("index_only", [True, False])
def test_extended_windows_drive_uses_the_same_project_and_restrictions(
    tmp_path: Path, index_only: bool,
) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    sid, ws = _sid(7), r"C:\Example\Garden"
    extended = r"\\?\C:\Example\Garden"
    assert _candidate_os_paths(extended) == _candidate_os_paths(ws)
    assert "/mnt/c/example/garden" in path_forms(extended)
    if not index_only:
        _codex(home, Path("c:/example/garden"), sid, _talk(7))
    history_db(home / ".codex" / HISTORY_DB, {sid: [(5, agent("extra", "Iris note."))]})
    index_db(home / ".codex" / INDEX_DB, [(sid, "", extended, "cli")])
    cfg = _cfg(unknown_workspace="open", unknown_model="open")
    assert _run(home, out, cache, cfg)["resolved_history_workspaces"] == 1
    result = query_telemetry_events(out / "open", query="Iris", project="garden",
                                    include_delegated=True)
    assert result["total_matches"] == 1
    cfg.sources.exclude = [ws]
    restricted = _run(home, out, cache, cfg)
    assert restricted["hidden"] == {"isolated": 1 if index_only else 2}
    assert not _md(out / "open")


@pytest.mark.parametrize("path", [r"\\?\UNC\server\folder", r"\\.\C:\dev", r"\\?\C:relative",
                                  r"\\?\Volume{abcd}\folder", r"\\?\GLOBALROOT\Device\test"])
def test_non_drive_names_are_not_rewritten(path: str) -> None:
    assert _plain_drive_path(path) == path
