"""Recovered Codex turns and SQLite history retain their normal shared privacy rules."""

from pathlib import Path

from codex_thread_fixtures import HISTORY_DB, agent, history_db
from test_transcripts_incremental import (
    _append,
    _cfg,
    _codex,
    _codex_rows,
    _md,
    _run,
    _settle,
    _sid,
)

from aitopsy.telemetry import query_telemetry_events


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

    def replies(lane: str) -> set[str]:
        found = query_telemetry_events(out / lane, query="orchid", expected_lane=lane,
                                       include_delegated=True)
        return {row["text"] for row in found["events"]}

    cfg = _cfg(unknown_workspace="open", unknown_model="open")
    frozen = _run(home, out, cache, cfg, explain=True)
    assert frozen["open_frozen"] and frozen["unreadable"] == 1
    assert len(frozen.get("codex_gap_candidates", [])) == 1
    cfg.transcripts.recover_codex_gaps = frozen["codex_gap_candidates"]
    assert _run(home, out, cache, cfg)["complete"]
    assert replies("open") == {before, after, extra}

    # The marker is present only in the resumed rollout. The history DB stays unchanged.
    _append(path, _codex_rows(sid, ws, [("user", "/private")], start=4))
    marked = _run(home, out, cache, cfg)
    assert marked["complete"] and marked["conversations"]["open"] == 0
    assert not _md(out / "open") and not replies("open")
    assert replies("hidden") == {before, after, extra}
