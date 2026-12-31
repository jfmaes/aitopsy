"""An incremental ``aitopsy transcripts`` run writes exactly what a full run writes.

Every scenario changes the sources (or the rules, or the workspaces) between two runs of
one mirror that keeps a cache, then compares the second run with a full run of the same
sources into a fresh folder: the same Markdown bytes in both lanes, the same telemetry
generations and the same telemetry rows (row ids aside).
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

from aitopsy import transcripts as tr
from aitopsy import transcripts_parallel as tpar
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts, run_lock
from aitopsy.transcripts_cache import cache_file

MACHINE = "box"
LONG_BLOCK = ("Always run the full verification suite, compare the generated reports with "
              "the committed baselines and record every difference in the review notes.")


# -- fixtures --------------------------------------------------------------------------
_CLOCK = [0]


def _settle(path: Path) -> Path:
    """Give ``path`` a distinct mtime well before the run: a file modified in the last
    two seconds counts as still changing and is read again by the next run."""
    _CLOCK[0] += 1
    when = 1_700_000_000_000_000_000 + _CLOCK[0] * 1_000_000_000
    os.utime(path, ns=(when, when))
    return path


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(path.read_text() + "".join(json.dumps(r) + "\n" for r in rows))
    _settle(path)
def _claude(home: Path, ws: Path, sid: str, turns: list[tuple[str, str]], *,
            ts0: int = 0) -> Path:
    path = home / ".claude" / "projects" / f"-{ws.name}" / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (role, text) in enumerate(turns):
        message: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant":
            message["model"] = "claude-sonnet-4-5"
        rows.append({"type": role, "sessionId": sid, "cwd": str(ws), "uuid": f"{sid}-{k}",
                     "timestamp": f"2026-12-1{ts0 % 9}T08:{k:02d}:00Z", "message": message})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return _settle(path)


def _codex_rows(sid: str, ws: Path, turns: list[tuple[str, str]], start: int = 0,
                ) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k, (role, text) in enumerate(turns, start=start):
        kind = "input_text" if role == "user" else "output_text"
        rows.append({"timestamp": f"2026-12-15T09:{k:02d}:00Z", "type": "response_item",
                     "payload": {"type": "message", "role": role,
                                 "content": [{"type": kind, "text": text}]}})
    return rows


def _codex(home: Path, ws: Path, sid: str, turns: list[tuple[str, str]]) -> Path:
    path = (home / ".codex" / "sessions" / "2026" / "12" / "15"
            / f"rollout-2026-12-15T09-00-00-{sid}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"timestamp": "2026-12-15T09:00:00Z", "type": "session_meta",
         "payload": {"id": sid, "cwd": str(ws), "instructions": ""}},
        {"timestamp": "2026-12-15T09:00:00Z", "type": "turn_context",
         "payload": {"cwd": str(ws), "model": "gpt-5-codex"}},
        *_codex_rows(sid, ws, turns),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return _settle(path)


def _sid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _talk(n: int, *extra: str) -> list[tuple[str, str]]:
    turns = [("user", f"Session {n}: please look at job {n} today."),
             ("assistant", f"Job {n} is open and ready.")]
    for k, text in enumerate(extra):
        turns += [("user", text), ("assistant", f"Reply {n}.{k} is done.")]
    return turns


def _world(tmp_path: Path) -> dict[str, Any]:
    home = tmp_path / "home"
    ws = {name: tmp_path / name for name in ("app", "lib", "tools")}
    for path in ws.values():
        path.mkdir()
    files = {}
    for n in range(4):
        files[f"c{n}"] = _claude(home, ws["app"] if n % 2 else ws["lib"], _sid(n), _talk(n))
    for n in range(10, 13):
        files[f"x{n}"] = _codex(home, ws["tools"], _sid(n), _talk(n))
    return {"home": home, "ws": ws, "files": files}


def _cfg(workers: int = 1, **transcripts: Any) -> Any:
    sources = transcripts.pop("sources", None)
    data: dict[str, Any] = {"transcripts": {"isolated": "hidden", "workers": workers,
                                            **transcripts}}
    if sources:
        data["sources"] = sources
    return config_from_mapping(data)


def _run(home: Path, out: Path, cache: Path | None, cfg: Any, **kw: Any) -> dict[str, Any]:
    return export_transcripts(cfg, out, roots=[home], time_zone="UTC", machine=MACHINE,
                              sources=("claude_code", "codex"), cache_dir=cache, **kw)


def _md(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and p.suffix == ".md"}


def _rows(db: Path) -> tuple[list[Any], list[Any]]:
    if not db.exists():
        return [], []
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        convs = conn.execute("SELECT * FROM conversations ORDER BY conv_id").fetchall()
        cols = [r[1] for r in conn.execute("PRAGMA table_info(events)") if r[1] != "rowid"]
        events = conn.execute(
            f"SELECT {', '.join(cols)} FROM events ORDER BY conv_id, turn_index, text"
        ).fetchall()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'events_fts'").fetchone():
            hits = conn.execute("SELECT COUNT(*) FROM events_fts").fetchone()[0]
            assert hits == len(events)  # the full-text index covers exactly the rows
    finally:
        conn.close()
    return convs, events


def _generation(root: Path) -> str | None:
    manifest = root / ".telemetry.manifest.json"
    return json.loads(manifest.read_text())["generation"] if manifest.exists() else None


_SAME_KEYS = ("conversations", "hidden", "not_written", "duplicates", "empty",
              "conversations_read", "stores", "unreadable", "undated", "days", "complete")


def _assert_same_as_full(home: Path, out: Path, res: dict[str, Any], tmp_path: Path,
                         cfg: Any, **kw: Any) -> dict[str, Any]:
    ref_out = tmp_path / f"ref-{len(list(tmp_path.glob('ref-*')))}"
    ref = _run(home, ref_out, None, cfg, force=True, **kw)
    for key in _SAME_KEYS:
        assert res[key] == ref[key], key
    assert res["generations"] == ref["generations"]
    for lane in ("open", "hidden"):
        mine, theirs = out / lane / MACHINE, ref_out / lane / MACHINE
        assert _md(mine) == _md(theirs), lane
        assert _generation(mine) == _generation(theirs), lane
        assert _rows(mine / "telemetry.sqlite") == _rows(theirs / "telemetry.sqlite"), lane
    return ref


def _inc(res: dict[str, Any]) -> dict[str, Any]:
    assert "incremental" in res, res
    return res["incremental"]


# -- the cache and the hook contract ---------------------------------------------------
def test_cache_lives_outside_the_mirror_and_is_private(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    res = _run(w["home"], out, cache, _cfg())
    assert res["complete"] and not _inc(res)["warm"]
    path = cache_file(cache, out, MACHINE)
    assert path.is_file() and out not in path.parents
    assert path.parent == cache / "transcripts"
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    # The workspace-state signature names workspaces: it is not left in the mirror.
    assert not list(out.glob(".transcripts-sig.*"))
    assert str(w["ws"]["app"]) not in "".join(
        p.read_text(errors="ignore") for p in out.iterdir() if p.is_file())
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        conn.close()
    again = _run(w["home"], out, cache, _cfg())
    assert again.get("fast_path") is True
    assert again["generations"] == res["generations"]


def test_require_warm_never_runs_cold(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cold = _run(w["home"], out, cache, _cfg(), require_warm=True)
    assert cold["skipped"] == "cold" and cold["complete"] is False
    assert not (out / "open").exists()
    first = _run(w["home"], out, cache, _cfg())
    _append(w["files"]["x10"], _codex_rows(
        _sid(10), w["ws"]["tools"], [("user", "One more question")], start=7))
    warm = _run(w["home"], out, cache, _cfg(), require_warm=True)
    assert "skipped" not in warm and _inc(warm)["warm"]
    assert warm["generations"]["open"] != first["generations"]["open"]
    # Changed rules make the cache cold: the hook does nothing rather than a full run.
    other = _run(w["home"], out, cache, _cfg(scrub_hidden=False), require_warm=True)
    assert other["skipped"] == "cold"
    with run_lock(out, MACHINE):
        busy = _run(w["home"], out, cache, _cfg(), require_warm=True)
    assert busy["skipped"] == "busy"


# -- equivalence scenarios ---------------------------------------------------------------
def test_codex_rollout_append_reads_one_member(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    path = w["files"]["x11"]
    extra = _codex_rows(_sid(11), w["ws"]["tools"],
                        [("user", "APPENDED question about the parser"),
                         ("assistant", "APPENDED answer about the parser")], start=5)
    _append(path, extra)
    res = _run(w["home"], out, cache, _cfg())
    inc = _inc(res)
    assert inc["warm"] and inc["members_read"] == 1
    assert inc["batches_reused"] >= 1 and inc["files_built"] == 1  # only that conversation
    assert b"APPENDED answer" in b"".join(_md(out / "open" / MACHINE).values())
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_deleted_chat_leaves_the_mirror(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    first = _run(w["home"], out, cache, _cfg())
    w["files"]["c1"].unlink()
    w["files"]["x12"].unlink()
    res = _run(w["home"], out, cache, _cfg())
    assert _inc(res)["warm"]
    assert sum(res["conversations"].values()) == sum(first["conversations"].values()) - 2
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_hide_pattern_added(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    hide = tmp_path / "hide.txt"
    hide.write_text("# nothing yet\n")
    _run(w["home"], out, cache, _cfg(), hide_list=hide)
    hide.write_text(f"{w['ws']['lib']}*\n")
    res = _run(w["home"], out, cache, _cfg(), hide_list=hide)
    assert res["hidden"].get("hide_list", 0) == 2
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg(), hide_list=hide)


def test_private_marker_added_rebuilds_only_that_workspace(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    (w["ws"]["app"] / ".aitopsy-private").write_text("")
    res = _run(w["home"], out, cache, _cfg())
    inc = _inc(res)
    assert inc["warm"] and inc["members_read"] == 0 and inc["batches_normalized"] == 0
    assert res["hidden"] == {"marker": 2}
    assert inc["files_built"] == 2 and inc["files_reused"] == 5
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def _worktree(tmp_path: Path, wt: Path, main: Path) -> None:
    pointed = main / ".git" / "worktrees" / wt.name
    pointed.mkdir(parents=True, exist_ok=True)
    (pointed / "commondir").write_text("../..\n")
    (main / ".git" / "config").write_text("[core]\n")
    (wt / ".git").write_text(f"gitdir: {pointed}\n")


def test_worktree_main_checkout_changed(tmp_path: Path) -> None:
    w = _world(tmp_path)
    main_a, main_b = tmp_path / "main-a", tmp_path / "main-b"
    for main in (main_a, main_b):
        main.mkdir()
    (main_b / ".aitopsy-private").write_text("")  # the new main checkout is marked
    excluded = tmp_path / "main-c"
    excluded.mkdir()
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = _cfg(sources={"exclude": [str(excluded)]})
    _worktree(tmp_path, w["ws"]["lib"], main_a)
    _worktree(tmp_path, w["ws"]["tools"], main_a)
    first = _run(w["home"], out, cache, cfg)
    assert first["hidden"] == {}
    _worktree(tmp_path, w["ws"]["lib"], main_b)  # marked main
    _worktree(tmp_path, w["ws"]["tools"], excluded)  # excluded main
    res = _run(w["home"], out, cache, cfg)
    assert _inc(res)["warm"]
    assert res["hidden"] == {"isolated": 3, "marker": 2}
    _assert_same_as_full(w["home"], out, res, tmp_path, cfg)


def test_block_crossing_the_hot_threshold(tmp_path: Path) -> None:
    """A fifth session makes a block boilerplate: four unchanged chats change too."""
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    for n in range(20, 24):  # four sessions carry the block inside a mixed message
        _claude(w["home"], w["ws"]["app"], _sid(n),
                _talk(n, f"Context for run {n}.\n\n{LONG_BLOCK}"))
    _run(w["home"], out, cache, _cfg())
    _codex(w["home"], w["ws"]["tools"], _sid(24), _talk(24, f"Run 24.\n\n{LONG_BLOCK}"))
    res = _run(w["home"], out, cache, _cfg())
    inc = _inc(res)
    assert inc["warm"] and inc["chats_read_again"] >= 4  # their batch had to be redone
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_chat_crossing_a_batch_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        ) -> None:
    monkeypatch.setattr(tpar.BatchPlanner.__init__, "__kwdefaults__",
                        {"max_convs": 3, "max_bytes": tpar.CHUNK_MAX_BYTES})
    w = _world(tmp_path)
    for n in range(30, 37):
        _claude(w["home"], w["ws"]["app"], _sid(n), _talk(n))
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    # A chat that sorts first shifts every later chat of the workspace to another batch.
    _claude(w["home"], w["ws"]["app"], "0-first", _talk(99))
    res = _run(w["home"], out, cache, _cfg())
    assert _inc(res)["warm"]
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_fork_added_across_parallel_chunks(tmp_path: Path) -> None:
    from test_pass1_batches import _chat, _fork_home

    home = _fork_home(tmp_path)
    fork = home / ".claude" / "projects" / "-ws-a" / "z-fork.jsonl"
    fork.unlink()
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = _cfg(workers=2)
    export_transcripts(cfg, out, roots=[home], time_zone="UTC", machine=MACHINE,
                       sources=("claude_code",), cache_dir=cache)
    shared = [("user", "Plan the storage migration for the billing service"),
              ("assistant", "Sure, here is a short plan."),
              ("user", "Add a rollback step as well please"),
              ("assistant", "Added the rollback step.")]
    _chat(fork.parent, "z-fork", tmp_path / "ws-a",
          [*shared, ("user", "Now write the FORK_CANARY tests"), ("assistant", "Tests written.")])
    res = export_transcripts(cfg, out, roots=[home], time_zone="UTC", machine=MACHINE,
                             sources=("claude_code",), cache_dir=cache)
    assert _inc(res)["warm"]
    assert b"FORK_CANARY" not in b"".join(_md(out / "open").values())
    assert res["hidden"] == {"marker": 2}
    ref = export_transcripts(_cfg(workers=1), tmp_path / "ref", roots=[home], time_zone="UTC",
                             machine=MACHINE, sources=("claude_code",))
    for lane in ("open", "hidden"):
        assert _md(out / lane) == _md(tmp_path / "ref" / lane)
    assert res["generations"] == ref["generations"]


def test_member_edited_mid_run_is_read_again(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    path = w["files"]["x10"]
    _append(path, _codex_rows(_sid(10), w["ws"]["tools"], [("user", "FIRST edit")], start=6))
    real = tpar.decode_chat
    fired: list[bool] = []

    def decode(*args: Any, **kwargs: Any) -> Any:
        got = real(*args, **kwargs)
        if not fired:  # the file changes after it was frozen and decoded
            fired.append(True)
            path.write_text(path.read_text() + json.dumps(_codex_rows(
                _sid(10), w["ws"]["tools"], [("user", "SECOND edit")], start=7)[0]) + "\n")
        return got

    monkeypatch.setattr(tpar, "decode_chat", decode)
    mid = _run(w["home"], out, cache, _cfg())
    assert fired and mid["complete"]
    assert b"SECOND edit" not in b"".join(_md(out / "open" / MACHINE).values())
    monkeypatch.undo()
    res = _run(w["home"], out, cache, _cfg())
    assert res.get("fast_path") is None and _inc(res)["members_read"] == 1
    assert b"SECOND edit" in b"".join(_md(out / "open" / MACHINE).values())
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_open_chat_demoted_to_hidden_leaves_no_bytes_in_open_db(tmp_path: Path) -> None:
    w = _world(tmp_path)
    canary = "ZQXCANARY7781 the secret plan that must never leave the machine"
    priv = tmp_path / "soon-private"
    priv.mkdir()
    _claude(w["home"], priv, _sid(50), _talk(50, canary))
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    open_db = out / "open" / MACHINE / "telemetry.sqlite"
    assert b"ZQXCANARY7781" in open_db.read_bytes()
    (priv / ".aitopsy-private").write_text("")
    res = _run(w["home"], out, cache, _cfg())
    inc = _inc(res)
    assert inc["warm"] and inc["files_reused"] >= 5  # the open database was seeded
    assert res["hidden"] == {"marker": 1}
    raw = open_db.read_bytes()
    assert b"ZQXCANARY7781" not in raw and b"zqxcanary7781" not in raw
    assert not list((out / "open").rglob("*.sqlite-journal"))
    assert b"ZQXCANARY7781" in (out / "hidden" / MACHINE / "telemetry.sqlite").read_bytes()
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_parallel_incremental_matches_full(tmp_path: Path) -> None:
    """Many chats (parallel Pass 1/2/3 pools on the cold run), then one appended."""
    w = _world(tmp_path)
    for n in range(100, 160):
        _codex(w["home"], w["ws"]["tools"] if n % 3 else w["ws"]["lib"], _sid(n), _talk(n))
    out, cache = tmp_path / "out", tmp_path / "cache"
    cold = _run(w["home"], out, cache, _cfg(workers=2))
    assert cold["complete"]
    path = w["home"] / ".codex" / "sessions" / "2026" / "12" / "15" / \
        f"rollout-2026-12-15T09-00-00-{_sid(130)}.jsonl"
    _append(path, _codex_rows(_sid(130), w["ws"]["tools"], [("user", "LATE question")],
                              start=6))
    res = _run(w["home"], out, cache, _cfg(workers=2))
    assert _inc(res)["members_read"] == 1
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg(workers=1))


def test_out_of_band_mirror_edit_falls_back_to_a_full_run(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    victim = next((out / "open" / MACHINE).rglob("2026-*.md"))
    victim.write_text("tampered\n")
    res = _run(w["home"], out, cache, _cfg())
    assert not _inc(res)["warm"]
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_without_cache_dir_nothing_changes(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out = tmp_path / "out"
    res = export_transcripts(_cfg(), out, roots=[w["home"]], time_zone="UTC",
                             machine=MACHINE, sources=("claude_code", "codex"))
    assert "incremental" not in res
    assert (out / f".transcripts-sig.{MACHINE}.json").is_file()  # legacy signature
    assert tr._export.__name__ == "_export"


def test_corrupt_cache_degrades_to_a_full_run(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    cache_file(cache, out, MACHINE).write_bytes(b"not a database at all" * 100)
    assert _run(w["home"], out, cache, _cfg(), require_warm=True)["skipped"] == "cold"
    res = _run(w["home"], out, cache, _cfg())
    assert res["complete"] and not _inc(res)["warm"]
    _assert_same_as_full(w["home"], out, res, tmp_path, _cfg())


def test_require_warm_skips_when_the_mirror_was_edited(tmp_path: Path) -> None:
    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    _run(w["home"], out, cache, _cfg())
    victim = next((out / "open" / MACHINE).rglob("2026-*.md"))
    victim.write_text("tampered\n")
    res = _run(w["home"], out, cache, _cfg(), require_warm=True)
    assert res["skipped"] == "cold"
    assert victim.read_text() == "tampered\n"  # a hook never starts the full run itself


_CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
import test_transcripts_incremental as t
from pathlib import Path
tmp = Path(sys.argv[2])
print(json.dumps(t._run(tmp / "home", tmp / "out", tmp / "cache", t._cfg())["incremental"]))
"""


def test_unchanged_peers_are_reused_by_another_process(tmp_path: Path) -> None:
    """Cached file keys do not depend on the process (set order is salted per process)."""
    import subprocess
    import sys

    w = _world(tmp_path)
    for n in range(40, 46):
        _codex(w["home"], w["ws"]["tools"], _sid(n), _talk(n, f"Distinct question {n}"))
    _run(w["home"], tmp_path / "out", tmp_path / "cache", _cfg())
    _append(w["files"]["x11"], _codex_rows(_sid(11), w["ws"]["tools"],
                                           [("user", "APPENDED question")], start=5))
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).parent), str(tmp_path)],
        env=env, check=True, capture_output=True, text=True,
    )
    inc = json.loads(done.stdout.strip().splitlines()[-1])
    assert inc["warm"] and inc["files_built"] == 1 and inc["files_reused"] >= 8


@pytest.mark.skipif(sqlite3.threadsafety != 3, reason="serialized SQLite required")
@pytest.mark.parametrize("failure", [None, "open", "hidden"])
def test_two_lane_staging_is_joined_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None,
) -> None:
    import threading

    from aitopsy.telemetry_incremental import SeededTelemetryWriter

    w = _world(tmp_path)
    out, cache = tmp_path / "out", tmp_path / "cache"
    cfg = _cfg(workers=2, private_sources=["codex"])
    _run(w["home"], out, cache, cfg)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    _claude(w["home"], w["ws"]["lib"], _sid(0), _talk(0, "Open edit"))
    _codex(w["home"], w["ws"]["tools"], _sid(10), _talk(10, "Hidden edit"))

    finalize = SeededTelemetryWriter.finalize
    owners: dict[str, int] = {}

    def record(writer: SeededTelemetryWriter, generation: str) -> Any:
        owners[writer.lane] = threading.get_ident()
        if writer.lane == failure:
            raise OSError("staging failed")
        return finalize(writer, generation)

    monkeypatch.setattr(SeededTelemetryWriter, "finalize", record)
    if failure:
        with pytest.raises(OSError, match="staging failed"):
            _run(w["home"], out, cache, cfg)
        assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    else:
        result = _run(w["home"], out, cache, cfg)
        assert _inc(result)["warm"]
        _assert_same_as_full(w["home"], out, result, tmp_path, cfg)
    assert owners["open"] == threading.get_ident()
    assert owners["hidden"] != owners["open"]
    assert not list(out.glob(".telemetry-stage-*"))
