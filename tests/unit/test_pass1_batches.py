"""Pass-1 batching is one deterministic plan, and backstop sessions hash the same everywhere.

* A fork whose parent sits in another parallel Pass-1 chunk must still be normalized in
  the parent's batch, so the parent's ``/private`` marker reaches it (``fork_of``).
* ``BackstopTracker`` session ids must not depend on the process (``hash(str)`` is salted
  per process), or one session seen by the parent and a worker counts twice.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from aitopsy.config import config_from_mapping
from aitopsy.evidence.backstop import BackstopTracker
from aitopsy.transcripts import export_transcripts


def _line(kind: str, session: str, cwd: Path, uuid: str, parent: str | None, text: str,
          ts: str) -> str:
    message: dict[str, object] = {"role": kind, "content": text}
    if kind == "assistant":
        message["model"] = "claude-sonnet-4-5"
    return json.dumps({
        "type": kind, "sessionId": session, "cwd": str(cwd), "uuid": uuid,
        "parentUuid": parent, "timestamp": ts, "message": message,
    })


def _chat(project: Path, name: str, cwd: Path, turns: list[tuple[str, str]]) -> None:
    project.mkdir(parents=True, exist_ok=True)
    lines, parent = [], None
    for i, (kind, text) in enumerate(turns):
        uuid = f"{name}-{i}" if i >= 4 else f"shared-{i}"  # forks copy their first lines
        lines.append(_line(kind, name, cwd, uuid, parent, text, f"2026-12-19T08:{i:02d}:00Z"))
        parent = uuid
    (project / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fork_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    ws_a, ws_b = tmp_path / "ws-a", tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()
    shared = [
        ("user", "Plan the storage migration for the billing service"),
        ("assistant", "Sure, here is a short plan."),
        ("user", "Add a rollback step as well please"),
        ("assistant", "Added the rollback step."),
    ]
    proj_a = home / ".claude" / "projects" / "-ws-a"
    # The owner typed /private after the fork point: only the parent holds the marker,
    # and the two share no reply of COPY_MIN_CHARS, so only fork_of can join them.
    _chat(proj_a, "a-parent", ws_a, [*shared, ("user", "/private"),
                                      ("assistant", "Noted, kept private.")])
    _chat(proj_a, "z-fork", ws_a, [*shared, ("user", "Now write the FORK_CANARY tests"),
                                    ("assistant", "Tests written.")])
    proj_b = home / ".claude" / "projects" / "-ws-b"
    for i in range(58):
        _chat(proj_b, f"f-{i:03d}", ws_b, [("user", f"Filler question number {i} here"),
                                            ("assistant", f"Filler answer {i}.")])
    return home


def _export(home: Path, out: Path, workers: int) -> dict[str, object]:
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "workers": workers}})
    return export_transcripts(cfg, out, roots=[home], time_zone="UTC", machine="box",
                              sources=("claude_code",))


def _md(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*.md")} \
        if root.exists() else {}


def test_fork_across_parallel_chunks_inherits_parent_marker(tmp_path: Path) -> None:
    home = _fork_home(tmp_path)
    out_ser, out_par = tmp_path / "ser", tmp_path / "par"
    res_ser = _export(home, out_ser, 1)
    res_par = _export(home, out_par, 2)
    for out in (out_ser, out_par):
        open_text = b"".join(_md(out / "open").values())
        assert b"FORK_CANARY" not in open_text  # the fork follows its private parent
        assert b"FORK_CANARY" in b"".join(_md(out / "hidden").values())
    assert res_ser["conversations"] == res_par["conversations"]
    assert res_ser["hidden"] == res_par["hidden"] == {"marker": 2}
    for lane in ("open", "hidden"):
        assert _md(out_ser / lane) == _md(out_par / lane)


def test_plan_batches_matches_serial_bucketing() -> None:
    from aitopsy.transcripts_parallel import plan_batches

    chats = [("w1", 10), ("w2", 10), ("w1", 10), ("w1", 10), ("w2", 10)]
    assert plan_batches(chats, max_convs=2, max_bytes=10**9) == [[0, 2], [1, 4], [3]]
    assert plan_batches(chats, max_convs=10, max_bytes=20) == [[0, 2], [1, 4], [3]]
    assert plan_batches([], max_convs=2, max_bytes=10) == []


_OBS_SCRIPT = """
import json, sys
from types import SimpleNamespace as NS
from aitopsy.evidence.backstop import BackstopTracker
turn = NS(role="user", text="x" * 120, transport={}, meta={}, kind="text")
conv = NS(store_kind="jsonl", provider_session_id="session-42", conv_id="c1", turns=[turn])
print(json.dumps([o[1] for o in BackstopTracker.extract_observations([conv])]))
"""


def _session_hash(seed: str) -> list[int]:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    done = subprocess.run([sys.executable, "-c", _OBS_SCRIPT], env=env, check=True,
                          capture_output=True, text=True)
    return json.loads(done.stdout)


def test_backstop_session_hash_is_stable_across_processes() -> None:
    first, second = _session_hash("1"), _session_hash("2")
    assert first and first == second
    assert all(0 <= s < 2**64 for s in first)


def test_one_session_in_two_processes_counts_once() -> None:
    from types import SimpleNamespace as NS

    block = "A long standalone paragraph that recurs across the stores " * 3
    turn = NS(role="user", text=block, transport={}, meta={}, kind="text")
    conv = NS(store_kind="jsonl", provider_session_id="s-1", conv_id="c1", turns=[turn])
    tracker = BackstopTracker(min_sessions=2)
    tracker.observe([conv])  # the parent process, serial store
    worker_obs = _OBS_SCRIPT.replace('"x" * 120', repr(block)).replace("session-42", "s-1")
    env = {**os.environ, "PYTHONHASHSEED": "7"}
    done = subprocess.run([sys.executable, "-c", worker_obs.replace(
        "print(json.dumps([o[1] for o in",
        "print(json.dumps([[o[0].hex(), o[1], o[2], o[3], o[4]] for o in")],
        env=env, check=True, capture_output=True, text=True)
    replay = [(bytes.fromhex(d), s, c, f, t) for d, s, c, f, t in json.loads(done.stdout)]
    tracker.replay_observations(replay)  # a forkserver worker, parallel store
    assert tracker.repeated() == frozenset()
    assert tracker.hashes() == frozenset()
