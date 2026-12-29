"""One reviewed interruption must never grant a blanket JSONL exception."""

import io
import json
from pathlib import Path

import pytest
from test_transcripts_incremental import _cfg, _codex, _md, _run, _settle, _sid, _talk

from aitopsy import cli
from aitopsy.errors import ConfigError
from aitopsy.sources.codex import CodexAdapter

_RESUME = (b'{"timestamp":"2026-12-15T10:00:00Z","ordinal":4,"type":"event_msg",'
           b'"payload":{"type":"task_started"}}\n')


def _interrupted(home: Path, *, unknown: bool = False) -> Path:
    path = _codex(home, home / "app", _sid(7), _talk(7, "Check after restart."))
    rows = path.read_bytes().splitlines(keepends=True)
    if unknown:
        for i in (0, 1):
            row = json.loads(rows[i])
            row["payload"].pop("cwd")
            row["payload"].pop("model", None)
            rows[i] = json.dumps(row).encode() + b"\n"
    prefix = b"".join(rows[:4]) + (
        b'{"timestamp":"2026-12-15T09:02:00Z","ordinal":4,"type":"response_item","payload":'
        b'{"type":"custom_tool_call","input":"BROKEN_CANARY'
    )
    path.write_bytes(prefix.ljust(4096, b"x") + b"\n" + _RESUME + b"".join(rows[4:]))
    return _settle(path)


@pytest.mark.parametrize("workers", [1, 2])
def test_exact_recovery_normal_rules_and_revocation(tmp_path: Path, workers: int) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    path = _interrupted(home, unknown=True)
    original = path.read_bytes()
    # Trigger the parallel decoder and strict snapshot comparison.
    for i in range(10, 59 if workers == 2 else 11):
        _codex(home, home / "app", _sid(i), _talk(i))
    cfg = _cfg(workers, unknown_workspace="open", unknown_model="open",
               sources={"exclude": [str(tmp_path / "excluded")]})
    frozen = _run(home, out, cache, cfg, explain=True)
    assert frozen["open_frozen"] and frozen["written"]["open"] == 0
    key, = frozen["codex_gap_candidates"]
    assert len(key) == 64
    cfg.transcripts.recover_codex_gaps = [key]
    for _ in range(2):
        result = _run(home, out, cache, cfg)
        assert result["complete"] and result["unreadable"] == 0
        assert result["recovered_codex_gaps"] == 1 and not result["hidden"]
        text = b"".join(_md(out / "open").values())
        assert b"Job 7 is open" in text and b"Check after restart." in text
        assert b"Partial recovery" in text and b"source line 5" in text
        assert b"BROKEN_CANARY" not in text and key.encode() not in text
    assert path.read_bytes() == original
    # A new member forces an incremental pass that reuses the repaired chat.
    _codex(home, home / "app", _sid(80), _talk(80))
    warm = _run(home, out, cache, cfg)
    assert warm["incremental"]["warm"] and warm["recovered_codex_gaps"] == 1
    assert b"source line 5" in b"".join(_md(out / "open").values())
    records = list(CodexAdapter()._read_rollout(path, path.name))
    assert sum(bool(r["meta"].get("unparseable")) for r in records) == 1
    cfg.transcripts.unknown_model = "hidden"
    assert _run(home, out, cache, cfg)["hidden"] == {"model_unknown": 1}
    cfg.transcripts.unknown_model = "open"
    assert _run(home, out, cache, cfg)["complete"]
    cfg.transcripts.recover_codex_gaps = []
    revoked = _run(home, out, cache, cfg)
    assert revoked["open_frozen"] and revoked["unreadable"] == 1
    assert revoked["pending_codex_gaps"] == 1 and "codex_gap_candidates" not in revoked
    assert b"Job 7 is open" not in b"".join(_md(out / "open").values())


@pytest.mark.parametrize("edit", ["different_session", "prefix", "fragment", "resume", "ordinal",
                                  "misaligned", "glued", "bad_resume", "second_gap",
                                  "different_error"])
def test_other_damage_stays_frozen(tmp_path: Path, edit: str) -> None:
    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    path = _interrupted(home)
    cfg = _cfg(unknown_workspace="open", unknown_model="open")
    key, = _run(home, out, cache, cfg, explain=True)["codex_gap_candidates"]
    cfg.transcripts.recover_codex_gaps = [key]
    assert _run(home, out, cache, cfg)["complete"]
    data = path.read_bytes()
    if edit == "different_session":
        path = path.with_name(path.name.replace(_sid(7), _sid(8)))
    elif edit == "prefix":
        data = data.replace(b"Job 7", b"Job 8")
    elif edit == "fragment":
        data = data.replace(b"BROKEN", b"CHANGE")
    elif edit == "resume":
        data = data.replace(b"10:00:00", b"11:00:00")
    elif edit == "ordinal":
        data = data.replace(_RESUME, _RESUME.replace(b'":4,', b'":5,'))
    elif edit == "misaligned":
        data = data.replace(b"BROKEN", b"UNFINISHED")
    elif edit == "glued":
        data = data.replace(b"\n" + _RESUME, _RESUME)
    elif edit == "bad_resume":
        data = data.replace(_RESUME, b'{"type":\n')
    elif edit == "second_gap":
        data += b'{"incomplete"\n'
    elif edit == "different_error":
        path = _codex(home, home / "app", _sid(8), _talk(8))
        data = path.read_bytes() + b'{"invalid"\n'
    path.write_bytes(data)
    _settle(path)
    result = _run(home, out, cache, cfg, explain=True)
    assert result["open_frozen"] and result["unreadable"] == 1
    assert result["written"]["open"] == 0 and key not in result["codex_gap_candidates"]
    if edit in ("ordinal", "misaligned", "glued", "bad_resume", "second_gap", "different_error"):
        assert not result["codex_gap_candidates"]


def test_recovery_cli_and_local_model(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _interrupted(home)
    with pytest.raises(ConfigError):
        _cfg(recover_codex_gaps=["*"])
    config = tmp_path / "config.toml"
    config.write_text('[transcripts]\nlocal_models=["gpt-5-codex"]\n')
    args = ["transcripts", "--root", str(home), "--state-dir", str(tmp_path / "state"),
            "--config", str(config), "--out", str(tmp_path / "out"), "--explain", "--json"]

    def invoke(*extra: str) -> dict:
        out = io.StringIO()
        assert cli.run([*args, *extra], out=out, err=io.StringIO()) == 0, out.getvalue()
        return json.loads(out.getvalue())["data"]

    key, = invoke()["codex_gap_candidates"]
    result = invoke("--recover-codex-gap", key)
    assert result["complete"] and result["hidden"] == {"local_model": 1}
    assert invoke()["open_frozen"]


def test_live_append_cannot_hide_a_recovered_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_transcripts_incremental import _append, _codex_rows

    home, out, cache = tmp_path / "home", tmp_path / "out", tmp_path / "cache"
    repaired = _interrupted(home)
    shared = "An assistant reply shared by a fork. " * 7
    _append(repaired, _codex_rows(_sid(7), home / "app", [("assistant", shared)], 5))
    cfg = _cfg(unknown_workspace="open", unknown_model="open",
               sources={"exclude": [str(tmp_path / "unrelated")]})
    key, = _run(home, out, cache, cfg, explain=True)["codex_gap_candidates"]
    cfg.transcripts.recover_codex_gaps = [key]
    path = _codex(home, home / "app", _sid(8), [*_talk(8), ("assistant", shared)])
    freeze = CodexAdapter.freeze_members
    captures = []

    def append_after_freeze(self, spec, rels):
        snapshot = freeze(self, spec, rels)
        captures.append(snapshot.snapshot_id)
        if len(captures) == 1:
            _append(path, _codex_rows(_sid(8), home / "app", [("user", "new request")], 4))
        return snapshot

    monkeypatch.setattr(CodexAdapter, "freeze_members", append_after_freeze)
    result = _run(home, out, cache, cfg)
    assert result["complete"] and result["conversations"] == {"open": 2, "hidden": 0}
    assert len(captures) == 1
    assert b"new request" not in b"".join(_md(out / "open").values())
    assert _run(home, out, cache, cfg)["complete"]
    assert b"new request" in b"".join(_md(out / "open").values())


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("scope", ["file", "ancestor", "store"])
def test_explicit_rollout_exclusions_still_hide_recovered_turns(
    tmp_path: Path, scope: str, cached: bool,
) -> None:
    home, out = tmp_path / "home", tmp_path / "out"
    cache = tmp_path / "cache" if cached else None
    path = _interrupted(home)
    target = {"file": path, "ancestor": path.parent.parent, "store": home / ".codex" / "sessions"}
    cfg = _cfg(unknown_model="open", unknown_workspace="open",
               sources={"exclude": [str(target[scope])]})
    key, = _run(home, out, cache, cfg, explain=True)["codex_gap_candidates"]
    cfg.transcripts.recover_codex_gaps = [key]
    result = _run(home, out, cache, cfg)
    assert result["complete"] and result["hidden"] == {"isolated": 1}
    assert not _md(out / "open")
