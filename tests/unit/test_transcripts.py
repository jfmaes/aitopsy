"""``aitopsy transcripts``: conversations as files, a hide list and exclusion first.

Every session, workspace, name and secret here is synthetic and lives under the test's
temporary directory. The checks follow the three outcomes of a conversation: not written
(an isolated workspace), hidden (a model the owner runs, a typed ``/private``, the hide
list) and open (everything else, masked), and what happens to the output between runs.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aitopsy import transcripts
from aitopsy.config import config_from_mapping
from aitopsy.transcripts import export_transcripts

TERM = "zebracorp"  # a synthetic restricted name
SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # synthetic token shape
MARK = "QUOKKA-LEDGER"  # appears in the text of every conversation that must not be written


def _config(**privacy: Any) -> Any:
    return config_from_mapping({
        "privacy": {"restricted_terms": [TERM], **privacy},
        "sources": {"exclude": ["*/clients/*", "*/clients"]},
    })


def _session(home: Path, sid: str, cwd: Path | str | None, turns: list[tuple[str, Any]], *,
             start: str = "2026-03-01T10:00:00Z", folder: str | None = None,
             stamps: bool = True, model: str | None = None) -> Path:
    """One synthetic session file; turn ``i`` is one minute after ``start``."""
    hh, mm = int(start[11:13]), int(start[14:16])
    lines = []
    for i, (role, content) in enumerate(turns):
        total = hh * 60 + mm + i
        day = int(start[8:10]) + total // 1440
        msg: dict[str, Any] = {"role": role, "content": content}
        if model and role == "assistant":
            msg["model"] = model
        obj: dict[str, Any] = {
            "type": role, "sessionId": sid, "uuid": f"{sid}-{i}",
            "message": msg,
        }
        if stamps:
            obj["timestamp"] = (f"{start[:8]}{day:02d}T{(total // 60) % 24:02d}:"
                                f"{total % 60:02d}:00Z")
        if cwd is not None:
            obj["cwd"] = str(cwd)
        lines.append(json.dumps(obj))
    name = folder or ("-" + "-".join(cwd.parts[-2:]) if isinstance(cwd, Path) else "-nowhere")
    path = home / ".claude" / "projects" / name / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _sid(n: int) -> str:
    return f"7100{n:04d}-2222-4551-8101-121212121211"


def _ws(tmp_path: Path, *parts: str) -> Path:
    path = tmp_path.joinpath("work", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run(tmp_path: Path, config: Any = None, **kwargs: Any) -> dict[str, Any]:
    return export_transcripts(
        config or _config(), tmp_path / "out", roots=[tmp_path / "home"], time_zone="UTC",
        machine="box", **kwargs)


def _lane(tmp_path: Path, lane: str) -> Path:
    return tmp_path / "out" / lane / "box"


def _files(tmp_path: Path, lane: str) -> list[Path]:
    root = _lane(tmp_path, lane)
    return sorted(p for p in root.rglob("*.md") if "days" not in p.parts) if root.is_dir() else []


def _file_inspect_text(path: Path) -> str:
    if path.suffix == ".sqlite":
        return path.read_bytes().decode("latin-1")
    return path.read_text(encoding="utf-8")


def _open_text(tmp_path: Path) -> str:
    """Everything a reader of the open folder can see: names and contents (including SQLite)."""
    root = tmp_path / "out" / "open"
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
    return "\n".join(f"{p}\n{_file_inspect_text(p)}" for p in files)


def _all_text(tmp_path: Path) -> str:
    out = tmp_path / "out"
    files = sorted(p for p in out.rglob("*") if p.is_file()) if out.is_dir() else []
    return "\n".join(_file_inspect_text(p) for p in files)


PLAN = [
    ("user", "Please plan the parser rewrite for the ledger module."),
    ("assistant", [
        {"type": "thinking", "thinking": "HIDDEN_THOUGHT about the ledger."},
        {"type": "text", "text": "Plan: split the tokenizer first."},
        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls src"}},
    ]),
    ("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "TOOL_OUTPUT_LINE"}]),
    ("assistant", "Done. We decided to split the tokenizer."),
]


def test_open_conversation_is_one_readable_file_with_a_day_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(1), _ws(tmp_path, "alpha"), [("user", "yes"), *PLAN],
             start="2026-03-01T23:58:00Z")
    result = _run(tmp_path)
    assert result["complete"] and result["conversations"] == {"open": 1, "hidden": 0}, result
    (path,) = _files(tmp_path, "open")
    text = path.read_text(encoding="utf-8")
    assert path.parent == _lane(tmp_path, "open") / "2026" / "03"
    assert path.name.startswith("2026-03-01_alpha-")
    assert "## You · 2026-03-01 23:58" in text and "## Assistant" in text
    assert "We decided to split the tokenizer." in text
    assert "HIDDEN_THOUGHT" not in text and "TOOL_OUTPUT_LINE" not in text
    assert "tool calls or results left out" in text
    # The title skips the bare confirmation the conversation opens with.
    assert "\n# Please plan the parser rewrite" in text
    # Active on both sides of midnight: listed on each day, by the times of its turns.
    days = _lane(tmp_path, "open") / "days"
    assert sorted(p.name for p in days.iterdir()) == ["2026-03-01.md", "2026-03-02.md"]
    first = (days / "2026-03-01.md").read_text(encoding="utf-8")
    assert "| 23:58 | alpha-" in first and f"(../2026/03/{path.name})" in first
    assert "1 from claude_code" in first
    assert not _files(tmp_path, "hidden")


@pytest.mark.parametrize("case", ["excluded_path", "restricted_workspace", "tool_paths",
                                  "unknown_workspace", "second_workspace"])
def test_a_conversation_that_cannot_be_cleared_is_written_nowhere(
    tmp_path: Path, case: str
) -> None:
    home = tmp_path / "home"
    turns = [("user", f"Summarize the {MARK} figures."), ("assistant", f"{MARK} is ready.")]
    cwd: Path | None = _ws(tmp_path, "alpha")
    expect = case
    if case == "excluded_path":
        cwd = _ws(tmp_path, "clients", "acme")
    elif case == "restricted_workspace":
        cwd, expect = _ws(tmp_path, f"{TERM}-portal"), None
    elif case == "tool_paths":
        target = _ws(tmp_path, "clients", "acme") / "notes.txt"
        turns.insert(1, ("assistant", [{"type": "tool_use", "id": "t", "name": "Read",
                                        "input": {"file_path": str(target)}}]))
    elif case == "unknown_workspace":
        cwd = None
    path = _session(home, _sid(2), cwd, turns)
    if case == "second_workspace":  # it starts at home and moves into an excluded folder
        lines = path.read_text(encoding="utf-8").splitlines()
        last = json.loads(lines[-1])
        last["cwd"] = str(_ws(tmp_path, "clients", "acme"))
        path.write_text("\n".join([*lines[:-1], json.dumps(last)]) + "\n", encoding="utf-8")
        expect = "excluded_path"
    result = _run(tmp_path)
    assert not _files(tmp_path, "open") and not _files(tmp_path, "hidden")
    assert MARK not in _all_text(tmp_path)
    if expect is None:  # its folder names the restricted term: the store never lists it
        assert result["not_written"] == {} and result["conversations_read"] == 0, result
    else:
        assert result["not_written"] == {expect: 1}, result


def test_hide_list_moves_a_conversation_out_of_the_open_folder(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(3), _ws(tmp_path, "alpha"), PLAN)
    _session(home, _sid(4), _ws(tmp_path, "journal"),
             [("user", f"Keep {MARK} to myself."), ("assistant", "Noted.")])
    first = _run(tmp_path)
    assert len(_files(tmp_path, "open")) == 2 and first["conversations"]["hidden"] == 0
    hide = tmp_path / "out" / "hide.txt"
    hide.write_text("# my private notes\n*/work/journal\n", encoding="utf-8")
    second = _run(tmp_path)
    (kept,) = _files(tmp_path, "open")
    (moved,) = _files(tmp_path, "hidden")
    assert "alpha" in kept.name and "journal" in moved.name
    open_text = "\n".join(p.read_text(encoding="utf-8")
                          for p in (tmp_path / "out" / "open").rglob("*.md"))
    assert MARK not in open_text and "journal" not in open_text
    assert MARK in moved.read_text(encoding="utf-8")
    assert second["removed"] == 1 and second["hide_patterns"] == 1
    assert second["hidden"] == {"hide_list": 1}
    assert (_lane(tmp_path, "hidden") / "days" / "2026-03-01.md").is_file()


def test_secrets_are_masked_in_open_files_only(tmp_path: Path) -> None:
    home = tmp_path / "home"
    turns = [("user", f"Use the token {SECRET} for the upload."),
             ("assistant", f"I stored {SECRET} in the environment.")]
    _session(home, _sid(5), _ws(tmp_path, "alpha"), turns)
    _run(tmp_path, config=_config(parameterize_secrets=False))
    (path,) = _files(tmp_path, "open")
    text = path.read_text(encoding="utf-8")
    assert SECRET not in text and "for the upload" in text
    assert SECRET not in _all_text(tmp_path)


def test_naming_a_restricted_term_in_conversation_is_no_reason(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(2), _ws(tmp_path, "alpha"),
             [("user", f"Draft a note to the {TERM} team about {MARK}."),
              ("assistant", f"Here is the note for {TERM}.")])
    result = _run(tmp_path)
    (path,) = _files(tmp_path, "open")
    assert MARK in path.read_text(encoding="utf-8") and result["not_written"] == {}


def test_isolated_workspaces_can_be_kept_hidden_instead(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(2), _ws(tmp_path, "clients", "acme"),
             [("user", f"Summarize the {MARK} figures."), ("assistant", "Done.")])
    result = _run(tmp_path, isolated="hidden")
    (path,) = _files(tmp_path, "hidden")
    assert MARK in path.read_text(encoding="utf-8") and not _files(tmp_path, "open")
    assert result["hidden"] == {"isolated": 1} and result["not_written"] == {}
    again = _run(tmp_path)  # the default again: isolated, so no longer written
    assert not _files(tmp_path, "hidden") and again["removed"] == 2  # it and its day file
    assert MARK not in _all_text(tmp_path)


def test_hidden_mode_also_reads_the_session_folders_the_rules_refuse(tmp_path: Path) -> None:
    home = tmp_path / "home"
    turns = [("user", f"Summarize the {MARK} figures."), ("assistant", "Done.")]
    _session(home, _sid(30), _ws(tmp_path, f"{TERM}-portal"), turns)
    # Its folder names the restricted term, its messages name an ordinary workspace.
    _session(home, _sid(31), _ws(tmp_path, "alpha"), turns, folder=f"-work-{TERM}-vault")
    _session(home, _sid(32), _ws(tmp_path, "beta"), PLAN)
    skipped = _run(tmp_path)
    assert skipped["conversations_read"] == 1 and MARK not in _all_text(tmp_path)
    result = _run(tmp_path, isolated="hidden")
    assert result["conversations_read"] == 3, result
    assert len(_files(tmp_path, "hidden")) == 2 and len(_files(tmp_path, "open")) == 1
    assert result["hidden"] == {"isolated": 2}
    open_text = "\n".join(p.read_text(encoding="utf-8")
                          for p in (tmp_path / "out" / "open").rglob("*.md"))
    assert MARK not in open_text and TERM not in open_text


def test_hidden_mode_keeps_a_conversation_without_a_workspace_hidden(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(33), None, [("user", f"Explain {MARK}."), ("assistant", "A ledger.")])
    assert _run(tmp_path)["not_written"] == {"unknown_workspace": 1}
    result = _run(tmp_path, isolated="hidden")
    (path,) = _files(tmp_path, "hidden")
    assert MARK in path.read_text(encoding="utf-8") and not _files(tmp_path, "open")
    assert result["hidden"] == {"unknown_workspace": 1} and result["not_written"] == {}


def _model_session(home: Path, sid: str, cwd: Path, model: str) -> Path:
    path = _session(home, sid, cwd, [("user", f"Explain {MARK} to me, case {sid[:8]}."),
                                     ("assistant", f"It is a ledger, case {sid[:8]}.")])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[1]["message"]["model"] = model
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_a_conversation_with_a_model_the_owner_runs_stays_hidden(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _model_session(home, _sid(20), _ws(tmp_path, "alpha"), "DeepSeek-V4-Local")
    _model_session(home, _sid(21), _ws(tmp_path, "beta"), "hosted-model-9")
    hide = tmp_path / "hide.txt"
    hide.write_text("model: deepseek*   # runs on my own hardware\nmodel: glm*\n",
                    encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    (local,) = _files(tmp_path, "hidden")
    (hosted,) = _files(tmp_path, "open")
    assert "alpha" in local.name and "beta" in hosted.name
    assert result["hidden"] == {"local_model": 1} and result["local_model_patterns"] == 2
    assert "alpha" not in "\n".join(
        p.read_text(encoding="utf-8") for p in (tmp_path / "out" / "open").rglob("*.md"))


def _opencode(home: Path, cwd: Path, model: str | None) -> None:
    path = home / ".local" / "share" / "opencode" / "opencode.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, title TEXT, directory TEXT,"
        " time_created INTEGER);"
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,"
        " data TEXT);"
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,"
        " time_created INTEGER, data TEXT);")
    conn.execute("INSERT INTO session VALUES ('s1', NULL, 'chat', ?, 1772359200000)", (str(cwd),))
    reply = {"role": "assistant", **({"modelID": model} if model else {})}
    conn.execute("INSERT INTO message VALUES ('m1', 's1', 1772359200000, ?)",
                 (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO message VALUES ('m2', 's1', 1772359260000, ?)", (json.dumps(reply),))
    conn.execute("INSERT INTO part VALUES ('p1', 'm1', 's1', 1772359200000, ?)",
                 (json.dumps({"type": "text", "text": f"Explain {MARK} to me."}),))
    conn.execute("INSERT INTO part VALUES ('p2', 'm2', 's1', 1772359260000, ?)",
                 (json.dumps({"type": "text", "text": "It is a ledger."}),))
    conn.commit()
    conn.close()


@pytest.mark.parametrize(("model", "lane", "why"), [
    ("glm-5-local", "hidden", "local_model"), ("hosted-model-9", "open", None),
    (None, "hidden", "model_unknown")])
def test_second_store_is_placed_by_its_model(
    tmp_path: Path, model: str | None, lane: str, why: str | None
) -> None:
    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), model)
    hide = tmp_path / "hide.txt"
    hide.write_text("model: glm*\n", encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    (path,) = _files(tmp_path, lane)
    assert MARK in path.read_text(encoding="utf-8"), result
    assert not _files(tmp_path, "open" if lane == "hidden" else "hidden")
    assert result["hidden"] == ({why: 1} if why else {}), result
    assert "harness: opencode" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(("typed", "lane"), [
    ("/private", "hidden"), ("  /private this one is mine", "hidden"),
    ("<command-name>/private</command-name>", "hidden"),
    ("look in /private/var/tmp for the file", "open"), ("keep this private", "open")])
def test_typing_the_marker_keeps_the_conversation_hidden(
    tmp_path: Path, typed: str, lane: str
) -> None:
    home = tmp_path / "home"
    _session(home, _sid(22), _ws(tmp_path, "alpha"),
             [("user", f"Explain {MARK} to me."), ("assistant", "It is a ledger."),
              ("user", typed), ("assistant", "Understood.")])
    result = _run(tmp_path)
    assert len(_files(tmp_path, lane)) == 1, result
    assert not _files(tmp_path, "open" if lane == "hidden" else "hidden")
    assert result["hidden"] == ({"marker": 1} if lane == "hidden" else {})


def test_second_run_rewrites_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(6), _ws(tmp_path, "alpha"), PLAN)
    _session(home, _sid(7), _ws(tmp_path, "beta"), TALK, start="2026-03-02T09:00:00Z")
    first = _run(tmp_path)
    assert len(_files(tmp_path, "open")) == 2 and first["written"]["open"] == 4  # + two days
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "out").rglob("*.md")}
    second = _run(tmp_path)
    assert second["written"] == {"open": 0, "hidden": 0} and second["unchanged"] == 4, second
    assert second["removed"] == 0
    assert stamps == {p: p.stat().st_mtime_ns for p in (tmp_path / "out").rglob("*.md")}


def test_an_unreadable_store_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    _session(home, _sid(8), _ws(tmp_path, "alpha"), PLAN)
    real = transcripts.scan

    def truncated(*args: Any, **kwargs: Any) -> Any:
        import dataclasses

        return dataclasses.replace(real(*args, **kwargs), truncated=True)

    monkeypatch.setattr(transcripts, "scan", truncated)
    result = _run(tmp_path)
    assert result["complete"] is False and result["open_frozen"] is True
    assert not _files(tmp_path, "open")  # an incomplete run adds nothing to open/


def test_turns_without_a_usable_time_are_not_placed_on_a_day(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(10), _ws(tmp_path, "alpha"), PLAN, stamps=False)
    result = _run(tmp_path)
    (path,) = _files(tmp_path, "open")
    assert path.parent.name == "undated" and result["undated"] == 1
    assert not (_lane(tmp_path, "open") / "days").exists()
    assert "first_activity: unknown" in path.read_text(encoding="utf-8")


def test_a_copied_session_is_written_once(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "alpha")
    original = _session(home, _sid(11), ws, PLAN)
    copy = original.with_name(f"{_sid(12)}.jsonl")
    copy.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
    result = _run(tmp_path)
    assert len(_files(tmp_path, "open")) == 1, result


def test_a_thread_no_person_typed_goes_to_its_own_folder(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = _ws(tmp_path, "alpha")
    _session(home, _sid(13), ws, PLAN)
    sub = home / ".claude" / "projects" / "-work-alpha" / _sid(13) / "subagents" / "agent-a.jsonl"
    sub.parent.mkdir(parents=True)
    rows = [("user", "Search the repository for tokenizer call sites."),
            ("assistant", "Found three call sites in the lexer.")]
    sub.write_text("".join(json.dumps({
        "type": role, "sessionId": _sid(13), "uuid": f"sub-{i}", "isSidechain": True,
        "cwd": str(ws), "timestamp": f"2026-03-01T10:1{i}:00Z",
        "message": {"role": role, "content": content},
    }) + "\n" for i, (role, content) in enumerate(rows)), encoding="utf-8")
    _run(tmp_path)
    names = [p.relative_to(_lane(tmp_path, "open")).parts[0] for p in _files(tmp_path, "open")]
    assert sorted(names) == ["2026", "delegated"]
    day = (_lane(tmp_path, "open") / "days" / "2026-03-01.md").read_text(encoding="utf-8")
    assert "## Started by an agent" in day and "(../delegated/2026/03/" in day


def test_the_copies_made_to_read_the_stores_are_gone_after_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    home = tmp_path / "home"
    _session(home, _sid(40), _ws(tmp_path, "alpha"),
             [("user", f"Explain {MARK}."), ("assistant", "A ledger.")])
    result = _run(tmp_path)
    assert len(_files(tmp_path, "open")) == 1
    assert list(scratch.iterdir()) == [], result
    assert result["scratch_removed"] is True


def test_unknown_time_zone_is_a_usage_error(tmp_path: Path) -> None:
    from aitopsy.errors import UsageError

    with pytest.raises(UsageError):
        export_transcripts(_config(), tmp_path / "out", roots=[tmp_path / "home"],
                           time_zone="Nowhere/Never")


def test_command_runs_without_a_board(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from aitopsy import cli

    home = tmp_path / "home"
    _session(home, _sid(14), _ws(tmp_path, "alpha"), PLAN)
    state = tmp_path / "state"
    code = cli.main(["--json", "--state-dir", str(state), "transcripts", "--out",
                     str(tmp_path / "out"), "--root", str(home), "--tz", "UTC",
                     "--machine", "box"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["ok"] is True, data
    assert data["data"]["conversations"]["open"] == 1 and data["data"]["days"] == 1
    assert not (state / "blackboard.sqlite").exists()


# -- findings of the first code review: each was reproduced before it was fixed ----------
TALK = [("user", f"Summarize the {MARK} figures for me please."),
        ("assistant", f"The {MARK} figures are up eleven percent on the previous quarter.")]
HIDE_GLM = "model: glm*\n"


def _append(path: Path, sid: str, cwd: Path, content: Any, n: int = 9) -> None:
    row = {"type": "user", "sessionId": sid, "uuid": f"{sid}-x{n}", "cwd": str(cwd),
           "timestamp": f"2026-03-01T11:{n:02d}:00Z",
           "message": {"role": "user", "content": content}}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def test_a_lost_index_or_an_interrupted_run_cannot_leave_a_marked_conversation_open(
    tmp_path: Path
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    path = _session(home, _sid(50), ws, TALK)
    _run(tmp_path)
    (written,) = _files(tmp_path, "open")
    assert MARK in _open_text(tmp_path)
    for item in (tmp_path / "out").iterdir():  # whatever the export keeps between runs
        if item.is_file():
            item.unlink()
    written.with_name(written.name + ".part").write_text(f"{MARK} half written", encoding="utf-8")
    _append(path, _sid(50), ws, "/private")
    _run(tmp_path)
    assert MARK not in _open_text(tmp_path)
    assert len(_files(tmp_path, "hidden")) == 1


def test_a_copy_in_an_ordinary_folder_follows_the_isolated_original(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    original = _session(home, _sid(51), ws, TALK, folder=f"-work-{TERM}-vault")
    copy = home / ".claude" / "projects" / "-work-alpha" / f"{_sid(52)}.jsonl"
    copy.parent.mkdir(parents=True)
    copy.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
    result = _run(tmp_path, isolated="hidden")
    assert MARK not in _open_text(tmp_path), result
    assert not _files(tmp_path, "open")


def test_copies_that_disagree_about_the_model_are_hidden(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    hosted = _model_session(home, _sid(53), ws, "hosted-model-9")
    rows = [json.loads(line) for line in hosted.read_text(encoding="utf-8").splitlines()]
    rows[1]["message"]["model"] = "glm-5-local"
    hosted.with_name(f"{_sid(54)}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    hide = tmp_path / "hide.txt"
    hide.write_text(HIDE_GLM, encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path), result


def test_the_marker_counts_beside_an_attachment(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    path = _session(home, _sid(55), ws, TALK)
    _append(path, _sid(55), ws, [
        {"type": "text", "text": "/private"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}])
    result = _run(tmp_path)
    assert MARK not in _open_text(tmp_path), result
    assert result["hidden"] == {"marker": 1}


def test_a_marked_conversation_takes_its_sub_agents_with_it(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    path = _session(home, _sid(56), ws, [("user", "Plan the quarterly review for me."),
                                         ("assistant", "Here is the plan for the review.")])
    _append(path, _sid(56), ws, "/private")
    sub = path.parent / _sid(56) / "subagents" / "agent-a.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text("".join(json.dumps({
        "type": role, "sessionId": _sid(56), "uuid": f"sub-{i}", "isSidechain": True,
        "cwd": str(ws), "timestamp": f"2026-03-01T10:1{i}:00Z",
        "message": {"role": role, "content": content},
    }) + "\n" for i, (role, content) in enumerate(TALK)), encoding="utf-8")
    result = _run(tmp_path)
    assert MARK not in _open_text(tmp_path), result
    assert not _files(tmp_path, "open") and len(_files(tmp_path, "hidden")) == 2


def test_a_sub_agent_on_a_local_model_does_not_hide_its_hosted_parent(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    path = _model_session(home, _sid(57), ws, "hosted-model-9")
    sub = path.parent / _sid(57) / "subagents" / "agent-a.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text("".join(json.dumps({
        "type": role, "sessionId": _sid(57), "uuid": f"sub-{i}", "isSidechain": True,
        "cwd": str(ws), "timestamp": f"2026-03-01T10:1{i}:00Z",
        "message": {"role": role, "content": content,
                    **({"model": "glm-5-local"} if role == "assistant" else {})},
    }) + "\n" for i, (role, content) in enumerate(
        [("user", "Count the tokenizer call sites."), ("assistant", "There are three of them.")]
    )), encoding="utf-8")
    hide = tmp_path / "hide.txt"
    hide.write_text(HIDE_GLM, encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert len(_files(tmp_path, "open")) == 1 and len(_files(tmp_path, "hidden")) == 1, result
    assert "three of them" not in _open_text(tmp_path) and MARK in _open_text(tmp_path)


def test_a_windows_workspace_is_matched_in_the_form_the_exclusion_uses(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(58), "D:\\Secret\\Project", TALK, folder="-d-other")
    config = config_from_mapping({"sources": {"exclude": ["D:\\Secret"]}})
    result = _run(tmp_path, config=config)
    assert MARK not in _all_text(tmp_path), result
    assert result["not_written"] == {"excluded_path": 1}


@pytest.mark.parametrize("target", [
    "../clients/acme/notes.md", "/srv/My Documents/clients/acme/notes.md",
    "clients\\acme\\notes.md"])
def test_tool_paths_that_are_relative_or_hold_spaces_still_isolate(
    tmp_path: Path, target: str
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    turns = [TALK[0], ("assistant", [{"type": "tool_use", "id": "t", "name": "Read",
                                      "input": {"file_path": target}}]), TALK[1]]
    _session(home, _sid(59), ws, turns)
    result = _run(tmp_path)
    assert MARK not in _all_text(tmp_path), result
    assert result["not_written"] == {"tool_paths": 1}


def test_a_model_name_with_a_provider_prefix_matches_its_pattern(tmp_path: Path) -> None:
    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), "local/glm-5-local")
    hide = tmp_path / "hide.txt"
    hide.write_text(HIDE_GLM, encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path) and result["hidden"] == {"local_model": 1}, result


def test_no_model_on_record_is_never_open_in_a_store_that_can_use_local_models(
    tmp_path: Path
) -> None:
    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), None)
    result = _run(tmp_path)  # no hide list at all
    assert MARK not in _open_text(tmp_path) and result["hidden"] == {"model_unknown": 1}, result


def test_each_run_leaves_only_what_it_wrote(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(60), _ws(tmp_path, "alpha"), PLAN)
    gone = _session(home, _sid(61), _ws(tmp_path, "beta"), TALK, start="2026-03-02T09:00:00Z")
    _run(tmp_path)
    (stray_home,) = {p.parent for p in _files(tmp_path, "open") if "alpha" in p.name}
    (stray_home / "left-behind.md").write_text(f"{MARK} stray", encoding="utf-8")
    gone.unlink()
    result = _run(tmp_path)
    (left,) = _files(tmp_path, "open")
    assert "alpha" in left.name and MARK not in _open_text(tmp_path), result
    assert result["removed"] >= 2


def test_a_run_that_finds_nothing_leaves_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _session(home, _sid(62), _ws(tmp_path, "alpha"), TALK)
    _run(tmp_path)
    assert MARK in _open_text(tmp_path)
    empty = tmp_path / "empty-home"
    empty.mkdir()
    result = export_transcripts(_config(), tmp_path / "out", roots=[empty], time_zone="UTC",
                                machine="box")
    assert result["conversations_read"] == 0 and _open_text(tmp_path) == ""


def test_hidden_mode_hides_what_the_exclusions_would_have_kept_out_of_a_conversation(
    tmp_path: Path
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    _session(home, _sid(63), ws, TALK)  # excluded as a file, in an ordinary folder
    _session(home, _sid(64), _ws(tmp_path, "beta"), PLAN)  # an ordinary one beside it
    storage = home / ".local" / "share" / "opencode" / "storage"

    def put(rel: str, data: dict[str, Any]) -> None:
        target = storage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding="utf-8")

    put("session/proj1/ses_a.json", {"id": "ses_a", "title": "chat", "directory": str(ws),
                                     "time": {"created": 1_772_359_200_000}})
    put("message/ses_a/msg_1.json", {"id": "msg_1", "role": "user",
                                     "time": {"created": 1_772_359_200_001}})
    put("message/ses_a/msg_2.json", {"id": "msg_2", "role": "assistant", "modelID": "hosted-9",
                                     "time": {"created": 1_772_359_200_002}})
    put("part/msg_1/prt_1.json", {"id": "prt_1", "type": "text", "text": "What is in the vault?"})
    put("part/msg_2/prt_2.json", {"id": "prt_2", "type": "text",
                                  "text": "The vault holds the OKAPI-REGISTER."})
    config = config_from_mapping({"sources": {
        "exclude": [f"*/{_sid(63)}.jsonl", "*/part/msg_2", "*/part/msg_2/*"]}})
    result = _run(tmp_path, config=config, isolated="hidden")
    text = _open_text(tmp_path)
    assert MARK not in text and "OKAPI-REGISTER" not in text, result
    (ordinary,) = _files(tmp_path, "open")
    assert "beta" in ordinary.name and len(_files(tmp_path, "hidden")) == 2
    assert result["hidden"] == {"isolated": 2}


# -- findings of the second code review: each was reproduced before it was fixed ---------
def test_a_fork_follows_the_branch_that_was_marked(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    first = _session(home, _sid(70), ws, [*TALK, ("user", "Now chart them by region."),
                                          ("assistant", "Here is the chart by region.")])
    shared = first.read_text(encoding="utf-8").splitlines()[:2]
    fork = first.with_name(f"{_sid(71)}.jsonl")
    fork.write_text("\n".join(shared) + "\n", encoding="utf-8")  # same turns, same ids
    _append(fork, _sid(71), ws, "Compare them with last year instead.", n=3)
    _append(fork, _sid(71), ws, "/private", n=4)
    result = _run(tmp_path)
    assert MARK not in _open_text(tmp_path), result


def test_the_same_session_in_two_stores_of_one_harness_is_one_conversation(
    tmp_path: Path
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    storage = home / ".local" / "share" / "opencode" / "storage"
    for rel, data in (
        ("session/proj1/s1.json", {"id": "s1", "title": "chat", "directory": str(ws),
                                   "time": {"created": 1_772_359_200_000}}),
        ("message/s1/m1.json", {"id": "m1", "role": "user"}),
        ("message/s1/m2.json", {"id": "m2", "role": "assistant", "modelID": "hosted-9"}),
        ("part/m1/p1.json", {"id": "p1", "type": "text", "text": f"Explain {MARK} to me."}),
        ("part/m2/p2.json", {"id": "p2", "type": "text", "text": "It is a ledger."}),
    ):
        (storage / rel).parent.mkdir(parents=True, exist_ok=True)
        (storage / rel).write_text(json.dumps(data), encoding="utf-8")
    _opencode(home, ws, "hosted-9")  # its successor store, session s1 again
    conn = sqlite3.connect(home / ".local" / "share" / "opencode" / "opencode.db")
    conn.execute("INSERT INTO message VALUES ('m3', 's1', 1772359320000, ?)",
                 (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO part VALUES ('p3', 'm3', 's1', 1772359320000, ?)",
                 (json.dumps({"type": "text", "text": "/private"}),))
    conn.commit()
    conn.close()
    result = _run(tmp_path)
    assert MARK not in _open_text(tmp_path), result


@pytest.mark.parametrize("call", ["read", "quoted", "relative"])
def test_an_excluded_folder_is_seen_in_a_tool_call_however_it_is_written(
    tmp_path: Path, call: str
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    private = _ws(tmp_path, "Private Files")
    target = private / "notes.md"
    use = {"read": {"name": "Read", "input": {"file_path": str(target)}},
           "quoted": {"name": "Bash", "input": {"command": f'cat "{target}" | head'}},
           "relative": {"name": "Read", "input": {"file_path": "../Private Files/notes.md"}}}[call]
    _session(home, _sid(72), ws, [TALK[0], ("assistant", [{"type": "tool_use", "id": "t", **use}]),
                                  TALK[1]])
    config = config_from_mapping({"sources": {"exclude": [str(private)]}})
    result = _run(tmp_path, config=config)
    assert MARK not in _all_text(tmp_path), result
    assert result["not_written"] == {"tool_paths": 1}


def test_a_provider_pattern_matches_a_store_that_records_the_provider_apart(
    tmp_path: Path
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    _opencode(home, ws, "qwen3:8b")
    conn = sqlite3.connect(home / ".local" / "share" / "opencode" / "opencode.db")
    conn.execute("UPDATE message SET data = ? WHERE id = 'm2'", (json.dumps(
        {"role": "assistant", "modelID": "qwen3:8b", "providerID": "ollama"}),))
    conn.commit()
    conn.close()
    hide = tmp_path / "hide.txt"
    hide.write_text("model: ollama/*\n", encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path) and result["hidden"] == {"local_model": 1}, result


def test_a_model_pattern_matches_the_name_with_its_tag() -> None:
    assert transcripts.model_matches("ollama/qwen3:8b", ["qwen3:8b"])
    assert transcripts.model_matches("ollama/qwen3:8b", ["qwen3"])
    assert transcripts.model_matches("ollama/qwen3:8b", ["ollama/*"])
    assert not transcripts.model_matches("hosted/qwen-max", ["qwen3*"])


def test_a_failed_run_leaves_nothing_of_a_newly_marked_conversation_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    path = _session(home, _sid(73), _ws(tmp_path, "alpha"), TALK)
    _session(home, _sid(74), _ws(tmp_path, "beta"), PLAN)
    _run(tmp_path)
    assert MARK in _open_text(tmp_path)
    _append(path, _sid(73), _ws(tmp_path, "alpha"), "/private")

    def fail(root: Path, wanted: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(transcripts, "_fill", fail)
    with pytest.raises(OSError):
        _run(tmp_path)
    assert MARK not in _open_text(tmp_path)  # not in a file, not in a day file


@pytest.mark.parametrize("mode", ["skip", "hidden"])
def test_a_folder_isolated_since_the_last_run_leaves_the_open_folder(
    tmp_path: Path, mode: str
) -> None:
    home = tmp_path / "home"
    _session(home, _sid(75), _ws(tmp_path, "okapi-notes"), TALK)
    _run(tmp_path, isolated=mode)
    assert MARK in _open_text(tmp_path)
    config = config_from_mapping({"privacy": {"restricted_terms": ["okapi*"]}})
    result = _run(tmp_path, config=config, isolated=mode)
    assert MARK not in _open_text(tmp_path), result
    assert len(_files(tmp_path, "hidden")) == (1 if mode == "hidden" else 0), result


def test_a_hide_list_that_was_asked_for_has_to_exist(tmp_path: Path) -> None:
    from aitopsy.errors import UsageError

    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), "glm-5-local")
    with pytest.raises(UsageError):
        _run(tmp_path, hide_list=tmp_path / "gone.txt")
    assert not (tmp_path / "out" / "open").exists()


def test_two_runs_into_one_folder_do_not_overlap(tmp_path: Path) -> None:
    from aitopsy.errors import AitopsyError

    _session(tmp_path / "home", _sid(76), _ws(tmp_path, "alpha"), TALK)
    (tmp_path / "out").mkdir()
    with transcripts.run_lock(tmp_path / "out", "box"), pytest.raises(AitopsyError):
        _run(tmp_path)
    assert not (tmp_path / "out" / "open").exists()
    assert _run(tmp_path)["conversations"]["open"] == 1  # released: the next run goes through


@pytest.mark.parametrize("name", [".", "..", "..."])
def test_a_machine_name_cannot_point_outside_its_own_folder(tmp_path: Path, name: str) -> None:
    from aitopsy.errors import UsageError

    home = tmp_path / "home"
    _session(home, _sid(77), _ws(tmp_path, "alpha"), TALK)
    _run(tmp_path)
    before = _open_text(tmp_path)
    with pytest.raises(UsageError):
        export_transcripts(_config(), tmp_path / "out", roots=[tmp_path / "empty"],
                           time_zone="UTC", machine=name)
    assert _open_text(tmp_path) == before  # the files of machine "box" are untouched


def test_a_hide_list_pattern_reaches_the_copies_of_what_it_names(tmp_path: Path) -> None:
    home = tmp_path / "home"
    original = _session(home, _sid(78), _ws(tmp_path, "journal"), TALK)
    copy = home / ".claude" / "projects" / "-work-alpha" / f"{_sid(79)}.jsonl"
    copy.parent.mkdir(parents=True)
    copy.write_text(original.read_text(encoding="utf-8").replace(
        str(_ws(tmp_path, "journal")), str(_ws(tmp_path, "alpha"))), encoding="utf-8")
    hide = tmp_path / "hide.txt"
    hide.write_text("*/work/journal\n", encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path), result


# -- findings of the third code review: the omissions (the design limits are in the docs) --
def test_a_provider_pattern_matches_a_model_name_that_holds_slashes(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    _opencode(home, ws, "x")
    conn = sqlite3.connect(home / ".local" / "share" / "opencode" / "opencode.db")
    conn.execute("UPDATE message SET data = ? WHERE id = 'm2'", (json.dumps(
        {"role": "assistant", "modelID": "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M",
         "providerID": "ollama"}),))
    conn.commit()
    conn.close()
    hide = tmp_path / "hide.txt"
    hide.write_text("model: ollama/*\n", encoding="utf-8")
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path) and result["hidden"] == {"local_model": 1}, result


def test_a_hide_list_saved_with_a_byte_order_mark_still_applies(tmp_path: Path) -> None:
    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), "glm-5-local")
    hide = tmp_path / "hide.txt"
    hide.write_bytes(b"\xef\xbb\xbf" + HIDE_GLM.encode("utf-8"))
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path) and result["hidden"] == {"local_model": 1}, result


def test_a_run_that_could_not_read_a_store_adds_nothing_to_the_open_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _session(home, _sid(80), _ws(tmp_path, "alpha"), PLAN)
    _run(tmp_path)
    kept = _open_text(tmp_path)
    _session(home, _sid(81), _ws(tmp_path, "beta"), TALK,  # new since, and readable
             start="2026-03-05T09:00:00Z")
    real = transcripts.scan

    def truncated(*args: Any, **kwargs: Any) -> Any:
        import dataclasses

        return dataclasses.replace(real(*args, **kwargs), truncated=True)

    monkeypatch.setattr(transcripts, "scan", truncated)
    result = _run(tmp_path)
    assert result["complete"] is False and result["open_frozen"] is True
    assert MARK not in _open_text(tmp_path) and _open_text(tmp_path) == kept
    monkeypatch.setattr(transcripts, "scan", real)
    assert _run(tmp_path)["conversations"]["open"] == 2 and MARK in _open_text(tmp_path)


def test_a_listed_session_keeps_its_sub_agents_hidden_after_it_is_gone(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    parent = _session(home, _sid(82), ws, [("user", "Plan the quarterly review for me."),
                                           ("assistant", "Here is the plan for the review.")])
    sub = parent.parent / _sid(82) / "subagents" / "agent-a.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text("".join(json.dumps({
        "type": role, "sessionId": _sid(82), "uuid": f"sub-{i}", "isSidechain": True,
        "cwd": str(ws), "timestamp": f"2026-03-01T10:1{i}:00Z",
        "message": {"role": role, "content": content},
    }) + "\n" for i, (role, content) in enumerate(TALK)), encoding="utf-8")
    hide = tmp_path / "hide.txt"
    hide.write_text(f"{_sid(82)}\n", encoding="utf-8")
    assert MARK not in (_run(tmp_path, hide_list=hide) and _open_text(tmp_path))
    parent.unlink()
    result = _run(tmp_path, hide_list=hide)
    assert MARK not in _open_text(tmp_path), result


def test_a_worktree_of_an_excluded_checkout_is_isolated(tmp_path: Path) -> None:
    home = tmp_path / "home"
    main = _ws(tmp_path, "clients", "acme")
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (main / ".git" / "worktrees" / "wt" / "commondir").write_text("../..\n", encoding="utf-8")
    tree = _ws(tmp_path, "trees", "wt")
    (tree / ".git").write_text(f"gitdir: {main}/.git/worktrees/wt\n", encoding="utf-8")
    _session(home, _sid(83), tree, TALK)
    config = config_from_mapping({"sources": {"exclude": [str(main)]}})
    result = _run(tmp_path, config=config)
    assert MARK not in _all_text(tmp_path), result
    assert result["not_written"] == {"workspace": 1}


@pytest.mark.parametrize("command", [
    "cd clients && cat ledger.md", 'cat "$PWD/clients/ledger.md"', "ls ./clients"])
def test_a_shell_command_that_steps_into_an_excluded_folder_isolates(
    tmp_path: Path, command: str
) -> None:
    home, ws = tmp_path / "home", _ws(tmp_path, "alpha")
    (ws / "clients").mkdir()
    turns = [TALK[0], ("assistant", [{"type": "tool_use", "id": "t", "name": "Bash",
                                      "input": {"command": command}}]), TALK[1]]
    _session(home, _sid(84), ws, turns)
    config = config_from_mapping({"sources": {"exclude": [str(ws / "clients")]}})
    result = _run(tmp_path, config=config)
    assert MARK not in _all_text(tmp_path), result
    assert result["not_written"] == {"tool_paths": 1}


def test_isolated_open_exports_cloud_conversations_but_still_hides_local_model_and_private(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    isolated_ws = _ws(tmp_path, "clients", "acme")
    _session(home, _sid(85), isolated_ws, TALK, model="claude-sonnet-5")
    _session(home, _sid(86), isolated_ws, [("user", "/private\nKeep this local."), TALK[1]],
             model="claude-sonnet-5")
    _session(home, _sid(87), isolated_ws, [("user", "Local spark chat."), TALK[1]],
             model="deepseek-v4")
    hide = tmp_path / "hide.txt"
    hide.write_text("model: *deepseek*\n", encoding="utf-8")
    config = config_from_mapping({"sources": {"exclude": [str(isolated_ws)]}})
    result = _run(tmp_path, config=config, hide_list=hide, isolated="open")
    assert result["conversations"] == {"open": 1, "hidden": 2}, result
    assert result["not_written"] == {}, result
    assert result["hidden"] == {"local_model": 1, "marker": 1}, result
    assert MARK in _open_text(tmp_path)
    assert "Keep this local." not in _open_text(tmp_path)
    assert "Local spark chat." not in _open_text(tmp_path)


def test_utc_works_without_tzdata_and_local_zone_uses_historical_dst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC
    from zoneinfo import ZoneInfoNotFoundError

    from aitopsy.errors import UsageError

    def no_tzdata(key: str) -> Any:
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(transcripts, "ZoneInfo", no_tzdata)
    zone, label = transcripts.zone_for("UTC")
    assert zone is UTC and label == "UTC"
    local_zone, _local_label = transcripts.zone_for(None)
    sample = transcripts.datetime(2026, 7, 26, 12, 0, tzinfo=local_zone)
    assert sample.utcoffset() is not None
    assert sample.tzname() is not None
    assert sample.astimezone(UTC).tzinfo is UTC
    with pytest.raises(UsageError, match="unknown time zone"):
        transcripts.zone_for("Europe/Brussels")


def test_unknown_source_fails_before_touching_existing_mirror(tmp_path: Path) -> None:
    from aitopsy.errors import UsageError

    home = tmp_path / "home"
    _session(home, _sid(88), _ws(tmp_path, "alpha"), PLAN)
    first = _run(tmp_path)
    assert first["written"]["open"] >= 2
    before = {p: p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("*.md")}
    with pytest.raises(UsageError, match="unknown source adapter"):
        transcripts.export_transcripts(
            config_from_mapping({}),
            tmp_path / "out",
            roots=[home],
            sources=("not_a_real_adapter",),
        )
    after = {p: p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("*.md")}
    assert after == before


def test_empty_antigravity_conversations_dir_does_not_freeze_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.sources import antigravity as ag_mod

    monkeypatch.setattr(ag_mod, "protobuf_available", lambda: False)
    home = tmp_path / "home"
    (home / ".gemini" / "antigravity" / "conversations").mkdir(parents=True)
    _session(home, _sid(89), _ws(tmp_path, "alpha"), PLAN)
    result = _run(tmp_path)
    assert result["complete"] is True and result["open_frozen"] is False
    assert result["conversations"]["open"] == 1


def test_web_export_conversations_are_not_marked_delegated_and_appear_in_mcp_search(
    tmp_path: Path,
) -> None:
    from aitopsy.transcripts_mcp import TranscriptStore

    home = tmp_path / "home"
    drop = home / "Downloads" / "chatgpt-export"
    drop.mkdir(parents=True)
    export_json = drop / "conversations.json"
    export_json.write_text(
        json.dumps([
            {
                "id": "chatgpt-web-1",
                "title": "Architecture check",
                "create_time": 1772362800.0,
                "mapping": {
                    "n1": {
                        "id": "n1",
                        "parent": None,
                        "children": ["n2"],
                        "message": {
                            "id": "m1",
                            "author": {"role": "user"},
                            "create_time": 1772362800.0,
                            "content": {
                                "content_type": "text",
                                "parts": ["Explain zero-dep packaging."],
                            },
                        },
                    },
                    "n2": {
                        "id": "n2",
                        "parent": "n1",
                        "children": [],
                        "message": {
                            "id": "m2",
                            "author": {"role": "assistant"},
                            "create_time": 1772362860.0,
                            "metadata": {"model_slug": "gpt-5"},
                            "content": {
                                "content_type": "text",
                                "parts": [
                                    "Standard library wheels need zero third-party packages."
                                ],
                            },
                        },
                    },
                },
            }
        ]),
        encoding="utf-8",
    )
    result = _run(tmp_path, isolated="open")
    assert result["conversations"]["open"] == 1, result
    store = TranscriptStore(tmp_path / "out" / "open")
    hits = store.search_transcripts(query="zero-dep")
    assert hits["total_matches"] == 1
    assert not hits["matches"][0]["path"].startswith("delegated/")


def test_reserved_machine_names_long_id_uniqueness_and_part_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from aitopsy.errors import UsageError

    home = tmp_path / "home"
    ws = _ws(tmp_path, "alpha")
    for reserved in ("CON", "nul", "COM1", ".."):
        with pytest.raises(UsageError):
            transcripts.export_transcripts(
                config_from_mapping({}), tmp_path / "out", roots=[home], machine=reserved
            )

    prefix = "a" * 90
    _session(home, f"{prefix}-one", ws, [("user", "First distinct chat."), ("assistant", "One.")])
    _session(home, f"{prefix}-two", ws, [("user", "Second distinct chat."), ("assistant", "Two.")])
    res = _run(tmp_path)
    open_files = _files(tmp_path, "open")
    assert res["conversations"]["open"] == 2 and len(open_files) == 2

    # Simulated os.replace failure cleans up temporary .part file
    target_root = tmp_path / "atomic"

    def boom(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        transcripts._fill(target_root, {"2026/03/sample.md": "hello\n"})
    assert list(target_root.rglob("*.part")) == []


def test_transcripts_config_validation_and_defaults() -> None:
    from aitopsy.errors import ConfigError

    default_cfg = config_from_mapping({})
    assert default_cfg.transcripts.isolated == "skip"
    assert default_cfg.transcripts.unknown_workspace is None
    assert default_cfg.transcripts.unknown_model is None
    assert default_cfg.transcripts.tool_paths is None
    assert default_cfg.transcripts.detail == "prose"
    assert default_cfg.transcripts.local_models == []
    assert default_cfg.transcripts.hide == []

    for bad in (
        {"isolated": "bogus"},
        {"unknown_workspace": "bogus"},
        {"unknown_model": "skip"},
        {"tool_paths": "bogus"},
        {"detail": "verbose"},
        {"local_models": "deepseek*"},
        {"hide": [123]},
        {"extra_key": "nope"},
    ):
        with pytest.raises(ConfigError):
            config_from_mapping({"transcripts": bad})


def test_transcripts_config_routes_unknown_and_tool_paths_without_opening_excluded_stores(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    # 1. Store folder itself matches restricted TERM -> must never be read when isolated="skip"
    _session(
        home,
        _sid(90),
        _ws(tmp_path, "alpha"),
        [("user", "Vault secret VAULT-ONLY-TOKEN."), ("assistant", "Ack.")],
        folder=f"-work-{TERM}-vault",
    )
    # 2. Decoded cwd is in excluded clients/* -> skipped (not written anywhere)
    client_ws = _ws(tmp_path, "clients", "acme")
    _session(
        home,
        _sid(91),
        client_ws,
        [("user", "Client secret CLIENT-ONLY-TOKEN."), ("assistant", "Ack.")],
    )
    # 3. No workspace on record (e.g. web chat / unbound session) -> hidden/
    _session(
        home,
        _sid(92),
        None,
        [("user", "Unbound chat WEB-HIDDEN-TOKEN."), ("assistant", "Ack.")],
    )
    # 4. Normal workspace whose tool call touches excluded clients/* -> hidden/
    _session(
        home,
        _sid(93),
        _ws(tmp_path, "alpha"),
        [
            ("user", "Touched excluded path TOOL-HIDDEN-TOKEN."),
            (
                "assistant",
                [
                    {
                        "type": "tool_use",
                        "id": "t93",
                        "name": "Read",
                        "input": {"file_path": str(client_ws / "notes.md")},
                    }
                ],
            ),
            ("assistant", "Checked."),
        ],
    )
    # 5. Local model from [transcripts].local_models -> hidden/
    _model_session(home, _sid(94), _ws(tmp_path, "beta"), "DeepSeek-V4.1-Flash")
    # 6. Pattern from [transcripts].hide -> hidden/
    _session(
        home,
        _sid(95),
        _ws(tmp_path, "journal"),
        [("user", "Journal entry JOURNAL-HIDDEN-TOKEN."), ("assistant", "Saved.")],
    )
    # 7. Ordinary hosted chat -> open/
    _session(
        home,
        _sid(96),
        _ws(tmp_path, "gamma"),
        [("user", "Public architecture OPEN-VISIBLE-TOKEN."), ("assistant", "Ready.")],
        model="claude-sonnet-4-6",
    )
    # Also add a hide.txt pattern to confirm additive merge with [transcripts]
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "hide.txt").write_text("model: glm*\n", encoding="utf-8")

    cfg = config_from_mapping({
        "privacy": {"restricted_terms": [TERM]},
        "sources": {"exclude": ["*/clients/*", "*/clients"]},
        "transcripts": {
            "isolated": "skip",
            "unknown_workspace": "hidden",
            "tool_paths": "hidden",
            "local_models": ["*deepseek*"],
            "hide": ["*/work/journal"],
        },
    })
    res = _run(tmp_path, config=cfg)
    assert res["isolated"] == "skip"
    assert res["unknown_workspace"] == "hidden"
    assert res["tool_paths"] == "hidden"
    assert res["local_model_patterns"] == 2
    assert res["hide_patterns"] == 1
    assert res["not_written"] == {"excluded_path": 1}, res
    assert res["hidden"] == {
        "hide_list": 1,
        "local_model": 1,
        "tool_paths": 1,
        "unknown_workspace": 1,
    }, res
    assert res["conversations"] == {"open": 1, "hidden": 4}, res

    all_blob = _all_text(tmp_path)
    open_blob = _open_text(tmp_path)
    assert "VAULT-ONLY-TOKEN" not in all_blob
    assert "CLIENT-ONLY-TOKEN" not in all_blob
    for hidden_tok in ("WEB-HIDDEN-TOKEN", "TOOL-HIDDEN-TOKEN", "JOURNAL-HIDDEN-TOKEN"):
        assert hidden_tok not in open_blob
        assert hidden_tok in all_blob
    assert "OPEN-VISIBLE-TOKEN" in open_blob


def test_granular_isolation_monotonic_propagation_and_cli_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from aitopsy import cli

    home = tmp_path / "home"
    client_ws = _ws(tmp_path, "clients", "acme")
    normal_ws = _ws(tmp_path, "alpha")

    # Parent in hard-excluded workspace (skip); sub-agent in normal_ws touching tool_paths (hidden).
    # Monotonic propagation must keep BOTH at skip (neither written to hidden/ nor open/).
    parent = _session(
        home,
        _sid(97),
        client_ws,
        [("user", "Parent CLIENT-PARENT-TOK."), ("assistant", "Delegating.")],
    )
    sub = parent.parent / _sid(97) / "subagents" / "agent-sub.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text(
        "\n".join([
            json.dumps({
                "type": "user",
                "sessionId": _sid(97),
                "uuid": "sub97-0",
                "isSidechain": True,
                "cwd": str(normal_ws),
                "timestamp": "2026-03-01T10:10:00Z",
                "message": {"role": "user", "content": "Sub CLIENT-SUB-TOK."},
            }),
            json.dumps({
                "type": "assistant",
                "sessionId": _sid(97),
                "uuid": "sub97-1",
                "isSidechain": True,
                "cwd": str(normal_ws),
                "timestamp": "2026-03-01T10:11:00Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tsub",
                            "name": "Read",
                            "input": {"file_path": str(client_ws / "a.txt")},
                        },
                        {"type": "text", "text": "Sub done CLIENT-SUB-TOK."},
                    ],
                },
            }),
        ])
        + "\n",
        encoding="utf-8",
    )

    # Plus one standalone unknown-workspace chat to verify CLI overrides vs config.toml
    _session(
        home,
        _sid(98),
        None,
        [
            ("user", "Standalone web chat CLI-UNK-TOK."),
            (
                "assistant",
                [
                    {"type": "thinking", "thinking": "CLI-FULL-THOUGHT-TOK"},
                    {"type": "text", "text": "Web answer."},
                ],
            ),
        ],
    )

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[sources]\nexclude = ["*/clients/*", "*/clients"]\n\n'
        '[transcripts]\nisolated = "skip"\nunknown_workspace = "hidden"\n'
        'tool_paths = "hidden"\ndetail = "full"\n',
        encoding="utf-8",
    )
    state = tmp_path / "state"
    code = cli.main([
        "--json",
        "--config",
        str(cfg_path),
        "--state-dir",
        str(state),
        "transcripts",
        "--out",
        str(tmp_path / "out"),
        "--root",
        str(home),
        "--tz",
        "UTC",
        "--machine",
        "box",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["ok"] is True, payload
    data = payload["data"]
    assert data["detail"] == "full"
    assert data["conversations"] == {"open": 0, "hidden": 1}, data
    assert data["not_written"] == {"excluded_path": 2}, data
    all_blob = _all_text(tmp_path)
    assert "CLIENT-PARENT-TOK" not in all_blob and "CLIENT-SUB-TOK" not in all_blob
    assert "CLI-UNK-TOK" in all_blob and "CLI-FULL-THOUGHT-TOK" in all_blob

    # Explicit CLI flags override [transcripts] config values
    code2 = cli.main([
        "--json",
        "--config",
        str(cfg_path),
        "--state-dir",
        str(state),
        "transcripts",
        "--out",
        str(tmp_path / "out"),
        "--root",
        str(home),
        "--tz",
        "UTC",
        "--machine",
        "box",
        "--unknown-model",
        "open",
        "--unknown-workspace",
        "skip",
        "--tool-paths",
        "skip",
        "--detail",
        "prose",
    ])
    payload2 = json.loads(capsys.readouterr().out)
    assert code2 == 0 and payload2["ok"] is True, payload2
    data2 = payload2["data"]
    assert data2["detail"] == "prose"
    assert data2["unknown_workspace"] == "skip" and data2["tool_paths"] == "skip"
    assert data2["unknown_model"] == "open"
    assert data2["conversations"] == {"open": 0, "hidden": 0}, data2
    assert _all_text(tmp_path) == ""


def test_spread_does_not_overwrite_known_clean_workspace_with_unknown() -> None:
    """A workspace-less sibling/subagent must not taint a known clean workspace as R_UNKNOWN."""
    from aitopsy.transcripts import R_UNKNOWN, R_WORKSPACE, IsolationPolicy, _Conv, _spread

    policy = IsolationPolicy(isolated="hidden", unknown_workspace="hidden", tool_paths="hidden")
    known_clean = _Conv(
        conv=None,
        workspaces=["/home/user/projects/aitopsy"],
        keys=["aitopsy"],
        natives=[("codex", "s1")],
        models=["gpt-5"],
        no_model=False,
        marked=False,
        isolated=None,
        copy_of=None,
        fork_of=None,
        replies=frozenset(),
        conv_id="c1",
    )
    subagent_no_ws = _Conv(
        conv=None,
        workspaces=[],
        keys=[],
        natives=[("codex", "s2")],
        models=["gpt-5"],
        no_model=False,
        marked=False,
        isolated=R_UNKNOWN,
        copy_of=None,
        fork_of=None,
        replies=frozenset(),
        conv_id="c2",
    )
    _spread(
        [known_clean, subagent_no_ws],
        links=[(("codex", "s1"), ("codex", "s2"))],
        policy=policy,
    )
    assert known_clean.isolated is None
    assert subagent_no_ws.isolated == R_UNKNOWN

    # Real isolation (e.g. R_WORKSPACE) MUST still propagate to linked family members.
    known_clean2 = _Conv(
        conv=None,
        workspaces=["/home/user/projects/aitopsy"],
        keys=["aitopsy"],
        natives=[("codex", "s3")],
        models=["gpt-5"],
        no_model=False,
        marked=False,
        isolated=None,
        copy_of=None,
        fork_of=None,
        replies=frozenset(),
        conv_id="c3",
    )
    restricted_sib = _Conv(
        conv=None,
        workspaces=["/home/user/projects/clients/acme"],
        keys=["acme"],
        natives=[("codex", "s4")],
        models=["gpt-5"],
        no_model=False,
        marked=False,
        isolated=R_WORKSPACE,
        copy_of=None,
        fork_of=None,
        replies=frozenset(),
        conv_id="c4",
    )
    _spread(
        [known_clean2, restricted_sib],
        links=[(("codex", "s3"), ("codex", "s4"))],
        policy=policy,
    )
    assert known_clean2.isolated == R_WORKSPACE
    assert restricted_sib.isolated == R_WORKSPACE


def test_unknown_model_can_open_independently_and_reclassifies_cache(tmp_path: Path) -> None:
    _opencode(tmp_path / "home", _ws(tmp_path, "alpha"), None)
    cache = tmp_path / "cache"
    settings = {"isolated": "hidden", "unknown_workspace": "open"}
    first = _run(tmp_path, config_from_mapping({"transcripts": settings}), cache_dir=cache)
    assert first["hidden"] == {"model_unknown": 1}
    cfg = config_from_mapping({"transcripts": {**settings, "unknown_model": "open"}})
    second = _run(tmp_path, cfg, cache_dir=cache)
    assert second["conversations"] == {"open": 1, "hidden": 0}
    assert MARK in _open_text(tmp_path)
    third = _run(tmp_path, cfg, cache_dir=cache, unknown_model="hidden")
    assert third["hidden"] == {"model_unknown": 1}
    assert MARK not in _open_text(tmp_path)


@pytest.mark.parametrize("reason", ["marker", "local_model", "private_source", "hide_list",
                                    "isolated"])
def test_opening_unknowns_respects_explicit_rules(tmp_path: Path, reason: str) -> None:
    cwd = _ws(tmp_path, TERM if reason == "isolated" else "alpha")
    if reason == "marker":
        (cwd / ".aitopsy-private").touch()
    _opencode(tmp_path / "home", cwd, "example/local-9" if reason == "local_model" else None)
    cfg = config_from_mapping({
        "privacy": {"restricted_terms": [TERM]},
        "transcripts": {
            "isolated": "hidden", "unknown_workspace": "open", "unknown_model": "open",
            "local_models": ["local-*"], "hide": ["*/alpha"] if reason == "hide_list" else [],
            "private_sources": ["opencode"] if reason == "private_source" else [],
        },
    })
    result = _run(tmp_path, cfg)
    assert result["hidden"] == {reason: 1}
    assert MARK not in _open_text(tmp_path)


@pytest.mark.parametrize(("model", "why"), [
    ("hosted", {}), (None, {"model_unknown": 1}), ("local-x", {"local_model": 1}),
])
def test_brain_artifact_is_not_an_extra_reply(
    tmp_path: Path, model: str | None, why: dict[str, int],
) -> None:
    case = tmp_path / "home" / ".gemini" / "antigravity" / "brain" / "example"
    (case / "logs").mkdir(parents=True)
    (case / "logs" / "transcript.jsonl").write_text("\n".join(map(json.dumps, [
        {"type": "USER_INPUT", "cwd": str(tmp_path / "example"), "text": "Check example."},
        {"type": "PLANNER_RESPONSE", "model": model, "content": "Ready."},
    ])) + "\n", encoding="utf-8")
    (case / "task.md").write_text("# Task\nPlan a review", encoding="utf-8")
    cfg = config_from_mapping({"transcripts": {"isolated": "hidden", "local_models": ["local-*"]}})
    result = _run(tmp_path, cfg, sources=("antigravity",))
    assert result["complete"] and result["hidden"] == why
    assert result["conversations"]["open"] == (0 if why else 1)


def test_missing_workspace_cannot_mask_project_or_tool_restrictions() -> None:
    from types import SimpleNamespace

    from aitopsy.discovery.roots import PathFilter
    from aitopsy.domain.evidence import AuthorKind
    from aitopsy.policy.restricted import RestrictedMatcher

    matcher = RestrictedMatcher.with_terms([TERM])
    paths = PathFilter(exclude=("/work/quarantine",))
    event = SimpleNamespace(author=AuthorKind.TOOL_CALL, blocks=[], text="pwd")
    conv = SimpleNamespace(label=SimpleNamespace(project_id=None), events=[event])
    assert transcripts.isolation_reason(conv, [], matcher, paths) == transcripts.R_UNKNOWN
    event.text = "cat /work/quarantine/report.md"
    assert transcripts.isolation_reason(conv, [], matcher, paths) == transcripts.R_TOOLS
    conv.label.project_id = f"{TERM}-1a2b3c4d"
    assert transcripts.isolation_reason(conv, [], matcher, paths) == transcripts.R_KEY


def test_strict_missing_workspace_is_local_and_never_stops_real_restrictions() -> None:
    from aitopsy.transcripts import (
        R_UNKNOWN,
        R_WORKSPACE,
        HideRules,
        IsolationPolicy,
        _Conv,
        _spread,
        place,
    )

    policy = IsolationPolicy(isolated="hidden", unknown_workspace="skip", tool_paths="open")
    members = [
        _Conv(None, ws, [], [("codex", str(i))], [], False, False, reason,
              None, None, frozenset(), conv_id=str(i))
        for i, (ws, reason) in enumerate([(["/restricted"], R_WORKSPACE), ([], R_UNKNOWN),
                                          (["/clean"], None)])
    ]
    _spread(members, links=[(("codex", "0"), ("codex", "1"))],
            copy_links=[(("codex", "1"), ("codex", "2"))], policy=policy)
    assert [place(item, HideRules(), policy) for item in members] == [
        ("hidden", "isolated"), (None, R_UNKNOWN), ("hidden", "isolated"),
    ]
