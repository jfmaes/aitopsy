"""Exact, bounded Map excerpts: outcomes, root causes and late corrections stay quotable.

Synthetic turns only. Every quotable row must be the exact text at its offsets, a quote
must resolve inside one shown part (never across two), repeated text keeps the offset of
the part the worker saw, and a tool result's status comes only from typed metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.compaction import compact_tool_output
from aitopsy.pipeline.map_view import (
    STATUS_EXIT_0,
    STATUS_FAILED,
    STATUS_INCOMPLETE,
    STATUS_NO_ERROR,
    STATUS_UNKNOWN,
    map_char_len,
    render_map_turns,
    render_omissions,
    rendered_texts_by_turn,
    tool_status,
    visible_slices,
)
from aitopsy.pipeline.pack_builder import challenge_for, expected_receipt, first_words
from aitopsy.pipeline.prompts import map_payload
from aitopsy.pipeline.triage import UnitView, safe_turn_meta, score_view, tail_has_signal
from aitopsy.pipeline.validators import validate_submission

PACK = "pk_" + "1" * 20
ROOT = "ValueError: an empty sku label reached the importer in src/stock.py during load."
LAST = "FAILED tests/test_stock.py after validation found a missing field in the fixture."
OUTCOME = "Result: 31 passed in 2.04s after checking the sku importer in src/stock.py."
NOTE = "Always keep the original sku label in src/ledger.py for later comparison."
LATE = "Never change the bin count in src/stock.py during an import run."
TRACE = ("File src/stock.py line 9 near loader\n" * 12 + ROOT + "\n"
         + "Walking the next frame of the converter stack.\n" * 160 + LAST + "\nexit code 1")
LOG = "tests/test_stock.py::test_load PASSED\n" * 170 + OUTCOME
PASTE = (NOTE + " " + ("The attached export is included for side by side review. " * 150)
         + " Correction. " + LATE)


def _compacted(text: str, *, failed: bool | None) -> str:
    out = compact_tool_output(text, command=None, exit_code=None, is_error=failed)
    return out.render() if out.compacted else text


def _view(turns, *, kinds=None, meta=None, reader=None, lane="local_only") -> UnitView:
    rows = tuple((i, a, t) for i, (a, t) in enumerate(turns))
    return UnitView("cv-slices", 0, 0, len(rows), rows, "demo", lane,
                    turn_kinds=kinds or {}, turn_meta=meta or {}, reader_lane=reader)


def _long_view() -> UnitView:
    return _view(
        [("human_typed", "Fix the sku import failure in src/stock.py for blank labels."),
         ("tool_result", _compacted(TRACE, failed=True)),
         ("assistant", "I checked src/stock.py and will normalize the sku label first."),
         ("tool_result", _compacted(LOG, failed=None)),
         ("human_typed", PASTE)],
        kinds={1: "error", 3: "tool_io"})


def _texts(view: UnitView) -> dict[int, str]:
    return view.texts_by_turn()


def test_every_quotable_row_is_the_exact_text_at_its_offsets() -> None:
    view = _long_view()
    rows = render_map_turns(view)
    texts = _texts(view)
    for row in rows:
        if not row.get("quotable"):
            continue
        start = row.get("char_start", 0)
        assert texts[row["turn"]][start:start + len(row["text"])] == row["text"]
        if "parts" in row:
            assert row["char_end"] - row["char_start"] == len(row["text"])
            assert row["turn_chars"] == len(texts[row["turn"]])
    for idx, parts in visible_slices(view).items():
        assert all(texts[idx][p.start:p.end] == p.text for p in parts)
        assert [p.start for p in parts] == sorted(p.start for p in parts)


@pytest.mark.parametrize("probe", [ROOT, LAST, OUTCOME, NOTE, LATE])
def test_root_cause_terminal_summary_outcome_and_late_correction_are_quotable(probe) -> None:
    rows = render_map_turns(_long_view())
    assert any(probe in row["text"] for row in rows if row.get("quotable"))


def test_long_turns_are_bounded_and_report_what_was_elided() -> None:
    view = _long_view()
    per_turn: dict[int, int] = {}
    for row in render_map_turns(view):
        per_turn[row["turn"]] = per_turn.get(row["turn"], 0) + len(row["text"])
    assert per_turn[1] <= 1400 and per_turn[3] <= 1400 and per_turn[4] <= 6000
    assert map_char_len(view) < sum(len(t) for t in _texts(view).values()) // 2
    seen = render_omissions(view)
    assert seen["elided_turns"] == 3 and seen["withheld_turns"] == 0
    assert {r for _t, r, _c in seen["turns"]} == {"elided"}
    assert json.dumps(seen).isascii() and NOTE not in json.dumps(seen)


@pytest.mark.parametrize(("kind", "meta", "status"), [
    ("error", {}, STATUS_FAILED),
    ("tool_io", {"exit_code": 7}, STATUS_FAILED),
    ("tool_io", {"is_error": True}, STATUS_FAILED),
    ("tool_io", {"tool_status": "timeout"}, STATUS_FAILED),
    ("tool_io", {"tool_status": "cancelled", "exit_code": 0}, STATUS_FAILED),
    ("tool_io", {"exit_code": 0}, STATUS_EXIT_0),
    ("tool_io", {"is_error": False}, STATUS_NO_ERROR),
    ("tool_io", {"tool_status": "succeeded"}, STATUS_NO_ERROR),
    ("tool_io", {}, STATUS_UNKNOWN),
    ("tool_io", {"tool_status": "completed"}, STATUS_UNKNOWN),
    ("tool_io", {"tool_status": "incomplete"}, STATUS_UNKNOWN),
    ("tool_io", {"truncated": True, "exit_code": 0}, STATUS_INCOMPLETE),
])
def test_tool_status_comes_only_from_typed_metadata(kind, meta, status) -> None:
    assert tool_status(kind, meta) == status


def test_no_ok_stub_for_failed_unknown_or_incomplete_results() -> None:
    clean_words = "Test process wrote several lines to the terminal. " * 30 + "Tests aborted."
    view = _view([("tool_result", clean_words), ("tool_result", clean_words),
                  ("tool_result", clean_words)],
                 kinds={0: "error", 1: "tool_io", 2: "tool_io"},
                 meta={0: {"exit_code": 1}, 2: {"truncated": True}})
    rows = render_map_turns(view)
    assert all("TOOL OK" not in r.get("text", "") for r in rows)
    assert all(not str(r.get("summary", "")).lower().startswith("ok") for r in rows)
    status = {r["turn"]: r["status"] for r in rows}
    assert status == {0: STATUS_FAILED, 1: STATUS_UNKNOWN, 2: STATUS_INCOMPLETE}
    incomplete = [r for r in rows if r["turn"] == 2]
    assert len(incomplete) == 1 and incomplete[0]["quotable"] is False
    assert "Tests aborted" not in json.dumps(incomplete)
    assert next(r for r in rows if r["turn"] == 0)["exit_code"] == 1


def test_result_pairs_with_its_call_only_when_the_typed_id_is_unambiguous() -> None:
    meta = {0: {"tool_use_id": "call_a"}, 1: {"tool_use_id": "call_b"},
            2: {"tool_use_id": "call_b"}, 3: {"tool_use_id": "call_a"},
            4: {"call_id": "dup"}, 5: {"call_id": "dup"}, 6: {"call_id": "dup"}}
    view = _view([("tool_call", 'Bash({"command": "pytest -q tests/a.py"})'),
                  ("tool_call", 'Bash({"command": "pytest -q tests/b.py"})'),
                  ("tool_result", "2 passed in 0.10s"), ("tool_result", "1 failed in 0.20s"),
                  ("tool_call", 'Bash({"command": "make lint"})'),
                  ("tool_call", 'Bash({"command": "make test"})'),
                  ("tool_result", "lint finished")], meta=meta)
    pairs = {r["turn"]: r.get("call_turn") for r in render_map_turns(view)
             if r["author"] == "tool_result"}
    assert pairs == {2: 1, 3: 0, 6: None}


def test_repeated_text_keeps_the_offset_of_the_part_that_was_shown() -> None:
    line = "tests/test_stock.py::test_load PASSED"
    text = (line + "\n") * 80 + OUTCOME
    view = _view([("human_typed", "Run the sku importer tests in src/stock.py please."),
                  ("tool_result", text)], kinds={1: "tool_io"})
    parts = visible_slices(view)[1]
    assert len(parts) == 2 and parts[1].start > 0
    claim = OUTCOME
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [_disposition(
        view, [{"kind": "knowledge_doc", "claim": claim, "quote": claim, "quote_turn": 1,
                "anchors": ["src/stock.py"]}])]}
    result = validate_submission(sub, [view], pack_id=PACK)
    assert result.ok, result.violations
    (cand,) = result.decisions[view.unit_id].candidates
    assert cand.span_ref.char_start == text.index(OUTCOME)
    assert text[cand.span_ref.char_start:cand.span_ref.char_end] == OUTCOME
    assert cand.span_ref == SpanRef.from_text(view.conv_id, 1, 1, text,
                                              text.index(OUTCOME), len(text))


def _disposition(view: UnitView, candidates) -> dict:
    ch = challenge_for(PACK, view)
    return {"unit": view.unit_id, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": ch.turn, "first_words": expected_receipt(view, ch.turn)},
            "episodes": [{"turn_start": view.turn_start, "turn_end": view.turn_end - 1,
                          "intent": "fix sku import", "outcome": "unknown"}],
            "candidates": candidates}


def test_a_quote_never_splices_two_parts_of_one_turn() -> None:
    view = _long_view()
    head, tail = visible_slices(view)[4]
    spliced = " ".join(head.text.split()[-5:] + tail.text.split()[:5])
    assert spliced not in _texts(view)[4]
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [_disposition(
        view, [{"kind": "knowledge_doc", "claim": "Keep src/ledger.py for comparison",
                "quote": spliced, "quote_turn": 4, "anchors": ["src/ledger.py"]}])]}
    result = validate_submission(sub, [view], pack_id=PACK)
    assert not result.ok and result.violations[0]["check"] == "C3_quote"
    elided = "The attached export is included for side by side review."
    hidden_middle = _texts(view)[4].index(elided, head.end + 200)
    assert all(not (p.start <= hidden_middle < p.end) for p in (head, tail))


def test_tail_receipt_echoes_the_first_part_the_payload_marks() -> None:
    view = _long_view()
    payload = map_payload(PACK, "map", [view])
    marked = [r for r in payload["units"][0]["turns"] if r.get("is_tail_challenge")]
    assert len(marked) == 1
    ch = challenge_for(PACK, view)
    assert marked[0]["turn"] == ch.turn
    assert first_words(marked[0]["text"]) == expected_receipt(view, ch.turn)
    assert first_words(rendered_texts_by_turn(view)[ch.turn]) == expected_receipt(view, ch.turn)


def test_assistant_code_dump_keeps_prose_head_and_closing_note() -> None:
    closing = "Closing note: the pool timeout of 30s in src/pool.py prevents stalls."
    text = ("Intro: the pool rewrite below keeps src/pool.py readable.\n```python\n"
            + "x = 1\n" * 1500 + "```\n" + closing)
    view = _view([("assistant", text)])
    rows = render_map_turns(view)
    assert any(closing in r["text"] for r in rows)
    assert sum(len(r["text"]) for r in rows) <= 3500


def test_signals_and_priorities_ignore_material_no_worker_sees() -> None:
    hidden = "Traceback (most recent call last): RuntimeError deadlock root cause regression"
    base = [("human_typed", f"Plan the sku import in src/stock.py step {i}.") for i in range(9)]
    with_thinking = _view([*base, ("assistant", hidden)], kinds={9: "thinking"})
    plain = _view(base)
    assert score_view(with_thinking) == score_view(plain)
    assert not tail_has_signal(with_thinking)


def test_safe_turn_meta_keeps_only_typed_bounded_status() -> None:
    meta = safe_turn_meta({
        "exit_code": 0, "is_error": False, "truncated": "yes", "tool_use_id": "toolu_01",
        "call_id": "x" * 300, "tool": "Bash", "command": "pytest   -q", "tool_status": "Timeout",
        "raw_stdout": "secret output", "author_rule": "transport",
    })
    assert meta == {"exit_code": 0, "is_error": False, "tool_use_id": "toolu_01",
                    "tool": "Bash", "command": "pytest -q", "tool_status": "timeout"}
    assert safe_turn_meta({"exit_code": True}) == {}
    assert safe_turn_meta("not a dict") == {}


# -- real CLI path: plan-run -> work claim -> work submit -> show -----------------------
def _cli(root: Path):
    import io
    from contextlib import redirect_stderr

    from aitopsy.cli import run

    def call(*argv: str) -> dict:
        out = io.StringIO()
        with redirect_stderr(io.StringIO()):
            code = run(["--json", "--state-dir", str(root / "state"), "--config",
                        str(root / "config.toml"), *argv], out=out)
        reply = json.loads(out.getvalue())
        assert code == 0, reply
        return reply["data"]

    return call


def test_cli_worker_sees_and_cites_both_ends_of_long_turns(tmp_path: Path) -> None:
    from aitopsy.pipeline.prompts import parse_data_block

    (tmp_path / "config.toml").write_text(
        '[inference]\nmode="work_pull"\nworker_lane="local_only"\n', encoding="utf-8")
    repo = tmp_path / "stock"
    repo.mkdir()
    logs = (tmp_path / "home" / ".gemini" / "antigravity" / "brain"
            / "21212121-1111-4444-8111-333333333333" / ".system_generated" / "logs")
    logs.mkdir(parents=True)
    records = [
        {"type": "USER_INPUT", "text": "Fix the sku import failure in src/stock.py now."},
        {"type": "PLANNER_RESPONSE", "tool_calls": [
            {"name": "run_command", "args": {"command": "pytest tests/test_stock.py"}}]},
        {"type": "ERROR_MESSAGE", "text": TRACE},
        {"type": "PLANNER_RESPONSE", "content": "I checked src/stock.py and normalized it.",
         "thinking": "PRIVATE_REASONING_CANARY"},
        {"type": "TOOL_RESULT", "text": LOG},
        {"type": "USER_INPUT", "text": PASTE},
    ]
    rows = [dict(step_index=k, cwd=str(repo), ts=f"2026-03-01T10:0{k}:00Z", **r)
            for k, r in enumerate(records)]
    for name in ("transcript.jsonl", "transcript_full.jsonl"):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cli = _cli(tmp_path)
    cli("plan-run", "--root", str(tmp_path / "home"))
    lease = cli("work", "claim", "--worker", "probe")["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    assert "PRIVATE_REASONING_CANARY" not in json.dumps(unit)
    probes = [ROOT, LAST, OUTCOME, NOTE, LATE]
    cands = []
    for probe in probes:
        row = next(r for r in unit["turns"] if r.get("quotable") and probe in r["text"])
        anchor = next(w for w in probe.split() if "/" in w).rstrip(".")
        cands.append({"kind": "knowledge_doc", "claim": probe, "quote": probe,
                      "quote_turn": row["turn"], "anchors": [anchor],
                      "bucket": "general_dev"})
    t = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == t)
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Fix sku import", "outcome": "unknown"}],
            "candidates": cands}
    sub = tmp_path / "sub.json"
    sub.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                               "dispositions": [disp]}), encoding="utf-8")
    done = cli("work", "submit", lease["lease_id"], str(sub))
    assert done["accepted"] and done["candidates"] == len(probes) and done["pruned_count"] == 0
    import contextlib
    import sqlite3

    with contextlib.closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        refs = dict(db.execute("SELECT quote, span_ref FROM candidates"))
    assert sorted(refs) == sorted(probes)
    proj_path = next((tmp_path / "state").rglob("projection*.sqlite"))
    with contextlib.closing(sqlite3.connect(proj_path)) as proj:
        turns = {(c, int(i)): (a, t) for c, i, a, t in proj.execute(
            "SELECT conv_id, turn_index, author_kind, text FROM projection_turns")}
    for quote, ref in refs.items():
        span = SpanRef.parse(ref)
        author, text = turns[(span.conv_id, span.turn_start)]
        assert text[span.char_start:span.char_end] == quote  # exact bytes at the cited offsets
        assert SpanRef.from_text(span.conv_id, span.turn_start, span.turn_end, text,
                                 span.char_start, span.char_end) == span
        if author != "tool_result":  # reopening tool output is the reader's (show) policy
            assert cli("show", ref)["text"] == quote


def test_status_binds_only_to_the_pinned_revision(tmp_path: Path) -> None:
    from test_wave8_thinking_compaction_watchdog import _seed_board

    from aitopsy.board.connection import connect
    from aitopsy.board.migrate import migrate
    from aitopsy.evidence.projection import open_projection
    from aitopsy.evidence.projection_identity import text_digest
    from aitopsy.pipeline.triage import load_view

    conn = connect(tmp_path / "b.sqlite")
    migrate(conn)
    proj = open_projection(tmp_path / "p.sqlite")
    (cid,) = _seed_board(conn, proj, "2026-03-01", 1)
    output = "tests/test_stock.py::test_load PASSED\n" * 30 + "31 passed in 2.04s"
    conn.execute("UPDATE events SET author_kind = 'tool_result', message_kind = 'tool_io', "
                 "meta_json = ?, text_hash = ? WHERE conv_id = ?",
                 (json.dumps({"exit_code": 0, "tool_use_id": "tu_1", "raw": "x"}),
                  text_digest(output), cid))
    proj.execute("UPDATE projection_turns SET author_kind = 'tool_result', "
                 "message_kind = 'tool_io', text = ? WHERE conv_id = ?", (output, cid))
    conn.commit()
    proj.commit()
    view = load_view(conn, proj, "r1", cid, 0)
    assert view.turn_meta == {0: {"exit_code": 0, "tool_use_id": "tu_1"}}
    assert {r["status"] for r in render_map_turns(view)} == {STATUS_EXIT_0}
    # A later re-ingest moved the conversation to another snapshot: its events now describe
    # a different version, so the frozen unit's status becomes unknown, never borrowed.
    conn.execute("INSERT INTO snapshots VALUES ('sn2', 'st1', 'file_copy', '/tmp/s2', 'dg2', "
                 "10, 1, '{}', 'n')")
    conn.execute("UPDATE conversations SET snapshot_id = 'sn2' WHERE conv_id = ?", (cid,))
    conn.commit()
    stale = load_view(conn, proj, "r1", cid, 0)
    assert stale.turn_meta == {}
    assert {r["status"] for r in render_map_turns(stale)} == {STATUS_UNKNOWN}
    conn.execute("UPDATE segment_ledger SET source_rev = NULL WHERE conv_id = ?", (cid,))
    conn.commit()
    assert load_view(conn, proj, "r1", cid, 0).turn_meta == {}  # legacy: no proof, no status
    proj.close()
    conn.close()


def test_a_typed_failure_is_a_stage0_error_signal_without_any_keyword() -> None:
    quiet = "Checks were launched and will report later. " * 3
    plain = _view([("human_typed", "Run the sku checks in src/stock.py now please."),
                   ("tool_result", quiet)], kinds={1: "tool_io"})
    failed = _view([("human_typed", "Run the sku checks in src/stock.py now please."),
                    ("tool_result", quiet)], kinds={1: "tool_io"}, meta={1: {"exit_code": 3}})
    assert score_view(failed) > score_view(plain)
