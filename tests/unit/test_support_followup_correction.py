"""A typed instruction its own author explicitly withdraws in the next typed message.

"Use DuckDB in src/db.py." - (assistant acknowledgement) - "Actually no, do not use DuckDB
in src/db.py; keep SQLite." The first instruction is no longer current: map refuses it,
and an older artifact that cites it is held when its pinned evidence is replayed. The
correction stays quotable, raw history and citations are unchanged, and unrelated or
affirming follow-ups never withdraw anything.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli
from test_support_pipeline import _artifact, _hold, _review, _seed, env  # noqa: F401

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support

SENT = "Use DuckDB in src/db.py."
CORR = "Actually no, do not use DuckDB in src/db.py; keep SQLite."
ACK = "I will switch src/db.py to DuckDB."


@pytest.mark.parametrize("later", [
    CORR,
    "Actually no, keep SQLite instead.",
    "On second thought, do not use DuckDB.",
    "Scratch that.",
    "Actually no, do not use DuckDB in src/db.py and also update the guide.",
    "Wait, no: keep SQLite in src/db.py.",
    "On second thought, do not use DuckDB in src/db.py.",
    "Scratch that. Keep SQLite in src/db.py.",
])
def test_explicit_self_corrections_withdraw_the_instruction(later: str) -> None:
    assert support.self_corrects(later, SENT)


@pytest.mark.parametrize("later", [
    "No issues so far, thanks.",
    "Actually no errors in src/db.py.",
    "Wait, no jobs pending in src/db.py.",
    "Actually no, do not use DuckDB in src/nav.py.",
    "Actually no, do not change the icon in src/nav.py.",
    "Actually no, do not rename the variables in src/db.py.",
    "Yes, use DuckDB in src/db.py.",
    "On second thought, also add an index in src/db.py.",
    "",
])
def test_unrelated_or_affirming_followups_withdraw_nothing(later: str) -> None:
    assert not support.self_corrects(later, SENT)


def test_only_the_corrected_sentence_of_a_longer_turn_is_withdrawn() -> None:
    assert not support.self_corrects(CORR, "Set the retry limit to 3 in src/net.py.")


def test_a_replacement_can_change_the_only_number_and_omit_the_filename() -> None:
    fix = "Wait, no: leave it at 3."
    assert support.self_corrects(fix, "Set retries to 5 in src/net.py.")
    assert not support.self_corrects(fix, "The last job ran successfully.")


@pytest.mark.parametrize("later", [
    "Wait, no.",
    "Actually no, keep it at 30.",
    "Scratch that.",
    "I changed my mind. Use 30 seconds.",
    "On second thought, leave the timeout alone.",
    "On second thought, set it to 30 seconds.",
    "No wait, keep it at 30.",
    "No, wait. Keep it at 30.",
    "Wait, no - keep it at 30.",
    "Actually no keep it at 30.",
    "Never mind, leave it at 30.",
    "Ignore that. Keep it at 30.",
    "Sorry, no. Keep it at 30.",
    "Actually, don't change the timeout.",
    "Please disregard my last message. Just keep it at 30.",
    "I was wrong. It should be 30 seconds.",
    "Hold on, no — make it 30 seconds.",
    "Please ignore my previous message.",
    "Wait — no, change that to 30 seconds.",
    "Actually, no. Just make it 30 seconds.",
    "Let's disregard my last message.",
    "On second thought, don't do it.",
    "Wait, no, I meant 30 seconds.",
    "Actually, make that 30 seconds instead.",
    "Wait, don't do that.",
    "Cancel my previous request.",
    "Disregard the previous instruction.",
    "Sorry, I was wrong. It's 30 seconds.",
])
def test_replacement_without_the_original_path_or_amount(later: str) -> None:
    earlier = "Set the request timeout in config/app.toml to 45 seconds please."
    assert support.self_corrects(later, earlier)


@pytest.mark.parametrize("later", [
    "Wait, no jobs pending in config/app.toml.",
    "Actually no errors in config/app.toml.",
    "Actually no, set the format to JSON in config/ui.toml.",
    "Actually no, don't change the icon in config/app.toml.",
    "On second thought, also set the retries in config/app.toml.",
    "No problem, go ahead.",
    "Yes, I still want the request timeout in config/app.toml.",
    "Thank you.",
    "Wait, no need to change the title of the page.",
    "That explanation is wrong.",
])
def test_an_interjection_or_unrelated_reply_is_not_a_correction(later: str) -> None:
    earlier = "Set the request timeout in config/app.toml to 45 seconds please."
    assert not support.self_corrects(later, earlier)


@pytest.mark.parametrize("separator", [
    " ", ", ", ". ", "! ", ": ", "; ", " - ", "\u2014", " \u2013 ",
])
@pytest.mark.parametrize("opener", ["No{}wait", "Wait{}no", "Actually{}no"])
def test_separator_between_cue_words_is_independent_of_order(opener, separator):
    reply = opener.format(separator) + ", set it to 30 seconds."
    assert support.self_corrects(reply, "Please increase the timeout in src/db.py to 120 seconds.")


@pytest.mark.parametrize("reply,withdrawn", [
    ("OK, on second thought, keep SQLite.", True),
    ("Hmm, actually no, leave it alone.", True),
    ("OK, on second thought, also add an index.", False),
    ("Hmm, actually no errors occurred.", False),
    ("OK, thanks.", False),
])
def test_a_leading_interjection_does_not_change_the_correction(reply, withdrawn):
    assert support.self_corrects(reply, SENT) is withdrawn


# -- real CLI: worker submit -> run -> sync -> search ---------------------------------


def _session(home: Path, workspace: Path, rows: list[tuple[str, str]]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000943"
    log = home / ".claude" / "projects" / "-ws-followup" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"followup-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-04-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _flow(tmp_path: Path, rows: list[tuple[str, str]], quotes: list[tuple[str, int]]
          ) -> tuple[Cli, str, dict[str, Any], Path]:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    alpha = tmp_path / "projects" / "alpha"
    _session(tmp_path / "home", alpha, rows)
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]
    pack_file = tmp_path / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "followup-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn and r.get("quotable"))
    sub = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "choose the database", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": q, "quote": q, "quote_turn": t,
                        "anchors": ["src/db.py"], "bucket": "general_dev"}
                       for q, t in quotes],
    }]}
    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps(sub), encoding="utf-8")
    reply = cli("work", "submit", lease["lease_id"], str(result_file))
    assert reply.get("accepted", True), reply
    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    assert cli("sync")["ok"]
    return cli, project_key_for_path(str(alpha)), reply, kb


def _bodies(kb: Path) -> str:
    with contextlib.closing(sqlite3.connect(kb.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return "\n".join(str(b) for (b,) in sink.execute("SELECT body FROM documents"))


def _answers(cli: Cli, key: str) -> dict[str, str]:
    found = cli("search", "--browse", "--project", key, "--limit", "10")["results"]
    out = {}
    for hit in found:
        if hit["kind"] != "knowledge_doc":
            continue
        for ref in hit["citations"]:
            opened = cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
            assert opened["verified"]
            out[opened["text"]] = hit["authority"]
    return out


def test_cli_blocks_the_withdrawn_instruction_and_keeps_the_correction(tmp_path: Path) -> None:
    rows = [("user", SENT), ("assistant", ACK), ("user", CORR)]
    cli, key, reply, kb = _flow(tmp_path, rows, [(SENT, 0), (CORR, 2)])
    assert [(p["candidate_index"], p["reason"]) for p in reply["pruned"]] == [
        (0, "support.retracted")]
    assert _answers(cli, key) == {CORR: "human_verified"}
    assert CORR in _bodies(kb)
    # Raw history keeps the original instruction as raw chat.
    raw = cli("search", "DuckDB", "--project", key)["results"]
    assert any(r["source"] == "projection" and r["authority"] == "raw_chat"
               and SENT in json.dumps(r) for r in raw)


def test_cli_keeps_the_instruction_after_an_unrelated_correction(tmp_path: Path) -> None:
    other = "Actually no, do not rename the variables in src/db.py."
    rows = [("user", SENT), ("assistant", ACK), ("user", other)]
    cli, key, reply, _kb = _flow(tmp_path, rows, [(SENT, 0)])
    assert reply["pruned_count"] == 0, reply["pruned"]
    assert _answers(cli, key) == {SENT: "human_verified"}


def test_cli_blocks_a_directly_adjacent_typed_correction(tmp_path: Path) -> None:
    fix = "Scratch that. Keep SQLite in src/db.py."
    rows = [("user", SENT), ("user", fix), ("assistant", "Keeping SQLite in src/db.py.")]
    cli, key, reply, _kb = _flow(tmp_path, rows, [(SENT, 0), (fix, 1)])
    assert [(p["candidate_index"], p["reason"]) for p in reply["pruned"]] == [
        (0, "support.retracted")]
    assert _answers(cli, key) == {fix: "human_verified"}


@pytest.mark.parametrize("ack", [False, True])
@pytest.mark.parametrize("gap", [" - ", "\u2014", " \u2013 "])
def test_dashed_correction_without_the_path_does_not_reach_search(tmp_path, ack, gap):
    old = "Please increase the request timeout in src/db.py to 120 seconds."
    keep = "Keep the error logs in src/db.py."
    rows = [("user", old)]
    if ack:
        rows.append(("assistant", "Understood."))
    rows.extend([("user", f"No{gap}wait, set it to 30 seconds."), ("user", keep)])
    cli, key, reply, _kb = _flow(tmp_path, rows, [(old, 0), (keep, len(rows) - 1)])
    assert [(p["candidate_index"], p["reason"]) for p in reply["pruned"]] == [
        (0, "support.retracted")]
    assert _answers(cli, key) == {keep: "human_verified"}


# -- pinned evidence at compile / reader / delivery -----------------------------------


@pytest.mark.parametrize("later,held", [
    (CORR, True),
    ("No, wait. Keep SQLite.", True),
    ("No\u2014wait. Keep SQLite.", True),
    ("On second thought, leave it alone.", True),
    ("Actually no, keep SQLite instead.", True),
    ("Actually no, do not rename the variables in src/db.py.", False),
    ("Yes, use DuckDB in src/db.py.", False),
])
def test_older_artifact_is_judged_with_its_pinned_followup(env, later, held):  # noqa: F811
    refs = _seed(env, {"db": [("human_typed", SENT), ("assistant", ACK),
                              ("human_typed", later)]})
    doc = _artifact(env, "ar_db", SENT, [refs[("db", 0)]], tier="human_verified")
    # A live edit after the pin can neither add nor undo the withdrawal.
    env.proj.execute("UPDATE projection_turns SET text=?, source_revision='new' "
                     "WHERE conv_id='db' AND turn_index=2",
                     ("Thanks." if held else CORR,))
    env.proj.commit()
    if held:
        assert _hold(env, doc)["rule"] == "grounding.contested"
    else:
        assert _review(env, doc)
    # The correction itself stays deliverable.
    fix = _artifact(env, "ar_fix", later, [refs[("db", 2)]], tier="human_verified")
    assert _review(env, fix)
