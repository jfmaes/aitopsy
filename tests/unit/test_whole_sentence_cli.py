"""Whole-sentence quotes through the real CLI: worker pack -> map -> fold -> sync -> search.

One synthetic Claude-Code-style session (under the test's temporary directory) holds a
typed sentence, an assistant's technical observation inside a long sliced turn, and a
long typed turn with a qualified sentence in the middle. A pull worker submits those three
whole sentences, a clipped fragment of another sentence and an unsupported paraphrase.
The eligible sentences are cited byte for byte, labelled by their true author, folded,
delivered and found by scoped search; the clipped fragment and the paraphrase are pruned
with bounded reasons and are never served as answers.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block


def test_note_preview_keeps_the_qualifier_and_marks_a_longer_cut() -> None:
    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.mcp.search import SNIPPET_CHARS, present

    text = ("For the administrative reconciliation dashboard in src/display.py, "
            "restrict the downloadable registration records to previously validated customer "
            "organizations after completing the annual reconciliation and classification "
            "procedure with the appointed representative, except when the archive is overdue.")
    assert 280 < len(text) <= 420
    hit = dict(source="kb", id="a", title="Dashboard", text=text, span_ref="r",
               lane=PrivacyLane.LOCAL_ONLY, status="current", authority="chat_extract",
               kind="knowledge_doc", citations=["r"])
    result, = present([hit], "reconciliation")
    assert result["snippet"].endswith(text)
    assert not result.get("snippet_truncated")
    across, = present([{**hit, "text": text + "\nExcept when in maintenance."}], "reconciliation")
    assert across["snippet"].endswith("Except when in maintenance.")
    assert not across.get("snippet_truncated")
    longer, = present([{**hit, "text": text * 3}], "reconciliation")
    assert longer["snippet_truncated"] and longer["snippet"].endswith("…")
    raw, = present([{**hit, "source": "projection", "text": text}], "reconciliation")
    assert raw["snippet_truncated"] and raw["snippet"].endswith("…")
    assert len(raw["snippet"]) <= SNIPPET_CHARS


TYPED = ("Retain the original receipt identifier for each imported purchase in src/ledger.py so "
         "that if two users submit the same order during a network failure the billing worker "
         "can still refuse the second charge.")
OBS = ("The analytics worker in src/events.py must retain the timezone supplied with each event "
       "until the archive has been processed and verified by the destination.")
INSIDE = ("Run the ledger export in src/export.py only after reconciling all changed accounts, "
          "with a second review required for every invoice larger than 400 euros.")
SOURCE = ("Apply the schema migration in src/schema.py before processing the support tickets, "
          "except when the archive was produced by the version 2 converter that still writes "
          "legacy headers.")
CLIPPED = " ".join(SOURCE.split()[:21])  # drops "except when ..." and the final period
PARAPHRASE = ("Keep receipt identifiers in src/ledger.py so the billing worker refuses every "
              "second charge for the same order, including during a network failure.")


def _filler(length: int, topic: str) -> str:
    """Distinct, complete filler sentences of exactly ``length`` characters."""
    text, k = "", 0
    while length - len(text) > 100:
        text += f"Filler {topic} {k} keeps the nightly report steady. "
        k += 1
    return text + "Padding " + "z" * (length - len(text) - 9) + "."


def _session(home: Path, workspace: Path) -> list[tuple[str, str]]:
    workspace.mkdir(parents=True, exist_ok=True)
    rows = [
        ("user", TYPED),
        ("assistant", _filler(600, "obs") + " " + OBS + " " + _filler(3200, "tail")),
        ("user", "Two more constraints for the export work. " + _filler(1500, "typed") + " "
         + INSIDE + " " + SOURCE + " " + _filler(5000, "later")),
        ("assistant", "Understood, the export waits for the reconciliation and the review."),
    ]
    sid = "00000000-0000-4000-8000-000000000701"
    log = home / ".claude" / "projects" / "-ws-whole" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"whole-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-04-02T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")
    return rows


def _cand(claim: str, quote: str, turn: int, anchor: str, kind: str = "knowledge_doc"
          ) -> dict[str, Any]:
    return {"kind": kind, "claim": claim, "quote": quote, "quote_turn": turn,
            "anchors": [anchor], "bucket": "general_dev"}


def _submission(pack: dict[str, Any]) -> dict[str, Any]:
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn and r.get("quotable"))
    return {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the ledger constraints", "outcome": "resolved"}],
        "candidates": [
            _cand(TYPED, TYPED, 0, "src/ledger.py"),
            _cand(OBS, OBS, 1, "src/events.py"),
            _cand(INSIDE, INSIDE, 2, "src/export.py"),
            _cand(CLIPPED, CLIPPED, 2, "src/schema.py"),
            _cand(PARAPHRASE, TYPED, 0, "src/ledger.py"),
        ],
    }]}


def _documents(path: Path) -> list[tuple[str, str, str]]:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return [(str(k), str(t), str(b)) for k, t, b in sink.execute(
            "SELECT project_key, title, body FROM documents WHERE kind != 'memory_map'")]


def test_whole_sentences_flow_from_worker_to_scoped_search(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    alpha = tmp_path / "projects" / "alpha"
    rows = _session(tmp_path / "home", alpha)
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]

    # The worker receives the p15 rules and exact, sliced parts of the long turns.
    pack_file = tmp_path / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "whole-sentence-test",
                "--out", str(pack_file))["lease"]
    assert lease is not None
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    rules = pack["messages"][0]["content"]
    assert "WHOLE SENTENCE" in rules and "IDENTICAL text" in rules
    shown = parse_data_block(pack["messages"][1]["content"])["units"][0]["turns"]
    for turn, sentence in ((0, TYPED), (1, OBS), (2, INSIDE), (2, SOURCE)):
        parts = [r for r in shown if r["turn"] == turn and r.get("quotable")]
        assert any(sentence in r["text"] for r in parts), turn
        assert turn == 0 or len(parts) > 1  # the long turns are shown as several parts
        full = rows[turn][1]
        for r in parts:  # every part is an exact excerpt of its turn
            lo = r.get("char_start", 0)
            assert full[lo:lo + len(r["text"])] == r["text"]

    # Map: the three whole sentences are kept, the fragment and the paraphrase are held.
    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps(_submission(pack)), encoding="utf-8")
    reply = cli("work", "submit", lease["lease_id"], str(result_file))
    assert reply.get("accepted", True), reply
    assert reply["pruned_count"] == 2, reply["pruned"]
    assert sorted((p["candidate_index"], p["reason"]) for p in reply["pruned"]) == [
        (3, "quote.whole.partial"), (4, "quote.whole.claim")]

    # Fold, compile, verify, deliver and replay.
    result = cli("run", "--plan", plan)
    assert result["status"] == "COMPLETED", result
    assert result["fold"]["ops"] == {"ADD_DECISION": 3}, result["fold"]
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]

    docs = _documents(kb)
    key = project_key_for_path(str(alpha))
    bodies = "\n".join(body for _k, _t, body in docs)
    assert {k for k, _t, _b in docs} == {key}
    for sentence in (TYPED, OBS, INSIDE):
        assert sentence in bodies
    assert CLIPPED not in bodies and PARAPHRASE not in bodies

    # Scoped search serves each eligible sentence with its true author and exact citation.
    expected = {TYPED: ("receipt identifier duplicate order", "human_verified", "human_typed"),
                OBS: ("analytics worker timezone archive", "assistant_uncorroborated",
                      "assistant"),
                INSIDE: ("ledger export invoice review", "human_verified", "human_typed")}
    for sentence, (query, authority, author) in expected.items():
        found = cli("search", query, "--project", key)
        assert found["project_key"] == key
        answers = [r for r in found["results"] if r["source"] == "kb"]
        hit = next(r for r in answers if r["span_ref"] and cli(
            "show", r["span_ref"])["text"] == sentence)
        assert hit["authority"] == authority and hit["status"] == "current", hit
        opened = cli("show", hit["span_ref"])
        assert opened["verified"] and opened["author_kinds"] == [author]
        assert opened["text"].encode("utf-8") == sentence.encode("utf-8")
        assert opened["project_id"] == key

    # Held examples are never answers: their source is found only as raw chat.
    for query, held in (("schema migration support tickets converter", CLIPPED),
                        ("receipt identifiers billing worker second charge", PARAPHRASE)):
        found = cli("search", query, "--project", key)
        answers = [r for r in found["results"] if r["source"] == "kb"]
        assert not any(held in json.dumps(r) for r in answers)
        assert all(r["authority"] == "raw_chat" for r in found["results"]
                   if r["source"] == "projection")
    held = cli("search", "schema migration support tickets converter", "--project", key)
    assert not any("src/schema.py" in json.dumps(r) for r in held["results"]
                   if r["source"] == "kb")
    assert any(r["source"] == "projection" and r["status"] == "current"
               for r in held["results"])
    # a bare repository slug is another scope and never sees alpha's knowledge
    assert cli("search", "receipt identifier", "--project", "alpha")["count"] == 0


def test_rollup_keeps_the_qualifying_end_of_a_long_decision(tmp_path: Path) -> None:
    """An episode and a key decision each have to stand on their own before the citations."""
    from pull_session_fixtures import answer_pack, write_session

    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode="work_pull"\nworker_lane="local_only"\n'
                      f'[sink]\nkind="sqlite"\ndestination={json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private=true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    decision = (
        "Preserve the original transaction reference and the reimbursement authorisation in "
        "src/payments.py for international transfers during reconciliation with the external "
        "payment administrator and the regional controllers, except for transactions covered "
        "by the alternative reporting procedure."
    )
    assert 240 < len(decision) < 420 and 20 < len(decision.split()) <= 40
    home = tmp_path / "home"
    for idx, statement in enumerate((
        decision,
        "Only use src/customers.py to match invoices with an existing customer number.",
        "Use src/tax.py for the calculation of consumption tax on software licenses.",
        "Run the account reconciliation in src/bank.py after the monthly reports are signed.",
    ), start=1):
        write_session(home, idx, tmp_path / "accounts", statement, f"Reviewing case {idx}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "rollup")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            candidate = unit["candidates"][0]
            candidate["quote_turn"] = 0
            unit["episodes"][0].update(gist=candidate["quote"], outcome="unknown",
                                       bucket=candidate["bucket"])
        reply.write_text(json.dumps(answer), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(reply))["accepted"]
    assert cli("run", "--plan", run)["status"] == "COMPLETED"
    assert cli("sync", "--run", run)["ok"]
    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        body, = sink.execute("SELECT body FROM documents WHERE kind='memory_map'").fetchone()
    episodes, headings, choices = body.partition("## Evidence")[0].partition("## Key Decisions")
    assert headings
    for section in (episodes, choices):
        relevant = [line for line in section.splitlines() if "transaction reference" in line]
        assert len(relevant) == 1 and relevant[0].endswith(decision)
