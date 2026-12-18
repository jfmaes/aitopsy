"""Multilingual preferences and personal details through the real CLI and local search.

One synthetic Claude-Code-style session (under the test's temporary directory) holds a
typed French and a typed Portuguese preference, a technical instruction, the user's typed
name and residence, and an assistant's assertion about the user's home address. A local
(ordinary) pull worker never receives either personal turn; its exact preferences and the
technical statement are minted, folded, delivered and found by scoped search with their
true author, while a translated paraphrase and a personal quote are pruned. When the
operator later authorizes an explicitly private worker, the withheld turns are revisited
once: only the user's own typed self-report becomes private knowledge, the assistant's
assertion never does, and an ordinary search still returns nothing personal.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from pull_session_fixtures import Cli

from aitopsy.commands._common import update_config
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block

FRENCH = "Je préfère des tableaux compacts dans les notes de version."
PORTUGUESE = "Prefiro listas numeradas nos guias de instalação da equipa."
SELF = "Je m'appelle Inès Moreau et j'habite à Montclaire-sur-Lys."
ASSERTED = "Your home address is in Montclaire-sur-Lys according to the signup form."
TECH = "Keep the colour tokens in src/palette.py next to the weekly report generator."
TRANSLATED = "I prefer compact tables in the release notes."
PERSONAL_WORDS = ("Inès", "Moreau", "Montclaire", "signup form")
ROWS = [
    ("user", FRENCH),
    ("assistant", "D'accord, les notes de version auront des tableaux compacts."),
    ("user", SELF),
    ("assistant", ASSERTED),
    ("user", TECH),
    ("assistant", "Done, the colour tokens stay in src/palette.py."),
    ("user", PORTUGUESE),
    ("assistant", "Combinado, as listas ficam numeradas."),
]


def _session(home: Path, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000901"
    log = home / ".claude" / "projects" / "-ws-atelier" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"atelier-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-02T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(ROWS)), encoding="utf-8")


def _cand(kind: str, claim: str, quote: str, turn: int, anchors: tuple[str, ...] = (),
          lane: str | None = None) -> dict[str, Any]:
    cand = {"kind": kind, "claim": claim, "quote": quote, "quote_turn": turn,
            "anchors": list(anchors), "bucket": "general_dev"}
    if lane is not None:
        cand["recommended_lane"] = lane
    return cand


def _submit(cli: Cli, tmp_path: Path, worker: str, candidates: list[dict[str, Any]],
            run: str | None = None) -> tuple[str, dict[str, Any]]:
    pack_file = tmp_path / f"{worker}.json"
    claim = ["work", "claim", "--worker", worker, "--out", str(pack_file)]
    lease = cli(*claim, *(("--run", run) if run else ()))["lease"]
    assert lease is not None
    pack_text = pack_file.read_text(encoding="utf-8")
    pack = json.loads(pack_text)
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn and r.get("quotable"))
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record layout preferences", "outcome": "resolved"}],
        "candidates": candidates,
    }]}
    result = tmp_path / f"{worker}.result.json"
    result.write_text(json.dumps(answer), encoding="utf-8")
    reply = cli("work", "submit", lease["lease_id"], str(result))
    assert reply.get("accepted", True), reply
    return json.dumps(parse_data_block(pack["messages"][1]["content"]),
                      ensure_ascii=False), reply


def _documents(path: Path) -> list[tuple[str, str]]:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return [(str(lane), str(body)) for lane, body in sink.execute(
            "SELECT lane, body FROM documents")]


def _personal(payload: Any) -> bool:
    text = json.dumps(payload, ensure_ascii=False)
    return any(word in text for word in PERSONAL_WORDS)


def test_preferences_are_served_and_personal_details_stay_private(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    workspace = tmp_path / "projects" / "atelier"
    _session(tmp_path / "home", workspace)
    key = project_key_for_path(str(workspace))
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]

    # An ordinary worker sees the preferences and the technical turn, never a personal one.
    shown, reply = _submit(cli, tmp_path, "ordinary", [
        _cand("preference", FRENCH, FRENCH, 0),
        _cand("knowledge_doc", TECH, TECH, 4, ("src/palette.py",)),
        _cand("preference", PORTUGUESE, PORTUGUESE, 6),
        _cand("preference", SELF, SELF, 2),
        _cand("preference", TRANSLATED, FRENCH, 0),
    ], run=plan)
    assert FRENCH in shown and PORTUGUESE in shown and TECH in shown
    assert not _personal(shown)
    assert sorted((p["candidate_index"], p["reason"]) for p in reply["pruned"]) == [
        (3, "quote_turn.hidden"), (4, "injection.uncorroborated_directive")]

    result = cli("run", "--plan", plan)
    assert result["status"] == "COMPLETED" and result["fold"]["ops"] == {"ADD_DECISION": 3}
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"] and cli("replay", "--verify")["ok"]
    documents = _documents(kb)
    bodies = "\n".join(body for _lane, body in documents)
    assert FRENCH in bodies and PORTUGUESE in bodies and TECH in bodies
    assert TRANSLATED not in bodies and not _personal(documents)

    # Retrieval: each preference is served with its exact, verified, typed citation.
    for query, sentence in (("tableaux compacts notes de version", FRENCH),
                            ("listas numeradas guias", PORTUGUESE)):
        found = cli("search", query, "--project", key)
        answers = [r for r in found["results"] if r["source"] == "kb"]
        hit = next(r for r in answers if r["span_ref"]
                   and cli("show", r["span_ref"])["text"] == sentence)
        assert hit["authority"] == "human_verified" and hit["status"] == "current", hit
        opened = cli("show", hit["span_ref"])
        assert opened["verified"] and opened["author_kinds"] == ["human_typed"]
    for query in ("Inès Moreau Montclaire", "home address signup form"):
        assert cli("search", query, "--project", key)["results"] == []
    # A private reader may see the user's own typed raw turn, never the assistant's claim.
    private = cli("search", "home address signup form", "--project", key,
                  "--max-lane", "private")
    assert not any("signup form" in json.dumps(r) for r in private["results"])

    # An explicitly private worker revisits the withheld turns exactly once.
    update_config(config, {"inference": {"worker_lane": "private"}})
    assert cli("run", "--incremental")["status"] == "AWAITING_WORKERS"
    shown, reply = _submit(cli, tmp_path, "private-review", [
        _cand("preference", SELF, SELF, 2, lane="private"),
        _cand("preference", ASSERTED, ASSERTED, 3, lane="private"),
    ])
    assert SELF in shown and ASSERTED in shown
    assert [(p["candidate_index"], p["reason"]) for p in reply["pruned"]] == [
        (1, "profile.self_report")]
    assert cli("run", "--incremental")["status"] == "COMPLETED"
    assert cli("run", "--incremental")["status"] == "NO_CHANGES"
    assert cli("sync")["ok"]
    documents = _documents(kb)
    assert [lane for lane, body in documents if "Inès" in body] == ["private"]
    assert not any("signup form" in body for _lane, body in documents)
    assert cli("search", "Inès Moreau Montclaire", "--project", key)["results"] == []
    private = cli("search", "Inès Moreau Montclaire", "--project", key, "--max-lane", "private")
    answers = [r for r in private["results"] if r["source"] == "kb"]
    assert answers and all(r["authority"] == "human_verified" for r in answers)
    assert any(SELF in json.dumps(r, ensure_ascii=False) for r in answers)
