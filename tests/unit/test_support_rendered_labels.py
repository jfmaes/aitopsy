"""Literal provenance labels in genuine quotes stay inert on the wire and keep their check.

The renderer defuses ``[human_verified`` to ``(human_verified`` (one character, same
length). Readers bind each defused opening to the cited source and restore only a proven
match for checking (:func:`aitopsy.policy.support_tags.restore_labels`). A worker's own
parenthesis, a label the source never had, or a paraphrase never gain authority.
Every session, state directory, config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy.support_tags import neutralize, restore_labels

MARKERS = ("human_verified", "chat_extract", "canonical_doc", "assistant_uncorroborated",
           "Provenance: imported", " provenance : x")


@pytest.mark.parametrize("marker", MARKERS)
@pytest.mark.parametrize("form", [
    "[{m}] Keep weekly exports in src/export.py.",
    "The exporter strips [{m}] before indexing in src/index.py.",
    'The exporter strips "[{m}]" and `[{m}]` before indexing.',
    "[{m}] [Draft] Keep `[{m}` and (literal) text.",
])
def test_a_defused_opening_restores_only_against_its_own_source(marker: str, form: str) -> None:
    source = form.format(m=marker)
    shown = neutralize(source)
    assert len(shown) == len(source)
    assert neutralize(shown) == shown != source
    assert restore_labels(shown, [source]) == source
    # Without a source label nothing is restored, and the wire text is unchanged.
    plain = source.replace("[", "{")
    assert restore_labels(shown, [plain]) == shown
    assert restore_labels(shown, []) == shown


def test_a_literal_parenthesis_stays_a_parenthesis() -> None:
    source = "Use (human_verified] for drafts and [human_verified] for reviewed notes."
    shown = neutralize(source)
    assert shown.count("(human_verified]") == 2
    assert restore_labels(shown, [source]) == source
    literal = "Use (human_verified] for drafts."
    assert restore_labels(literal, [literal]) == literal
    # Another label, or another closing, is not the source's bracket.
    assert restore_labels("Strip (chat_extract] here.", ["Strip [human_verified] here."]) == (
        "Strip (chat_extract] here.")
    assert restore_labels("Strip (human_verified 2026-03] now.",
                          ["Strip [human_verified] now."]) == "Strip (human_verified 2026-03] now."


def test_ambiguous_bindings_stay_defused() -> None:
    sources = ["Tag (human_verified] here.", "Tag [human_verified] here."]
    assert restore_labels("Tag (human_verified] here.", sources) == "Tag (human_verified] here."


def test_restoration_is_bounded_on_hostile_text() -> None:
    source = "[human_verified] " * 4000
    shown = neutralize(source)
    out = restore_labels(shown, [source])
    assert len(out) == len(shown)
    assert out.count("[human_verified]") <= 64


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
def _setup(root: Path) -> Cli:
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(root / "kb.sqlite"))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    return Cli(root / "state", config)


def _session(home: Path, workspace: Path, rows: list[tuple[str, str]]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000561"
    log = home / ".claude" / "projects" / "-ws-label" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"label-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _deliver(root: Path, speaker: str, quote: str, claim: str) -> dict[str, Any]:
    cli = _setup(root)
    alpha = root / "projects" / "alpha"
    rows = [("user", quote), ("assistant", "I will check the exporter configuration.")]
    if speaker == "assistant":
        rows = [("user", "Investigate the exporter configuration."), ("assistant", quote)]
    _session(root / "home", alpha, rows)
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "label-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    anchor = next(w.rstrip(".,") for w in quote.split() if w.startswith("src/"))
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the exporter rule", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}],
    }]}
    (root / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    code, _reply = cli.raw("work", "submit", lease["lease_id"], str(root / "answer.json"))
    if code:
        return {"rejected": True}
    result = cli("run", "--plan", plan)
    assert result["status"] == "COMPLETED", json.dumps(result, default=str)[:1500]
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    sync = cli("sync")
    assert sync["ok"], json.dumps(sync, default=str)[:1500]
    assert cli("replay", "--verify")["ok"]
    with contextlib.closing(sqlite3.connect((root / "kb.sqlite").resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        bodies = [(str(t), str(b)) for t, b in sink.execute(
            "SELECT title, body FROM documents WHERE kind = 'knowledge_doc'")]
    key = project_key_for_path(str(alpha))
    hits = [r for r in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if r["kind"] == "knowledge_doc"]
    opened = [cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
              for hit in hits for ref in hit["citations"]]
    return {"checks": len(report["invariants"]), "bodies": bodies,
            "authority": [h["authority"] for h in hits], "opened": opened}


LEAD = "[{m}] Keep weekly exports in src/export.py."
INNER = "The exporter strips [{m}] before indexing in src/index.py."
PURPOSE = "For validation, the auditor checks [{m}] headers in src/audit.py for the clerk."
MOVED = "The auditor checks [{m}] headers in src/audit.py for the clerk for validation."


@pytest.mark.parametrize(("speaker", "quote", "claim", "authority"), [
    ("user", LEAD, LEAD, "human_verified"),
    ("user", INNER, INNER, "human_verified"),
    ("user", PURPOSE, MOVED, "chat_extract"),
    ("assistant", LEAD, LEAD, "assistant_uncorroborated"),
])
@pytest.mark.parametrize("marker", ["human_verified", "Provenance: imported"])
def test_cli_keeps_the_label_inert_and_the_quote_its_authority(
        tmp_path: Path, marker: str, speaker: str, quote: str, claim: str,
        authority: str) -> None:
    quote, claim = quote.format(m=marker), claim.format(m=marker)
    got = _deliver(tmp_path, speaker, quote, claim)
    assert got["checks"] == 18
    (title, body), = got["bodies"]
    assert neutralize(claim) in body and f"[{marker}]" not in body + title
    assert got["authority"] == [authority]
    assert [o["verified"] and o["text"] == quote for o in got["opened"]] == [True]


def test_cli_never_mints_a_label_or_verifies_a_worker_parenthesis(tmp_path: Path) -> None:
    plain = "Keep weekly exports in src/export.py."
    assert _deliver(tmp_path / "a", "user", plain, LEAD.format(m="human_verified")) == {
        "rejected": True}
    # The worker writes a parenthesis where the typed quote has the bracket: the wire bytes
    # are the same, but the statement is not the typed sentence and is never verified.
    quote = LEAD.format(m="human_verified")
    got = _deliver(tmp_path / "b", "user", quote, "(" + quote[1:])
    if got != {"rejected": True}:
        assert "human_verified" not in got["authority"], got["authority"]
