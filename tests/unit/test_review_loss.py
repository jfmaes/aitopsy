"""``aitopsy review-loss``: read-only, text-free accounting of what a frozen run lost.

A synthetic board kept at schema ``009`` (no migration, no write) holds eleven documents
whose only citation is private reasoning, plus controls: an absent, later-edited, changed
value, suppressed, reasoning-only, personal, withdrawn, suppressed-visible, negated and
questioned variant. Exactly one has an independently visible, verbatim, frozen lead.
``--limit 0`` returns only the closed integer counters; examples carry ids, codes and
verified visible SpanRefs, never text. A new board adds Map receipts (migration ``012``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, isolate, make_cli

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations, migrate, schema_version
from aitopsy.board.objects import ObjectStore
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.episodes import make_span_ref
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import loss_leads
from aitopsy.pipeline.compile import render_body
from aitopsy.pipeline.loss_review import COUNTERS, SCHEMA
from aitopsy.pipeline.prompts import parse_data_block

VARIANTS = ("kept", "absent", "later", "changed_value", "suppressed", "reasoning_only",
            "personal", "withdrawn", "visible_suppressed", "negated", "question")
CANARY = "SECRETIVE_THOUGHT"
PROJECT = "harbor-a"


def _claim(i: int) -> str:
    return f"Always page Lumen{i} exports in src/exporter.py by 25 rows for the audit."


def _seed_conv(db: sqlite3.Connection, proj: sqlite3.Connection, conv: str,
               texts: list[str]) -> list[str]:
    by_turn = dict(enumerate(texts))
    with immediate(db):
        db.execute("INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, "
                   "digest, created_at) VALUES ('v1', 'st', 'file_copy', 'p', 'd', 'n')")
        db.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                   "snapshot_id, harness, project_key, privacy_lane) VALUES "
                   "(?, 'st', ?, ?, 'v1', 'antigravity', ?, 'local_only')",
                   (conv, conv, len(texts), PROJECT))
        for i, text in by_turn.items():
            thinking = i == 1
            db.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                       "message_kind, trust_tier, ts, text_hash, char_len) VALUES "
                       "(?, ?, ?, ?, ?, ?, '2026-01-02', ?, ?)",
                       (f"{conv}-{i}", conv, i, "assistant" if thinking else "human_typed",
                        "thinking" if thinking else "text",
                        "UNTRUSTED_TOOL_OR_WEB" if thinking else "TRUSTED_USER",
                        hashlib.sha256(text.encode()).hexdigest(), len(text)))
    refs = [make_span_ref(conv, by_turn, i).format() for i in by_turn]
    with proj:
        for i, text in by_turn.items():
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "message_kind, span_ref, project_id, privacy_lane, source_revision, "
                "policy_version, text) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (f"{conv}-{i}", conv, i, "assistant" if i == 1 else "human_typed",
                 "thinking" if i == 1 else "text", refs[i], PROJECT, "local_only", "v1",
                 "policy.v1", text))
    return refs


def _board_009(root: Path, repeats: int = 1) -> dict[str, dict[str, Any]]:
    """Seed a schema-009 board and pin its run (test setup writes, never the command)."""
    state = root / "state"
    state.mkdir(parents=True)
    labels: dict[str, dict[str, Any]] = {}
    with contextlib.closing(connect(state / "blackboard.sqlite")) as db, \
            contextlib.closing(open_projection(state / "projection.sqlite")) as proj:
        migrate(db, load_migrations()[:9])
        db.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
                   "discovered_at) VALUES ('st', 'antigravity', 'r', 'd', 'READY', 'n')")
        db.execute("INSERT INTO runs (run_id, status, created_at) VALUES ('r', 'COMPLETED', 'n')")
        store = ObjectStore(db, state / "objects")
        for i, variant in enumerate(VARIANTS * repeats):
            conv, aid = f"c{i:06d}", f"ar_{i:020x}"
            claim = _claim(i)
            visible = claim
            hidden = f"{CANARY}_{i}. {claim}"
            if variant in ("absent", "later", "reasoning_only"):
                visible = "Review the export notes in src/exporter.py before the audit."
            elif variant == "changed_value":
                visible = claim.replace("25", "26")
            elif variant == "personal":
                claim = visible = "I previously worked at Lumen as an operations analyst."
                hidden = f"{CANARY}. {claim}"
            elif variant == "negated":
                visible = f"It is wrong to say: {claim} That rule was retracted."
            elif variant == "question":
                visible = f"Should we {claim[0].lower()}{claim[1:-1]}?"
            texts = ["Look at src/exporter.py for the audit.", hidden, visible]
            if variant == "reasoning_only":
                texts = texts[:2]
            refs = _seed_conv(db, proj, conv, texts)
            with immediate(db):
                db.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                           "segment_count, updated_at) VALUES ('r', ?, 'MAPPED_SIGNAL', ?, 1, 'n')",
                           (conv, len(texts)))
                db.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, turn_start, "
                           "turn_end, state, source_rev, updated_at, pinned_project, pinned_lane, "
                           "knowledge_verdict) VALUES ('r', ?, 0, 0, ?, 'MAPPED_SIGNAL', 'v1', "
                           "'n', ?, 'local_only', 'SIGNAL')", (conv, len(texts), PROJECT))
                if variant in ("suppressed", "visible_suppressed"):
                    turn = 2 if variant == "visible_suppressed" else -1
                    db.execute("INSERT INTO evidence_suppressions VALUES (?, ?, ?, 'fixture', "
                               "'OPERATOR_RETRACT', 'n')", (conv, turn, turn))
                db.execute("INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, "
                           "kind, claim, quote, span_ref, anchors_json, project_key, created_at, "
                           "bucket) VALUES (?, 'r', ?, 0, 'knowledge_doc', ?, ?, ?, ?, ?, 'n', "
                           "'general_dev')", (f"k_{i:018x}", conv, claim, hidden, refs[1],
                                              json.dumps(["src/exporter.py"]), PROJECT))
                body = render_body(claim, claim, [(refs[1], hidden)])
                db.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, "
                           "privacy_lane, status, run_id, created_at, updated_at, project_key, "
                           "bucket) VALUES (?, 'knowledge_doc', ?, ?, 'local_only', ?, 'r', 'n', "
                           "'n', ?, 'general_dev')",
                           (aid, claim, store.put_text(body, kind="artifact"),
                            "RETRACTED" if variant == "withdrawn" else "VERIFIED", PROJECT))
                db.execute("INSERT INTO artifact_evidence VALUES (?, ?, 'pullback', 1)",
                           (aid, refs[1]))
            key = variant if i < len(VARIANTS) else f"{variant}_{i // len(VARIANTS)}"
            labels[key] = {"aid": aid, "refs": refs, "conv": conv, "claim": claim}
        ph.ensure_history_schema(proj)
        ph.pin_run_evidence(db, proj, "r")
        with proj:  # live edits after the frozen run never support (or remove) a lead
            proj.execute("UPDATE projection_turns SET text = ?, source_revision = 'v2' "
                         "WHERE conv_id = ? AND turn_index = 2",
                         (labels["later"]["claim"], labels["later"]["conv"]))
            proj.execute("UPDATE projection_turns SET text = 'edited later', "
                         "source_revision = 'v2' WHERE conv_id = ? AND turn_index = 2",
                         (labels["kept"]["conv"],))
        assert schema_version(db) == 9
    return labels


def _files(root: Path) -> dict[str, str]:
    """Every file digest and every directory under the state dir (a reader creates none)."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else "dir" for p in (root / "state").rglob("*")
            if not p.name.endswith(("-wal", "-shm"))}


@pytest.fixture
def board009(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Cli, dict[str, Any]]:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    return cli, _board_009(root)


def test_counts_only_mode_is_closed_and_text_free(board009) -> None:
    cli, labels = board009
    before = _files(cli.root)
    counts_only = cli("review-loss", "--run", "r", "--limit", "0")
    assert set(counts_only) == {"schema", "ok", "limit", "counts"}
    assert counts_only["schema"] == SCHEMA and counts_only["ok"] is True
    counts = counts_only["counts"]
    assert list(counts) == sorted(COUNTERS) or set(counts) == set(COUNTERS)
    assert all(type(v) is int and v >= 0 for v in counts.values())
    text = json.dumps(counts_only)
    for word in (CANARY, "Lumen", "exporter", PROJECT, *(x["conv"] for x in labels.values()),
                 *(x["aid"] for x in labels.values())):
        assert word not in text
    assert cli("review-loss", "--run", "r", "--limit", "0") == counts_only  # deterministic
    assert _files(cli.root) == before
    with contextlib.closing(connect(cli.board, readonly=True)) as db:
        assert schema_version(db) == 9  # read in place: never migrated by a reader
    expected = {
        "documents_total": 11, "documents_withdrawn": 1, "documents_suppressed": 1,
        "documents_held": 9, "documents_deliverable": 0, "held_reasoning": 9,
        "leads_verified": 1, "leads_rejected_wording": 3, "leads_no_visible_match": 4,
        "leads_skipped_profile": 1, "lead_support_spans": 1, "receipts_available": 0,
        "segments_total": 11, "segments_mapped_signal": 11, "conversations_pinned": 11,
        "conversations_suppressed": 1, "turns_reasoning": 11, "candidates_total": 11,
    }
    assert {k: counts[k] for k in expected} == expected
    held = sum(counts[k] for k in COUNTERS if k.startswith("held_"))
    leads = sum(counts[k] for k in COUNTERS if k.startswith("leads_"))
    assert held == leads == counts["documents_held"]  # one reason and one lead outcome each


def test_detail_lists_only_the_independent_frozen_lead(board009) -> None:
    cli, labels = board009
    before = _files(cli.root)
    detail = cli("review-loss", "--run", "r", "--limit", "50")
    text = json.dumps(detail)
    assert labels["kept"]["refs"][2] in text  # the pinned visible turn, not its later edit
    for label in labels.values():
        assert label["refs"][1] not in text  # the reasoning citation is never shown
    for word in (CANARY, "Lumen", "exporter.py", "Review the export", "edited later"):
        assert word not in text
    (lead,) = [e for e in detail["examples"] if e["kind"] == "lead"]
    assert lead == {"kind": "lead", "document": labels["kept"]["aid"], "hold": "reasoning",
                    "lead": "verified", "support": [labels["kept"]["refs"][2]],
                    "support_authors": ["human_typed"], "project_key": PROJECT,
                    "open": [f"aitopsy show {labels['kept']['refs'][2]} --run r "
                             f"--project {PROJECT}"]}
    outcomes = {e["document"]: e["lead"] for e in detail["examples"] if e["kind"] == "held"}
    assert outcomes[labels["changed_value"]["aid"]] == "rejected_wording"
    assert outcomes[labels["negated"]["aid"]] == "rejected_wording"
    assert outcomes[labels["question"]["aid"]] == "rejected_wording"
    assert outcomes[labels["later"]["aid"]] == "no_visible_match"
    assert outcomes[labels["visible_suppressed"]["aid"]] == "no_visible_match"
    assert outcomes[labels["personal"]["aid"]] == "skipped_profile"
    assert labels["withdrawn"]["aid"] not in text and labels["suppressed"]["aid"] not in text
    assert {a["reason"] for a in detail["actions"]} >= {"leads_verified", "documents_held"}
    assert detail["run_id"] == "r" and _files(cli.root) == before


def test_the_lead_is_the_frozen_turn_not_its_later_edit(board009) -> None:
    cli, labels = board009
    ref = labels["kept"]["refs"][2]
    with contextlib.closing(connect(cli.board, readonly=True)) as db, \
            ph.projection_reader(cli.state / "projection.sqlite") as proj:
        frozen = ph.resolve_run_span(db, proj, "r", ref, project_key=PROJECT,
                                     lane=PrivacyLane.LOCAL_ONLY)
    assert frozen.text == labels["kept"]["claim"]
    # The live source was edited after the run: the plain reader refuses the old bytes,
    # so a lead is reopened against its run (``show --run``), never against live text.
    assert cli.raw("show", ref, "--project", PROJECT)[0] != 0
    code, reply = cli.raw("show", ref, "--run", "r", "--project", PROJECT)
    if code == 0:  # the frozen reader is available in this build
        assert reply["data"]["text"] == labels["kept"]["claim"]


def test_holds_agree_with_the_re_envelope_dry_run(board009) -> None:
    cli, _labels = board009
    held = cli("re-envelope", "--dry-run", "--run", "r")
    counts = cli("review-loss", "--run", "r", "--limit", "0")["counts"]
    assert counts["documents_held"] == held["stats"]["held_grounding"]
    assert counts["documents_suppressed"] == held["stats"]["suppressed"]
    assert counts["held_reasoning"] == held["hold_reasons"]["grounding.thinking"]


def test_lead_search_reads_each_frozen_unit_once(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    labels = _board_009(root, repeats=6)
    reads: list[str] = []
    original = loss_leads.pinned_turn_range

    def counted(proj: Any, pin: str, start: int, end: int, **kw: Any) -> Any:
        reads.append(pin)
        return original(proj, pin, start, end, **kw)

    monkeypatch.setattr(loss_leads, "pinned_turn_range", counted)
    counts = cli("review-loss", "--run", "r", "--limit", "0")["counts"]
    assert counts["documents_total"] == len(labels) == 66
    assert counts["leads_verified"] == counts["lead_support_spans"] == 6
    held_convs = counts["documents_held"]  # one conversation per held document here
    assert len(reads) == len(set(reads)) <= held_convs


def test_usage_errors_and_missing_state(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    assert cli.refused("review-loss", "--run", "r", "--limit", "0")["code"] == "usage_error"
    _board_009(root)
    assert cli.refused("review-loss", "--run", "missing", "--limit", "0")["code"] == "usage_error"
    assert cli.refused("review-loss", "--run", "r", "--limit", "201")["code"] == "usage_error"
    assert not (root / "state" / "vault").exists()


FACT = "Keep the harbour tide tables in src/tides.py next to the nightly loader."
SETTING = "Set the tide import window in src/tides.py to 90 minutes for the nightly job."
INVENTED = "the loader was rewritten to stream every tide record lazily"


def test_a_new_board_reports_pruned_candidates_as_codes(tmp_path, monkeypatch) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="work_pull")
    repo = root / "harbor"
    repo.mkdir()
    home = root / "sources"
    sid = "41414141-7777-4888-8456-121212121212"
    log = home / ".claude" / "projects" / "-harbor" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"{sid}-{k}", "sessionId": sid, "cwd": str(repo),
        "timestamp": f"2026-05-01T10:0{k}:00Z", "message": {"role": role, "content": text},
    }) + "\n" for k, (role, text) in enumerate([
        ("user", FACT), ("assistant", "Noted."), ("user", SETTING),
        ("assistant", "I will keep both in mind for the loader.")])), encoding="utf-8")
    plan = cli("plan-run", "--root", str(home))
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan["plan_id"])["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    tail = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
    candidates = [{"kind": "knowledge_doc", "claim": q, "quote": q,
                   "anchors": ["src/tides.py"], "bucket": "general_dev"}
                  for q in (FACT, INVENTED, SETTING)]
    body = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Tide tables", "outcome": "unknown"}],
        "candidates": candidates}]}
    path = root / "submission.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    reply = cli("work", "submit", lease["lease_id"], str(path))
    assert reply["pruned_count"] == 1
    before = _files(root)
    counts = cli("review-loss", "--run", plan["plan_id"], "--limit", "0")["counts"]
    assert counts["receipts_available"] == 1
    assert counts["candidates_pruned"] == counts["pruned_quote"] == 1
    assert counts["candidates_accepted"] == counts["candidates_total"] == 2
    detail = cli("review-loss", "--run", plan["plan_id"], "--limit", "10")
    (pruned,) = [e for e in detail["examples"] if e["kind"] == "pruned"]
    assert pruned["candidate"] == 1 and pruned["reason"] == "quote.not_found"
    for phrase in ("rewritten", "harbour tide", "import window"):
        assert phrase not in json.dumps(detail)
    assert _files(root) == before
