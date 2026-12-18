"""Tier-0 + Tier-1 fusion: workspace rule predicates, board sessions, semantic friction,
scoped proposal ids, and correction specificity (synthetic data only)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from aitopsy.board.connection import immediate
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    MessageKind,
    SpanRef,
)
from aitopsy.domain.utilization import ActuatorId, DetectorId
from aitopsy.evidence.projection import open_projection
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.utilization import (
    DetectorContext,
    fuse_tier1_events,
    load_board_sessions,
    load_workspace_rule_predicates,
    predicates_from_text,
    rank_proposals,
    run_detectors,
)
from aitopsy.utilization.features import Session, classify_correction, extract_features
from aitopsy.utilization.scoring import actuator_for

AGENTS = (
    "# Repo rules\n\n"
    "- Never run `git push --force` on shared branches.\n"
    "- Use `uv run pytest` instead of `pytest`.\n"
    "- Prefer small commits.\n"
    "- Always regenerate docs; do not use `make legacy-docs`.\n"
    "```\n- Never run `rm -rf /` (inside a fence: ignored)\n```\n"
    "<!-- aitopsy:begin repo-rules -->\n- [keep-id] Never call `curl | sh` installers.\n"
    "<!-- aitopsy:end repo-rules -->\n"
)


def _ev(conv: str, turn: int, author: AuthorKind, text: str, **meta: object) -> CanonicalEvent:
    kind = MessageKind.COMMAND if author is AuthorKind.TOOL_CALL else MessageKind.TEXT
    block = ContentBlock(kind, text, meta=meta)
    return CanonicalEvent(f"{conv}-{turn}", conv, turn, author, kind, (block,))


def test_workspace_rule_predicates_are_deterministic_and_crlf_safe(tmp_path: Path) -> None:
    preds = {p.text: p for p in predicates_from_text(AGENTS)}
    assert "Prefer small commits." not in preds  # positive prose has no predicate
    assert not any("rm -rf" in t for t in preds)  # fenced examples are ignored
    force = preds["Never run `git push --force` on shared branches."]
    assert force.violated_by("git  push --force origin main") and not force.violated_by("git push")
    swap = preds["Use `uv run pytest` instead of `pytest`."]
    assert swap.violated_by("pytest -q") and not swap.violated_by("uv run pytest -q")
    assert preds["Never call `curl | sh` installers."].rule_id == "keep-id"
    shuffled = "\n".join(reversed(AGENTS.split("\n")))
    assert {p.rule_id for p in predicates_from_text(shuffled)} >= {force.rule_id, swap.rule_id}
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_bytes(AGENTS.replace("\n", "\r\n").encode())
    (repo / "CLAUDE.md").write_text("- Don't use `npm install -g`.\n", encoding="utf-8")
    loaded = load_workspace_rule_predicates([repo, tmp_path / "missing"])
    assert force.rule_id in {p.rule_id for p in loaded} and len(loaded) == len(preds) + 1
    assert [p.rule_id for p in loaded] == sorted(p.rule_id for p in loaded)


def test_rule_artifacts_feed_predicates(board: sqlite3.Connection, tmp_path: Path) -> None:
    from aitopsy.board.objects import ObjectStore

    store = ObjectStore(board, overflow_dir=tmp_path / "objects")
    body = store.put_text("# Rule\n\n- Never run `docker system prune -a`.\n", kind="artifact")
    with immediate(board):
        board.execute(
            "INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, status, "
            "created_at, updated_at) VALUES ('ar1', 'rule', 't', ?, 'local_only', 'VERIFIED', "
            "'now', 'now')",
            (body,),
        )
    (pred,) = load_workspace_rule_predicates([], conn=board, store=store)
    assert pred.rule_id.startswith("ar-") and pred.violated_by("docker system prune -a --volumes")


def test_workspace_rules_make_d12_and_d13_fire() -> None:
    rules = tuple(predicates_from_text(AGENTS))
    pushes = [
        Session(f"s{i}", (_ev(f"s{i}", 0, AuthorKind.HUMAN_TYPED, "ship it"),
                          _ev(f"s{i}", 1, AuthorKind.TOOL_CALL, "git push --force origin main",
                              tool="bash", command="git push --force origin main")))
        for i in range(3)
    ]  # fmt: skip
    injected = [
        Session(f"i{i}", (_ev(f"i{i}", 0, AuthorKind.HARNESS_INJECTED, AGENTS),
                          _ev(f"i{i}", 1, AuthorKind.HUMAN_TYPED, "tidy README.md")))
        for i in range(3)
    ]  # fmt: skip
    events = run_detectors(pushes + injected, DetectorContext(rules=rules))
    detectors = {e.detector for e in events}
    assert DetectorId.D12 in detectors and DetectorId.D13 in detectors


def test_corrections_ignore_bare_requests_and_pasted_logs() -> None:
    assert classify_correction('Traceback (most recent call last):\n  File "x.py"') is None
    assert classify_correction("ERROR: tests still fail in module x") is None
    assert classify_correction("Output it as JSON please") is None
    assert classify_correction("No, that's wrong") is not None
    assert classify_correction("it still fails\nE   AssertionError") is not None
    bare = "no, it's not working and tests still fail"
    request = Session("r", (_ev("r", 0, AuthorKind.HUMAN_TYPED, bare),))
    assert extract_features(request).corrections == []
    pasted = Session("p", (
        _ev("p", 0, AuthorKind.HUMAN_TYPED, "fix it"),
        _ev("p", 1, AuthorKind.ASSISTANT, "Done."),
        _ev("p", 2, AuthorKind.HUMAN_PASTED, "still failing: wrong environment"),
    ))  # fmt: skip
    assert extract_features(pasted).corrections == []


def _seed_board(board: sqlite3.Connection) -> sqlite3.Connection:
    proj = open_projection(None)
    rows = [
        ("c2", 0, "human_typed", "text", "add retries to the client", {}),
        ("c2", 1, "tool_call", "command", "pytest -q",
         {"tool": "bash", "command": "pytest -q", "exit_code": 1, "junk": "x"}),
        ("c2", 2, "assistant", "text", "All tests pass now.", {}),
        ("c2", 3, "human_typed", "text", "it still fails, did you run it?", {}),
    ]  # fmt: skip
    with immediate(board):
        board.execute("UPDATE conversations SET project_key = 'proj-a' WHERE conv_id = 'c2'")
        for conv, turn, author, kind, text, meta in rows:
            board.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
                "text_hash, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"{conv}-{turn}", conv, turn, author, kind, text_digest(text),
                 json.dumps(meta)),
            )
            ref = SpanRef.from_text(conv, turn, turn, text, 0, len(text)).format()
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
                "VALUES (?, ?, ?, ?, ?, 'proj-a', 'local_only', 'r', 'p', ?)",
                (f"{conv}-{turn}", conv, turn, author, ref, text),
            )
        board.execute(
            "INSERT INTO episode_annotations (run_id, conv_id, segment_idx, turn_start, turn_end, "
            "intent, outcome, task_class, corrections_json) VALUES ('r1', 'c2', 0, 0, 3, "
            "'add retries', 'partial', 'bugfix', '[\"FALSE_DONE\"]')"
        )
        span = SpanRef.from_text("c2", 3, 3, rows[3][4], 0, 13).format()
        board.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, task_class, correction, project_key, created_at) VALUES "
            "('k1', 'r1', 'c2', 0, 'rule', 'Always run the tests before claiming done.', "
            "'it still fails', ?, 'bugfix', 'RULE_VIOLATION', 'proj-a', 'now')",
            (span,),
        )
    return proj


def test_board_sessions_restore_meta_and_fuse_tier1(board: sqlite3.Connection, run: str) -> None:
    proj = _seed_board(board)
    (session,) = [s for s in load_board_sessions(board, proj, run_id=run) if s.conv_id == "c2"]
    tool = session.events[1].blocks[0].meta
    assert tool == {"tool": "bash", "command": "pytest -q", "exit_code": 1}
    assert session.project_key == "proj-a" and session.task_class == "bugfix"
    assert session.episodes and session.episodes[0].task_class == "bugfix"
    tier0 = run_detectors([session])
    fused = fuse_tier1_events(board, [session], tier0=tier0, run_id=run)
    tier1 = [e for e in fused if e.payload.get("source") == "tier1"]
    assert {e.detector for e in tier1} == {DetectorId.D10, DetectorId.D12}
    rule = next(e for e in tier1 if e.payload["record"] == "candidate")
    assert actuator_for(rule) is ActuatorId.A2 and rule.payload["project_key"] == "proj-a"
    assert rule.span_ref is not None and rule.episode_id is not None
    note = next(e for e in tier1 if e.payload["record"] == "annotation")
    assert note.span_ref is not None and note.span_ref.verify(session.events[3].text)
    assert fuse_tier1_events(board, [session], tier0=tier0, run_id=run) == fused
    order = [list(DetectorId).index(e.detector) for e in fused]
    assert order == sorted(order) and len({e.friction_id for e in fused}) == len(fused)


def _procedure(project: str, i: int) -> dict[str, str | list[str]]:
    ref = SpanRef.from_text(f"{project}-c{i}", 0, 0, "use uv", 0, 6).format()
    return {"kind": "skill", "candidate_id": f"{project}{i}", "span_ref": ref,
            "project_key": project, "anchors": ["make release", "git tag"],
            "claim": "Release checklist: run `make release` then `git tag` the build",
            "quote": "run make release then git tag the build"}


def test_fuse_from_records_and_scoped_proposal_ids() -> None:
    ref = SpanRef.from_text("x1", 0, 0, "use uv", 0, 6).format()
    lone = [{"kind": "skill", "claim": "Release checklist", "span_ref": ref, "project_key": "a"},
            {"kind": "workflow", "claim": "Plan first", "span_ref": ref, "project_key": "a"}]
    assert fuse_tier1_events(lone) == []  # one-episode skill/workflow claims never propose
    recs = [
        *(_procedure(p, i) for p in ("alpha-1234abcd", "beta-1234abcd") for i in range(3)),
        {"kind": "knowledge_doc", "claim": "ignored", "span_ref": ref},
        {"kind": "rule", "claim": "Use uv for everything", "span_ref": ref,
         "correction": "user repeated it"},
        {"conv_id": "x1", "turn_start": 0, "turn_end": 0, "intent": "i", "outcome": "abandoned"},
    ]  # fmt: skip
    events = fuse_tier1_events(recs)
    detectors = [DetectorId.D2] * 6 + [DetectorId.D4, DetectorId.D14]
    assert [e.detector for e in events] == detectors
    rule = events[6]  # a stated rule is a spec gap -> A2, not a covered-but-violated D12
    assert actuator_for(rule) is ActuatorId.A2 and rule.payload["kind"] == "SPEC_GAP"
    ranked = rank_proposals(events)
    skill_ids = {r.proposal.proposal_id for r in ranked if r.proposal.actuator is ActuatorId.A4}
    assert len(skill_ids) == 2  # same pattern in two repos never collides
    twins = [_procedure("gamma-1234abcd", 0), _procedure("gamma-5678abcd", 1),
             _procedure("gamma-9999abcd", 2)]  # path-hash twins pool into one canonical repo
    assert len([e for e in fuse_tier1_events(twins) if e.detector is DetectorId.D2]) == 3
