"""Stage-0 evidence: authorship, lineage collapse, compaction, episodes, SpanRef, projection."""

from __future__ import annotations

import hashlib

import pytest

from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import AuthorKind, EpisodeOutcome, SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ExitCode, InvariantError, PolicyBlockedError, exit_code_for
from aitopsy.evidence import (
    ConversationSummary,
    MessageEnvelope,
    RawConversation,
    RawTurn,
    ThreadInfo,
    backstop_hashes,
    classify,
    compact_tool_output,
    detect_duplicate_conversations,
    fold_subagent_threads,
    normalize_batch,
    open_projection,
    project_batch,
    resolve_span_ref,
    search,
    segment_conversation,
    span_for_substring,
)
from aitopsy.evidence.episodes import turn_texts
from aitopsy.evidence.lineage import prefix_segment_exclusions

BANNER = '[T3 Code: the agent in T3 thread "th-1" sent this message, not the user.]'
REMINDER = "<system-reminder>\nAs you answer, use the following context.\n</system-reminder>"


def _user(text: str, **transport: object) -> MessageEnvelope:
    return MessageEnvelope("user", text, transport)


# -- authorship --------------------------------------------------------------------------


def test_t3_peer_banner_and_delegation_prompt_are_peer_agent() -> None:
    banner = classify(_user(f"{BANNER}\n\nPlease review the parser module."))
    assert banner.author is AuthorKind.PEER_AGENT
    assert banner.rule == "markup.t3_peer_banner"
    delegated = classify(_user("Act as the implementation sub-agent for this task.\nDo X."))
    assert delegated.author is AuthorKind.PEER_AGENT


def test_system_reminder_injection_vs_quoted_by_typing_human() -> None:
    injected = classify(_user(REMINDER))
    assert injected.author is AuthorKind.HARNESS_INJECTED
    mixed_text = f"{REMINDER}\nplease fix the flaky retry test"
    mixed = classify(_user(mixed_text))
    assert mixed.author is AuthorKind.HUMAN_TYPED
    assert mixed.visible_text(mixed_text) == "please fix the flaky retry test"
    assert mixed.injected_spans[0].marker == "tag:system-reminder"
    quoted = f"why does {REMINDER} keep appearing in my prompts?"
    for transport in ({"author_kind": "human_typed"}, {"source": "keyboard"}):
        result = classify(_user(quoted, **transport))
        assert result.author is AuthorKind.HUMAN_TYPED
        assert result.injected_spans == ()
        assert result.visible_text(quoted) == quoted


def test_transport_metadata_wins_over_markup() -> None:
    assert classify(_user("hello", isMeta=True)).author is AuthorKind.HARNESS_INJECTED
    assert classify(_user(BANNER, author_kind="human_typed")).author is AuthorKind.HUMAN_TYPED
    assert classify(MessageEnvelope("assistant", REMINDER)).author is AuthorKind.ASSISTANT
    assert classify(MessageEnvelope("tool", "ok")).author is AuthorKind.TOOL_RESULT
    assert classify(_user("x", is_sidechain=True)).author is AuthorKind.PEER_AGENT


def test_typed_vs_pasted_and_raw_hash_preserved() -> None:
    typed_text = "the retry decorator swallows the timeout, can you look?"
    typed = classify(_user(typed_text))
    assert typed.author is AuthorKind.HUMAN_TYPED
    assert typed.text_hash == hashlib.sha256(typed_text.encode()).hexdigest()
    log = "\n".join(f"2026-12-10 10:00:{i:02d} ERROR worker {i} crashed" for i in range(12))
    assert classify(_user(log)).author is AuthorKind.HUMAN_PASTED
    assert classify(_user("short", pasted_contents={"1": "..."})).author is AuthorKind.HUMAN_PASTED


def test_backstop_hash_retags_recurring_instruction_block() -> None:
    block = "Always run the full test-suite before claiming a task is complete in this repo."
    sessions = {f"s{i}": [f"{block}\n\nquestion number {i}"] for i in range(5)}
    hashes = backstop_hashes(sessions)
    assert len(hashes) == 1
    assert classify(_user(block), injected_hashes=hashes).author is AuthorKind.HARNESS_INJECTED
    partial = classify(_user(f"{block}\n\nwhy is CI red?"), injected_hashes=hashes)
    assert partial.author is AuthorKind.HUMAN_TYPED
    assert partial.visible_text(f"{block}\n\nwhy is CI red?") == "why is CI red?"


# -- lineage -----------------------------------------------------------------------------

DIALOG = [
    ("user", "fix the import cycle in the loader module"),
    ("assistant", "I moved the registry import inside the function."),
    ("user", "continue"),
    ("assistant", "Done; tests pass."),
    ("user", "continue"),
]


def _conv(conv_id: str, store: str, dialog=DIALOG, **kw: object) -> RawConversation:
    turns = [
        RawTurn(role, text if store != "t3" else f"  {text}  ", locator=f"{conv_id}#{i}")
        for i, (role, text) in enumerate(dialog)
    ]
    kw.setdefault("project_id", "alpha")
    return RawConversation(conv_id, f"snap-{conv_id}", store, turns, **kw)  # type: ignore[arg-type]


def test_t3_wrapper_and_native_session_collapse_to_one_canonical_event_per_turn() -> None:
    batch = normalize_batch(
        [
            _conv("t3-thread-1", "t3", provider_session_id="sess-A"),
            _conv("cc-file-A", "claude_code", provider_session_id="sess-A"),
        ]
    )
    assert len(batch.conversations) == 1
    conv = batch.conversations[0]
    assert conv.conv_id == "sess-A"
    assert conv.source_conv_ids == ("cc-file-A", "t3-thread-1")
    assert [e.turn_index for e in conv.events] == list(range(len(DIALOG)))
    assert all(len(e.occurrence_ids) == 2 for e in conv.events)
    assert [e.text for e in conv.events][2:5:2] == ["continue", "continue"]  # repeats kept
    assert conv.events[0].text == DIALOG[0][1]  # native store text preferred over wrapper
    assert {(e.src_id, e.kind) for e in batch.edges} == {
        ("cc-file-A", "wrapper"),
        ("t3-thread-1", "wrapper"),
    }
    assert len(batch.occurrences) == 2 * len(DIALOG)


def test_export_resnapshot_prefix_and_browser_vs_local_lineage() -> None:
    old = _conv("exp-v1", "chatgpt_export", dialog=DIALOG[:3], native_id="n1", snapshot_rank=1)
    new = _conv("exp-v2", "chatgpt_export", native_id="n1", snapshot_rank=2)
    batch = normalize_batch([old, new])
    dup = batch.by_id()["exp-v1"].duplicate
    assert dup is not None and dup.state is LedgerState.EXCLUDED_DUPLICATE_PREFIX
    assert dup.lineage_of == "exp-v2" and batch.by_id()["exp-v2"].duplicate is None
    assert any(e.kind == "prefix_of" for e in batch.edges)
    hashes = tuple(f"h{i}" for i in range(10))
    disp = detect_duplicate_conversations(
        [
            ConversationSummary("web", "claude_export", (*hashes[:8], "x", "y"), is_export=True),
            ConversationSummary("local", "claude_code", hashes),
            ConversationSummary("local-copy", "claude_code", hashes),
        ]
    )
    # 80% shingle similarity is not proof: the web copy's two distinct turns stay.
    assert "web" not in disp and "local" not in disp
    assert disp["local-copy"].state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE
    assert disp["local-copy"].lineage_of == "local"


def test_fork_prefix_segments_and_subagent_folding() -> None:
    parent = [f"t{i}" for i in range(120)]
    fork = parent[:100] + [f"f{i}" for i in range(30)]
    assert prefix_segment_exclusions(fork, parent) == [0, 1]
    threads = [
        ThreadInfo("root", None, cwd="/srv/work/app"),
        ThreadInfo("w1", "root", cwd="/tmp/worker-1"),
        ThreadInfo("w2", "w1", cwd="/tmp/worker-2"),
        ThreadInfo("w3", "root", cwd="/tmp/worker-3", has_failure_fix_chain=True),
        ThreadInfo("w4", "root", cwd="/tmp/worker-4", has_unresolved=True),
    ]
    assert fold_subagent_threads(threads) == {"w1": "root", "w2": "root"}


# -- compaction --------------------------------------------------------------------------


def _log(ts: str, uid: str, pid: int) -> str:
    lines = [f"step {i}: ok" for i in range(99)]
    lines.append(
        f"{ts} ERROR pid={pid} request {uid} failed: ConnectionRefusedError: "
        "[Errno 111] Connection refused (db.py:42)"
    )
    return "\n".join(lines)


def test_tool_output_compaction_keeps_head_tail_and_stable_err_sig() -> None:
    raw = _log("2026-12-10T10:00:00Z", "123e4567-e89b-12d3-a456-426614174000", 4242)
    out = compact_tool_output(raw, command="pytest -x", exit_code=1)
    assert out.head == tuple(raw.splitlines()[:20]) and out.tail == tuple(raw.splitlines()[-40:])
    assert out.omitted_lines == 40 and out.total_lines == 100
    assert out.raw_hash == hashlib.sha256(raw.encode()).hexdigest()
    assert (out.raw_char_start, out.raw_char_end) == (0, len(raw))
    assert out.err_sig is not None
    assert "ConnectionRefusedError" in out.err_sig and "Connection refused" in out.err_sig
    for volatile in ("4242", "2026", "123e4567"):
        assert volatile not in out.err_sig
    other = compact_tool_output(
        _log("2027-01-02T03:04:05Z", "0" * 8 + "-1111-2222-3333-" + "4" * 12, 7)
    )
    assert other.err_sig == out.err_sig
    rendered = out.render()
    assert rendered.startswith("$ pytest -x\n[exit 1]") and "40 lines omitted" in rendered
    short = compact_tool_output("all good", exit_code=0)
    assert not short.compacted and short.err_sig is None


# -- episodes, segments, SpanRef & projection --------------------------------------------


def test_segments_are_fixed_half_open_fifty_turn_windows() -> None:
    bounds = [(s.turn_start, s.turn_end) for s in segment_conversation("c", 120)]
    assert bounds == [(0, 50), (50, 100), (100, 120)]
    assert segment_conversation("c", 0) == []


def test_episode_split_and_outcomes() -> None:
    dialog = [
        ("user", "the cache test fails on CI"),
        ("assistant", "Pinned the clock in the fixture."),
        ("user", "thanks, that fixed it"),
        ("user", "new task: add a --json flag to the report command"),
        ("assistant", "Here is a draft."),
        ("user", "never mind, forget it"),
    ]
    conv = normalize_batch([_conv("ep", "codex", dialog=dialog)]).conversations[0]
    assert [(e.turn_start, e.turn_end) for e in conv.episodes] == [(0, 2), (3, 5)]
    assert [e.outcome for e in conv.episodes] == [EpisodeOutcome.RESOLVED, EpisodeOutcome.ABANDONED]
    assert conv.episodes[0].intent == "the cache test fails on CI"


def test_compartment_never_derived_from_turn_text_and_unknown_is_per_store() -> None:
    cue = "Contents of /srv/work/alpha-svc/AGENTS.md (project instructions):\nUse uv."
    turns = [RawTurn("user", f"<system-reminder>\n{cue}\n</system-reminder>\nwhy is CI red?", "0")]
    conv = normalize_batch([RawConversation("c9", "s9", "claude_code", turns)]).conversations[0]
    assert conv.label.project_id == "__unknown__:s9"  # text cues are not provenance
    assert conv.label.lane is PrivacyLane.PRIVATE  # unknown lane provenance -> strict
    assert conv.events[0].text == "why is CI red?"
    trusted = [RawTurn("user", "why is CI red?", "0", {"cwd": "/srv/work/alpha-svc"})]
    named = normalize_batch([RawConversation("c8", "s8", "claude_code", trusted)])
    assert named.conversations[0].label.project_id.startswith("alpha-svc-")


def test_spanref_round_trip_and_cross_project_isolation() -> None:
    token = "sk-" + "test" * 8
    dialog = [
        ("user", f'calling the API with curl -H "Authorization: Bearer {token}" fails'),
        ("assistant", "Rotate the key and retry with the refreshed bearer token."),
    ]
    alpha = _conv("a1", "codex", dialog=dialog, privacy_lane="local_only")
    beta = _conv("b1", "codex", dialog=DIALOG[:2], project_id="beta", privacy_lane="cloud")
    batch = normalize_batch([alpha, beta])
    conv_a = batch.by_id()["a1"]
    assert token not in conv_a.events[0].text and "${BEARER_TOKEN}" in conv_a.events[0].text
    assert conv_a.redactions and all(token not in str(r) for r in conv_a.redactions)
    db = open_projection()
    assert project_batch(db, batch.conversations, source_revision="rev1") == 4
    ref = span_for_substring("a1", turn_texts(conv_a.events), 0, 1, "Rotate the key")
    assert SpanRef.parse(ref.format()) == ref
    got = resolve_span_ref(db, ref.format(), project_id="alpha", lane=PrivacyLane.LOCAL_ONLY)
    assert got.text == "Rotate the key" and got.project_id == "alpha"
    with pytest.raises(PolicyBlockedError) as blocked:
        resolve_span_ref(db, ref, project_id="beta", lane=PrivacyLane.LOCAL_ONLY)
    assert exit_code_for(blocked.value) == ExitCode.POLICY == 6
    with pytest.raises(PolicyBlockedError):
        resolve_span_ref(db, ref, project_id="alpha", lane=PrivacyLane.CLOUD)
    cloud_ref = span_for_substring("b1", turn_texts(batch.by_id()["b1"].events), 0, 0, "import")
    assert resolve_span_ref(db, cloud_ref, project_id="alpha", lane=PrivacyLane.CLOUD).text
    tampered = SpanRef(ref.conv_id, 0, 1, ref.char_start, ref.char_end, "0" * 8)
    with pytest.raises(InvariantError):
        resolve_span_ref(db, tampered, project_id="alpha", lane=PrivacyLane.LOCAL_ONLY)
    hits = search(db, "rotate key", project_id="alpha", lane=PrivacyLane.PRIVATE)
    assert [h.conv_id for h in hits] == ["a1"]
    assert search(db, "rotate key", project_id="beta", lane=PrivacyLane.PRIVATE) == []
    columns = {r[1] for r in db.execute("PRAGMA table_info(projection_turns)")}
    assert "extra_json" not in columns and "raw" not in " ".join(columns)


def test_projection_refuses_unparameterized_text() -> None:
    conv = normalize_batch([_conv("p1", "codex", dialog=DIALOG[:1])]).conversations[0]
    leaked = "ghp_" + "Q" * 36
    event = conv.events[0]
    bad_event = type(event)(
        event.event_id,
        event.conv_id,
        0,
        event.author,
        event.kind,
        (type(event.blocks[0])(event.kind, f"token {leaked}"),),
    )
    bad = type(conv)(conv.conv_id, conv.label, conv.source_conv_ids, (bad_event,), (), ())
    with pytest.raises(PolicyBlockedError):
        project_batch(open_projection(), [bad], source_revision="rev1")
