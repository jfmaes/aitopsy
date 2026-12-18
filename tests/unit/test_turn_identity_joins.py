"""Canonical physical turns: only proven-equivalent copies of one turn collapse.

Synthetic raw conversations only. Two stores observing the same session (a shared trusted
provider session id or an explicit ``wrapper`` link) must merge exact and formatting-only
mirrors, a truncated (shorter prefix) wrapper copy and a uniformly decorated wrapper copy,
while keeping every meaningful difference as its own event: case-sensitive names, changed
numbers or polarity, reused native ids with other content, tool calls vs results, other
commands, conflicting tool outcomes and hidden vs visible copies. A merged human turn is
never more trusted than its least trusted copy, and one tool use never inherits another
use's status. Session keys stay separate per named project when one provider session id is
claimed by two projects.
"""

from __future__ import annotations

import hashlib
from itertools import permutations
from types import SimpleNamespace

import pytest

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.evidence import NormalizedBatch, RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.lineage import text_key
from aitopsy.pipeline.links import resolve_links

FACT = "Keep the invoice export batch size in src/export/batcher.py at 250 rows per flush."
REPLY = "I set the batch size in src/export/batcher.py to 250 rows and reran the export."


def _turn(role: str, text: str, loc: str, *, author: str | None = None,
          meta: dict | None = None, command: str | None = None,
          mid: str | None = None) -> RawTurn:
    transport = {"author_kind": author} if author else {}
    return RawTurn(role, text, loc, transport, native_message_id=mid, meta=meta or {},
                   command=command)


def _raw(cid: str, store: str, turns: list[RawTurn], *, project: str | None = "ledger",
         session: str | None = "sess-1", native: str | None = None,
         wraps: str | None = None) -> RawConversation:
    links = ({"kind": "wrapper", "dst_native_id": wraps},) if wraps else ()
    return RawConversation(cid, f"snap-{cid}", store, turns, project_id=project,
                           provider_session_id=session, native_id=native or f"n-{cid}",
                           links=links)


def _kept(batch) -> list:
    return [c for c in batch.conversations if c.duplicate is None]


def _events(batch) -> list:
    return [e for c in _kept(batch) for e in c.events]


def _pair(first: RawTurn, second: RawTurn, **kw) -> list:
    a = _raw("cc-1", "claude_code", [first], **kw)
    b = _raw("t3-1", "t3_code", [second], **kw)
    return _events(normalize_batch([a, b]))


# -- proven copies still collapse -------------------------------------------------------


def test_formatting_only_mirror_collapses_onto_the_preferred_copy() -> None:
    drifted = "  " + FACT.replace(" in ", "\n  in ", 1) + "\r\n"
    (event,) = _pair(_turn("user", FACT, "a0"), _turn("user", drifted, "b0"))
    assert len(event.occurrence_ids) == 2 and event.text == FACT


def test_truncated_wrapper_prefix_collapses_but_an_extended_wrapper_stays() -> None:
    native = _raw("cc-1", "claude_code", [_turn("assistant", REPLY, "a0")], session=None,
                  native="sess-native")
    trimmed = _raw("t3-1", "t3_code", [_turn("assistant", REPLY[:44], "b0")], session=None,
                   wraps="sess-native")
    (event,) = _events(normalize_batch([native, trimmed]))
    assert len(event.occurrence_ids) == 2 and event.text == REPLY
    extended = _raw("t3-1", "t3_code",
                    [_turn("assistant", REPLY + " Then drop the stale batches.", "b0")],
                    session=None, wraps="sess-native")
    texts = sorted(e.text for e in _events(normalize_batch([native, extended])))
    assert texts == sorted([REPLY, REPLY + " Then drop the stale batches."])


def test_uniform_wrapper_decoration_collapses_but_an_edit_under_it_stays() -> None:
    dialog = [("user", FACT), ("assistant", REPLY),
              ("user", "Now log the flush count in src/export/batcher.py as well."),
              ("assistant", "Added a flush counter to src/export/batcher.py logging.")]
    native = _raw("cc-1", "claude_code",
                  [_turn(r, t, f"a{i}") for i, (r, t) in enumerate(dialog)], session=None,
                  native="sess-native")
    decorated = [(r, f"[mirror] {t}") for r, t in dialog]
    wrapper = _raw("t3-1", "t3_code",
                   [_turn(r, t, f"b{i}") for i, (r, t) in enumerate(decorated)], session=None,
                   wraps="sess-native")
    batch = normalize_batch([native, wrapper])
    (conv,) = _kept(batch)
    assert [e.text for e in conv.events] == [t for _r, t in dialog]
    assert all(len(e.occurrence_ids) == 2 for e in conv.events)
    edited = [*decorated[:1], ("assistant", "[mirror] " + REPLY.replace("250", "300")),
              *decorated[2:]]
    wrapper = _raw("t3-1", "t3_code",
                   [_turn(r, t, f"b{i}") for i, (r, t) in enumerate(edited)], session=None,
                   wraps="sess-native")
    (conv,) = _kept(normalize_batch([native, wrapper]))
    texts = [e.text for e in conv.events]
    assert len(texts) == 5 and REPLY in texts
    assert "[mirror] " + REPLY.replace("250", "300") in texts  # the edit is its own evidence


# -- meaningful differences stay apart --------------------------------------------------


@pytest.mark.parametrize("variant", [
    FACT.replace("batcher.py", "Batcher.py"),  # case-sensitive name
    FACT.replace("250", "500"),  # number
    "Never k" + FACT[1:],  # polarity
])
@pytest.mark.parametrize("joined_by", ["session", "wrapper"])
def test_case_number_and_polarity_variants_are_distinct_evidence(
    variant: str, joined_by: str,
) -> None:
    kw = {} if joined_by == "session" else {"session": None}
    native = _raw("cc-1", "claude_code", [_turn("user", FACT, "a0")], native="sess-native", **kw)
    other = _raw("t3-1", "t3_code", [_turn("user", variant, "b0")],
                 wraps="sess-native" if joined_by == "wrapper" else None, **kw)
    batch = normalize_batch([native, other])
    assert len(_kept(batch)) == 1  # one session ...
    assert sorted(e.text for e in _events(batch)) == sorted([FACT, variant])  # ... two turns


def test_reused_native_id_never_merges_conflicting_content() -> None:
    changed = FACT.replace("250", "125")
    events = _pair(_turn("user", FACT, "a0", mid="m-7"), _turn("user", changed, "b0", mid="m-7"))
    assert sorted(e.text for e in events) == sorted([FACT, changed])
    assert all(len(e.occurrence_ids) == 1 for e in events)
    (same,) = _pair(_turn("user", FACT, "a0", mid="m-7"), _turn("user", FACT, "b0", mid="m-7"))
    assert len(same.occurrence_ids) == 2


def test_hidden_copy_never_obscures_or_taints_visible_prose() -> None:
    events = _pair(_turn("assistant", REPLY, "a0", meta={"hidden": True}),
                   _turn("assistant", REPLY, "b0"))
    visible = [e for e in events if e.kind is not MessageKind.META]
    assert len(visible) == 1 and visible[0].author is AuthorKind.ASSISTANT
    assert len(visible[0].occurrence_ids) == 1
    assert any(e.kind is MessageKind.META for e in events)  # the hidden copy stays private


@pytest.mark.parametrize("first,second", [("human_pasted", "human_typed"),
                                          ("human_typed", "human_pasted")])
def test_a_merged_human_turn_is_never_more_trusted_than_its_weakest_copy(
    first: str, second: str,
) -> None:
    events = _pair(_turn("user", FACT, "a0", author=first), _turn("user", FACT, "b0",
                                                                    author=second))
    assert all(e.author is not AuthorKind.HUMAN_TYPED or len(e.occurrence_ids) == 1
               for e in events)


# -- tool calls, results, commands and status --------------------------------------------


def _result(text: str, loc: str, **meta: object) -> RawTurn:
    return _turn("tool", text, loc, author="tool_result", meta=dict(meta))


def test_conflicting_exit_codes_stay_apart_and_keep_their_outcome() -> None:
    events = _pair(_result("Export job finished.", "a0", exit_code=0),
                   _result("Export job finished.", "b0", exit_code=4))
    outcome = {e.blocks[0].meta.get("exit_code"): e.kind for e in events}
    assert outcome == {0: MessageKind.TOOL_IO, 4: MessageKind.ERROR}


def test_an_explicit_failure_survives_a_mirror_without_status() -> None:
    for first, second in (({}, {"is_error": True}), ({"is_error": True}, {})):
        (event,) = _pair(_result("Export job finished.", "a0", **first),
                         _result("Export job finished.", "b0", **second))
        assert event.kind is MessageKind.ERROR and event.blocks[0].meta.get("is_error") is True


def test_transport_ids_alone_do_not_split_an_otherwise_identical_result() -> None:
    (event,) = _pair(_result("3 passed", "a0", exit_code=0, tool_use_id="toolu_a"),
                     _result("3 passed", "b0", exit_code=0, tool_use_id="call_b"))
    assert len(event.occurrence_ids) == 2
    assert event.blocks[0].meta.get("tool_use_id") == "toolu_a"  # the preferred copy's id


def test_one_tool_use_never_inherits_another_uses_status() -> None:
    events = _pair(_result("3 passed", "a0", exit_code=0, tool_use_id="toolu_a"),
                   _result("3 passed", "b0", tool_use_id="call_b"))
    bound = {e.blocks[0].meta.get("tool_use_id"): e.blocks[0].meta.get("exit_code")
             for e in events}
    assert bound == {"toolu_a": 0, "call_b": None}


def test_tool_calls_and_results_never_pair() -> None:
    events = _pair(_turn("assistant", "pytest -q tests/test_batcher.py", "a0",
                         author="tool_call"),
                   _result("pytest -q tests/test_batcher.py", "b0"))
    assert sorted(e.author.value for e in events) == ["tool_call", "tool_result"]


def test_commands_bind_call_identity_in_a_session_and_across_chats() -> None:
    def call(cmd: str, loc: str) -> RawTurn:
        return _turn("assistant", "Run shell command", loc, author="tool_call", command=cmd)

    events = _pair(call("pytest tests/test_batcher.py", "a0"),
                   call("pytest tests/test_loader.py", "b0"))
    assert {e.blocks[0].meta.get("command") for e in events} == {
        "pytest tests/test_batcher.py", "pytest tests/test_loader.py"}
    separate = normalize_batch([
        _raw("cc-1", "claude_code", [call("pytest tests/test_batcher.py", "a0")], session=None),
        _raw("cc-2", "codex", [call("pytest tests/test_loader.py", "b0")], session=None),
    ])
    assert all(c.duplicate is None for c in separate.conversations)
    same = normalize_batch([
        _raw("cc-1", "claude_code", [call("pytest tests/test_batcher.py", "a0")], session=None),
        _raw("cc-2", "codex", [call("pytest tests/test_batcher.py", "b0")], session=None),
    ])
    assert sum(c.duplicate is not None for c in same.conversations) == 1


def test_results_bound_to_other_commands_stay_apart_but_a_missing_binding_merges() -> None:
    events = _pair(_result("2 passed", "a0", command="pytest tests/test_batcher.py"),
                   _result("2 passed", "b0", command="pytest tests/test_loader.py"))
    assert {e.blocks[0].meta.get("command") for e in events} == {
        "pytest tests/test_batcher.py", "pytest tests/test_loader.py"}
    (event,) = _pair(_result("2 passed", "a0", command="pytest tests/test_batcher.py"),
                     _result("2 passed", "b0"))
    assert len(event.occurrence_ids) == 2
    assert event.blocks[0].meta.get("command") == "pytest tests/test_batcher.py"


# -- positions, ids and order -----------------------------------------------------------


@pytest.mark.parametrize(("earlier", "later"), [
    ("2026-03-12T09:00:04Z", "2026-03-12T09:00:04.500Z"),
    ("2026-03-12T10:00:04+01:00", "2026-03-12T09:00:04.025Z"),
    ("2026-03-12T00:01:00.01+02:00", "2026-03-11T22:02:01Z"),
    ("2026-03-12T09:00:04.1Z", "2026-03-12T09:00:04.12Z"),
])
def test_native_turns_and_corrected_facts_compare_instants(earlier, later) -> None:
    from aitopsy.pipeline.fold_index import norm_ts

    original = RawTurn("assistant", "Earlier observation", "a", ts=earlier)
    result = RawTurn("user", "Later correction", "b", ts=later)
    for pair in ((original, result), (result, original)):
        native = _raw("a-1", "claude_code", list(pair), session=None)
        events = _events(normalize_batch([native]))
        assert [e.ts for e in events] == [earlier, later]
    assert norm_ts(earlier) < norm_ts(later)


@pytest.mark.parametrize(("first", "second", "store"), [
    ("2026-03-12T10:00:04+01:00", "2026-03-12T09:00:04.000Z", "claude_code"),
    ("unavailable", "2026-03-12T09:00:04Z", "claude_code"),
    ("2026-03-12T09:00:04.100Z", "2026-03-12T09:00:04Z", "chatgpt_export"),
])
def test_source_order_wins_when_clock_cannot_establish_order(first, second, store) -> None:
    events = _events(normalize_batch([_raw("a-1", store, [
        RawTurn("assistant", "First observation", "a", ts=first),
        RawTurn("user", "Second observation", "b", ts=second),
    ], session=None)]))
    assert [e.ts for e in events] == [first, second]


def test_repeated_turns_keep_positions_and_deterministic_ids() -> None:
    dialog = [("user", "continue"), ("assistant", REPLY), ("user", "continue")]

    def build(cid: str, store: str) -> RawConversation:
        return _raw(cid, store, [_turn(r, t, f"{cid}#{i}") for i, (r, t) in enumerate(dialog)])

    runs = []
    for order in permutations([build("cc-1", "claude_code"), build("t3-1", "t3_code")]):
        (conv,) = normalize_batch(list(order)).conversations
        runs.append([(e.event_id, e.text, len(e.occurrence_ids)) for e in conv.events])
    assert runs[0] == runs[1]
    assert [t for _i, t, _n in runs[0]] == [t for _r, t in dialog]
    assert all(n == 2 for _i, _t, n in runs[0])
    legacy = [hashlib.sha256(f"sess-1\x00{b}\x00{text_key(t)}\x00{nth}".encode()).hexdigest()[:24]
              for b, t, nth in (("human", "continue", 0), ("assistant", REPLY, 0),
                                ("human", "continue", 1))]
    assert [i for i, _t, _n in runs[0]] == legacy  # unchanged ids for unchanged evidence


def test_split_copies_get_distinct_stable_event_ids() -> None:
    upper = FACT.replace("batcher.py", "Batcher.py")
    ids = []
    for order in permutations([_raw("cc-1", "claude_code", [_turn("user", FACT, "a0")]),
                               _raw("t3-1", "t3_code", [_turn("user", upper, "b0")])]):
        (conv,) = normalize_batch(list(order)).conversations
        ids.append(sorted((e.text, e.event_id) for e in conv.events))
    assert ids[0] == ids[1] and len({i for _t, i in ids[0]}) == 2


# -- one provider session claimed by two named projects ------------------------------------


def test_one_session_id_in_two_projects_stays_two_deterministic_conversations() -> None:
    a = _raw("cc-1", "claude_code", [_turn("user", FACT, "a0")], project="alpha")
    b = _raw("t3-1", "t3_code", [_turn("user", FACT.replace("250", "64"), "b0")],
             project="beta")
    seen = []
    for order in permutations([a, b]):
        batch = normalize_batch(list(order))
        seen.append(sorted((c.conv_id, c.label.project_id, c.source_conv_ids)
                           for c in batch.conversations))
    assert seen[0] == seen[1]
    assert [p for _c, p, _s in seen[0]] == ["alpha", "beta"]
    assert len({c for c, _p, _s in seen[0]}) == 2  # never one derived key for both


def test_native_owner_keeps_the_session_key_and_a_foreign_claimant_is_qualified() -> None:
    owner = _raw("cc-1", "claude_code", [_turn("user", FACT, "a0")], project="alpha",
                 native="sess-1")
    foreign = _raw("t3-1", "t3_code", [_turn("user", FACT, "b0")], project="beta")
    labels = {c.label.project_id: c.conv_id for c in normalize_batch([owner, foreign])
              .conversations}
    assert labels["alpha"] == "sess-1" and labels["beta"].startswith("sess-1~")


def test_unknown_claimant_is_not_promoted_into_either_conflicting_project() -> None:
    a = _raw("cc-1", "claude_code", [_turn("user", FACT, "a0")], project="alpha")
    b = _raw("t3-1", "t3_code", [_turn("user", FACT, "b0")], project="beta")
    u = _raw("cx-1", "codex", [_turn("user", "Also export the VAT column.", "c0")],
             project=None)
    batch = normalize_batch([a, b, u])
    by_source = {s: c for c in batch.conversations for s in c.source_conv_ids}
    assert by_source["cx-1"].label.project_id.startswith("__unknown__")
    assert by_source["cx-1"].conv_id not in (by_source["cc-1"].conv_id,
                                            by_source["t3-1"].conv_id)


def test_non_conflicting_shared_session_still_joins_under_its_session_id() -> None:
    a = _raw("cc-1", "claude_code", [_turn("user", FACT, "a0")])
    b = _raw("t3-1", "t3_code", [_turn("user", FACT, "b0"), _turn("assistant", REPLY, "b1")])
    (conv,) = normalize_batch([a, b]).conversations
    assert conv.conv_id == "sess-1" and conv.source_conv_ids == ("cc-1", "t3-1")
    assert [len(e.occurrence_ids) for e in conv.events] == [2, 1]


def test_late_wrapper_resolution_never_crosses_named_workspaces() -> None:
    def chat(cid: str, store: str, project: str | None) -> NormalizedBatch:
        return normalize_batch([_raw(cid, store, [_turn("user", FACT, f"{cid}#0"),
                                                  _turn("assistant", REPLY, f"{cid}#1")],
                                     project=project, session=None)])

    refs = {"cc-1": {"native_id": "n-cc-1", "harness": "claude_code"},
            "t3-1": {"native_id": "n-t3-1", "harness": "t3_code"}}
    cases = (("alpha", "alpha", True), ("alpha", "beta", False), ("alpha", None, True),
             (None, "beta", False))
    for native_project, wrapper_project, excluded in cases:
        # Separate chunks: only the late link resolution can relate the two chats.
        parts = (chat("cc-1", "claude_code", native_project),
                 chat("t3-1", "t3_code", wrapper_project))
        batch = NormalizedBatch(conversations=[c for p in parts for c in p.conversations])
        result = SimpleNamespace(link_duplicates={}, collapsed_links=0)
        edges = resolve_links(result, [("n-t3-1", "n-cc-1", "wrapper")], refs, batch)
        assert ("t3-1", "cc-1", "wrapper") in edges  # the link itself is always kept
        assert (result.link_duplicates == {"t3-1": "cc-1"}) is excluded, (
            native_project, wrapper_project)
