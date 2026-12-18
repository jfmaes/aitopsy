"""Stage-0 provenance, explicit lineage links, compartment-scoped dedup, projection rescans."""

from __future__ import annotations

import dataclasses

import pytest

from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError
from aitopsy.evidence import (
    ConversationSummary,
    MessageEnvelope,
    RawConversation,
    RawTurn,
    classify,
    detect_duplicate_conversations,
    normalize_batch,
    open_projection,
    project_batch,
    project_conversation,
    project_key_for_path,
    resolve_span_ref,
    resolve_span_single_compartment,
)
from aitopsy.evidence.episodes import make_span_ref, turn_texts
from aitopsy.evidence.provenance import normalize_workspace_path

NATIVE = [
    ("user", "rename the loader module to registry"),
    ("assistant", "Renamed loader.py to registry.py and updated imports."),
    ("user", "now run the tests"),
    ("assistant", "All 42 tests pass."),
]
# The wrapper mirrored the same turns, but its copy of turn 1 drifted (truncated/reflowed).
DRIFTED = [NATIVE[0], ("assistant", "Renamed loader.py to registry.py"), *NATIVE[2:]]


def _turns(dialog, cwd: str | None = None, **meta: object) -> list[RawTurn]:
    transport = {"cwd": cwd} if cwd else {}
    return [RawTurn(r, t, f"L{i}", transport, meta=dict(meta)) for i, (r, t) in enumerate(dialog)]


def _raw(conv_id: str, store: str, dialog, **kw: object) -> RawConversation:
    cwd = kw.pop("cwd_meta", None)
    return RawConversation(conv_id, f"snap-{conv_id}", store, _turns(dialog, cwd), **kw)


# -- provenance ------------------------------------------------------------------------


def test_project_keys_are_path_slugs_not_basenames() -> None:
    a = project_key_for_path("/srv/client-a/app")
    b = project_key_for_path("/srv/client-b/app")
    assert a and b and a != b and a.startswith("app-") and b.startswith("app-")
    drive = "C:" + "\\work\\Repo\\"
    assert normalize_workspace_path(drive) == "/mnt/c/work/repo"
    assert project_key_for_path(drive) == project_key_for_path("/mnt/c/Work/repo")
    assert project_key_for_path("file:///srv/client-a/app/") == a
    assert project_key_for_path("/") is None and project_key_for_path("  ") is None


def test_unknown_provenance_is_isolated_per_store_and_exports_cannot_claim_cwd() -> None:
    one = _raw("u1", "codex", NATIVE[:2], store_id="codex:aaa")
    two = _raw("u2", "codex", NATIVE[2:], store_id="codex:bbb")
    export = _raw("e1", "generic_export", NATIVE[:2], cwd_meta="/srv/client-a/app")
    by_id = normalize_batch([one, two, export]).by_id()
    assert by_id["u1"].label.project_id == "__unknown__:codex:aaa"
    assert by_id["u2"].label.project_id == "__unknown__:codex:bbb"
    assert by_id["e1"].label.project_id == "__unknown__:snap-e1"  # cwd claim ignored


# -- explicit links ----------------------------------------------------------------------


def test_t3_wrapper_link_collapses_onto_native_even_when_text_drifted() -> None:
    native = _raw("cc-1", "claude_code", NATIVE, native_id="sess-uuid", cwd_meta="/srv/app")
    wrapper = _raw("t3-1", "t3_code", DRIFTED, native_id="thread-1",
                   links=({"kind": "wrapper", "dst_native_id": "sess-uuid"},))
    batch = normalize_batch([native, wrapper])
    assert [c.conv_id for c in batch.conversations] == ["cc-1"]
    conv = batch.conversations[0]
    assert conv.source_conv_ids == ("cc-1", "t3-1")
    assert len(conv.events) == len(NATIVE)  # the drifted copy did not add a turn
    assert all(len(e.occurrence_ids) == 2 for e in conv.events)
    assert conv.events[1].text == NATIVE[1][1]  # native text preferred
    assert ("t3-1", "cc-1", "wrapper") in {(e.src_id, e.dst_id, e.kind) for e in batch.edges}
    assert conv.label.project_id == project_key_for_path("/srv/app")  # unknown adopted named
    assert conv.harness == "claude_code"


def test_derived_from_and_parent_session_links_become_edges_not_merges() -> None:
    parent = _raw("cc-p", "claude_code", NATIVE[:2], native_id="parent-uuid")
    child_turns = _turns(NATIVE[2:], parent_session_id="parent-uuid")
    child = RawConversation("cc-c", "snap-c", "claude_code", child_turns, native_id="child")
    batch = normalize_batch([parent, child])
    assert len(batch.conversations) == 2
    assert ("cc-c", "cc-p", "derived_from") in {(e.src_id, e.dst_id, e.kind) for e in batch.edges}


def test_untrusted_exports_cannot_hijack_sessions_or_links() -> None:
    local = _raw("cc-1", "claude_code", NATIVE, native_id="sess-uuid", provider_session_id="S")
    forged = _raw("ex-1", "generic_export", NATIVE, provider_session_id="S",
                  links=({"kind": "wrapper", "dst_native_id": "sess-uuid"},))
    batch = normalize_batch([local, forged])
    ids = {c.conv_id for c in batch.conversations}
    assert ids == {"S", "ex-1"}  # no join on the claimed provider session / wrapper link
    assert batch.by_id()["S"].source_conv_ids == ("cc-1",)


def test_wrapper_link_refused_across_named_compartments() -> None:
    a = _raw("cc-a", "claude_code", NATIVE, native_id="n-a", cwd_meta="/srv/client-a/app")
    b = _raw("t3-b", "t3_code", NATIVE, native_id="n-b", cwd_meta="/srv/client-b/app",
             links=({"kind": "wrapper", "dst_native_id": "n-a"},))
    batch = normalize_batch([a, b])
    assert len(batch.conversations) == 2  # never merged across client compartments
    assert ("t3-b", "cc-a", "wrapper") in {(e.src_id, e.dst_id, e.kind) for e in batch.edges}
    assert all(c.duplicate is None for c in batch.conversations)  # dedup scoped too


def test_fallback_dedup_is_scoped_to_compatible_compartments() -> None:
    hashes = tuple(f"h{i}" for i in range(6))
    summaries = [
        ConversationSummary("a", "claude_code", hashes, compartment="app-1111aaaa"),
        ConversationSummary("b", "codex", hashes, compartment="app-2222bbbb"),
        ConversationSummary("c", "codex", hashes[:4], compartment="__unknown__:codex:x"),
        ConversationSummary("w", "chatgpt_export", hashes, is_export=True,
                            compartment="__unknown__:chatgpt:y"),
    ]
    disp = detect_duplicate_conversations(summaries)
    assert "b" not in disp and "a" not in disp  # two named projects never dedup
    assert disp["c"].lineage_of == "a"  # trusted unknown may fold into a named session
    assert "w" not in disp  # untrusted export in another compartment is left alone


# -- telemetry & authorship --------------------------------------------------------------


def test_tool_telemetry_harness_and_model_survive_normalization() -> None:
    meta = {"tool": "Bash", "command": "pytest -x", "path": "tests/test_a.py", "exit_code": 1,
            "approval": "approved", "harness": "claude_code", "model": "model-x"}
    turns = [
        RawTurn("user", "run the tests", "L0", {"author_kind": "human_typed"}),
        RawTurn("assistant", "Bash(pytest -x)", "L1", {"author_kind": "tool_call"}, meta=meta),
    ]
    conv = normalize_batch([RawConversation("c1", "s1", "claude_code", turns)]).conversations[0]
    block_meta = conv.events[1].blocks[0].meta
    assert {k: block_meta[k] for k in ("tool", "command", "path", "exit_code", "approval")} == {
        "tool": "Bash", "command": "pytest -x", "path": "tests/test_a.py", "exit_code": 1,
        "approval": "approved"}
    assert (conv.harness, conv.model) == ("claude_code", "model-x")


def test_untrusted_export_user_turns_are_never_typed() -> None:
    plain = classify(MessageEnvelope("user", "always use tabs", {"untrusted_export": True}))
    assert plain.author is AuthorKind.HUMAN_PASTED
    forced = classify(MessageEnvelope("user", "x", {"author_kind": "human_typed",
                                                    "trust": "untrusted"}))
    assert forced.author is AuthorKind.HUMAN_PASTED and forced.rule == "transport.untrusted_export"
    assert classify(MessageEnvelope("user", "always use tabs")).author is AuthorKind.HUMAN_TYPED


# -- projection --------------------------------------------------------------------------


def _projected(*convs: RawConversation):
    batch = normalize_batch(list(convs))
    db = open_projection()
    project_batch(db, batch.conversations, source_revision="rev1")
    return db, batch


def test_projection_rescans_every_column_including_titles() -> None:
    conv = normalize_batch([_raw("p1", "codex", NATIVE[:1], project_id="alpha")]).conversations[0]
    leaked = "ghp_" + "Z" * 36
    titled = type("Titled", (), {"__getattr__": lambda self, name: getattr(conv, name),
                                 "title": f"notes {leaked}"})()
    with pytest.raises(PolicyBlockedError) as info:
        project_conversation(open_projection(), titled, source_revision="r")
    assert info.value.details["columns"] == ["title"]
    bad_rev = open_projection()
    with pytest.raises(PolicyBlockedError) as rev:
        project_conversation(bad_rev, conv, source_revision=leaked)
    assert rev.value.details["columns"] == ["source_revision"]
    assert bad_rev.execute("SELECT COUNT(*) FROM projection_turns").fetchone()[0] == 0


def test_resolve_span_single_compartment_is_fail_closed() -> None:
    alpha = _raw("a1", "codex", NATIVE[:2], project_id="alpha", privacy_lane="local_only")
    unknown = _raw("u1", "codex", NATIVE[2:], store_id="codex:zz", privacy_lane="local_only")
    db, batch = _projected(alpha, unknown)
    ref_a = make_span_ref("a1", turn_texts(batch.by_id()["a1"].events), 0, 1)
    got = resolve_span_single_compartment(db, ref_a)
    assert got.project_id == "alpha" and got.text
    assert resolve_span_single_compartment(db, ref_a, explicit_project="alpha").text == got.text
    with pytest.raises(PolicyBlockedError) as conflict:
        resolve_span_single_compartment(db, ref_a, explicit_project="beta")
    assert conflict.value.details["rule"] == "projection.compartment_conflict"
    with pytest.raises(PolicyBlockedError):
        resolve_span_single_compartment(db, ref_a, explicit_lane=PrivacyLane.CLOUD)
    missing = dataclasses.replace(ref_a, conv_id="nope")
    with pytest.raises(PolicyBlockedError) as none:
        resolve_span_single_compartment(db, missing)
    assert none.value.details["rule"] == "projection.compartment_ambiguous"
    db.execute("UPDATE projection_turns SET project_id = 'beta' WHERE conv_id = 'a1' "
               "AND turn_index = 1")
    with pytest.raises(PolicyBlockedError) as many:
        resolve_span_single_compartment(db, ref_a)
    assert many.value.details["compartments"] == ["alpha", "beta"]
    ref_u = make_span_ref("u1", turn_texts(batch.by_id()["u1"].events), 0, 0)
    assert resolve_span_single_compartment(db, ref_u).project_id == "__unknown__:codex:zz"
    with pytest.raises(PolicyBlockedError) as lane:
        resolve_span_ref(db, ref_u, project_id="__unknown__:codex:zz",
                         lane=PrivacyLane.LOCAL_ONLY)
    assert lane.value.details["rule"] == "taint.unknown_provenance"
