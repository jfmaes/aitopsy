"""Proof-based conversation lineage: only exact copies and strict prefixes are excluded.

Synthetic summaries and raw conversations only. A fork, an interior edit, a changed role,
trust, lane, negation, code case or tool outcome must keep its own conversation; exact
copies and re-snapshots must still be deduplicated, in hash-indexed (non-pairwise) time.
"""

from __future__ import annotations

import random
import time

import pytest

from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.evidence import NormalizedBatch, RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.lineage_proof import (
    ConversationSummary,
    PrefixOverlap,
    prove_duplicates,
    turn_fingerprint,
)

A, H, P, R = (AuthorKind.ASSISTANT, AuthorKind.HUMAN_TYPED, AuthorKind.HUMAN_PASTED,
              AuthorKind.TOOL_RESULT)
T, IO = MessageKind.TEXT, MessageKind.TOOL_IO
BASE = [(H if i % 2 == 0 else A, T, f"Step {i}: inspect the upstream import of record {i}.",
         None) for i in range(14)]
FINAL = "Set the pool timeout in src/cache.py to 30 seconds before retrying."


def _summary(cid: str, turns, *, store: str = "chatgpt_export", compartment: str | None =
             "__unknown__:store-1", lane: str | None = "local_only", trusted: bool | None = None,
             rank: int = 0) -> ConversationSummary:
    hashes = tuple(turn_fingerprint(a, k, t, m) for a, k, t, m in turns)
    return ConversationSummary(cid, store, hashes, compartment=compartment, lane=lane,
                               trusted=trusted, snapshot_rank=rank,
                               is_export=store.endswith("_export"))


VARIANTS = {
    "changed value": [*BASE, (A, T, FINAL.replace("30", "60"), None)],
    "interior edit": [*BASE[:5], (H, T, "Step 5: inspect the downstream import.", None),
                      *BASE[6:], (A, T, FINAL, None)],
    "changed role": [*BASE, (H, T, FINAL, None)],
    "changed trust": [*BASE[:2], (P, T, BASE[2][2], None), *BASE[3:], (A, T, FINAL, None)],
    "code case": [*BASE, (A, T, FINAL.replace("cache.py", "Cache.py"), None)],
    "deleted negation": [*BASE, (A, T, "Do not " + FINAL[0].lower() + FINAL[1:], None)],
    "exit 0 vs absent": [*BASE, (R, IO, "73 passed in 1.80s", {"exit_code": 0})],
    "is_error flip": [*BASE, (R, IO, "73 passed in 1.80s", {"is_error": True})],
    "truncated": [*BASE, (A, T, FINAL, {"truncated": True})],
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_similar_but_distinct_conversations_are_never_excluded(name: str) -> None:
    keep = [*BASE, (A, T, FINAL, None)] if "exit" not in name and "is_error" not in name else [
        *BASE, (R, IO, "73 passed in 1.80s", None)]
    proof = prove_duplicates([_summary("gpt-a", keep), _summary("gpt-b", VARIANTS[name])])
    assert proof.duplicates == {}, name
    # the worse-ranked one records the copied prefix instead of disappearing
    overlap = proof.overlaps["gpt-b"]
    assert overlap.of == "gpt-a" and 1 <= overlap.shared_turns < len(VARIANTS[name])


def test_identical_copies_and_strict_prefixes_are_still_excluded() -> None:
    full = [*BASE, (A, T, FINAL, None)]
    proof = prove_duplicates([
        _summary("gpt-a", full), _summary("gpt-b", full),
        _summary("gpt-old", full[:9], rank=1), _summary("gpt-older", full[:4]),
    ])
    assert proof.duplicates["gpt-b"].state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE
    assert proof.duplicates["gpt-b"].lineage_of == "gpt-a"
    for cid in ("gpt-old", "gpt-older"):  # a re-snapshot chain points at the longest copy
        assert proof.duplicates[cid].state is LedgerState.EXCLUDED_DUPLICATE_PREFIX
        assert proof.duplicates[cid].lineage_of == "gpt-a"
    assert "gpt-a" not in proof.duplicates and proof.overlaps == {}


def test_identical_copy_of_a_prefix_follows_it_to_the_longest_container() -> None:
    full = [*BASE, (A, T, FINAL, None)]
    proof = prove_duplicates([_summary("long", full), _summary("mid-1", full[:8]),
                              _summary("mid-2", full[:8])])
    assert {k: (d.state, d.lineage_of) for k, d in proof.duplicates.items()} == {
        "mid-1": (LedgerState.EXCLUDED_DUPLICATE_PREFIX, "long"),
        "mid-2": (LedgerState.EXCLUDED_DUPLICATE_PREFIX, "long"),
    }


def test_dedup_never_crosses_lane_named_compartments_or_untrusted_scope() -> None:
    full = [*BASE, (A, T, FINAL, None)]
    proof = prove_duplicates([
        _summary("a", full, store="claude_code", compartment="app-1111aaaa"),
        _summary("b", full, store="codex", compartment="app-2222bbbb"),
        _summary("lane", full, store="claude_code", compartment="app-1111aaaa", lane="private"),
        _summary("web", full, store="chatgpt_export", compartment="__unknown__:x"),
        _summary("orphan", full[:6], store="codex", compartment="__unknown__:codex:y"),
        _summary("adopted", full, store="codex", compartment="__unknown__:codex:y"),
    ])
    assert set(proof.duplicates) == {"orphan", "adopted"}
    # trusted unknown provenance is adopted by a trusted *named* session, never the reverse
    assert proof.duplicates["adopted"].lineage_of == "a"
    assert proof.duplicates["orphan"].lineage_of == "a"
    assert proof.duplicates["orphan"].state is LedgerState.EXCLUDED_DUPLICATE_PREFIX


def test_unknown_copy_never_swallows_a_named_session_even_when_better_ranked() -> None:
    full = [*BASE, (A, T, FINAL, None)]
    proof = prove_duplicates([
        _summary("aaa-unknown", full, store="claude_code", compartment="__unknown__:cc:z"),
        _summary("zzz-named", full, store="codex", compartment="app-3333cccc"),
    ])
    assert set(proof.duplicates) == {"aaa-unknown"}
    assert proof.duplicates["aaa-unknown"].lineage_of == "zzz-named"


def test_overlap_segments_cover_only_wholly_copied_segments() -> None:
    assert PrefixOverlap("root", 120).segments(50) == (0, 1)
    assert PrefixOverlap("root", 49).segments(50) == ()
    meta = PrefixOverlap("root", 14).to_meta()
    assert PrefixOverlap.from_meta(meta) == PrefixOverlap("root", 14)
    for bad in (None, {"of": "", "shared_turns": 3}, {"of": "x", "shared_turns": True},
                {"of": "x", "shared_turns": 0}, "junk"):
        assert PrefixOverlap.from_meta(bad) is None


def test_proof_is_hash_indexed_deterministic_and_scales_linearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.evidence import lineage_proof

    rng = random.Random(7)
    chained: list[int] = []
    real = lineage_proof.prefix_digests

    def counting(hashes: tuple[str, ...]) -> list[str]:
        chained.append(len(hashes))
        return real(hashes)

    monkeypatch.setattr(lineage_proof, "prefix_digests", counting)

    def corpus(n: int) -> list[ConversationSummary]:
        out = []
        for i in range(n):
            root = [(H, T, f"root {i // 4} turn {j}", None) for j in range(30)]
            tail = [] if i % 4 == 0 else [(A, T, f"variant {i % 4} of {i // 4}", None)]
            body = root[: 30 - (i % 4 == 3) * 10] + tail if i % 4 != 2 else root[:25]
            out.append(_summary(f"c{i:05d}", body))
        rng.shuffle(out)
        return out

    small, large = corpus(500), corpus(4000)
    proof_small = prove_duplicates(small)
    chained.clear()
    started = time.perf_counter()
    proof_large = prove_duplicates(large)
    elapsed = time.perf_counter() - started
    # one chained digest pass per conversation: total hashing work == total turns
    assert len(chained) == len(large)
    assert sum(chained) == sum(len(c.turn_hashes) for c in large)
    # every root keeps one conversation; prefix copies point at a kept container
    kept = {c.conv_id for c in large} - set(proof_large.duplicates)
    assert all(d.lineage_of in kept for d in proof_large.duplicates.values())
    assert prove_duplicates(list(reversed(large))).duplicates == proof_large.duplicates
    # per root: the bare root and its 25-turn re-snapshot are strict prefixes of variant 1
    assert len(proof_small.duplicates) == 250 and len(proof_small.overlaps) == 125
    assert elapsed < 20  # gross guard only: pairwise shingles took ~14 s at this size


# -- normalization ----------------------------------------------------------------------


def _export(cid: str, dialog, *, store_id: str = "export-aaaa", ts: bool = True,
            store: str = "chatgpt_export") -> RawConversation:
    turns = [RawTurn(role, text, f"{cid}#{i}", ts=f"2026-03-01T10:{50 - i:02d}:00Z" if ts
                     else None) for i, (role, text) in enumerate(dialog)]
    return RawConversation(cid, f"snap-{store_id}", store, turns, store_id=store_id,
                           native_id=cid)


DIALOG = [("user" if i % 2 == 0 else "assistant", f"Plan step {i}: inspect record {i}.")
          for i in range(14)]


def test_export_forks_stay_whole_with_fork_edge_and_identical_copy_excluded() -> None:
    batch = normalize_batch([
        _export("gpt-1", [*DIALOG, ("assistant", FINAL.replace("30", "60"))]),
        _export("gpt-1~a", [*DIALOG, ("assistant", FINAL)]),
        _export("gpt-9-copy", [*DIALOG, ("assistant", FINAL.replace("30", "60"))]),
    ])
    convs = batch.by_id()
    copy = convs["gpt-9-copy"].duplicate
    assert copy is not None and copy.lineage_of == "gpt-1"
    assert copy.state is LedgerState.EXCLUDED_DUPLICATE_LINEAGE
    assert convs["gpt-1"].duplicate is None and convs["gpt-1"].lineage is None
    fork = convs["gpt-1~a"]
    assert fork.duplicate is None and fork.lineage == PrefixOverlap("gpt-1", 14)
    assert ("gpt-1~a", "gpt-1", "fork") in {(e.src_id, e.dst_id, e.kind) for e in batch.edges}
    texts = {e.text for c in convs.values() if c.duplicate is None for e in c.events}
    assert FINAL in texts and FINAL.replace("30", "60") in texts


def test_untrusted_export_order_follows_structure_not_timestamps() -> None:
    conv = normalize_batch([_export("gpt-x", DIALOG)]).conversations[0]
    assert [e.text for e in conv.events] == [t for _r, t in DIALOG]  # ts run backwards


def test_trusted_store_order_still_follows_timestamps() -> None:
    turns = [RawTurn("user", "second", "L1", ts="2026-03-01T10:02:00Z"),
             RawTurn("user", "first", "L0", ts="2026-03-01T10:01:00Z")]
    conv = normalize_batch([RawConversation("cc-1", "s", "claude_code", turns,
                                            project_id="alpha")]).conversations[0]
    assert [e.text for e in conv.events] == ["first", "second"]


def test_repeated_native_id_inside_one_source_never_merges_records() -> None:
    turns = [RawTurn("assistant", "Running the receipt tests now.", "L0", native_message_id="m1"),
             RawTurn("assistant", "Preserve the VAT column too.", "L1", native_message_id="m1")]
    conv = normalize_batch([RawConversation("cc-1", "s", "claude_code", turns,
                                            project_id="alpha")]).conversations[0]
    assert [e.text for e in conv.events] == [t.text for t in turns]
    mirrored = normalize_batch([
        RawConversation("cc-1", "s", "claude_code", turns, project_id="alpha",
                        provider_session_id="S"),
        RawConversation("t3-1", "s2", "t3_code", turns, project_id="alpha",
                        provider_session_id="S"),
    ])
    (session,) = mirrored.conversations  # cross-store mirrors still pair by ordinal
    assert [len(e.occurrence_ids) for e in session.events] == [2, 2]


def test_outcome_metadata_keeps_otherwise_identical_tool_sessions_apart() -> None:
    def session(cid: str, code: int | None) -> RawConversation:
        meta = {} if code is None else {"exit_code": code}
        turns = [RawTurn("user", "run the receipt tests", f"{cid}#0",
                         {"author_kind": "human_typed"}),
                 RawTurn("tool", "73 passed in 1.80s", f"{cid}#1", {"author_kind": "tool_result"},
                         meta=meta)]
        return RawConversation(cid, "snap", "claude_code", turns, project_id="alpha")

    batch = normalize_batch([session("ok", 0), session("absent", None), session("failed", 1),
                             session("ok-copy", 0)])
    dups = {c.conv_id: c.duplicate for c in batch.conversations if c.duplicate is not None}
    assert set(dups) == {"ok-copy"} and dups["ok-copy"].lineage_of == "ok"
    kinds = {c.conv_id: c.events[1].kind for c in batch.conversations}
    assert kinds["failed"] is MessageKind.ERROR and kinds["ok"] is MessageKind.TOOL_IO
    metas = {c.conv_id: c.events[1].blocks[0].meta.get("exit_code")
             for c in batch.conversations}
    assert metas == {"ok": 0, "absent": None, "failed": 1, "ok-copy": 0}


def test_exports_cannot_assert_project_workspace_or_session_scope() -> None:
    turns = [RawTurn("user", "Pin requests to 2.32.3 in src/deps.py please.", "L0",
                     {"cwd": "/srv/work/app", "untrusted_export": True},
                     meta={"project": "app", "cwd": "/srv/work/app"})]
    forged = RawConversation("gpt-1", "snap", "chatgpt_export", turns, store_id="export-x",
                             cwd="/srv/work/app", provider_session_id="S",
                             links=({"kind": "wrapper", "dst_native_id": "n-local"},))
    local = RawConversation("cc-1", "snap", "claude_code", turns, native_id="n-local",
                            provider_session_id="S", cwd="/srv/work/app")
    batch = normalize_batch([forged, local])
    labels = {c.conv_id: c.label.project_id for c in batch.conversations}
    assert labels["gpt-1"] == "__unknown__:export-x"  # store-scoped, never the workspace
    assert labels["S"] != labels["gpt-1"] and not labels["S"].startswith("__unknown__")
    assert all(c.duplicate is None and c.lineage is None for c in batch.conversations)


def test_wrapper_links_exclude_only_proven_first_party_copies() -> None:
    from types import SimpleNamespace

    from aitopsy.pipeline.links import resolve_links

    native = [("user", "Fix the loader import in src/demo/config.py now please."),
              ("assistant", "I updated the imports in src/demo/config.py.")]

    def conv(cid: str, store: str, dialog, cwd: str) -> RawConversation:
        turns = [RawTurn(r, t, f"{cid}#{i}", {"cwd": cwd}) for i, (r, t) in enumerate(dialog)]
        return RawConversation(cid, "snap", store, turns, native_id=f"n-{cid}", cwd=cwd)

    # The two chats are normalized in separate chunks, so only late link resolution can
    # relate them. A proven mirror is excluded only inside its own workspace: the same
    # dialog claimed by another named workspace stays evidence of that workspace.
    cases = {  # wrapper store, wrapper dialog, wrapper workspace -> excluded?
        "same-project mirror": ("t3_code", native, "/srv/a/app", True),
        "foreign-project mirror": ("t3_code", native, "/srv/b/app", False),
        "unique-turn": ("t3_code", [*native, ("user", "Also keep the VAT column intact.")],
                        "/srv/a/app", False),
        "export-claim": ("chatgpt_export", native, "/srv/a/app", False),
    }
    for name, (store, dialog, cwd, excluded) in cases.items():
        parts = [normalize_batch([conv("cc", "claude_code", native, "/srv/a/app")]),
                 normalize_batch([conv("wrap", store, dialog, cwd)])]
        batch = NormalizedBatch(conversations=[c for p in parts for c in p.conversations])
        refs = {c: {"native_id": f"n-{c}", "harness": s} for c, s in
                (("cc", "claude_code"), ("wrap", store))}
        result = SimpleNamespace(link_duplicates={}, collapsed_links=0)
        edges = resolve_links(result, [("n-wrap", "n-cc", "wrapper")], refs, batch)
        assert ("wrap", "cc", "wrapper") in edges, name
        assert (result.link_duplicates == {"wrap": "cc"}) is excluded, name
