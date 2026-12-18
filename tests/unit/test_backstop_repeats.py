"""Recurring user blocks: boilerplate stays protected, repeated requests stay visible.

Synthetic sessions only. Frequency alone never hides a standalone request and never
grants authority: a request repeated in many sessions becomes review-tier evidence
(``human_pasted``), while a block that recurs inside mixed messages or with any automation
signal (tags, injected files, hooks, peers, commands, hidden/meta transport, personal data)
keeps the historical boilerplate protection. Explicit typed attestation still wins.
"""

from __future__ import annotations

import pytest

from aitopsy.domain.evidence import AuthorKind
from aitopsy.evidence import RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.authorship import MessageEnvelope, backstop_hashes, block_hash, classify
from aitopsy.evidence.backstop import BackstopTracker

REQUEST = ("Rebuild the invoice index with scripts/reindex.py and compare the row counts in "
           "reports/index_counts.csv before merging.")
NOTE = ("Workspace policy for this repository: keep generated invoices out of version control "
        "and never commit files under build/.")


def _sessions(texts: list[str], *, store: str = "claude_code", transport: dict | None = None,
              meta: dict | None = None, kind: str | None = None) -> list[RawConversation]:
    return [RawConversation(f"cc-{i}", f"snap-{i}", store,
                            [RawTurn("user", text, f"L{i}", dict(transport or {}),
                                     meta=dict(meta or {}), kind=kind),
                             RawTurn("assistant", f"Working on step {i}.", f"A{i}")],
                            project_id="ledger")
            for i, text in enumerate(texts)]


def _tracker(convs: list[RawConversation]) -> BackstopTracker:
    tracker = BackstopTracker()
    for conv in convs:
        tracker.observe([conv])
    return tracker


def test_repeated_standalone_request_stays_visible_as_review_tier_evidence() -> None:
    convs = _sessions([REQUEST] * 6)
    tracker = _tracker(convs)
    assert block_hash(REQUEST) in tracker.repeated()
    assert block_hash(REQUEST) not in tracker.hashes()
    batch = normalize_batch(convs, injected_hashes=tracker.hashes(),
                            repeated_hashes=tracker.repeated())
    firsts = [c.events[0] for c in batch.conversations]
    assert all(e.text == REQUEST for e in firsts)  # nothing stripped or hidden
    assert {e.author for e in firsts} == {AuthorKind.HUMAN_PASTED}  # never typed authority
    assert {e.blocks[0].meta["author_rule"] for e in firsts} == {"backstop.repeated_prompt"}


def test_below_threshold_requests_keep_their_usual_classification() -> None:
    tracker = _tracker(_sessions([REQUEST] * 4))
    assert not tracker.repeated() and not tracker.hashes()
    assert classify(MessageEnvelope("user", REQUEST)).author is AuthorKind.HUMAN_TYPED


def test_mixed_recurrence_keeps_boilerplate_protection() -> None:
    convs = _sessions([f"{NOTE}\n\nPlease rename invoice batch {i} in src/batches.py."
                       for i in range(6)])
    tracker = _tracker(convs)
    assert block_hash(NOTE) in tracker.hashes() and not tracker.repeated()
    batch = normalize_batch(convs, injected_hashes=tracker.hashes(),
                            repeated_hashes=tracker.repeated())
    for i, conv in enumerate(batch.conversations):
        first = conv.events[0]
        assert NOTE not in first.text
        assert first.text == f"Please rename invoice batch {i} in src/batches.py."
        assert first.author is AuthorKind.HUMAN_TYPED


LEAK_CONTROLS = {
    "tag": ("<system-reminder>" + NOTE + "</system-reminder>", {}, {}, None),
    "instruction-file": ("Contents of /repo/AGENTS.md (project instructions):\n" + NOTE, {}, {},
                         None),
    "hook": ("UserPromptSubmit hook additional context: " + NOTE, {}, {}, None),
    "peer": ("[T3 Code: the agent in T3 thread demo-thread sent this message, not the user.] "
             + NOTE, {}, {}, None),
    "command": ("/release-notes " + NOTE, {}, {}, None),
    "meta-transport": (NOTE, {"isMeta": True}, {}, None),
    "hidden": (NOTE, {}, {"hidden": True}, None),
    "kind-meta": (NOTE, {}, {}, "meta"),
    "personal-data": (NOTE + " Questions go to +1 415 555 0134 after hours.", {}, {}, None),
}


@pytest.mark.parametrize("name", sorted(LEAK_CONTROLS))
def test_repeated_automation_never_becomes_a_visible_request(name: str) -> None:
    text, transport, meta, kind = LEAK_CONTROLS[name]
    convs = _sessions([text] * 6, transport=transport, meta=meta, kind=kind)
    tracker = _tracker(convs)
    assert not tracker.repeated(), name  # a signal makes it boilerplate, never a request
    batch = normalize_batch(convs, injected_hashes=tracker.hashes(),
                            repeated_hashes=tracker.repeated())
    for conv in batch.conversations:
        first = conv.events[0]
        exposed = first.author.is_human and NOTE in first.text and first.kind.value != "meta"
        assert not (exposed and first.author is AuthorKind.HUMAN_TYPED), name
        assert first.author is not AuthorKind.HUMAN_TYPED or NOTE not in first.text, name


def test_explicit_typed_attestation_and_pastes_are_never_changed_by_repetition() -> None:
    typed = _sessions([REQUEST] * 6, transport={"author_kind": "human_typed"})
    tracker = _tracker(typed)
    batch = normalize_batch(typed, repeated_hashes=tracker.repeated())
    assert {c.events[0].author for c in batch.conversations} == {AuthorKind.HUMAN_TYPED}
    pasted = _sessions([REQUEST] * 6, transport={"pasted": True})
    batch = normalize_batch(pasted, repeated_hashes=_tracker(pasted).repeated())
    assert {c.events[0].author for c in batch.conversations} == {AuthorKind.HUMAN_PASTED}


def test_backstop_hashes_contract_is_unchanged() -> None:
    block = "Always run the full test-suite before claiming a task is complete in this repo."
    hashes = backstop_hashes({f"s{i}": [block] for i in range(5)})
    assert hashes == frozenset({block_hash(block)})
    envelope = MessageEnvelope("user", block)
    assert classify(envelope, injected_hashes=hashes).author is AuthorKind.HARNESS_INJECTED


def test_class_moves_only_toward_protection_and_reports_earlier_chats() -> None:
    convs = _sessions([REQUEST] * 5)
    tracker = BackstopTracker()
    stale = [cid for conv in convs for cid in tracker.observe([conv])]
    assert sorted(stale) == [f"cc-{i}" for i in range(4)]  # chats seen before it was hot
    assert block_hash(REQUEST) in tracker.repeated()
    mixed = _sessions([f"{REQUEST}\n\nAlso drop the temp table."])[0]
    mixed = RawConversation("cc-mixed", "snap-m", "claude_code", mixed.turns,
                            project_id="ledger")
    upgraded = tracker.observe([mixed])
    assert sorted(upgraded) == sorted([*(f"cc-{i}" for i in range(5)), "cc-mixed"])
    assert block_hash(REQUEST) in tracker.hashes() and not tracker.repeated()
    again = tracker.observe(_sessions([REQUEST] * 3))  # never back to "repeated"
    assert again == [] and block_hash(REQUEST) in tracker.hashes()


def test_signature_tracks_the_class_of_a_chats_recurring_blocks() -> None:
    convs = _sessions([REQUEST] * 5)
    tracker = BackstopTracker()
    assert tracker.signature(convs[0]) is None
    for conv in convs:
        tracker.observe([conv])
    repeated_sig = tracker.signature(convs[0])
    tracker.observe(_sessions([f"{REQUEST}\n\nAnd archive the logs."]))
    boiler_sig = tracker.signature(convs[0])
    assert repeated_sig and boiler_sig and repeated_sig != boiler_sig


def test_tracker_memory_is_bounded_and_keeps_recurring_blocks() -> None:
    tracker = BackstopTracker(max_tracked=200)
    recurring = f"{REQUEST} (recurring)"
    for i in range(2000):
        texts = [f"Unique planning note number {i} about invoice shard {i} and its retry "
                 f"budget in src/shards/shard_{i}.py."]
        if i % 100 == 0 and i < 500:  # recurs before the bound could forget it
            texts = [recurring]
        conv = RawConversation(f"cc-{i}", f"snap-{i}", "claude_code",
                               [RawTurn("user", texts[0], f"L{i}")], project_id="ledger")
        tracker.observe([conv])
        assert tracker.stats()["cold"] <= 200
    assert tracker.stats()["evicted"] > 0
    assert block_hash(recurring) in tracker.repeated()


def test_exports_never_feed_the_backstop() -> None:
    tracker = _tracker(_sessions([REQUEST] * 6, store="chatgpt_export"))
    assert not tracker.repeated() and not tracker.hashes()
