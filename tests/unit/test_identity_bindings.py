"""Recorded identities keep their project: a re-observed session is keyed per project.

Synthetic raw conversations only. ``bound`` is what the board records (conversation id ->
project). A session re-imported under another named project, or one that gained or lost
its workspace, gets its own deterministic ``<key>~<digest>`` identity, and the recorded
key stays with its project -- including against the native-owner rule of a contested
shared session (a late foreign owner) and across ``A -> B -> A``. Unknown provenance
replacing unknown provenance is no conflict (both private, per-store compartments).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from itertools import permutations

import pytest

from aitopsy.evidence import RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.lineage_links import LinkNode, plan_sessions, rebinds
from aitopsy.pipeline.persist import expand_relocated_blocks

FACT = "Keep the invoice export batch size in src/export/batcher.py at 250 rows per flush."
REPLY = "I set the batch size in src/export/batcher.py to 250 rows and reran the export."


def test_withdrawal_follows_proven_source_and_shifted_text_only() -> None:
    moved = "base~abcdefabcdef"
    unrelated = "base~000000000000"
    lookalike = "base~named"
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE conversations(conv_id TEXT PRIMARY KEY, metadata_json TEXT)")
        conn.execute("CREATE TABLE events(conv_id TEXT, turn_index INTEGER, text_hash TEXT)")
        for cid in ("base", moved, unrelated, lookalike):
            source = "different" if cid == unrelated else "original"
            meta = json.dumps({"source_conv_ids": [source]})
            conn.execute("INSERT INTO conversations VALUES (?,?)", (cid, meta))
            turn = 2 if cid == "base" else 7
            conn.execute("INSERT INTO events VALUES (?,?,?)", (cid, turn, "same-text"))
        blocks = {"base": [(2, 2)]}
        expand_relocated_blocks(conn, blocks)
        assert blocks == {"base": [(2, 2)], moved: [(2, 2), (7, 7)]}
        blocks = {unrelated: [(-1, -1)]}
        expand_relocated_blocks(conn, blocks)
        assert blocks == {unrelated: [(-1, -1)]}


def _raw(cid: str, project: str | None, *, store: str = "claude_code",
         session: str | None = None, native: str | None = None,
         text: str = FACT) -> RawConversation:
    turns = (RawTurn("user", text, f"{cid}#0"), RawTurn("assistant", REPLY, f"{cid}#1"))
    return RawConversation(cid, f"snap-{cid}", store, turns, project_id=project,
                           provider_session_id=session, native_id=native or f"n-{cid}",
                           store_id=f"store-{store}")


def _by_project(batch) -> dict[str | None, str]:
    return {c.label.project_id: c.conv_id for c in batch.conversations}


def test_rebinding_truth_table() -> None:
    named, other, unknown, pooled = "alpha-1", "beta-2", "__unknown__:s1", None
    assert not rebinds(named, named)
    assert rebinds(named, other) and rebinds(named, unknown) and rebinds(unknown, named)
    assert rebinds(named, pooled) and rebinds(pooled, named)
    assert not rebinds(unknown, "__unknown__:s2") and not rebinds(unknown, pooled)


def test_moved_workspace_gets_its_own_identity_and_the_recorded_key_stays() -> None:
    moved = _raw("cc-1", "beta")
    fresh = normalize_batch([moved])
    assert fresh.conversations[0].conv_id == "cc-1"  # nothing recorded: the plain key
    batch = normalize_batch([moved], bound={"cc-1": "alpha"})
    (conv,) = batch.conversations
    assert conv.conv_id.startswith("cc-1~") and len(conv.conv_id) == len("cc-1~") + 12
    assert conv.label.project_id == "beta" and conv.source_conv_ids == ("cc-1",)
    again = normalize_batch([moved], bound={"cc-1": "alpha"}).conversations[0]
    assert again.conv_id == conv.conv_id  # deterministic: one stable identity per project
    assert {e.event_id for e in again.events}.isdisjoint(
        {e.event_id for e in fresh.conversations[0].events})  # never the recorded events
    assert not any(e.src_id == "cc-1" and e.dst_id == conv.conv_id for e in batch.edges)


def test_unchanged_owner_keeps_its_key_and_a_back_and_forth_reuses_both() -> None:
    bound = {"cc-1": "alpha"}
    home = normalize_batch([_raw("cc-1", "alpha")], bound=bound).conversations[0]
    away = normalize_batch([_raw("cc-1", "beta")], bound=bound).conversations[0]
    back = normalize_batch([_raw("cc-1", "alpha")], bound={**bound, away.conv_id: "beta"})
    assert home.conv_id == "cc-1" and back.conversations[0].conv_id == "cc-1"
    assert away.conv_id != "cc-1"
    later = normalize_batch([_raw("cc-1", "beta")], bound={**bound, away.conv_id: "beta"})
    assert later.conversations[0].conv_id == away.conv_id


@pytest.mark.parametrize(("recorded", "observed", "kept"), [
    ("alpha", None, False),  # a named chat that lost its workspace: unknown, own identity
    (None, "alpha", False),  # an unknown chat that gained one: never adopted into it
    ("__unknown__:store-claude_code", None, True),  # unknown -> unknown: no conflict
])
def test_named_and_unknown_never_adopt_each_other(recorded: str | None, observed: str | None,
                                                   kept: bool) -> None:
    raw = _raw("cc-1", observed)
    (conv,) = normalize_batch([raw], bound={"cc-1": recorded}).conversations
    assert (conv.conv_id == "cc-1") is kept


def test_a_late_foreign_owner_never_takes_a_recorded_shared_session() -> None:
    wrapper = _raw("t3-1", "alpha", store="t3_code", session="sess-1")
    owner = _raw("cc-1", "beta", session="sess-1", native="sess-1")
    plain = _by_project(normalize_batch([wrapper, owner]))
    assert plain["beta"] == "sess-1" and plain["alpha"].startswith("sess-1~")  # L's rule
    seen = []
    for order in permutations([wrapper, owner]):
        batch = normalize_batch(list(order), bound={"sess-1": "alpha"})
        seen.append(_by_project(batch))
    assert seen[0] == seen[1]
    assert seen[0]["alpha"] == "sess-1"  # the recorded project keeps the session
    tag = hashlib.sha256(b"beta").hexdigest()[:12]
    assert seen[0]["beta"] == f"sess-1~{tag}"  # the same per-side naming as a contested key
    gone = normalize_batch([owner], bound={"sess-1": "alpha"})  # the owner alone, later
    assert _by_project(gone)["beta"] == seen[0]["beta"]


def test_contested_sides_keep_the_derived_keys_they_were_recorded_under() -> None:
    wrapper = _raw("t3-1", "alpha", store="t3_code", session="sess-1")
    owner = _raw("cc-1", "beta", session="sess-1", native="sess-1")
    first = _by_project(normalize_batch([wrapper, owner]))
    bound = {"sess-1": "beta", first["alpha"]: "alpha"}
    again = _by_project(normalize_batch([wrapper, owner], bound=bound))
    assert again == first  # L's split is reproduced, nothing moves


def test_cloud_lane_named_projects_are_bound_by_project_too() -> None:
    raw = RawConversation("cc-1", "snap", "claude_code",
                          (RawTurn("user", FACT, "a"), RawTurn("assistant", REPLY, "b")),
                          project_id="beta", privacy_lane="cloud", store_id="s")
    (conv,) = normalize_batch([raw], bound={"cc-1": "alpha"}).conversations
    assert conv.label.project_id == "beta" and conv.conv_id.startswith("cc-1~")


def test_plan_sessions_without_bindings_is_unchanged() -> None:
    nodes = [LinkNode("a", "claude_code", "alpha", "n-a", "s-1"),
             LinkNode("b", "t3_code", "alpha", "n-b", "s-1")]
    plan = plan_sessions(nodes, lambda kind: 0)
    assert plan.keys == {"a": "s-1", "b": "s-1"}
    assert plan_sessions(nodes, lambda kind: 0, {"s-1": "alpha"}).keys == plan.keys
    moved = plan_sessions(nodes, lambda kind: 0, {"s-1": "beta"}).keys
    assert moved["a"] == moved["b"] and moved["a"].startswith("s-1~")
