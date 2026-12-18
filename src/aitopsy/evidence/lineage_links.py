"""Explicit-link session planning and compartment-scoped lineage (split from ``lineage``).

Adapters expose typed links (``wrapper``, ``derived_from``, ``fork``, ...) between
native conversations; T3 Code threads, for example, *wrap* a native Claude Code or
Codex session. This module turns those links plus shared provider-session ids into
one canonical session key per raw conversation:

* only **trusted** (local harness) stores may join sessions; an untrusted export can
  never claim a provider session or a wrapper link to hijack another conversation;
* a join is refused when it would mix two *named* project compartments (an unknown
  compartment may be adopted by a named one: same physical session, same trust);
* a shared session / delegation id *contested* by two named compartments joins its
  claimants per compartment only, never adopts an unknown claimant into either side,
  and derives one distinct, deterministic key per side: the side holding the session's
  native owner (``native_id`` equal to the id) keeps the bare id, every other side gets
  ``<id>~<compartment digest>`` (SpanRef-safe) -- so neither chunking nor a re-import can
  re-merge them;
* a key the board already records (``bound``: recorded conversation id -> project) never
  changes project: only a group of that recorded project keeps it, and any other group
  (another named project, or a named/unknown change in either direction) gets the
  deterministic ``<key>~<compartment digest>`` -- the side the board already holds wins
  over the native-owner rule, so a late foreign owner, a moved workspace or ``A -> B -> A``
  never rebinds or erases the earlier project's evidence (unknown <-> unknown is no
  conflict: both are private, per-store compartments, as before);
* sessions formed by an explicit ``wrapper`` link are marked for drift alignment, so a
  proven harmless wrapper drift still collapses onto the native turn
  (:mod:`.lineage_turns`);
* every other link kind becomes a typed :class:`Edge` between conversations.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.policy.taint import is_unknown_compartment

EDGE_KINDS = frozenset({"lineage", "fork", "wrapper", "resume", "prefix_of", "derived_from",
                        "supersedes"})
_UNTRUSTED_SUFFIX = "_export"


def is_unknown(project: str | None) -> bool:
    return is_unknown_compartment(project)


def is_untrusted_store(store_kind: str) -> bool:
    """Web/user exports (and generic transcripts) are untrusted provenance."""
    return store_kind.endswith(_UNTRUSTED_SUFFIX)


def is_plugin_store(store_kind: str) -> bool:
    """Kernel-bound: ``store_kind`` was loaded from a third-party entry point."""
    from aitopsy.sources.registry import plugin_origin  # local: sources imports evidence

    return plugin_origin(store_kind) is not None


def may_join(store_kind: str) -> bool:
    """Only first-party local harness stores may join sessions / assert wrapper links."""
    return not is_untrusted_store(store_kind) and not is_plugin_store(store_kind)


def compatible(a: str | None, b: str | None, *, trusted: bool) -> bool:
    """May two compartments be joined / deduplicated against each other?

    Equal compartments always are. Otherwise only trusted pairs qualify, and never
    two distinct *named* projects (unknown/cloud provenance may meet a named one).
    """
    if a == b:
        return True
    if not trusted:
        return False
    return is_unknown(a) or is_unknown(b)


def rebinds(recorded: str | None, observed: str | None) -> bool:
    """Would persisting ``observed`` move a conversation recorded under ``recorded``?

    Any change that involves a named project does (named -> other named, named ->
    unknown, unknown -> named); unknown/cloud provenance replacing unknown provenance
    does not (both are private, per-store compartments and were never a trusted project).
    """
    return recorded != observed and not (is_unknown(recorded) and is_unknown(observed))


@dataclass(frozen=True, slots=True)
class LinkNode:
    conv_id: str
    store_kind: str
    compartment: str | None
    native_id: str | None = None
    provider_session_id: str | None = None
    delegation_id: str | None = None
    links: Sequence[Mapping[str, Any]] = ()
    # The project the chat is persisted under (``TaintLabel.project_id``): unlike the
    # compartment it is kept for cloud-lane chats too. ``None`` falls back to it.
    project: str | None = None

    @property
    def trusted(self) -> bool:
        return may_join(self.store_kind)

    @property
    def recorded_as(self) -> str | None:
        return self.project if self.project is not None else self.compartment


@dataclass(slots=True)
class SessionPlan:
    keys: dict[str, str] = field(default_factory=dict)  # conv_id -> session key
    drift: set[str] = field(default_factory=set)  # sessions joined by explicit wrappers
    edges: list[tuple[str, str, str]] = field(default_factory=list)  # (src, dst, kind)


class _Groups:
    def __init__(self, nodes: Sequence[LinkNode]) -> None:
        self.parent = {n.conv_id: n.conv_id for n in nodes}
        self.named = {n.conv_id: ({n.compartment} - {None}) if not is_unknown(n.compartment)
                      else set() for n in nodes}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        merged = self.named[ra] | self.named[rb]
        if len(merged) > 1:
            return False  # would mix two named compartments
        low, high = sorted((ra, rb))
        self.parent[high] = low
        self.named[low] = merged
        return True


def _shared_id(node: LinkNode) -> str | None:
    return node.provider_session_id or node.delegation_id


def _join_shared_ids(nodes: Sequence[LinkNode], groups: _Groups) -> set[str]:
    """Union trusted claimants of each shared id; returns the ids two projects contest."""
    claims: dict[str, list[LinkNode]] = defaultdict(list)
    for node in sorted(nodes, key=lambda n: n.conv_id):
        key = _shared_id(node)
        if node.trusted and key:
            claims[key].append(node)
    contested: set[str] = set()
    for key, claimants in claims.items():
        named = {n.compartment for n in claimants if not is_unknown(n.compartment)}
        if len(named) <= 1:
            for node in claimants[1:]:
                groups.union(claimants[0].conv_id, node.conv_id)
            continue
        contested.add(key)  # join per compartment; no side may adopt an unknown claimant
        first: dict[str | None, str] = {}
        for node in claimants:
            if node.compartment in first:
                groups.union(first[node.compartment], node.conv_id)
            else:
                first[node.compartment] = node.conv_id
    return contested


def plan_sessions(
    nodes: Sequence[LinkNode], precedence: Callable[[str], int],
    bound: Mapping[str, str | None] | None = None,
) -> SessionPlan:
    """Resolve canonical session keys, drift-aligned sessions, and typed link edges.

    ``bound`` maps conversation ids the board already holds evidence for to the project
    they are recorded under; such a key stays with that project (see the module doc).
    """
    groups = _Groups(nodes)
    by_id = {n.conv_id: n for n in nodes}
    plan = SessionPlan()
    contested = _join_shared_ids(nodes, groups)
    by_native: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        if node.trusted and node.native_id:
            by_native[node.native_id].append(node.conv_id)
    wrapped_roots: set[str] = set()
    for node in sorted(nodes, key=lambda n: n.conv_id):
        if not node.trusted:
            continue  # untrusted exports cannot assert links
        for link in node.links:
            kind = str(link.get("kind") or "")
            dst = str(link.get("dst_conv_id") or link.get("dst_native_id") or "")
            targets = [dst] if dst in by_id else by_native.get(dst, [])
            for target in targets:
                if target == node.conv_id or kind not in EDGE_KINDS:
                    continue
                if kind == "wrapper" and by_id[target].trusted and groups.union(
                    node.conv_id, target
                ):
                    wrapped_roots.add(node.conv_id)
                    continue
                plan.edges.append((node.conv_id, target, kind))
    members: dict[str, list[LinkNode]] = defaultdict(list)
    for node in nodes:
        members[groups.find(node.conv_id)].append(node)
    keys = _session_keys(members, precedence, wrapped_roots, contested, bound or {})
    for root, group in members.items():
        for node in group:
            plan.keys[node.conv_id] = keys[root]
        if len(group) > 1 and any(groups.find(w) == root for w in wrapped_roots):
            plan.drift.add(keys[root])
    plan.edges = sorted(set(plan.edges))
    return plan


def _compartment_tag(group: list[LinkNode]) -> str:
    named = sorted({str(n.compartment) for n in group if not is_unknown(n.compartment)})
    side = named[0] if named else min(str(n.compartment or n.conv_id) for n in group)
    return hashlib.sha256(side.encode("utf-8")).hexdigest()[:12]


def group_project(group: Sequence[LinkNode]) -> str | None:
    """The project a session of ``group`` is persisted under (as ``session_label`` picks it)."""
    values = [n.recorded_as for n in group]
    named = sorted({v for v in values if v is not None and not is_unknown(v)})
    if named:
        return named[0]
    unknown = sorted({v for v in values if v})
    return unknown[0] if unknown else None


def _session_keys(
    members: Mapping[str, list[LinkNode]], precedence: Callable[[str], int],
    wrappers: set[str], contested: set[str], bound: Mapping[str, str | None],
) -> dict[str, str]:
    """One distinct key per group (contested shared ids qualified per compartment side;
    a key the board records keeps its recorded project, every other side is qualified)."""
    keys = {root: _session_key(group, precedence, wrappers) for root, group in members.items()}
    owners: dict[str, list[str]] = defaultdict(list)
    for root, group in members.items():
        if keys[root] in contested and any(n.trusted and n.native_id == keys[root]
                                           for n in group):
            owners[keys[root]].append(root)
    for root, group in sorted(members.items()):
        key = keys[root]
        if key in bound:  # an earlier stable decision wins over the native-owner rule
            if rebinds(bound[key], group_project(group)):
                keys[root] = f"{key}~{_compartment_tag(group)}"
        elif key in contested and owners.get(key) != [root]:
            keys[root] = f"{key}~{_compartment_tag(group)}"
    seen: dict[str, str] = {}
    for root in sorted(members, key=lambda r: min(n.conv_id for n in members[r])):
        key = keys[root]
        if key in seen:  # never two groups under one derived key
            first = min(n.conv_id for n in members[root])
            key = f"{key}~{hashlib.sha256(first.encode('utf-8')).hexdigest()[:12]}"
            keys[root] = key
        seen[key] = root
    return keys


def _session_key(
    group: list[LinkNode], precedence: Callable[[str], int], wrappers: set[str] = frozenset()
) -> str:
    shared = sorted({n.provider_session_id or n.delegation_id or "" for n in group
                     if n.trusted} - {""})
    if shared:
        return shared[0]
    if len(group) == 1:
        return group[0].conv_id
    # The wrapped (native) chat owns the session, never the wrapper that points at it.
    native = min(group, key=lambda n: (n.conv_id in wrappers, precedence(n.store_kind),
                                       n.conv_id))
    return native.conv_id


__all__ = [
    "EDGE_KINDS",
    "LinkNode",
    "SessionPlan",
    "compatible",
    "group_project",
    "is_plugin_store",
    "is_unknown",
    "is_untrusted_store",
    "may_join",
    "plan_sessions",
    "rebinds",
]
