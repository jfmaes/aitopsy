"""Stage-0 ingress normalization — everything deterministic, before any LLM sees data.

Pipeline per raw conversation (order is load-bearing):

1. **Compartment assignment** strictly from trusted store/conversation metadata
   (explicit project, ``cwd``/workspace of a local harness), keyed by a normalized
   workspace path slug (``<basename>-<hash8>``, so two ``app`` repos never merge).
   Turn *text* is never consulted (a pasted ``AGENTS.md`` path must not re-home a
   conversation), and unknown provenance is isolated *per store*
   (``__unknown__:<store>``) rather than pooled.
2. ``Occurrence`` per raw turn (raw hash + locator; raw bytes never mutated).
3. Transport-first authorship; injected spans removed from human turns only.
4. Tool-output compaction (head 20 / tail 40 / interior error lines / ``err_sig``;
   raw hash kept).
5. Secret + PII parameterization (structured redaction rows, no raw values).
6. Cross-store lineage collapse into one ``CanonicalEvent`` per *proven* physical turn
   (explicit ``wrapper``/``derived_from`` links honored, see :mod:`.lineage_links` and
   :mod:`.lineage_turns`), *proof-based* compartment-scoped duplicate dispositions and
   fork overlaps (:mod:`.lineage_proof`), episodes, and 50-turn segments. A canonical
   event carries the preferred copy's metadata plus the union of its copies' compatible
   typed status, so an explicit failure is never lost and one tool use never inherits
   another's outcome.
7. An adapter ``superseded_by`` hint (an Antigravity trajectory database next to a brain
   transcript with the same native id) is never proof by itself: the hinted alias is
   excluded only when its visible human/assistant prose equals, or is a strict prefix
   of, the target's (:mod:`.alias_proof`); otherwise it stays in the denominator with an
   ``alias`` record of the unverified relation and a copied-prefix overlap when proven.
8. A session key the board already records under one project (``bound``) is never moved
   to another: the same native session re-imported from another named workspace (or one
   that lost or gained its workspace) gets its own stable ``<key>~<digest>`` identity, and
   the recorded identity, its pins and its knowledge stay with the earlier project.

Structured tool telemetry (``tool``/``command``/``path``/``approval``, sanitized) and
typed status signals (int ``exit_code`` with ``0`` distinct from absent, ``is_error``,
``truncated``, ``hidden``, the bounded ``tool_status`` category, bounded
``tool_use_id``/``call_id``/``tool_call_id``) survive into ``ContentBlock.meta``;
``harness``/``model`` are carried on the :class:`NormalizedConversation`. Adapter-declared
kinds are honored: reasoning stays ``THINKING`` for every author, and ``META``, hidden or
unresolved truncated prose becomes ``META`` -- never a regular quotable turn.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    MessageKind,
    Occurrence,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.alias_proof import AliasHint, prove_aliases
from aitopsy.evidence.authorship import AuthorshipResult, MessageEnvelope, classify
from aitopsy.evidence.compaction import TOOL_ID_KEYS, compact_tool_output
from aitopsy.evidence.episodes import SEGMENT_TURNS, segment_conversation, split_episodes
from aitopsy.evidence.lineage import (
    STORE_PRECEDENCE,
    ConversationSummary,
    Edge,
    ObservedTurn,
    collapse_occurrences,
    lineage_edges,
    overlap_edges,
    prove_duplicates,
    turn_fingerprint,
)
from aitopsy.evidence.lineage_links import LinkNode, is_untrusted_store, may_join, plan_sessions
from aitopsy.evidence.lineage_proof import material_meta
from aitopsy.evidence.normalization_types import (
    NormalizedBatch,
    NormalizedConversation,
    RawConversation,
    RawTurn,
)
from aitopsy.evidence.provenance import (
    assign_compartment,
    infer_project,
    normalize_workspace_path,
    project_key_for_path,
    session_label,
    unknown_compartment,
)
from aitopsy.evidence.status import is_non_success, typed_status
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.secrets import redaction_events
from aitopsy.policy.taint import TaintLabel

_TOOL_KEYS = ("tool", "command", "path", "approval")
_PARENT_KEYS = ("parent_session_id", "parentSessionId")
SUPERSEDED_BY = "superseded_by"  # adapter hint: a lower-precedence alias of another chat


def clamp_authorship(result: AuthorshipResult, max_trust: str | None) -> AuthorshipResult:
    """Apply a kernel trust cap after classification (never upgrades authorship)."""
    if not max_trust:
        return result
    from aitopsy.sources.plugin_policy import clamp_author  # local: sources imports evidence

    author = clamp_author(result.author, max_trust)
    if author is result.author:
        return result
    return replace(result, author=author, rule=f"{result.rule}+kernel.max_trust")


def _message_kind(
    author: AuthorKind, text: str, err_sig: str | None, command: str | None,
    raw_kind: str | None = None, status: Mapping[str, Any] | None = None,
) -> MessageKind:
    status = status or {}
    if raw_kind == MessageKind.THINKING.value:
        return MessageKind.THINKING  # private reasoning is never knowledge, any author
    if raw_kind == MessageKind.META.value or status.get("hidden") is True:
        return MessageKind.META
    if author is AuthorKind.TOOL_RESULT:
        failed = bool(err_sig) or is_non_success(status)
        return MessageKind.ERROR if failed else MessageKind.TOOL_IO
    if status.get("truncated") is True:
        return MessageKind.META  # unresolved clipped prose is never a quotable turn
    if author is AuthorKind.TOOL_CALL:
        return MessageKind.COMMAND if command else MessageKind.TOOL_IO
    if text.lstrip().startswith(("diff --git", "--- a/")):
        return MessageKind.DIFF
    if "```" in text:
        return MessageKind.CODE
    return MessageKind.TEXT


def _occurrence(conv: RawConversation, turn: RawTurn) -> Occurrence:
    occ_id = hashlib.sha256(
        f"{conv.snapshot_id}\x00{conv.conv_id}\x00{turn.locator}".encode()
    ).hexdigest()[:24]
    return Occurrence(
        occurrence_id=occ_id,
        snapshot_id=conv.snapshot_id,
        conv_id=conv.conv_id,
        locator=turn.locator,
        object_hash=hashlib.sha256(turn.text.encode("utf-8")).hexdigest(),
        byte_start=turn.byte_start,
        byte_end=turn.byte_end,
    )


def _prepare_turn(
    turn: RawTurn, authorship: AuthorshipResult, *, compact: bool, hosts: bool, secrets: bool = True
) -> tuple[str, MessageKind, dict[str, Any], Any]:
    author = authorship.author
    visible = authorship.visible_text(turn.text) if author.is_human else turn.text
    meta: dict[str, Any] = {"author_rule": authorship.rule, "raw_hash": authorship.text_hash}
    if authorship.injected_spans and author.is_human:
        meta["injected_chars"] = len(turn.text) - authorship.residual_chars
    err_sig = None
    status = _status(turn)
    if author is AuthorKind.TOOL_RESULT and compact:
        failed = status.get("is_error")
        if failed is None and turn.kind == MessageKind.ERROR.value:
            failed = True  # adapter-declared error event without an explicit flag
        compacted = compact_tool_output(
            visible, command=turn.command, exit_code=status.get("exit_code"), is_error=failed
        )
        err_sig = compacted.err_sig
        meta.update(compacted.meta())
        visible = compacted.render() if compacted.compacted or turn.command else visible
    sanitized = sanitize(visible, hosts=hosts, secrets=secrets)
    if err_sig:
        meta["err_sig"] = sanitize(err_sig, hosts=hosts, secrets=secrets).text
    meta.update(_telemetry(turn, hosts, secrets))
    if turn.kind == MessageKind.ERROR.value and author is AuthorKind.TOOL_RESULT:
        status = {**status, "is_error": status.get("is_error", True)}
    kind = _message_kind(author, sanitized.text, err_sig, turn.command, turn.kind, status)
    return sanitized.text, kind, meta, sanitized


def _status(turn: RawTurn) -> dict[str, Any]:
    """Typed status signals; the kernel-typed ``RawTurn.exit_code`` backs adapter meta."""
    status = typed_status(turn.meta or {}, turn.transport or {})
    if "exit_code" not in status and turn.exit_code is not None:
        status.update(typed_status({"exit_code": turn.exit_code}))
    return status


def _telemetry(turn: RawTurn, hosts: bool, secrets: bool = True) -> dict[str, Any]:
    """Structured tool metadata from adapter meta/transport (string values sanitized)."""
    found: dict[str, Any] = {}
    for source in (turn.meta or {}, turn.transport or {}):
        for key in _TOOL_KEYS:
            if key not in found and source.get(key) not in (None, ""):
                found[key] = source[key]
    if turn.command and "command" not in found:
        found["command"] = turn.command
    out: dict[str, Any] = {}
    for key, value in found.items():
        if isinstance(value, bool | int | float):
            out[key] = value
        else:
            out[key] = sanitize(str(value), hosts=hosts, secrets=secrets).text
    for key, value in _status(turn).items():  # typed: int / bool / bounded id
        out[key] = (sanitize(value, hosts=hosts, secrets=secrets).text
                    if key in TOOL_ID_KEYS else value)
    return out


def _has_raw_secret(text: str, meta: Mapping[str, Any]) -> bool:
    if residual_findings(text, hosts=False, secrets=True):
        return True
    return any(
        isinstance(v := meta.get(k), str) and v and residual_findings(v, hosts=False, secrets=True)
        for k in ("err_sig", *_TOOL_KEYS, *TOOL_ID_KEYS)
    )


def _links(conv: RawConversation) -> tuple[Mapping[str, Any], ...]:
    """Adapter links plus ``derived_from`` edges implied by ``parent_session_id`` metadata."""
    links = list(conv.links)
    for turn in conv.turns:
        for source in (turn.meta or {}, turn.transport or {}):
            for key in _PARENT_KEYS:
                parent = source.get(key)
                if isinstance(parent, str) and parent and parent != conv.native_id:
                    links.append({"kind": "derived_from", "dst_native_id": parent})
    unique = {(str(x.get("kind")), str(x.get("dst_conv_id") or x.get("dst_native_id"))): x
              for x in links}
    return tuple(unique[k] for k in sorted(unique))


def _first_meta(conv: RawConversation, key: str) -> str | None:
    for turn in conv.turns:
        for source in (turn.meta or {}, turn.transport or {}):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _precedence(kind: str) -> int:
    return STORE_PRECEDENCE.get(kind, 2)


def normalize_batch(
    conversations: Sequence[RawConversation], *, injected_hashes: frozenset[str] = frozenset(),
    segment_turns: int = SEGMENT_TURNS, compact: bool = True, hosts: bool = True,
    secrets: bool = True, created_at: str = "1970-01-01T00:00:00Z",
    repeated_hashes: frozenset[str] = frozenset(),
    bound: Mapping[str, str | None] | None = None,
    skip_secret_scan: bool = False,
) -> NormalizedBatch:
    """Normalize raw conversations from any number of stores into canonical evidence.

    ``injected_hashes`` are recurring boilerplate blocks (stripped as harness context);
    ``repeated_hashes`` are recurring *standalone* prompts, kept visible but capped at
    ``human_pasted`` unless explicitly attested (see :func:`.authorship.classify`).
    ``bound`` (conversation id -> recorded project, read from the board by the caller)
    keeps every recorded identity in its project: a session observed under another
    project gets its own deterministic ``<key>~<digest>`` identity instead
    (:func:`.lineage_links.plan_sessions`).
    """
    batch = NormalizedBatch()
    observations: list[ObservedTurn] = []
    labels: dict[str, TaintLabel] = {}
    store_of: dict[str, RawConversation] = {}
    metas: dict[str, tuple[dict[str, Any], Any]] = {}
    for conv in conversations:
        labels[conv.conv_id] = assign_compartment(conv)  # step 1: before any stripping
        store_of[conv.conv_id] = conv
    plan = plan_sessions(
        [
            LinkNode(c.conv_id, c.store_kind, labels[c.conv_id].compartment, c.native_id,
                     c.provider_session_id, c.delegation_id, _links(c),
                     project=labels[c.conv_id].project_id)
            for c in conversations
        ],
        _precedence,
        bound,
    )
    for conv in conversations:
        for position, turn in enumerate(conv.turns):
            occ = _occurrence(conv, turn)
            authorship = clamp_authorship(classify(
                MessageEnvelope(turn.role, turn.text, turn.transport),
                injected_hashes=injected_hashes, repeated_hashes=repeated_hashes,
            ), conv.max_trust)
            batch.occurrences.append(occ)
            batch.authorship[occ.occurrence_id] = authorship
            text, kind, meta, sanitized = _prepare_turn(
                turn, authorship, compact=compact, hosts=hosts, secrets=secrets
            )
            if (
                not skip_secret_scan
                and (not secrets or not hosts)
                and not secrets
                and _has_raw_secret(text, meta)
            ):
                cur = labels[conv.conv_id]
                if cur.lane is not PrivacyLane.PRIVATE:
                    labels[conv.conv_id] = TaintLabel(
                        PrivacyLane.PRIVATE, cur.project_id or unknown_compartment(conv)
                    )
            metas[occ.occurrence_id] = (meta, sanitized)
            observations.append(_observed(conv, occ, turn, position, authorship.author, text,
                                          kind, meta, plan.keys.get(conv.conv_id)))
    lineage = collapse_occurrences(observations, drift_sessions=plan.drift)
    batch.primary.update(lineage.primary)
    # A recorded conversation re-observed under another project is not a wrapper of the
    # new identity derived from it (``<id>~<digest>``): the two stay separate evidence.
    batch.edges.extend(e for e in lineage.edges
                       if not (bound and e.src_id in bound
                               and e.dst_id.startswith(f"{e.src_id}~")))
    for src, dst, kind in plan.edges:
        a, b = lineage.conv_map.get(src, src), lineage.conv_map.get(dst, dst)
        if a != b:
            batch.edges.append(Edge(a, b, kind))
    sources: dict[str, list[str]] = {}
    for src, session in lineage.conv_map.items():
        sources.setdefault(session, []).append(src)
    session_labels = {
        session: session_label([labels[c] for c in sorted(src_ids)])
        for session, src_ids in sources.items()
    }
    attached = {
        session: tuple(_attach_meta(e, metas, lineage.primary.get(e.event_id))
                       for e in lineage.events[session])
        for session in sources
    }
    summaries = []
    for session, src_ids in sorted(sources.items()):
        ref = store_of[min(src_ids, key=lambda c: (-len(store_of[c].turns), c))]
        summaries.append(
            ConversationSummary(
                conv_id=session,
                store_kind=ref.store_kind,
                turn_hashes=tuple(
                    turn_fingerprint(
                        e.author, e.kind, e.text, e.blocks[0].meta,
                        # Native repetitions at another time are independent observations.
                        # Export timestamps can change on each re-export.
                        observed_at=None if is_untrusted_store(ref.store_kind) else e.ts,
                    )
                    for e in attached[session]
                ),
                native_id=ref.native_id,
                is_export=is_untrusted_store(ref.store_kind),
                snapshot_rank=ref.snapshot_rank,
                compartment=session_labels[session].compartment,
                trusted=all(may_join(store_of[c].store_kind) for c in src_ids),
                lane=session_labels[session].lane.value,
            )
        )
    proof = prove_duplicates(summaries)
    duplicates = dict(proof.duplicates)
    aliases = prove_aliases(
        _alias_hints(conversations, lineage.conv_map),
        {s: (attached[s], session_labels[s]) for s in sources}, duplicates,
    )
    duplicates.update(aliases.duplicates)
    overlaps = {**aliases.overlaps, **proof.overlaps}  # a same-scope fork proof wins
    batch.edges.extend(lineage_edges(duplicates))
    batch.edges.extend(overlap_edges(overlaps))
    for session, src_ids in sorted(sources.items()):
        events = attached[session]
        redactions: list[dict[str, Any]] = []
        for event in events:
            primary = lineage.primary.get(event.event_id) or _primary_occurrence(event, metas)
            redactions.extend(
                redaction_events(metas[primary][1], event_id=event.event_id, created_at=created_at)
            )
        ranked = sorted(src_ids, key=lambda c: (_precedence(store_of[c].store_kind), c))
        native = store_of[ranked[0]]
        dup_disp = duplicates.get(session)
        batch.conversations.append(
            NormalizedConversation(
                conv_id=session,
                label=session_labels[session],
                source_conv_ids=tuple(sorted(src_ids)),
                events=events,
                episodes=tuple(split_episodes(session, events)),
                segments=tuple(segment_conversation(session, len(events), segment_turns)),
                redactions=tuple(redactions),
                duplicate=dup_disp,
                harness=native.harness or _first_meta(native, "harness") or native.store_kind,
                model=next((m for c in ranked if (m := store_of[c].model
                                                  or _first_meta(store_of[c], "model"))), None),
                lineage=None if dup_disp is not None else overlaps.get(session),
                alias=aliases.records.get(session),
            )
        )
    return batch


def _observed(
    conv: RawConversation, occ: Occurrence, turn: RawTurn, position: int, author: AuthorKind,
    text: str, kind: MessageKind, meta: Mapping[str, Any], link_key: str | None,
) -> ObservedTurn:
    command = meta.get("command")
    return ObservedTurn(
        occurrence=occ, store_kind=conv.store_kind, author=author, text=text,
        position=position, kind=kind, ts=turn.ts, provider_session_id=conv.provider_session_id,
        native_message_id=turn.native_message_id, delegation_id=conv.delegation_id,
        link_key=link_key, command=command if isinstance(command, str) and command else None,
        status=tuple(sorted(material_meta(meta).items())),
        tool_ids=tuple(sorted((k, meta[k]) for k in TOOL_ID_KEYS
                              if isinstance(meta.get(k), str) and meta[k])),
    )


def _alias_hints(
    conversations: Sequence[RawConversation], conv_map: Mapping[str, str]
) -> list[AliasHint]:
    hints = []
    for conv in conversations:
        for link in conv.links:
            dst = link.get("dst_conv_id")
            if link.get("kind") == SUPERSEDED_BY and isinstance(dst, str) and dst:
                alias = conv_map.get(conv.conv_id, conv.conv_id)
                hints.append(AliasHint(alias, conv_map.get(dst, dst)))
    return hints


def _primary_occurrence(
    event: CanonicalEvent, metas: Mapping[str, tuple[dict[str, Any], Any]]
) -> str:
    """The occurrence whose sanitized text became the canonical event text (fallback)."""
    for occ_id in event.occurrence_ids:
        if metas[occ_id][1].text == event.text:
            return occ_id
    return event.occurrence_ids[0]


_UNION_KEYS = ("exit_code", "is_error", "truncated", "tool_status")


def _attach_meta(
    event: CanonicalEvent, metas: Mapping[str, tuple[dict[str, Any], Any]],
    primary: str | None = None,
) -> CanonicalEvent:
    """Preferred copy's metadata plus the union of its copies' compatible typed status."""
    primary = primary if primary in metas else _primary_occurrence(event, metas)
    meta = dict(metas[primary][0])
    have = material_meta(meta)  # typed values only: ``None`` is absent, never a status
    for occ_id in event.occurrence_ids:  # compatible by construction: no conflicting value
        for key, value in material_meta(metas[occ_id][0]).items():
            if key in _UNION_KEYS and key not in have:
                meta[key] = have[key] = value
    blocks = tuple(ContentBlock(b.kind, b.text, b.language, meta) for b in event.blocks)
    return CanonicalEvent(
        event_id=event.event_id,
        conv_id=event.conv_id,
        turn_index=event.turn_index,
        author=event.author,
        kind=event.kind,
        blocks=blocks,
        ts=event.ts,
        occurrence_ids=event.occurrence_ids,
    )


__all__ = [
    "NormalizedBatch", "NormalizedConversation", "RawConversation", "RawTurn",
    "assign_compartment", "clamp_authorship", "infer_project", "normalize_batch",
    "normalize_workspace_path", "project_key_for_path", "unknown_compartment",
]
