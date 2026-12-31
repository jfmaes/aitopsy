"""Focused Stage-0 ingest helpers split out to keep ``ingest.py`` <= 400 lines."""

from __future__ import annotations

import inspect
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.source import NativeChatRef
from aitopsy.evidence import RawConversation, RawTurn, normalize_batch
from aitopsy.evidence.backstop import BackstopTracker
from aitopsy.evidence.compaction import TOOL_ID_KEYS
from aitopsy.evidence.lineage_links import is_untrusted_store
from aitopsy.evidence.normalize import NormalizedBatch
from aitopsy.evidence.provenance import metadata_workspaces, project_key_for_path
from aitopsy.evidence.status import is_non_success, typed_status
from aitopsy.pipeline import incremental as inc
from aitopsy.pipeline import native_copies
from aitopsy.pipeline import persist as ppers
from aitopsy.policy.pii import sanitize
from aitopsy.sources import plugin_policy
from aitopsy.sources._util import local_workspace_path

_SESSION_KEYS = ("provider_session_id", "providerSessionId")
# Record schemas decoded without a message schema (a protobuf wire walk): their role is a
# guess, so a "user" row can never be trusted typed input (it may hold injected context).
SCHEMALESS_RECORD_SCHEMAS = frozenset({"trajectory-db-v1", "pb-wire-v1"})
_HUMAN_ROLES = frozenset({"user", "human"})
_TRANSPORT_FLAGS = (
    "isMeta", "is_meta", "isCompactSummary", "isSidechain", "is_sidechain",
    "delegation_id", "peer_thread_id", "pasted_contents", "has_pasted",
    "is_paste", "pasted", "author_unverified",
)


def raw_kind_of(rec: Mapping[str, Any]) -> str | None:
    val = rec.get("kind")
    if val is None:
        return None
    raw = val.value if hasattr(val, "value") else str(val)
    return raw.strip() or None


def mark_unparseable(result: Any, conv_id: str, exc: Exception) -> None:
    result.unparseable.append((conv_id, f"{type(exc).__name__}: {exc}"[:200]))


def _slug(hint: str | None) -> str | None:
    if not hint:
        return None
    parts = [p for p in re.split(r"[/\\]+", hint.strip()) if p]
    slug = re.sub(r"[^a-z0-9._-]+", "-", (parts[-1] if parts else hint).lower()).strip("-.")
    return slug or None


def _project_hint(adapter_id: str, hint: str | None, has_cwd: bool) -> str | None:
    """Trusted local hint -> ``<basename>-<hash8>`` compartment (exports never assert one)."""
    if has_cwd or not hint or is_untrusted_store(adapter_id):
        return None
    return project_key_for_path(hint) or _slug(hint)


def status_meta(meta: Mapping[str, Any], *, hosts: bool, secrets: bool) -> dict[str, Any]:
    """Typed, bounded status signals persisted in ``events.meta_json`` (see C/M readers).

    ``exit_code`` (int, ``0`` kept), ``is_error`` / ``truncated`` / ``hidden`` (bool), the
    fixed ``tool_status`` category (:mod:`aitopsy.evidence.status`: ``succeeded``,
    ``completed``, ``failed``, ``cancelled``, ``timeout``, ``incomplete``, ``other``) and
    sanitized ``tool_use_id`` / ``call_id`` / ``tool_call_id``. Every other adapter field
    stays out of evidence.
    """
    out: dict[str, Any] = {}
    for key, value in typed_status(meta).items():
        out[key] = (sanitize(value, hosts=hosts, secrets=secrets).text
                    if key in TOOL_ID_KEYS else value)
    return out


def _transport_for(
    adapter_id: str, rec: Mapping[str, Any], meta: Mapping[str, Any]
) -> dict[str, Any]:
    raw_author = rec.get("author")
    transport: dict[str, Any] = {}
    verified = bool(meta.get("author_verified"))
    unverified = raw_author == AuthorKind.HUMAN_TYPED.value or bool(meta.get("author_unverified"))
    if raw_author and (verified or not unverified):
        transport["author_kind"] = raw_author
    if is_untrusted_store(adapter_id) or meta.get("untrusted_export"):
        transport["untrusted_export"] = True
    for key in _TRANSPORT_FLAGS:
        if meta.get(key):
            transport[key] = meta[key]
    if (meta.get("schema") in SCHEMALESS_RECORD_SCHEMAS
            and str(rec.get("role") or "").lower() in _HUMAN_ROLES):
        transport["author_kind"] = AuthorKind.HUMAN_PASTED.value  # a role guess, never typed
        transport["role_guess"] = True
    return transport


def raw_conversation(
    conv_id: str, snapshot_id: str, cand: Any, ref: NativeChatRef,
    records: Sequence[Mapping[str, Any]], config: AitopsyConfig, rank: int,
    turn_meta: dict[tuple[str, str], dict[str, Any]], links: Sequence[Mapping[str, Any]] = (),
) -> tuple[RawConversation, str | None]:
    """Raw conversation for normalization, plus the dominant model id seen in its records.

    Third-party plugin records are bound by the kernel: provenance-asserting metadata
    (trust, project, workspace, session/wrapper links) is stripped, the compartment is
    the kernel per-store unknown compartment, and ``max_trust`` carries the configured
    cap that normalization applies right after authorship (before events exist).
    """
    adapter_id = cand.adapter_id
    binding = plugin_policy.binding_for(adapter_id, config)
    if binding.is_plugin:
        links = ()
    native = not binding.is_plugin and not is_untrusted_store(adapter_id)
    hint = local_workspace_path(ref.project_hint) if native else None
    turns: list[RawTurn] = []
    session: str | None = None
    cwd: str | None = None
    workspace: str | None = None
    extra_paths: dict[str, None] = {}
    models: Counter[str] = Counter()
    for rec in records:
        text = str(rec.get("text") or "")
        meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else {}
        if binding.is_plugin:
            meta = plugin_policy.strip_assertions(meta)
        if isinstance(meta.get("model"), str) and meta["model"].strip():
            models[meta["model"].strip()[:120]] += 1
        if meta.get("unparseable"):
            continue
        if native and not meta.get("untrusted_export"):
            if not cwd and meta.get("cwd"):
                cwd = next(metadata_workspaces({"cwd": meta["cwd"]}), None)
            if not cwd and not workspace:
                workspace = next(metadata_workspaces(meta), None)
            if not text.strip():
                extra_paths.update(dict.fromkeys(metadata_workspaces(meta)))
        # A visible tool failure is evidence even when the tool printed nothing.
        if not text.strip() and not (
            native and rec.get("author") == AuthorKind.TOOL_RESULT.value
            and not meta.get("hidden") and is_non_success(typed_status(meta))
        ):
            continue
        session = session or next((str(meta[k]) for k in _SESSION_KEYS if meta.get(k)), None)
        transport = _transport_for(adapter_id, rec, meta)
        if native and isinstance(meta.get("cwd"), str) and meta["cwd"]:
            transport["cwd"] = meta["cwd"]
        msg_id = str(meta["uuid"]) if meta.get("uuid") else None
        hosts, secrets = config.privacy.parameterize_hosts, config.privacy.parameterize_secrets
        extra = {**ppers.turn_meta_of(meta, hosts=hosts, secrets=secrets),
                 **status_meta(meta, hosts=hosts, secrets=secrets)}
        locator = str(rec.get("locator"))
        key = None if binding.is_plugin else native_copies.message_key(adapter_id, msg_id, locator)
        if key:  # the hashed provider message identity (see native_copies), never the id
            extra[native_copies.META_KEY] = key
        if extra:
            turn_meta[(conv_id, locator)] = extra
        command = meta.get("command") if isinstance(meta.get("command"), str) else None
        turns.append(RawTurn(
            str(rec.get("role") or "user"), text, locator, transport, rec.get("ts"), msg_id,
            command=command, exit_code=extra.get("exit_code"),
            byte_start=rec.get("byte_start"), byte_end=rec.get("byte_end"), meta=dict(meta),
            kind=raw_kind_of(rec),
        ))
    model = models.most_common(1)[0][0] if models else None
    # A titleless index row isn't a conversation. Its workspace belongs to the
    # index binder alone and must never be lent to an independent prompt log.
    cwd = (cwd or workspace or hint) if turns else None
    # Keep path-only records and a secondary absolute hint available to isolation checks
    # and raw_digest, without fabricating a message for either.
    if hint and hint != cwd:
        extra_paths[hint] = None
    if turns and extra_paths:
        turns[0] = replace(turns[0], transport={
            **turns[0].transport, "extra_workspaces": tuple(extra_paths),
        })
    project = (
        None if binding.is_plugin else _project_hint(adapter_id, ref.project_hint, cwd is not None)
    )
    raw = RawConversation(
        conv_id, snapshot_id, adapter_id, tuple(turns),
        project_id=project,
        privacy_lane=config.privacy.default_lane, provider_session_id=session,
        cwd=cwd, native_id=ref.native_id, snapshot_rank=rank, store_id=cand.store_id,
        harness=adapter_id, model=model, links=tuple(links),
        max_trust=binding.cap.value if binding.cap is not None else None,
    )
    return raw, model


def normalize_chunk(
    chunk: Sequence[RawConversation], config: AitopsyConfig, now: str, result: Any,
    *, injected_hashes: frozenset[str] = frozenset(), normalize_fn: Any = normalize_batch,
    repeated_hashes: frozenset[str] = frozenset(),
    bound: Mapping[str, str | None] | None = None,
) -> NormalizedBatch:
    """Normalize one linked chunk (per-component retry isolates a failing chat).

    ``bound`` (recorded conversation id -> project) keeps recorded identities in their
    project (see :func:`aitopsy.evidence.normalize.normalize_batch`).
    """
    kwargs: dict[str, Any] = {
        "segment_turns": config.sources.segment_turns,
        "hosts": config.privacy.parameterize_hosts, "created_at": now,
    }
    params = inspect.signature(normalize_fn).parameters
    if "secrets" in params:
        kwargs["secrets"] = config.privacy.parameterize_secrets
    if injected_hashes and "injected_hashes" in params:
        kwargs["injected_hashes"] = injected_hashes
    if repeated_hashes and "repeated_hashes" in params:
        kwargs["repeated_hashes"] = repeated_hashes
    if bound and "bound" in params:
        kwargs["bound"] = bound
    try:
        return normalize_fn(chunk, **kwargs)
    except Exception as exc:
        if not ppers.is_isolated_error(exc):
            raise
    merged = NormalizedBatch()
    for comp in inc.linked_components(chunk):
        items = [comp]
        while items:
            grp = items.pop(0)
            try:
                sub = normalize_fn(grp, **kwargs)
                merged.conversations.extend(sub.conversations)
                merged.occurrences.extend(sub.occurrences)
                merged.authorship.update(sub.authorship)
                merged.edges.extend(sub.edges)
                merged.primary.update(getattr(sub, "primary", {}) or {})
            except Exception as gexc:
                if not ppers.is_isolated_error(gexc):
                    raise
                if len(grp) > 1:
                    items = [[r] for r in grp] + items
                else:
                    mark_unparseable(result, grp[0].conv_id, gexc)
    return merged


def antigravity_transcript_map(
    staged: Sequence[tuple[Any, Any, Any, Any, Any, Any, Any]], conv_id_fn: Any,
) -> dict[str, str]:
    """Map ``native_id -> brain_conv_id`` for Antigravity brains holding transcripts."""
    out: dict[str, str] = {}
    for cand, adapter, snap, manifest, _links, _base, _rank in staged:
        if cand.adapter_id != "antigravity" or cand.kind != "brain_dir":
            continue
        has_transcript = {
            rel.split("/", 1)[0]
            for rel, _p in adapter.files(snap)
            if rel.endswith(("/logs/transcript.jsonl", "/logs/transcript_full.jsonl"))
        }
        for ref in manifest.chats:
            if ref.native_id in has_transcript:
                out.setdefault(ref.native_id, conv_id_fn(adapter, cand.adapter_id, ref))
    return out


def superseded_antigravity_target(
    adapter_id: str, store_kind: str, native_id: str, transcript_map: Mapping[str, str]
) -> str | None:
    if adapter_id != "antigravity" or store_kind == "brain_dir":
        return None
    return transcript_map.get(native_id)


def damaged_records(records: Sequence[Mapping[str, Any]]) -> int:
    """Adapter rows flagged ``unparseable`` (malformed lines) in one chat's records."""
    return sum(1 for rec in records
               if isinstance(rec.get("meta"), Mapping) and rec["meta"].get("unparseable"))


__all__ = [
    "SCHEMALESS_RECORD_SCHEMAS",
    "BackstopTracker", "antigravity_transcript_map", "damaged_records", "mark_unparseable",
    "normalize_chunk", "raw_conversation", "raw_kind_of", "status_meta",
    "superseded_antigravity_target",
]
