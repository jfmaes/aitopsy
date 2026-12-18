"""Store selection, closed snapshots, and validated change sets for incremental runs.

:func:`prepare_stores` resolves which stores an incremental run covers, takes exactly
one closed snapshot per selected store, records its full manifest, and asks the
adapter for ``changes(snapshot, cursor)`` against that *same* snapshot. The stored
cursor is reused only while its ``scope_hash`` still matches the current admission
scope; otherwise the store re-baselines (``mode = FULL``, ``bootstrap = True``). The
scope covers everything that decides *eligibility* too: whether private chats may be
extracted (:func:`~aitopsy.pipeline.triage.private_extraction_allowed`, which never
grants delivery) and the restricted-workspace terms (digests only), so switching to an
explicitly private worker or restricting a project re-plans the affected chats.

Explicit selectors fail loudly: an unknown ``--store``/``--harness`` is a
:class:`UsageError` (exit 2), and an explicitly selected store that is locked,
unsupported, unreadable, or incompletely snapshotted is an :class:`AccessError`
(exit 3) — never a silent ``NO_CHANGES``. Without a selector, unusable stores are
reported as ``issues`` and skipped. A store that could not be read completely keeps
its previous snapshot, cursor and membership (nothing is staged for it), so a
transient read failure is never mistaken for deleted chats.

For a built-in adapter the scope also covers the code that decodes its chats (a
digest of the shipped decoder sources), so an upgrade re-baselines instead of silently
keeping digests an older decoder produced. That makes a short path sound: when the new
closed snapshot is byte-for-byte the snapshot the committed cursor was computed from
(content-addressed ids), under the same scope, and every receipt on the board agrees
(:func:`proven_unchanged`), the change set is empty without decoding a single chat.
Any missing or inconsistent proof falls back to the adapter's full ``changes``.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.resources
import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.objects import json_hash
from aitopsy.board.source_cursors import store_cursor
from aitopsy.config import AitopsyConfig
from aitopsy.discovery import ScanReport, scan
from aitopsy.domain.source import (
    ChangeSet,
    ChatManifest,
    Cursor,
    Snapshot,
    SourceAdapter,
    StoreCandidate,
    StoreStatus,
)
from aitopsy.errors import AccessError, AitopsyError, InvariantError, UsageError
from aitopsy.paths import AppPaths
from aitopsy.pipeline import links as plinks
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline.incremental import NORMALIZE_VERSION
from aitopsy.pipeline.ingest import discovery_roots
from aitopsy.policy import POLICY_VERSION
from aitopsy.policy.restricted import matcher_for
from aitopsy.snapshot import SnapshotDamagedError, SnapshotIncompleteError, take_snapshot
from aitopsy.sources._base import CHAT_DIGEST_VERSION, BaseAdapter

_FAILURES = (AitopsyError, OSError, sqlite3.Error, ValueError, KeyError, TypeError)
# Packages whose code decides what a built-in adapter decodes from a snapshot's bytes.
_DECODER_PACKAGES = ("aitopsy.sources", "aitopsy.snapshot", "aitopsy.domain")
# ABI hooks whose replacement (subclass, plugin, test double) voids the short path.
_DECODING_HOOKS = ("manifest", "list_chats", "read_chat", "chat_digest", "changes", "files")


@dataclass(frozen=True, slots=True)
class PreparedStore:
    candidate: StoreCandidate
    adapter: SourceAdapter
    snapshot: Snapshot
    manifest: ChatManifest
    changes: ChangeSet
    base_generation: int
    scope_hash: str
    unreadable_added: tuple[str, ...]
    unreadable_removed: tuple[str, ...]
    mode: str = "DELTA"  # FULL when no in-scope cursor exists (baseline / re-baseline)
    proven_unchanged: bool = False  # empty change set proven without decoding any chat

    @property
    def store_id(self) -> str:
        return self.candidate.store_id

    @property
    def bootstrap(self) -> bool:
        return self.mode == "FULL"

    def counts(self) -> dict[str, int]:
        return {"added": len(self.changes.added), "changed": len(self.changes.changed),
                "removed": len(self.changes.removed),
                "unreadable_changed": len(self.unreadable_added) + len(self.unreadable_removed)}

    def is_noop(self) -> bool:
        return not self.bootstrap and not any(self.counts().values())


@dataclass(slots=True)
class Selection:
    candidates: list[StoreCandidate]
    adapters: Mapping[str, SourceAdapter]
    explicit: bool
    roots: list[str] | None
    exclusions: list[str]
    issues: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # The discovery scan behind this selection: an inspection bound may have skipped
    # stores (its ``discovery_truncated`` issue is in ``issues``), and the scan's filter
    # also governs stores the kernel snapshots itself.
    truncated: bool = False
    report: ScanReport | None = None


def successor_scope(conn: sqlite3.Connection) -> tuple[list[str] | None, list[str]]:
    """Explicit roots/exclusions of the latest applicable plan (for its scheduled successor)."""
    for (raw,) in conn.execute(
        "SELECT plan_json FROM runs WHERE status <> 'ABANDONED' "
        "ORDER BY created_at DESC, run_id DESC"
    ):
        try:
            body = json.loads(raw or "{}")
        except ValueError:
            continue
        if not isinstance(body, dict) or not ("explicit_roots" in body or body.get("roots")):
            continue
        roots = body["explicit_roots"] if "explicit_roots" in body else body.get("roots")
        excl = [str(x) for x in body.get("exclusions") or ()]
        return ([str(r) for r in roots] if roots else None), excl
    return None, []


_MATCHER_FIELDS = ("segments", "grams_", "prefixes", "synthetic", "confidential",
                   "confidential_exact")


def restricted_fingerprint(config: AitopsyConfig) -> str:
    """Digest of the effective restricted-workspace term set (never the terms)."""
    matcher = matcher_for(config)
    parts = [sorted(getattr(matcher, name, ()) or ()) for name in _MATCHER_FIELDS]
    data = json.dumps(parts, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def private_profile_reader(config: AitopsyConfig) -> bool:
    """Whether an ordinary unit would now be rendered for a private worker.

    A configured private backend may be unused. Only the selected reader's
    actual trust changes what it can see inside a mixed conversation.
    """
    from aitopsy.domain.policy import PrivacyLane
    from aitopsy.inference.openai_compat import endpoint_lane

    inf = config.inference
    if inf.mode == "work_pull":
        return inf.worker_lane == PrivacyLane.PRIVATE.value
    if inf.mode in {"cloud", "openai_compat"} and inf.endpoint:
        return endpoint_lane(inf.endpoint, config.privacy) is PrivacyLane.PRIVATE
    return False


@functools.lru_cache(maxsize=1)
def _decoder_sources_digest() -> str | None:
    """SHA-256 over the shipped decoder sources (``None`` when they cannot be read)."""
    digest = hashlib.sha256(CHAT_DIGEST_VERSION.encode("utf-8"))
    for name in _DECODER_PACKAGES:
        # A wheel can be imported directly from a ZIP, where __file__ is a
        # virtual path. Compare the same package resources in both layouts.
        try:
            members = importlib.resources.files(name).iterdir()
            files = sorted((p for p in members if p.name.endswith(".py")), key=lambda p: p.name)
            if not files:
                return None
            for path in files:
                data = path.read_bytes()
                digest.update(f"{name}/{path.name}\0{len(data)}\0".encode())
                digest.update(data)
        except (OSError, ImportError, TypeError):
            return None
    return digest.hexdigest()


def builtin_adapter(candidate: StoreCandidate, adapter: Any) -> bool:
    """The shipped adapter for ``candidate`` with none of its decoding hooks replaced."""
    from aitopsy.sources.registry import BUILTIN_ADAPTERS  # local: registry is lazy

    cls = type(adapter)
    if BUILTIN_ADAPTERS.get(candidate.adapter_id) != f"{cls.__module__}:{cls.__qualname__}":
        return False
    if not isinstance(adapter, BaseAdapter) or any(h in vars(adapter) for h in _DECODING_HOOKS):
        return False
    return all(getattr(cls, h) is getattr(BaseAdapter, h)
               for h in ("manifest", "chat_digest", "changes", "files"))


def decoder_fingerprint(candidate: StoreCandidate, adapter: Any) -> str | None:
    """Digest of the code that decodes a built-in adapter's chats (``None`` otherwise)."""
    return _decoder_sources_digest() if builtin_adapter(candidate, adapter) else None


def scope_hash(candidate: StoreCandidate, adapter: Any, config: AitopsyConfig, *,
               roots: Sequence[str] | None, exclusions: Sequence[str]) -> str:
    """SHA-256 of everything that changes what evidence a cursor's chats would produce."""
    from aitopsy.pipeline.triage import private_extraction_allowed  # local: triage -> ingest

    desc = getattr(adapter, "descriptor", None)
    privacy, sources = config.privacy, config.sources
    payload = {
        "adapter": [candidate.adapter_id, getattr(desc, "abi_version", 1),
                    list(getattr(desc, "supported_schema_versions", ()) or ()),
                    f"{type(adapter).__module__}.{type(adapter).__qualname__}",
                    getattr(adapter, "version", None), candidate.kind,
                    decoder_fingerprint(candidate, adapter)],
        "digests": [CHAT_DIGEST_VERSION, NORMALIZE_VERSION, POLICY_VERSION],
        "admission": {"roots": sorted(roots or ()), "exclusions": sorted(exclusions),
                      "config_roots": sorted(sources.roots), "config_exclude":
                      sorted(sources.exclude), "segment_turns": sources.segment_turns,
                      "web_exports": bool(sources.include_web_exports)},
        "trust": dict(sorted((getattr(sources, "max_trust", None) or {}).items())),
        "privacy": {"default_lane": privacy.default_lane,
                    "personal_lane": privacy.personal_lane,
                    "hosts": bool(privacy.parameterize_hosts),
                    "secrets": bool(privacy.parameterize_secrets),
                    "private_backend": bool(privacy.private_backend),
                    "bucket_floors": dict(sorted(privacy.bucket_floors.items())),
                    "private_extraction": bool(private_extraction_allowed(config)),
                    "profile_reader": private_profile_reader(config),
                    "restricted": restricted_fingerprint(config)},
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def select_stores(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    store_id: str | None, harness: str | None,
    adapters: Mapping[str, SourceAdapter] | None = None,
) -> Selection:
    """Discover stores under the successor scope and apply ``--store``/``--harness``."""
    if adapters is None:
        from aitopsy.sources import discover_all

        adapters = discover_all()
    if harness is not None and harness not in adapters:
        raise UsageError(f"unknown harness {harness!r}",
                         details={"harness": harness, "known": sorted(adapters)})
    roots, exclusions = successor_scope(conn)
    found = discovery_roots(config, [Path(r) for r in roots] if roots else None, exclusions)
    inbox = paths.state_dir / "inbox"
    if inbox.is_dir() and str(inbox) not in found.all_roots():
        found = dataclasses.replace(found, extra_roots=(*found.extra_roots, str(inbox)))
    report = scan(found, adapters.values(), config=config)  # the configured matcher
    cands = plinks.dedupe_candidates(report.candidates, plinks.registered_imports(conn))
    now = utc_now_iso()
    with immediate(conn):
        for cand in cands:
            ppers.upsert_store(conn, cand, now)
    if store_id is not None:
        picked = [c for c in cands if c.store_id == store_id]
        if not picked:
            known = conn.execute("SELECT 1 FROM source_stores WHERE store_id = ?",
                                 (store_id,)).fetchone()
            if known is None:
                raise UsageError(f"unknown store {store_id!r}", details={"store_id": store_id})
            raise AccessError(f"store {store_id} is not discoverable under the current scope",
                              details={"store_id": store_id})
        cands = picked
    if harness is not None:
        cands = [c for c in cands if c.adapter_id == harness]
        if not cands:
            raise UsageError(f"no stores discovered for harness {harness!r}",
                             details={"harness": harness})
    issues = [dataclasses.asdict(i) for i in report.issues]
    return Selection(list(cands), adapters, store_id is not None or harness is not None,
                     roots, exclusions, issues, report.truncated, report)


def _fail(sel: Selection, cand: StoreCandidate, code: str, message: str,
          **extra: Any) -> None:
    if sel.explicit:
        raise AccessError(f"selected store {cand.store_id} {message}",
                          details={"store_id": cand.store_id, "reason": code, **extra})
    sel.issues.append({"store_id": cand.store_id, "adapter_id": cand.adapter_id,
                       "code": code, "message": message[:300], **extra})


def _snapshot_failure(sel: Selection, cand: StoreCandidate, exc: BaseException) -> None:
    """Record (or, for an explicit selection, raise) why a store was not snapshotted."""
    if isinstance(exc, SnapshotIncompleteError):
        details = exc.details
        _fail(sel, cand, "snapshot_incomplete",
              f"could not be read completely ({details.get('unreadable_members', 0)} "
              "unreadable members); its previous snapshot, cursor and chats are kept",
              unreadable_members=int(details.get("unreadable_members") or 0),
              reasons=list(details.get("reasons") or ()))
    elif isinstance(exc, SnapshotDamagedError):
        _fail(sel, cand, "snapshot_damaged",
              "has a damaged snapshot cache that was left untouched; move it aside to retry",
              snapshot_id=exc.details.get("snapshot_id"))
    else:
        _fail(sel, cand, "snapshot_failed", f"could not be snapshotted: {type(exc).__name__}")


def validate_changes(store_id: str, snap: Snapshot, manifest: ChatManifest,
                     changes: ChangeSet) -> None:
    """Reject adapter change sets that are not a disjoint view of this exact snapshot."""
    members = {r.native_id for r in manifest.chats}
    added = [r.native_id for r in changes.added]
    changed = [r.native_id for r in changes.changed]
    problems = []
    if changes.store_id != store_id or manifest.store_id != store_id:
        problems.append("store identity mismatch")
    if changes.next_cursor is None or changes.next_cursor.store_id != store_id:
        problems.append("missing or foreign next cursor")
    if any(r.store_id != store_id or r.snapshot_id != snap.snapshot_id
           for r in (*changes.added, *changes.changed)):
        problems.append("change refs from another store or snapshot")
    if len(set(added)) != len(added) or len(set(changed)) != len(changed):
        problems.append("duplicate native ids in a change set")
    if set(added) & set(changed) or set(changes.removed) & (set(added) | set(changed)):
        problems.append("added/changed/removed sets overlap")
    if not (set(added) | set(changed)) <= members:
        problems.append("changed chats missing from the snapshot manifest")
    if set(changes.removed) & members:
        problems.append("removed chats still present in the snapshot manifest")
    if problems:
        raise InvariantError(f"adapter change set for {store_id} is inconsistent",
                             details={"store_id": store_id, "problems": problems})


def _prior_unreadable(conn: sqlite3.Connection, snapshot_id: str | None) -> set[str]:
    if not snapshot_id:
        return set()
    row = conn.execute("SELECT unreadable_json FROM snapshot_manifests WHERE snapshot_id = ?",
                       (snapshot_id,)).fetchone()
    try:
        return {str(x) for x in json.loads(row[0] or "[]")} if row else set()
    except ValueError:
        return set()


def _receipts_agree(conn: sqlite3.Connection, store_id: str, row: Any) -> bool:
    """The cursor is exactly what its one committing, completed run published.

    Nothing may be staged for the store (an in-flight reservation owns it), and the
    newest COMMITTED receipt must be the one that moved the cursor to its current
    generation, from a COMPLETED run, with the same snapshot, scope and value.
    """
    value, generation, scope, snapshot_id = row[0], row[2], row[3], row[4]
    if not isinstance(generation, int) or generation < 1:
        return False
    receipts = conn.execute(
        "SELECT d.phase, d.base_generation, d.snapshot_id, d.scope_hash, d.next_value, "
        "r.status FROM run_store_deltas d LEFT JOIN runs r ON r.run_id = d.run_id "
        "WHERE d.store_id = ?", (store_id,),
    ).fetchall()
    if any(r[0] == "STAGED" for r in receipts):
        return False
    committed = [r for r in receipts if r[0] == "COMMITTED"]
    if not committed or max(int(r[1]) for r in committed) != generation - 1:
        return False
    last = [r for r in committed if int(r[1]) == generation - 1]
    return len(last) == 1 and tuple(last[0])[2:] == (snapshot_id, scope, value, "COMPLETED")


def _manifest_recorded(conn: sqlite3.Connection, cand: StoreCandidate, snap: Snapshot,
                       manifest: ChatManifest) -> bool:
    """The board recorded this very snapshot and this very chat listing for the store."""
    row = conn.execute(
        "SELECT s.store_id, s.method, s.digest, m.adapter_id, m.chat_count, "
        "m.unreadable_json, m.manifest_hash FROM snapshots s JOIN snapshot_manifests m "
        "ON m.snapshot_id = s.snapshot_id WHERE s.snapshot_id = ?", (snap.snapshot_id,),
    ).fetchone()
    if row is None:
        return False
    try:
        unreadable = json.loads(row[5] or "[]")
    except ValueError:
        return False
    listing = [[r.native_id, r.locator] for r in manifest.chats]
    return (tuple(row)[:5] == (cand.store_id, snap.method.value, snap.digest, cand.adapter_id,
                               len(manifest.chats))
            and unreadable == list(manifest.unreadable) and row[6] == json_hash(listing))


def proven_unchanged(conn: sqlite3.Connection, cand: StoreCandidate, adapter: Any,
                     snap: Snapshot, manifest: ChatManifest, row: Any,
                     scope: str) -> ChangeSet | None:
    """An empty change set, proven without decoding a chat (``None``: no proof).

    Holds only for a built-in adapter whose committed in-scope cursor was computed from
    this very closed snapshot (content-addressed id), whose cursor lists exactly this
    manifest's chats, and whose board receipts agree (:func:`_receipts_agree`,
    :func:`_manifest_recorded`). The decoder is pinned by the scope (see
    :func:`decoder_fingerprint`), so identical bytes yield identical digests.
    """
    if row is None or row[0] is None or row[3] != scope or row[4] != snap.snapshot_id:
        return None
    if decoder_fingerprint(cand, adapter) is None:
        return None
    digests = BaseAdapter.cursor_digests(Cursor(cand.store_id, str(row[0]), ""))
    natives = [r.native_id for r in manifest.chats]
    if digests is None or len(digests) != len(natives) or set(digests) != set(natives):
        return None
    if not _receipts_agree(conn, cand.store_id, row):
        return None
    if not _manifest_recorded(conn, cand, snap, manifest):
        return None
    return ChangeSet(cand.store_id, (), (), (), Cursor(cand.store_id, str(row[0]), utc_now_iso()))


def prepare_one(conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig,
                sel: Selection, cand: StoreCandidate) -> PreparedStore | None:
    if cand.status is not StoreStatus.READY:
        _fail(sel, cand, f"store_{cand.status.value.lower()}", f"is {cand.status.value}")
        return None
    adapter = sel.adapters[cand.adapter_id]
    members = sel.report.member_filter(cand.path) if sel.report is not None else None
    try:
        spec = adapter.snapshot_spec(cand, str(paths.snapshots_dir))
        take = getattr(adapter, "take_snapshot", None)
        snap = take(spec) if callable(take) else take_snapshot(spec, path_filter=members)
        manifest = adapter.manifest(snap)
    except _FAILURES as exc:
        _snapshot_failure(sel, cand, exc)
        return None
    if snap.quick_check_ok is False:
        _fail(sel, cand, "snapshot_incomplete", "produced an incomplete snapshot")
        return None
    row = store_cursor(conn, cand.store_id)
    scope = scope_hash(cand, adapter, config, roots=sel.roots, exclusions=sel.exclusions)
    valid = row is not None and row[0] is not None and row[3] == scope
    cursor = Cursor(cand.store_id, str(row[0]), str(row[1] or "")) if valid and row else None
    try:
        proof = (proven_unchanged(conn, cand, adapter, snap, manifest, row, scope)
                 if cursor is not None else None)
        changes = proof if proof is not None else adapter.changes(snap, cursor)
    except _FAILURES as exc:
        _fail(sel, cand, "changes_failed", f"could not compute changes: {type(exc).__name__}")
        return None
    validate_changes(cand.store_id, snap, manifest, changes)
    prior = _prior_unreadable(conn, str(row[4]) if valid and row and row[4] else None)
    now = set(map(str, manifest.unreadable))
    return PreparedStore(
        cand, adapter, snap, manifest, changes, int(row[2]) if row else 0, scope,
        tuple(sorted(now - prior)), tuple(sorted(prior - now)),
        "DELTA" if cursor is not None else "FULL", proof is not None,
    )


def prepare_stores(
    conn: sqlite3.Connection, paths: AppPaths, config: AitopsyConfig, *,
    store_id: str | None, harness: str | None,
    adapters: Mapping[str, SourceAdapter] | None = None, selection: Selection | None = None,
) -> list[PreparedStore]:
    """One closed snapshot + validated change set per selected store (see module doc)."""
    paths.ensure()
    sel = selection or select_stores(conn, paths, config, store_id=store_id, harness=harness,
                                     adapters=adapters)
    out = [p for c in sel.candidates if (p := prepare_one(conn, paths, config, sel, c))]
    return out


__all__ = [
    "PreparedStore",
    "Selection",
    "builtin_adapter",
    "decoder_fingerprint",
    "prepare_one",
    "prepare_stores",
    "proven_unchanged",
    "restricted_fingerprint",
    "scope_hash",
    "select_stores",
    "successor_scope",
    "validate_changes",
]
