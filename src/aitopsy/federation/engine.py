"""``federate-specs`` engine: gate -> render -> airlock -> route -> sync -> ``canonical_docs``.

Federation is deliberately board-independent: it never writes ``artifacts``,
``decision_records`` or ``sink_outbox`` (so ``verify`` and ``replay --verify`` are
untouched); its only state is the ``canonical_docs`` manifest (migrations ``008``/``011``).

Per document:

1. **gate + render** (:mod:`.sources`, :mod:`.render`): restricted workspaces are refused
   before any read; committed blobs only; provenance lines under the H1 and every H2.
   A document read from a checkout carries that checkout's exact project compartment.
2. **airlock**: the lane is the strictest of the source lane (default
   ``privacy.default_lane``) and the bucket floor -- a ``lane = "private"`` source can only
   ever reach a private-capable destination. Content is scrubbed (``sanitize``) for that
   lane, any remaining line naming a confidential term is dropped, and a non-empty
   ``residual_findings`` scan blocks the document.
3. **aliases**: only curated manifest aliases, normalized, at most 8 per document and 2
   documents per alias (manifest order wins), never generic, never confidential.
4. **route + sync**: the matching ``[[sink.routes]]`` route -- or, with no routes, the sole
   default ``[sink]`` -- must be a sink that offers ``upsert_canonical`` (the built-in
   Markdown vault and SQLite knowledge base always do).
   ``source_key = aitopsy/canonical/<doc_key>:g<gen>``. Changed content upserts *in place*
   (same key, new version). Each write's idempotency key names the revision it replaces
   (``sha256(source_key:payload_hash[:previous_version])``): a retry of an unconfirmed
   write reuses it, while returning to earlier content (A -> B -> A) never reuses a key
   whose cached answer is a superseded version. Until the destination confirms the new
   version, the row is ``PENDING``, so an interrupted update can never read as
   ``unchanged``. The synced copy's **owner** is recorded (route id, sink kind,
   resolved local store path or remote address fingerprint): a re-route or a repointed
   local route first purges the copy at that exact owner and bumps the generation (a
   purged key is tombstoned remotely); a remote owner whose address changed, a removed
   route, or a pre-``011`` row whose space names several physical stores is refused
   (``purge_unroutable``) instead of guessed. ``purge_missing`` purges documents that left
   the manifest through the same owner rule. User-edited local copies are never removed.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.config import AitopsyConfig, SinkConfig, SinkRouteConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError
from aitopsy.federation.manifest import MAX_ALIASES_PER_DOC, MAX_DOCS_PER_ALIAS, Manifest
from aitopsy.federation.render import RenderedDoc, inactive_projects, parse_registry, render
from aitopsy.federation.sources import Gate, collect, registry_content
from aitopsy.inference.http_guard import is_loopback
from aitopsy.paths import AppPaths
from aitopsy.pipeline import delivery
from aitopsy.policy.pii import residual_findings, sanitize
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.policy.taint import lane_of
from aitopsy.sinks.canonical import (
    LOCAL_KINDS,
    canonical_sink,
    destination_fingerprint,
    local_destination,
    local_key,
    sink_family,
)
from aitopsy.sinks.markdown_vault import MarkdownVaultSink
from aitopsy.sinks.private_delivery import private_capable
from aitopsy.sinks.registry import build_sink
from aitopsy.sinks.sqlite_kb import SqliteKbSink

ORIGIN_TYPE = "canonical_doc"
GENERIC_ALIASES = frozenset({
    "readme", "agents", "agents.md", "claude.md", "brief", "docs", "documentation", "overview",
    "introduction", "intro", "setup", "install", "installation", "usage", "license", "notes",
    "changelog", "todo", "index", "home", "about", "summary", "project", "projects", "status",
})


@dataclass(slots=True)
class Prepared:
    doc: RenderedDoc
    lane: PrivacyLane
    title: str
    content: str
    metadata: dict[str, Any]
    payload_hash: str


def normalize_alias(alias: str) -> str:
    return " ".join(str(alias).strip().lower().split())


def apply_alias_policy(docs: list[RenderedDoc], matcher: RestrictedMatcher) -> list[str]:
    """Cap and validate curated aliases in place; return the warnings."""
    warnings: list[str] = []
    owners: dict[str, list[str]] = {}
    for doc in docs:
        kept: list[str] = []
        for raw in doc.aliases:
            alias = normalize_alias(raw)
            if not 2 <= len(alias) <= 80 or alias in GENERIC_ALIASES:
                warnings.append(f"{doc.doc_key}: alias dropped (generic or malformed)")
                continue
            if matcher.confidential_hit(alias):
                warnings.append(f"{doc.doc_key}: alias dropped (confidential term)")
                continue
            if len(owners.get(alias, [])) >= MAX_DOCS_PER_ALIAS:
                warnings.append(f"{doc.doc_key}: alias already used by "
                                f"{MAX_DOCS_PER_ALIAS} documents")
                continue
            if alias in kept:
                continue
            if len(kept) >= MAX_ALIASES_PER_DOC:
                warnings.append(f"{doc.doc_key}: more than {MAX_ALIASES_PER_DOC} aliases")
                break
            kept.append(alias)
            owners.setdefault(alias, []).append(doc.doc_key)
        doc.aliases = tuple(kept)
    return warnings


def _strip_confidential(text: str, matcher: RestrictedMatcher) -> tuple[str, int]:
    kept, dropped = [], 0
    for line in text.splitlines():
        if matcher.confidential_hit(line):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept) + ("\n" if text.endswith("\n") else ""), dropped


def prepare(doc: RenderedDoc, config: AitopsyConfig, matcher: RestrictedMatcher) -> Prepared:
    """Lane, scrub, confidential strip and residual scan (raises ``PolicyBlockedError``)."""
    base = lane_of(doc.spec.lane or config.privacy.default_lane)
    lane = delivery.effective_lane(config, lanes=[base], bucket=doc.bucket)
    san_kw, res_kw = delivery.scrub_kwargs(config, lane)
    content, dropped = _strip_confidential(sanitize(doc.content, **san_kw).text, matcher)
    title = sanitize(doc.title, **san_kw).text
    if matcher.confidential_hit(title):
        raise PolicyBlockedError("canonical title names a confidential term",
                                 details={"rule": "federation.confidential_title"})
    src = doc.source
    metadata = {
        **{k: v for k, v in doc.spec.metadata.items() if k not in ("aliases", "entity_keys",
                                                                   "primary_ids")},
        **doc.metadata,
        "source_type": ORIGIN_TYPE, "doc_key": doc.doc_key, "repo": src.repo_slug,
        "path": src.rel_path, "commit": src.git_commit, "date": src.date,
        "blob_hash": src.blob_hash, "bucket": doc.bucket, "lane": lane.value,
        "tags": [f"source_type:{ORIGIN_TYPE}", f"repo:{src.repo_slug}",
                 *([f"date:{src.date}"] if src.date else [])],
    }
    if src.project_key:
        metadata["project_key"] = src.project_key  # exact compartment of the checkout
    if doc.aliases:
        metadata["aliases"] = list(doc.aliases)
    meta_json = json.dumps(metadata, sort_keys=True, default=str)
    if matcher.confidential_hit(meta_json):
        raise PolicyBlockedError("canonical metadata names a confidential term",
                                 details={"rule": "federation.confidential_metadata"})
    for sample in (title, content, meta_json):
        leaks = residual_findings(sample, **res_kw)
        if leaks:
            raise PolicyBlockedError(
                "canonical document still carries unredacted findings",
                details={"rule": "federation.residual", "kinds": sorted({f.kind for f in leaks})},
            )
    payload_hash = hashlib.sha256(
        json.dumps([title, content, metadata], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    doc.redactions += dropped
    return Prepared(doc, lane, title, content, metadata, payload_hash)


@dataclass(slots=True)
class Target:
    """One configured destination (a route, or the default ``[sink]`` with no route id)."""

    route_id: str | None
    kind: str
    destination: str | None
    options: dict[str, Any]
    lanes: list[str] | None
    space: str
    fingerprint: str
    local_path: str | None

    def private_ok(self) -> bool:
        if private_capable(self.kind, self.destination, dict(self.options), self.lanes):
            return True
        return self.route_id is not None and is_loopback(str(self.destination or ""))


class _Targets:
    """Configured destinations by route id, built lazily (sink + policy route)."""

    def __init__(self, config: AitopsyConfig, paths: AppPaths) -> None:
        self.config, self.paths = config, paths
        self.built: dict[str | None, Any] = {}

    def _make(self, cfg: SinkRouteConfig | SinkConfig, route_id: str | None) -> Target:
        options = dict(cfg.options)
        space = str(options.get("space") or route_id or "default")
        return Target(
            route_id, cfg.kind, cfg.destination, options,
            list(cfg.lanes) if isinstance(cfg, SinkRouteConfig) else None, space,
            destination_fingerprint(cfg.kind, cfg.destination, options, self.paths),
            local_destination(cfg.kind, cfg.destination, self.paths),
        )

    def for_route(self, route_id: str | None) -> Target | None:
        if route_id is None:
            return self._make(self.config.sink, None)
        cfg = next((r for r in self.config.sink_routes if r.route_id == route_id), None)
        return None if cfg is None else self._make(cfg, route_id)

    def with_space(self, space: str) -> list[Target]:
        """Every configured destination named by ``space`` (legacy owner resolution)."""
        found = [self._make(c, c.route_id) for c in self.config.sink_routes]
        if not self.config.sink_routes:
            found.append(self._make(self.config.sink, None))
        return [t for t in found if t.space == space]

    def route(self, target: Target) -> Any:
        if target.route_id not in self.built:
            from aitopsy.sinks.routing import build_route, route_from_sink

            if target.route_id is None:
                sink = build_sink(self.config.sink, self.paths, self.config)
                self.built[None] = route_from_sink(sink, self.config.privacy)
            else:
                cfg = next(r for r in self.config.sink_routes if r.route_id == target.route_id)
                self.built[target.route_id] = build_route(cfg, self.config, self.paths)
        return self.built[target.route_id]

    def backend(self, target: Target) -> Any:
        return canonical_sink(self.route(target).sink)

    def recorded_local(self, row: sqlite3.Row) -> Any:
        """The local store a copy was written to, opened by its recorded path only."""
        kind, path = _col(row, "sink_kind"), _col(row, "destination")
        if not kind or not path or kind not in LOCAL_KINDS:
            return None
        if destination_fingerprint(str(kind), str(path), {}, self.paths) != _col(
            row, "destination_fp"
        ):
            return None  # the record does not describe one consistent local store
        if not Path(str(path)).exists():
            return False  # the whole store is gone: nothing left to purge there
        return canonical_sink(build_sink(SinkConfig(kind=str(kind), destination=str(path)),
                                         self.paths, self.config))

    @staticmethod
    def holds(target: Target, source_key: str) -> bool | None:
        """Strictly read-only presence probe of a local copy (safe in ``--dry-run``).

        ``None`` when the store cannot be probed (a remote store, or an unreadable file).
        """
        if target.local_path is None:
            return None
        path = Path(target.local_path)
        if not path.exists():
            return False
        key = local_key(source_key)
        if sink_family(target.kind) == "sqlite":
            store = SqliteKbSink(path, readonly=True)
            try:
                return store.lookup(key) is not None
            except AitopsyError:
                return None
            finally:
                store.close()
        return MarkdownVaultSink(path).lookup(key) is not None


def _col(row: sqlite3.Row | None, name: str) -> Any:
    return row[name] if row is not None and name in row.keys() else None  # noqa: SIM118


def _owner(row: sqlite3.Row | None) -> tuple[str | None, str] | None:
    """``(route_id, destination_fp)`` recorded for a synced copy (``None``: legacy)."""
    fp = _col(row, "destination_fp")
    return None if not fp else (_col(row, "route_id"), str(fp))


def _legacy_owner(row: sqlite3.Row, targets: _Targets) -> Target | str:
    """The single physical store a pre-``011`` row's space can name, else a refusal."""
    unique: dict[str, Target] = {}
    for target in targets.with_space(str(row["space"])):
        unique.setdefault(target.fingerprint, target)
    if len(unique) == 1:
        return next(iter(unique.values()))
    if not unique:
        return "owner_missing"
    probes = {fp: targets.holds(t, str(row["source_key"])) for fp, t in unique.items()}
    holders = [unique[fp] for fp, held in probes.items() if held]
    if len(holders) == 1 and None not in probes.values():
        return holders[0]  # verified by a read-only probe, never by guesswork
    return "legacy_ambiguous"


def _purge_copy(row: sqlite3.Row, targets: _Targets) -> str:
    """Remove one synced copy at its exact owner: ``purged`` or a refusal reason.

    Raises when the owner refuses (for example a user-edited local copy).
    """
    doc_id = str(row["remote_doc_id"] or "")
    if not doc_id:
        return "no_remote_id"
    owner = _owner(row)
    if owner is None:
        target = _legacy_owner(row, targets)
        if isinstance(target, str):
            return target
        backend = targets.backend(target)
    else:
        target = targets.for_route(owner[0])
        if target is not None and target.fingerprint == owner[1]:
            backend = targets.backend(target)
        else:
            backend = targets.recorded_local(row)
            if backend is False:
                return "purged"
            if backend is None:  # a remote owner moved, or its route is gone
                return "destination_changed" if target is not None else "owner_missing"
    if backend is None:
        return "unsupported_sink"
    backend.purge_document(doc_id)
    return "purged"


def _row(conn: sqlite3.Connection, doc_key: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM canonical_docs WHERE doc_key = ?", (doc_key,)).fetchone()


def _has_owner_columns(conn: sqlite3.Connection) -> bool:
    return any(r[1] == "destination_fp" for r in conn.execute("PRAGMA table_info(canonical_docs)"))


def _save(conn: sqlite3.Connection, prep: Prepared, *, space: str, gen: int, source_key: str,
          remote: dict[str, Any] | None, status: str, target: Target) -> None:
    src = prep.doc.source
    base = (prep.doc.doc_key, src.repo_slug, src.rel_path, src.git_commit, src.blob_hash,
            prep.payload_hash, ORIGIN_TYPE, source_key, space, prep.lane.value, gen,
            (remote or {}).get("document_id"), (remote or {}).get("version_id"), status,
            utc_now_iso())
    cols = ("doc_key, repo_slug, rel_path, git_commit, blob_hash, payload_hash, origin_type, "
            "source_key, space, lane, generation, remote_doc_id, remote_version_id, status, "
            "updated_at")
    update = ("repo_slug = excluded.repo_slug, rel_path = excluded.rel_path, "
              "git_commit = excluded.git_commit, blob_hash = excluded.blob_hash, "
              "payload_hash = excluded.payload_hash, source_key = excluded.source_key, "
              "space = excluded.space, lane = excluded.lane, generation = excluded.generation, "
              "remote_doc_id = excluded.remote_doc_id, "
              "remote_version_id = excluded.remote_version_id, status = excluded.status, "
              "updated_at = excluded.updated_at")
    values: tuple[Any, ...] = base
    if _has_owner_columns(conn):
        content = (remote or {}).get("content_hash")
        cols += (", project_key, workspace, route_id, sink_kind, destination, destination_fp, "
                 "content_hash")
        update += (", project_key = excluded.project_key, workspace = excluded.workspace, "
                   "route_id = excluded.route_id, sink_kind = excluded.sink_kind, "
                   "destination = excluded.destination, "
                   "destination_fp = excluded.destination_fp, "
                   "content_hash = excluded.content_hash")
        values = (*base, src.project_key, src.workspace, target.route_id, target.kind,
                  target.local_path, target.fingerprint,
                  content if isinstance(content, str) and len(content) == 64 else None)
    marks = ",".join("?" * len(values))
    with immediate(conn):
        conn.execute(f"INSERT INTO canonical_docs ({cols}) VALUES ({marks}) "
                     f"ON CONFLICT (doc_key) DO UPDATE SET {update}", values)


def _released(conn: sqlite3.Connection, doc_key: str, gen: int) -> None:
    """The old copy is gone and the new one is not written yet: never claim SYNCED."""
    with immediate(conn):
        conn.execute("UPDATE canonical_docs SET status = 'PENDING', generation = ?, "
                     "updated_at = ? WHERE doc_key = ?", (gen, utc_now_iso(), doc_key))


def _in_flight(conn: sqlite3.Connection, doc_key: str) -> None:
    """An in-place update is about to be sent: the recorded copy may stop being current.

    Owner, document and previous version stay recorded (a retry derives the same
    idempotency key, and ``purge_missing`` can still remove the copy); only the claim
    that the recorded revision is the synced one is withdrawn until the write succeeds.
    """
    with immediate(conn):
        conn.execute("UPDATE canonical_docs SET status = 'PENDING', updated_at = ? "
                     "WHERE doc_key = ? AND status = 'SYNCED'", (utc_now_iso(), doc_key))


def _updating_in_place(row: sqlite3.Row) -> bool:
    """A ``PENDING`` row whose recorded copy is still live at its recorded owner.

    :func:`_released` bumps ``generation`` after purging the old copy, so its row no
    longer matches the recorded ``source_key``; an interrupted in-place update keeps them
    in step (and its document can still be purged).
    """
    return bool(row["remote_doc_id"]) and row["source_key"] == (
        f"aitopsy/canonical/{row['doc_key']}:g{int(row['generation'])}")


def revision_key(source_key: str, payload_hash: str, previous_version: str | None) -> str:
    """Idempotency key of one revision write, stable across retries of that write.

    It names the version it replaces, so a retry coalesces (same row, same key) while a
    return to earlier content gets a new key: a destination that answers a reused key
    from its cache can never hand back a superseded version as the current one. A first
    write (no previous version) keeps the original ``sha256(source_key:payload_hash)``.
    """
    material = f"{source_key}:{payload_hash}"
    if previous_version:
        material += f":{previous_version}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _sync_one(conn: sqlite3.Connection, prep: Prepared, targets: _Targets,
              config: AitopsyConfig, *, dry_run: bool) -> dict[str, Any]:
    from aitopsy.sinks.routing import check_route

    doc = prep.doc
    entry: dict[str, Any] = {"doc_key": doc.doc_key, "bucket": doc.bucket,
                             "lane": prep.lane.value, "aliases": list(doc.aliases),
                             "redactions": doc.redactions}
    envelope = {"lane": prep.lane.value, "bucket": doc.bucket,
                "project_key": doc.source.project_key or doc.source.repo_slug,
                "title": prep.title, "body": prep.content}
    dest = delivery.resolve_destination(config, prep.lane, doc.bucket, envelope)
    target = targets.for_route(dest[1]) if dest is not None else None
    if target is None:
        return {**entry, "status": "held_unrouted"}
    entry.update(route_id=target.route_id, space=target.space)
    if prep.lane is PrivacyLane.PRIVATE and not target.private_ok():
        return {**entry, "status": "blocked", "reason": "private_requires_loopback"}
    row = _row(conn, doc.doc_key)
    gen = int(row["generation"]) if row is not None else 0
    synced = row is not None and row["status"] == "SYNCED"
    owner = _owner(row) if synced else None
    if synced and owner is None:
        legacy = _legacy_owner(row, targets) if row["space"] == target.space else None
        if isinstance(legacy, str):
            return {**entry, "status": "purge_unroutable", "reason": legacy}
        moved = legacy is None or legacy.fingerprint != target.fingerprint
    else:
        moved = synced and owner != (target.route_id, target.fingerprint)
    if moved:
        gen += 1  # the old key gets purged at its owner, and a purged key is tombstoned
    source_key = f"aitopsy/canonical/{doc.doc_key}:g{gen}"
    if (synced and not moved and owner is not None and row["payload_hash"] == prep.payload_hash
            and row["source_key"] == source_key
            and _col(row, "project_key") == doc.source.project_key):
        return {**entry, "status": "unchanged", "source_key": source_key}
    if dry_run:
        return {**entry, "status": f"would_{'reroute' if moved else 'upsert'}",
                "source_key": source_key}
    route = targets.route(target)
    try:
        check_route(route, envelope, scan=True)  # lane lattice, compartments, cloud airlock
    except PolicyBlockedError as exc:
        return {**entry, "status": "blocked", "reason": str(exc.details.get("rule") or exc)}
    backend = canonical_sink(route.sink)
    if backend is None:
        return {**entry, "status": "unsupported_sink"}
    if moved:
        outcome = _purge_copy(row, targets)
        if outcome != "purged":
            return {**entry, "status": "purge_unroutable", "reason": outcome}
        _released(conn, doc.doc_key, gen)
    elif row is not None:
        _in_flight(conn, doc.doc_key)
    remote = backend.upsert_canonical(
        source_key=source_key, title=prep.title, content_text=prep.content,
        metadata=prep.metadata,
        idempotency_key=revision_key(source_key, prep.payload_hash,
                                     _col(row, "remote_version_id")),
        version_tag=f"{(doc.source.git_commit or 'file')[:12]}-{prep.payload_hash[:12]}",
    )
    _save(conn, prep, space=target.space, gen=gen, source_key=source_key, remote=remote,
          status="SYNCED", target=target)
    action = "re-routed" if moved else ("updated" if row is not None else "created")
    return {**entry, "status": action, "source_key": source_key,
            "remote_doc_id": remote.get("document_id")}


def _purge_missing(conn: sqlite3.Connection, keep: set[str], targets: _Targets, *,
                   dry_run: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in conn.execute(
        "SELECT * FROM canonical_docs WHERE status IN ('SYNCED', 'PENDING') ORDER BY doc_key"
    ).fetchall():
        if row["doc_key"] in keep or (row["status"] == "PENDING"
                                      and not _updating_in_place(row)):
            continue
        entry = {"doc_key": row["doc_key"], "space": row["space"]}
        if dry_run:
            out.append({**entry, "status": "would_purge"})
            continue
        try:
            outcome = _purge_copy(row, targets)
        except (AitopsyError, OSError) as exc:
            out.append({**entry, "status": "failed", "reason": type(exc).__name__})
            continue
        if outcome != "purged":
            out.append({**entry, "status": "purge_unroutable", "reason": outcome})
            continue
        with immediate(conn):
            conn.execute("UPDATE canonical_docs SET status = 'PURGED', generation = generation + 1,"
                         " updated_at = ? WHERE doc_key = ?", (utc_now_iso(), row["doc_key"]))
        out.append({**entry, "status": "purged"})
    return out


def federate(
    conn: sqlite3.Connection | None,
    paths: AppPaths,
    config: AitopsyConfig,
    manifest: Manifest,
    *,
    only: list[str] | None = None,
    dry_run: bool = False,
    purge_missing: bool = False,
) -> dict[str, Any]:
    """Federate every manifest document; see the module docstring."""
    if conn is None and not dry_run:
        raise ValueError("a board connection is required unless dry_run")
    matcher = RestrictedMatcher.with_terms((*config.privacy.restricted_terms,
                                            *manifest.restricted_terms))
    inactive: set[str] = set()
    errors: list[dict[str, str]] = []
    if manifest.registry is not None and any(s.discover for s in manifest.sources):
        try:
            reg = parse_registry(registry_content(manifest, Gate(manifest, matcher)), matcher)
        except (ValueError, OSError):
            # A missing status filter must not silently admit archived projects.
            return {"dry_run": dry_run, "manifest": str(manifest.path), "documents": [],
                    "skipped": [], "purged": [], "alias_warnings": [], "counts": {},
                    "render_errors": [{"doc_key": "registry", "reason": "unavailable or excluded"}],
                    "ok": False}
        statuses = next((s.skip_registry_status for s in manifest.sources if s.discover), ())
        inactive = inactive_projects(reg, statuses)
    collected = collect(manifest, matcher, inactive_projects=inactive)
    rendered: list[RenderedDoc] = []
    for source in collected.docs:
        try:
            rendered.extend(render(source, matcher))
        except (ValueError, UnicodeDecodeError) as exc:
            errors.append({"doc_key": source.doc_key, "reason": f"render: {exc}"[:200]})
    if only:
        wanted = set(only)
        rendered = [d for d in rendered if d.doc_key in wanted]
    warnings = apply_alias_policy(rendered, matcher)
    routes = _Targets(config, paths)
    results: list[dict[str, Any]] = []
    for doc in rendered:
        try:
            prep = prepare(doc, config, matcher)
        except PolicyBlockedError as exc:
            results.append({"doc_key": doc.doc_key, "status": "blocked",
                            "reason": str(exc.details.get("rule") or exc.message)})
            continue
        try:
            results.append(_sync_one(conn, prep, routes, config, dry_run=dry_run)
                           if conn is not None else
                           {"doc_key": doc.doc_key, "status": "planned",
                            "lane": prep.lane.value, "bucket": doc.bucket})
        except (AitopsyError, OSError) as exc:
            results.append({"doc_key": doc.doc_key, "status": "failed",
                            "reason": f"{type(exc).__name__}: {exc}"[:240]})
    # Missing inputs and bad renders are not evidence of intentional removal.
    # Fail closed on partial discovery, a bad destination or a completely empty import.
    uncertain = any(r["reason"] not in ("excluded", "registry_inactive")
                    and not r["reason"].startswith("restricted") for r in collected.skipped)
    failed = any(r["status"] in {"failed", "blocked", "unsupported_sink", "held_unrouted",
                                "purge_unroutable"} for r in results)
    purge_requested = bool(purge_missing and conn is not None and not only)
    safe = bool(rendered) and not (uncertain or failed or errors)
    purged = (_purge_missing(conn, {d.doc_key for d in rendered}, routes, dry_run=dry_run)
              if purge_requested and safe else [])
    counts = Counter(r["status"] for r in [*results, *purged])
    return {
        "dry_run": dry_run, "manifest": str(manifest.path), "documents": results,
        "purged": purged, "purge_held": purge_requested and not safe,
        "skipped": collected.skipped, "render_errors": errors,
        "alias_warnings": warnings, "counts": dict(sorted(counts.items())),
        "ok": not errors and (not purge_requested or safe) and not any(counts[s] for s in (
            "failed", "blocked", "unsupported_sink", "held_unrouted", "purge_unroutable")),
    }


__all__ = ["GENERIC_ALIASES", "ORIGIN_TYPE", "apply_alias_policy", "federate",
           "normalize_alias", "prepare"]
