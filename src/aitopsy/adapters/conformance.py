"""``aitopsy adapter verify ID|source:ID|sink:ID``: ABI v1 conformance on fixtures.

Only the requested implementation is loaded (a built-in by its static target, or the
one named entry point); external plugins run under the kernel cap from
``[sources.max_trust]`` (default ``UNTRUSTED_TOOL_OR_WEB``), reported alongside.

Sources run against a *private copy* of ``--fixture DIR``: discovery stays inside the
private root and is repeatable, fingerprints are stable, the closed snapshot is
invariant when the private copy is mutated afterwards, a second ``changes()`` from the
returned cursor is empty, native ids are unique, record ``seq`` strictly increases,
and decoded spans/locators are deterministic. Sinks run a double upsert, lookup,
verify, and double retract on an isolated fixture; network sinks without a fixture
transport exit 3 (``fixture_transport_required``). Failures exit 4 with the report in
``error.details``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from importlib.metadata import EntryPoint, entry_points
from itertools import pairwise
from pathlib import Path
from typing import Any

from aitopsy.adapters.catalog import SINK_GROUP, SOURCE_GROUP
from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.deployment import SINK_KINDS
from aitopsy.domain.backend import KnowledgeSink, ReceiptStatus
from aitopsy.domain.policy import TrustTier
from aitopsy.domain.source import DiscoveryRoots, SourceAdapter
from aitopsy.errors import MissingDependencyError, UsageError, VerificationError
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import BUILTIN_SINKS, build_sink
from aitopsy.sources import registry

NETWORK_SINKS = frozenset({"ragflow", *SINK_KINDS, "llamaindex", "qdrant", "pgvector",
                           "external_http", "external_exec"})
DEFAULT_CAP = TrustTier.UNTRUSTED_TOOL_OR_WEB
_KEY = "c0" * 32


class FixtureTransportRequired(MissingDependencyError):
    code = "fixture_transport_required"


def _eps(group: str, given: Iterable[EntryPoint] | None) -> list[EntryPoint]:
    return sorted(given if given is not None else entry_points(group=group),
                  key=lambda e: e.name)


def resolve_target(
    target: str, *, source_eps: Iterable[EntryPoint] | None = None,
    sink_eps: Iterable[EntryPoint] | None = None,
) -> tuple[str, str, EntryPoint | None]:
    """``(kind, id, entry_point|None)``; unknown or ambiguous targets raise ``UsageError``."""
    kind, _, ident = target.partition(":") if ":" in target else ("", "", target)
    if kind not in ("", "source", "sink") or not ident:
        raise UsageError("target must be ID, source:ID, or sink:ID")
    found: list[tuple[str, str, EntryPoint | None]] = []
    if kind in ("", "source"):
        eps = [ep for ep in _eps(SOURCE_GROUP, source_eps) if ep.name == ident]
        if ident in registry.BUILTIN_ADAPTERS:
            found.append(("source", ident, None))
        found.extend(("source", ident, ep) for ep in eps)
    if kind in ("", "sink"):
        eps = [ep for ep in _eps(SINK_GROUP, sink_eps) if ep.name == ident]
        if ident in BUILTIN_SINKS:
            found.append(("sink", ident, None))
        found.extend(("sink", ident, ep) for ep in eps)
    if not found:
        raise UsageError("unknown adapter", details={"target": target})
    if len(found) > 1:
        raise UsageError("ambiguous adapter; prefix it with source: or sink:",
                         details={"target": target, "kinds": sorted({f[0] for f in found})})
    return found[0]


class _Checks:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failures: list[dict[str, str]] = []

    def check(self, name: str, ok: bool, reason: str = "failed") -> bool:
        if ok:
            self.passed.append(name)
        else:
            self.failures.append({"check": name, "reason": reason})
        return ok

    def guard(self, name: str, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception as exc:  # third-party code: report the type only
            self.failures.append({"check": name, "reason": f"raised {type(exc).__name__}"})
            return None


def _records(adapter: Any, snap: Any) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    manifest = adapter.manifest(snap)
    ids = [ref.native_id for ref in manifest.chats]
    return ids, {ref.native_id: list(adapter.read_chat(snap, ref)) for ref in manifest.chats}


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _mutate(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_file() and not path.is_symlink():
            path.write_bytes(b"mutated after snapshot\n")


def check_source(
    adapter: SourceAdapter, fixture: Path | Sequence[Path], work: Path
) -> _Checks:
    out = _Checks()
    raw_roots = [fixture] if isinstance(fixture, Path) else [Path(r) for r in fixture]
    if not raw_roots or any(not r.is_dir() or r.is_symlink() for r in raw_roots):
        raise UsageError("--fixture/--roots DIR (existing directories) required")
    for r in raw_roots:
        if any(p.is_symlink() for p in r.rglob("*")):
            raise UsageError("--fixture must not contain symlinks")
    if len(raw_roots) == 1:
        copied = [work / "root"]
        shutil.copytree(raw_roots[0], copied[0], symlinks=False)
    else:
        copied = []
        for idx, fx in enumerate(raw_roots):
            dst = work / f"root_{idx}"
            shutil.copytree(fx, dst, symlinks=False)
            copied.append(dst)
    roots = DiscoveryRoots(home=str(copied[0]), roots=tuple(str(p) for p in copied))
    first = out.guard("discover", lambda: list(adapter.discover(roots))) or []
    second = out.guard("discover_repeat", lambda: list(adapter.discover(roots))) or []
    adapter_id = adapter.descriptor.adapter_id
    resolved_copied = [p.resolve() for p in copied]
    out.check("discovery_nonempty", bool(first), "no store found under --fixture")
    out.check("discovery_repeatable", _canon(first) == _canon(second))
    out.check("root_containment", all(
        any(Path(c.path).resolve().is_relative_to(rc) for rc in resolved_copied)
        and c.adapter_id == adapter_id
        for c in first), "candidate outside the private root or under a foreign id")
    frozen: list[tuple[Any, Any]] = []
    for idx, cand in enumerate(first):
        fp = [out.guard("fingerprint", adapter.fingerprint, cand) for _ in range(2)]
        out.check("fingerprint_stable", fp[0] is not None and _canon(fp[0]) == _canon(fp[1]))
        snaps = work / f"snaps{idx}"
        snap = out.guard("snapshot", _snapshot, adapter, cand, snaps)
        if snap is None:
            continue
        out.check("snapshot_closed", Path(snap.path).resolve().is_relative_to(snaps.resolve()))
        before = out.guard("read", _records, adapter, snap)
        again = out.guard("read_repeat", _records, adapter, snap)
        if before is None or again is None:
            continue
        ids, recs = before
        out.check("deterministic_spans", _canon(before) == _canon(again))
        out.check("unique_native_ids", len(ids) == len(set(ids)))
        out.check("strictly_increasing_turns", all(
            all(int(b["seq"]) > int(a["seq"]) for a, b in pairwise(rows))
            for rows in recs.values()))
        changes = out.guard("changes", adapter.changes, snap, None)
        if changes is not None:
            nxt = out.guard("changes_repeat", adapter.changes, snap, changes.next_cursor)
            out.check("second_changes_empty", nxt is not None and nxt.is_empty)
        frozen.append((snap, before))
    for root_dir in copied:
        _mutate(root_dir)  # the live (private) store changes; closed snapshots must not
    for snap, before in frozen:
        after = out.guard("read_after_mutation", _records, adapter, snap)
        out.check("snapshot_invariant", after is not None and _canon(after) == _canon(before))
    return out


def _snapshot(adapter: Any, cand: Any, target: Path) -> Any:
    from aitopsy.snapshot import take_snapshot

    spec = adapter.snapshot_spec(cand, str(target))
    take = getattr(adapter, "take_snapshot", None)
    return take(spec) if callable(take) else take_snapshot(spec)


def check_sink(sink: KnowledgeSink) -> _Checks:
    out = _Checks()
    doc = {"artifact_id": "conformance-1", "kind": "knowledge_doc", "version": 1,
           "title": "Conformance fixture", "body": "Synthetic conformance document.",
           "lane": "local_only", "project_key": "conformance-00000000"}
    ups = [out.guard("upsert", sink.upsert, _KEY, doc) for _ in range(2)]
    out.check("double_upsert", all(r is not None and r.status is not ReceiptStatus.REJECTED
                                   for r in ups))
    match = out.guard("lookup", sink.lookup, _KEY)
    out.check("lookup_after_upsert", match is not None)
    verified = out.guard("verify", sink.verify, [_KEY])
    out.check("verify_after_upsert", verified is not None and bool(verified.ok))
    rets = [out.guard("retract", sink.retract, _KEY) for _ in range(2)]
    out.check("double_retract", all(r is not None and r.status is not ReceiptStatus.REJECTED
                                    for r in rets))
    out.check("lookup_after_retract", out.guard("lookup_gone", sink.lookup, _KEY) is None)
    return out


def _load_source(ident: str, ep: EntryPoint | None) -> SourceAdapter:
    if ep is None:
        return registry.builtin_adapter(ident)
    return registry._instantiate(ep.load())  # only the requested entry point is imported


def _load_sink(ident: str, ep: EntryPoint | None, work: Path) -> KnowledgeSink:
    paths = AppPaths(work / "state", work / "config.toml", work / "cache")
    if ep is None:
        if ident in NETWORK_SINKS:
            raise FixtureTransportRequired(
                "this sink needs a network endpoint; no fixture transport is available",
                details={"target": f"sink:{ident}"})
        cfg = SinkConfig(kind=ident, destination=str(work / "sink" / "kb.sqlite")
                         if ident == "sqlite" else str(work / "sink"))
        return build_sink(cfg, paths)
    cfg = SinkConfig(kind="plugin", plugin=ident, destination=str(work / "sink"),
                     options={"fixture": True})
    sink = ep.load()(cfg, paths)
    if getattr(sink, "requires_network", False) and not getattr(sink, "fixture_transport", None):
        raise FixtureTransportRequired("plugin sink has no fixture transport",
                                       details={"target": f"sink:{ident}"})
    return sink


def verify_adapter(
    target: str, *, fixture: str | Path | None = None,
    roots: Sequence[str | Path] | None = None,
    config: AitopsyConfig | None = None,
    source_eps: Iterable[EntryPoint] | None = None, sink_eps: Iterable[EntryPoint] | None = None,
) -> dict[str, Any]:
    kind, ident, ep = resolve_target(target, source_eps=source_eps, sink_eps=sink_eps)
    caps = dict(config.sources.max_trust) if config is not None else {}
    cap = None if ep is None or kind != "source" else caps.get(ident, DEFAULT_CAP.value)
    with tempfile.TemporaryDirectory(prefix="aitopsy-conformance-") as tmp:
        work = Path(tmp)
        if kind == "source":
            src_roots: Path | list[Path] | None = (
                Path(fixture) if fixture is not None else (
                    [Path(r) for r in roots] if roots else None
                )
            )
            if (
                src_roots is None
                or (isinstance(src_roots, Path) and not src_roots.is_dir())
                or (isinstance(src_roots, list) and any(not p.is_dir() for p in src_roots))
            ):
                raise UsageError("--fixture / --roots DIR (an existing directory) is required")
            checks = check_source(_load_source(ident, ep), src_roots, work)
        else:
            sink = _load_sink(ident, ep, work)
            try:
                checks = check_sink(sink)
            finally:
                # The checker owns this sink. Release its open files before
                # TemporaryDirectory removes the fixture on Windows.
                close = getattr(sink, "close", None)
                if callable(close):
                    close()
    report = {"target": f"{kind}:{ident}", "kind": kind, "origin":
              "builtin" if ep is None else "entry_point", "max_trust": cap,
              "ok": not checks.failures, "passed": sorted(set(checks.passed)),
              "failures": checks.failures}
    if checks.failures:
        raise VerificationError("adapter conformance failed", details=report)
    return report


__all__ = ["NETWORK_SINKS", "FixtureTransportRequired", "check_sink", "check_source",
           "resolve_target", "verify_adapter"]
