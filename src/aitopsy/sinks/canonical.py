"""Optional canonical document capability and local zero-dependency implementation.

Local copies (the built-in Markdown vault and SQLite knowledge base) are keyed by
``sha256(source_key)``, carry the exact project compartment of their source checkout
when one is known (the bare repository slug otherwise), and report the sink's receipt
hash so the board can later prove which exact copy it synced.

:func:`destination_fingerprint` names the *physical* destination of a route or of the
default ``[sink]`` (sink family, resolved local path or normalized address, and space):
federation records it as the owner of every synced copy, and refuses to purge or move a
copy whose configured destination no longer has the same fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from aitopsy.domain.backend import KnowledgeSink, ReceiptStatus
from aitopsy.errors import SinkError
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import expand, safe_key

SQLITE_KINDS = frozenset({"sqlite", "sqlite_kb"})
LOCAL_KINDS = frozenset({"markdown_vault", *SQLITE_KINDS})


@runtime_checkable
class CanonicalDocSink(Protocol):
    def upsert_canonical(
        self, *, source_key: str, title: str, content_text: str,
        metadata: dict[str, Any], idempotency_key: str, version_tag: str,
    ) -> dict[str, Any]: ...

    def purge_document(self, doc_id: str) -> bool: ...


def local_key(source_key: str) -> str:
    """Delivery key of a canonical document inside a local sink."""
    return hashlib.sha256(source_key.encode()).hexdigest()


def sink_family(kind: str) -> str:
    return "sqlite" if kind in SQLITE_KINDS else kind


def local_destination(kind: str, destination: str | None, paths: AppPaths) -> str | None:
    """Resolved path of a built-in local sink (its state-dir default when unset)."""
    family = sink_family(kind)
    if family == "sqlite":
        raw = destination or str(paths.state_dir / "sinks" / "knowledge.sqlite")
    elif family == "markdown_vault":
        raw = destination or str(paths.state_dir / "vault")
    else:
        return None
    return str(expand(raw).resolve())


def destination_fingerprint(kind: str, destination: str | None, options: Mapping[str, Any],
                            paths: AppPaths) -> str:
    """Stable identity of the physical store a route (or the default sink) writes to.

    Match the built-in factories' default paths and collection selectors. Only
    configured values enter the digest. Never resolve a credential or open a sink.
    """
    local = local_destination(kind, destination, paths)
    target = str(destination or "")
    selectors: list[Any] = []
    if kind == "jsonl_bundle":
        local = str(expand(target or paths.state_dir / "sinks" / "bundle.jsonl").resolve())
    elif kind == "llamaindex":
        bridge = options.get("bridge_url")
        if bridge or target.startswith(("http://", "https://")):
            target = str(bridge or target)
        else:
            local = str(expand(target or paths.state_dir / "sinks" / kind).resolve())
    elif kind == "qdrant":
        target = target or "http://127.0.0.1:6333"
        selectors.append(str(options.get("collection", "aitopsy")))
    elif kind == "ragflow":
        selectors.append(str(options.get("dataset_id") or ""))
    elif kind in ("lancedb", "pgvector"):
        selectors.append(str(options.get("table", "aitopsy_documents")))
        if kind == "pgvector":
            selectors.append(str(options.get("dsn_env", "AITOPSY_PGVECTOR_DSN")))
        else:
            from aitopsy.sinks.vector_common import uri_is_remote

            if not uri_is_remote(target):
                path = target.removeprefix("file://") or paths.state_dir / "sinks" / kind
                local = str(expand(path).resolve())
    elif kind == "external_exec":
        command = options.get("command") or [target]
        selectors.append([*command, *(options.get("args") or [])])
        target = ""
    if local is not None:
        material = ["aitopsy.canonical.destination.v1", sink_family(kind), local, ""]
    else:
        space = options.get("space")
        material = ["aitopsy.canonical.destination.v1", sink_family(kind),
                    target.strip().rstrip("/"), str(space) if space else ""]
    material.extend(selectors)
    return hashlib.sha256(json.dumps(material, separators=(",", ":")).encode()).hexdigest()


class LocalDocuments:
    """Use a separate key namespace, preserving edit conflicts and readback."""

    def __init__(self, sink: KnowledgeSink) -> None:
        self.sink = sink

    def upsert_canonical(
        self, *, source_key: str, title: str, content_text: str,
        metadata: dict[str, Any], idempotency_key: str, version_tag: str,
    ) -> dict[str, Any]:
        key = local_key(source_key)
        document = {
            "artifact_id": source_key,
            "kind": "canonical_doc",
            "title": title,
            "body": content_text,
            "project_key": metadata.get("project_key") or metadata["repo"],
            "lane": metadata["lane"],
            "bucket": metadata["bucket"],
            "version": version_tag,
            "meta": metadata,
            "provenance": {
                "source_type": "canonical_doc",
                "project": metadata["repo"],
                "evidence_date": metadata["date"],
            },
        }
        receipt = self.sink.upsert(key, document)
        if receipt.status != ReceiptStatus.COMMITTED or not self.sink.verify([key]).ok:
            raise SinkError("canonical write could not be verified, check for local edits")
        return {"document_id": key, "version_id": idempotency_key,
                "content_hash": receipt.content_hash}

    def purge_document(self, doc_id: str) -> bool:
        key = safe_key(doc_id)
        if self.sink.lookup(key) and not self.sink.verify([key]).ok:
            raise SinkError("canonical file was edited, refusing to remove it")
        receipt = self.sink.retract(key)
        if receipt.status != ReceiptStatus.RETRACTED or self.sink.lookup(key) is not None:
            raise SinkError("canonical removal could not be verified")
        if receipt.detail.get("kept_user_edit"):
            raise SinkError("canonical file was edited, refusing to remove it")
        return not receipt.detail.get("absent", False)


def canonical_sink(sink: KnowledgeSink) -> CanonicalDocSink | None:
    from aitopsy.sinks.markdown_vault import MarkdownVaultSink
    from aitopsy.sinks.sqlite_kb import SqliteKbSink

    if isinstance(sink, (MarkdownVaultSink, SqliteKbSink)):
        return LocalDocuments(sink)
    return sink if isinstance(sink, CanonicalDocSink) else None


__all__ = [
    "LOCAL_KINDS",
    "SQLITE_KINDS",
    "CanonicalDocSink",
    "LocalDocuments",
    "canonical_sink",
    "destination_fingerprint",
    "local_destination",
    "local_key",
    "sink_family",
]
