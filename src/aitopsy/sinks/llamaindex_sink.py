"""LlamaIndex adapter: an HTTP bridge (zero-dep) or an optional in-process docstore.

* ``[sink.options].bridge_url`` (or an http(s) ``destination``): speaks the
  ``aitopsy.sink.http.v1`` protocol to a small service that owns the LlamaIndex
  index, so the kernel stays dependency-free.
* Otherwise ``destination`` is a persist directory for a LlamaIndex
  ``SimpleDocumentStore``; this needs ``uv sync --extra llamaindex`` and raises
  :class:`MissingDependencyError` (exit 3) when the library is absent.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import (
    KnowledgeSink,
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import MissingDependencyError
from aitopsy.paths import AppPaths
from aitopsy.sinks.external_http import ExternalHttpSink
from aitopsy.sinks.registry import (
    doc_body,
    document_hash,
    expand,
    receipt,
    remote_id_for,
    safe_key,
)

INSTALL_HINT = "uv sync --extra llamaindex"


def _require_llama_index() -> tuple[Any, Any]:
    try:
        core = importlib.import_module("llama_index.core")
        docstore = importlib.import_module("llama_index.core.storage.docstore")
    except ImportError as exc:
        raise MissingDependencyError(
            f"the llamaindex sink needs llama-index-core; install with `{INSTALL_HINT}` "
            "or set [sink.options].bridge_url",
            details={"install": INSTALL_HINT, "missing": "llama_index"},
        ) from exc
    return core, docstore


class LlamaIndexSink:
    capabilities = SinkCapabilities(
        upsert=True,
        retract=True,
        readback=True,
        lanes=(PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE),
    )

    def __init__(self, persist_dir: str | Path, *, sink_id: str = "llamaindex") -> None:
        self._core, self._docstore_mod = _require_llama_index()
        self.persist_dir = expand(persist_dir)
        self.sink_id = sink_id
        self._store: Any = None

    @property
    def persist_path(self) -> Path:
        return self.persist_dir / "docstore.json"

    @property
    def store(self) -> Any:
        if self._store is None:
            cls = self._docstore_mod.SimpleDocumentStore
            path = self.persist_path
            self._store = cls.from_persist_path(str(path)) if path.exists() else cls()
        return self._store

    def _persist(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store.persist(persist_path=str(self.persist_path))

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        safe_key(delivery_key)
        chash = document_hash(document)
        remote_id = remote_id_for(delivery_key)
        metadata = {
            "delivery_key": delivery_key,
            "content_hash": chash,
            "artifact_id": str(document.get("artifact_id") or ""),
            "title": str(document.get("title") or ""),
        }
        node = self._core.Document(text=doc_body(document), id_=remote_id, metadata=metadata)
        self.store.add_documents([node], allow_update=True)
        self._persist()
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, remote_id, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        remote_id = remote_id_for(safe_key(delivery_key))
        present = self.store.get_document(remote_id, raise_error=False) is not None
        if present:
            self.store.delete_document(remote_id, raise_error=False)
            self._persist()
        return receipt(
            self.sink_id, delivery_key, ReceiptStatus.RETRACTED, remote_id, absent=not present
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        remote_id = remote_id_for(safe_key(delivery_key))
        node = self.store.get_document(remote_id, raise_error=False)
        if node is None:
            return None
        return LookupMatch(delivery_key, remote_id, (node.metadata or {}).get("content_hash"))

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        missing = tuple(k for k in delivery_keys if self.lookup(k) is None)
        return VerifyResult(
            self.sink_id, ok=not missing, checked=len(delivery_keys), missing=missing
        )


def build_llamaindex_sink(
    sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
) -> KnowledgeSink:
    opts = dict(sink.options)
    bridge = opts.get("bridge_url")
    dest = sink.destination or ""
    sink_id = str(opts.get("sink_id") or sink.kind)
    if bridge or dest.startswith(("http://", "https://")):
        return ExternalHttpSink(
            str(bridge or dest),
            sink_id=sink_id,
            token_env=opts.get("token_env"),
            timeout_s=float(opts.get("timeout_s", 30.0)),
            privacy=config.privacy if config else None,
            options=opts,
        )
    return LlamaIndexSink(dest or str(paths.state_dir / "sinks" / "llamaindex"), sink_id=sink_id)


__all__ = ["INSTALL_HINT", "LlamaIndexSink", "build_llamaindex_sink"]
