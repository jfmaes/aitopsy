"""Thin vector-store sinks: Qdrant (zero-dep REST), pgvector and LanceDB (optional extras).

Vectors come from :func:`aitopsy.embedding.resolve_embedder` (zero-dep hashed
TF-IDF by default). Optional client libraries are imported lazily inside the
constructors and raise :class:`MissingDependencyError` (exit 3) naming the
``uv sync --extra <name>`` command when absent.
"""

from __future__ import annotations

import json
from typing import Any

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import (
    EmbedderBackend,
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.inference.http_guard import require_http_url
from aitopsy.inference.openai_compat import api_key_from_env, http_json
from aitopsy.policy.taint import TaintLabel
from aitopsy.sinks.registry import (
    doc_body,
    document_hash,
    gate_document,
    narrow_lanes,
    receipt,
    remote_lanes,
    safe_key,
)
from aitopsy.sinks.vector_common import (
    LOCAL_LANES,
    VectorSinkBase,
    dsn_destination,
    dsn_is_local,
    ident,
    point_id,
    require,
    uri_destination,
    uri_is_remote,
    vector_payload,
)


class QdrantHttpSink(VectorSinkBase):
    """Qdrant REST API (``/collections/{c}/points``); no client library required."""

    def __init__(
        self,
        base_url: str,
        embedder: EmbedderBackend,
        *,
        collection: str = "aitopsy",
        sink_id: str = "qdrant",
        api_key_env: str = "QDRANT_API_KEY",
        timeout_s: float = 30.0,
        privacy: PrivacyConfig | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = require_http_url(base_url, "qdrant destination")
        self.embedder = embedder
        self.collection = ident(collection, "qdrant collection")
        self.sink_id = sink_id
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        lanes = remote_lanes(self.base_url, options)
        self.capabilities = SinkCapabilities(readback=True, retrieval=True, lanes=lanes)
        self._ready = False

    def _call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        key = api_key_from_env(self.api_key_env)
        return http_json(
            method,
            f"{self.base_url}/collections/{self.collection}{path}",
            body=body,
            headers={"api-key": key} if key else {},
            timeout_s=self.timeout_s,
            allow_404=method == "GET",
            sink=True,
        )

    def _ensure(self, dims: int) -> None:
        if self._ready:
            return
        status, _ = self._call("GET", "")
        if status == 404:
            self._call("PUT", "", {"vectors": {"size": dims, "distance": "Cosine"}})
        self._ready = True

    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        label = self._label(document, label)
        gate_document(self.base_url, self.capabilities.lanes, document, self.privacy, label=label)
        chash = document_hash(document)
        vector = self._vector(document, label)
        self._ensure(len(vector))
        pid = point_id(delivery_key)
        payload = vector_payload(delivery_key, document, chash)
        point = {"id": pid, "vector": vector, "payload": payload}
        self._call("PUT", "/points?wait=true", {"points": [point]})
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, pid, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        pid = point_id(delivery_key)
        status, _ = self._call("GET", f"/points/{pid}")
        if status != 404:
            self._call("POST", "/points/delete?wait=true", {"points": [pid]})
        return receipt(
            self.sink_id, delivery_key, ReceiptStatus.RETRACTED, pid, absent=status == 404
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        pid = point_id(delivery_key)
        status, data = self._call("GET", f"/points/{pid}")
        result = data.get("result") if isinstance(data, dict) else None
        if status == 404 or not isinstance(result, dict):
            return None
        payload = result.get("payload") or {}
        return LookupMatch(delivery_key, pid, payload.get("content_hash"))


class PgVectorSink(VectorSinkBase):
    """PostgreSQL + pgvector (``uv sync --extra pgvector``)."""

    def __init__(
        self,
        dsn: str,
        embedder: EmbedderBackend,
        *,
        table: str = "aitopsy_documents",
        sink_id: str = "pgvector",
        lanes: tuple[PrivacyLane, ...] | None = None,
        privacy: PrivacyConfig | None = None,
    ) -> None:
        self._psycopg = require("psycopg", "pgvector")
        self._register = require("pgvector.psycopg", "pgvector").register_vector
        self.dsn = dsn
        self.destination = dsn_destination(dsn)
        self.privacy = privacy or PrivacyConfig()
        self.embedder = embedder
        local = dsn_is_local(dsn)
        intrinsic = (PrivacyLane.LOCAL_ONLY,) if local else (PrivacyLane.CLOUD,)
        permitted = (PrivacyLane.CLOUD, *LOCAL_LANES) if local else intrinsic
        lanes = intrinsic if lanes is None else narrow_lanes(lanes, permitted, "pgvector")
        self.table = ident(table, "pgvector table")
        self.sink_id = sink_id
        self.capabilities = SinkCapabilities(readback=True, retrieval=True, lanes=lanes)
        self._conn: Any = None

    def _db(self, dims: int = 0) -> Any:
        if self._conn is None:
            conn = self._psycopg.connect(self.dsn, autocommit=True)
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._register(conn)
            width = dims or int(self.embedder.dimensions or 256)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self.table} (delivery_key text PRIMARY KEY, "
                f"remote_id text NOT NULL, content_hash text NOT NULL, title text, body text, "
                f"meta jsonb, embedding vector({width}))"
            )
            self._conn = conn
        return self._conn

    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        label = self._label(document, label)
        lanes = self.capabilities.lanes
        gate_document(self.destination, lanes, document, self.privacy, label=label)
        chash = document_hash(document)
        vector = self._vector(document, label)
        pid = point_id(delivery_key)
        meta = json.dumps(vector_payload(delivery_key, document, chash), sort_keys=True)
        self._db(len(vector)).execute(
            f"INSERT INTO {self.table} (delivery_key, remote_id, content_hash, title, body, meta, "
            "embedding) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s) ON CONFLICT (delivery_key) "
            "DO UPDATE SET content_hash = EXCLUDED.content_hash, title = EXCLUDED.title, "
            "body = EXCLUDED.body, meta = EXCLUDED.meta, embedding = EXCLUDED.embedding",
            (delivery_key, pid, chash, document.get("title"), doc_body(document), meta, vector),
        )
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, pid, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        cur = self._db().execute(
            f"DELETE FROM {self.table} WHERE delivery_key = %s", (safe_key(delivery_key),)
        )
        return receipt(
            self.sink_id,
            delivery_key,
            ReceiptStatus.RETRACTED,
            point_id(delivery_key),
            absent=cur.rowcount == 0,
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        row = (
            self._db()
            .execute(
                f"SELECT remote_id, content_hash FROM {self.table} WHERE delivery_key = %s",
                (safe_key(delivery_key),),
            )
            .fetchone()
        )
        return LookupMatch(delivery_key, row[0], row[1]) if row else None


class LanceDbSink(VectorSinkBase):
    """Embedded or remote (S3/Azure/LAN) LanceDB table (``uv sync --extra lancedb``)."""

    def __init__(
        self,
        uri: str,
        embedder: EmbedderBackend,
        *,
        table: str = "aitopsy_documents",
        sink_id: str = "lancedb",
        lanes: tuple[PrivacyLane, ...] | None = None,
        privacy: PrivacyConfig | None = None,
        storage_options: dict[str, str] | None = None,
        private_authorized: bool = False,
    ) -> None:
        self._lancedb = require("lancedb", "lancedb")
        self.uri = uri
        self.storage_options = dict(storage_options) if storage_options else {}
        remote = uri_is_remote(uri)
        self.destination = uri_destination(uri) if remote else "sink://lancedb/local"
        self.privacy = privacy or PrivacyConfig()
        self.embedder = embedder
        if remote and not private_authorized:
            intrinsic: tuple[PrivacyLane, ...] = (PrivacyLane.CLOUD,)
            permitted: tuple[PrivacyLane, ...] = intrinsic
        else:
            intrinsic = LOCAL_LANES
            permitted = (PrivacyLane.CLOUD, *LOCAL_LANES)
        lanes = intrinsic if lanes is None else narrow_lanes(lanes, permitted, "lancedb")
        self.table_name = ident(table, "lancedb table")
        self.sink_id = sink_id
        self.capabilities = SinkCapabilities(readback=True, retrieval=True, lanes=lanes)
        if remote and private_authorized:
            from aitopsy.sinks.vector_common import check_lancedb_private_proxy_guard

            check_lancedb_private_proxy_guard(uri, self.storage_options)
        if self.storage_options:
            self._db = self._lancedb.connect(uri, storage_options=self.storage_options)
        else:
            self._db = self._lancedb.connect(uri)

    def _table(self, seed: dict[str, Any] | None = None) -> Any:
        if self.table_name in self._db.table_names():
            return self._db.open_table(self.table_name)
        if seed is None:
            return None
        return self._db.create_table(self.table_name, data=[seed])

    def upsert(
        self, delivery_key: str, document: dict[str, Any], *, label: TaintLabel | None = None
    ) -> SinkReceipt:
        label = self._label(document, label)
        lanes = self.capabilities.lanes
        gate_document(self.destination, lanes, document, self.privacy, label=label)
        chash = document_hash(document)
        pid = point_id(delivery_key)
        row = {
            **vector_payload(delivery_key, document, chash),
            "remote_id": pid,
            "vector": self._vector(document, label),
        }
        table = self._table(row)
        (
            table.merge_insert("delivery_key")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute([row])
        )
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, pid, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        present = self.lookup(delivery_key) is not None
        table = self._table()
        if present and table is not None:
            table.delete(f"delivery_key = '{safe_key(delivery_key)}'")
        return receipt(
            self.sink_id,
            delivery_key,
            ReceiptStatus.RETRACTED,
            point_id(delivery_key),
            absent=not present,
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        table = self._table()
        if table is None:
            return None
        rows = table.search().where(f"delivery_key = '{safe_key(delivery_key)}'").limit(1)
        found = rows.to_list()
        if not found:
            return None
        return LookupMatch(delivery_key, str(found[0]["remote_id"]), found[0]["content_hash"])


__all__ = [
    "LanceDbSink",
    "PgVectorSink",
    "QdrantHttpSink",
    "point_id",
    "require",
]
