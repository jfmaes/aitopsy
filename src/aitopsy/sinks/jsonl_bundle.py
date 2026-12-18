"""Portable JSONL bundle sink: append-only upserts and tombstones, compactable.

Every line is one JSON record (``op`` = ``upsert`` | ``tombstone``). Replaying
the file in order yields the live set, so the bundle can be copied, diffed, or
ingested by any downstream RAG tool. A torn final line (crash mid-append) is
ignored on read and dropped by :meth:`JsonlBundleSink.compact`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import (
    atomic_write_text,
    document_hash,
    expand,
    receipt,
    remote_id_for,
    safe_key,
)

RECORD_SCHEMA = "aitopsy.jsonl_bundle.v1"


def _line(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"


class JsonlBundleSink:
    capabilities = SinkCapabilities(
        upsert=True,
        retract=True,
        readback=True,
        lanes=(PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE),
    )

    def __init__(self, path: str | Path, *, sink_id: str = "jsonl_bundle") -> None:
        self.path = expand(path)
        self.sink_id = sink_id

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> JsonlBundleSink:
        dest = sink.destination or str(paths.state_dir / "sinks" / "bundle.jsonl")
        return cls(dest, sink_id=str(sink.options.get("sink_id") or sink.kind))

    def _records(self) -> tuple[list[dict[str, Any]], int]:
        records: list[dict[str, Any]] = []
        torn = 0
        if not self.path.exists():
            return records, torn
        with self.path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    torn += 1
                    continue
                if isinstance(record, dict) and record.get("delivery_key"):
                    records.append(record)
        return records, torn

    def state(self) -> dict[str, dict[str, Any]]:
        live: dict[str, dict[str, Any]] = {}
        for record in self._records()[0]:
            if record.get("op") == "tombstone":
                live.pop(record["delivery_key"], None)
            else:
                live[record["delivery_key"]] = record
        return live

    def _append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(_line(record))
            handle.flush()
            os.fsync(handle.fileno())

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        safe_key(delivery_key)
        chash = document_hash(document)
        remote_id = remote_id_for(delivery_key)
        current = self.state().get(delivery_key)
        if current is not None and current.get("content_hash") == chash:
            return receipt(
                self.sink_id,
                delivery_key,
                ReceiptStatus.COMMITTED,
                remote_id,
                chash,
                unchanged=True,
            )
        self._append(
            {
                "schema": RECORD_SCHEMA,
                "op": "upsert",
                "delivery_key": delivery_key,
                "remote_id": remote_id,
                "content_hash": chash,
                "document": document,
            }
        )
        return receipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, remote_id, chash)

    def retract(self, delivery_key: str) -> SinkReceipt:
        safe_key(delivery_key)
        if delivery_key not in self.state():
            return receipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED, absent=True)
        self._append({"schema": RECORD_SCHEMA, "op": "tombstone", "delivery_key": delivery_key})
        return receipt(
            self.sink_id, delivery_key, ReceiptStatus.RETRACTED, remote_id_for(delivery_key)
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        record = self.state().get(delivery_key)
        if record is None:
            return None
        return LookupMatch(delivery_key, str(record.get("remote_id")), record.get("content_hash"))

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        live = self.state()
        missing = tuple(k for k in delivery_keys if k not in live)
        mismatched = tuple(
            k
            for k in delivery_keys
            if k in live
            and (
                not isinstance(live[k].get("document"), dict)
                or document_hash(live[k]["document"]) != live[k].get("content_hash")
            )
        )
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(delivery_keys),
            missing=missing,
            mismatched=mismatched,
        )

    def compact(self) -> dict[str, int]:
        """Rewrite the bundle with only live records (sorted by key), atomically."""
        records, torn = self._records()
        live = self.state()
        text = "".join(_line(live[k]) for k in sorted(live))
        atomic_write_text(self.path, text)
        return {"live": len(live), "dropped": len(records) - len(live), "torn": torn}


__all__ = ["RECORD_SCHEMA", "JsonlBundleSink"]
