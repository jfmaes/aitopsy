#!/usr/bin/env python3
"""Reference ``ExternalExecSink`` program for the ``aitopsy.sink.exec.v1`` protocol.

Wire it up in ``config.toml``::

    [sink]
    kind = "external_exec"

    [sink.options]
    command = ["python3", "examples/external_exec_sink.py"]
    args = ["--store", "./my-knowledge-store.json"]

aitopsy writes one JSON request per line on stdin and expects exactly one JSON
response line per request on stdout:

* ``upsert``  {"delivery_key", "content_hash", "document"} -> {"ok", "status", "remote_id", ...}
* ``retract`` {"delivery_key"}                             -> {"ok", "status": "RETRACTED"}
* ``lookup``  {"delivery_key"}                             -> {"ok", "found", "remote_id", ...}
* ``verify``  {"delivery_keys": [...]}                     -> {"ok", "missing", "mismatched"}

Errors answer ``{"ok": false, "error": "...", "retryable": bool}``. Replace the
JSON-file store below with calls into your own RAG engine; the file only needs
the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

PROTOCOL = "aitopsy.sink.exec.v1"


def document_hash(document: dict[str, Any]) -> str:
    """Same canonical hash aitopsy uses (sorted keys, compact, ``content_hash`` excluded)."""
    body = {k: v for k, v in document.items() if k != "content_hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JsonFileStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8") or "{}")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=self.path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2, sort_keys=True)
        os.replace(tmp, self.path)


def handle(store: JsonFileStore, request: dict[str, Any]) -> dict[str, Any]:
    op = request.get("op")
    key = str(request.get("delivery_key") or "")
    if op == "upsert":
        document = request.get("document")
        if not key or not isinstance(document, dict):
            return {"ok": False, "error": "upsert needs delivery_key and document"}
        content_hash = request.get("content_hash") or document_hash(document)
        remote_id = f"ext-{key[:24]}"
        store.data[key] = {
            "remote_id": remote_id,
            "content_hash": content_hash,
            "document": document,
        }
        store.save()
        return {
            "ok": True,
            "status": "COMMITTED",
            "remote_id": remote_id,
            "content_hash": content_hash,
        }
    if op == "retract":
        entry = store.data.pop(key, None)
        store.save()
        return {
            "ok": True,
            "status": "RETRACTED",
            "absent": entry is None,
            "remote_id": entry["remote_id"] if entry else None,
        }
    if op == "lookup":
        entry = store.data.get(key)
        if entry is None:
            return {"ok": True, "found": False}
        return {
            "ok": True,
            "found": True,
            "remote_id": entry["remote_id"],
            "content_hash": entry["content_hash"],
        }
    if op == "verify":
        keys = [str(k) for k in request.get("delivery_keys") or []]
        missing = [k for k in keys if k not in store.data]
        mismatched = [
            k
            for k in keys
            if k in store.data
            and document_hash(store.data[k]["document"]) != store.data[k]["content_hash"]
        ]
        return {"ok": True, "missing": missing, "mismatched": mismatched}
    return {"ok": False, "error": f"unsupported op {op!r}", "retryable": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", required=True, type=Path, help="JSON file holding documents")
    args = parser.parse_args(argv)
    store = JsonFileStore(args.store)
    for raw in sys.stdin:
        if not raw.strip():
            continue
        try:
            request = json.loads(raw)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            if request.get("protocol", PROTOCOL) != PROTOCOL:
                raise ValueError(f"unsupported protocol {request.get('protocol')!r}")
            response = handle(store, request)
        except (ValueError, KeyError, OSError) as exc:
            response = {"ok": False, "error": str(exc), "retryable": isinstance(exc, OSError)}
        sys.stdout.write(json.dumps(response, sort_keys=True) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
