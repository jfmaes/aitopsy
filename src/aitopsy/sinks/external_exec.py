"""Out-of-tree sink over NDJSON stdin/stdout (``aitopsy.sink.exec.v1``).

Each operation runs ``command`` (an argv list; never a shell string) once, writes
one JSON request line to stdin and reads one JSON response line from stdout:

    {"protocol", "op": "upsert", "delivery_key", "content_hash", "document"}
        -> {"ok": true, "status": "COMMITTED"|"ACCEPTED_ASYNC", "remote_id", "content_hash"}
    {"op": "retract", "delivery_key"}         -> {"ok": true, "status": "RETRACTED"}
    {"op": "lookup", "delivery_key"}          -> {"ok": true, "found", "remote_id", "content_hash"}
    {"op": "verify", "delivery_keys": [...]}  -> {"ok": true, "missing": [], "mismatched": []}

Failures answer ``{"ok": false, "error": "...", "retryable": bool}``. Timeouts and
non-zero exits are retryable. See ``examples/external_exec_sink.py``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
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
from aitopsy.errors import ConfigError, MissingDependencyError, SinkError
from aitopsy.inference.openai_compat import SinkTransientError
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import document_hash, receipt, remote_id_for, safe_key

PROTOCOL = "aitopsy.sink.exec.v1"


def _resolve_command(command: Sequence[str]) -> list[str]:
    if isinstance(command, str) or not command or not all(isinstance(a, str) for a in command):
        raise ConfigError("external_exec sink needs `command` as a non-empty list of strings")
    argv = list(command)
    exe = argv[0]
    located = exe if Path(exe).is_absolute() and Path(exe).exists() else shutil.which(exe)
    if located is None:
        raise MissingDependencyError(f"external sink program {exe!r} was not found")
    argv[0] = located
    return argv


class ExternalExecSink:
    def __init__(
        self,
        command: Sequence[str],
        *,
        sink_id: str = "external_exec",
        timeout_s: float = 30.0,
        lanes: Sequence[str | PrivacyLane] = (PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE),
    ) -> None:
        self.argv = _resolve_command(command)
        self.sink_id = sink_id
        self.timeout_s = timeout_s
        self.capabilities = SinkCapabilities(
            upsert=True,
            retract=True,
            readback=True,
            lanes=tuple(PrivacyLane(str(v)) for v in lanes),
        )

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> ExternalExecSink:
        opts = dict(sink.options)
        command = opts.get("command")
        if command is None and sink.destination:
            command = [sink.destination]
        args = opts.get("args") or []
        if not isinstance(args, list):
            raise ConfigError("[sink.options].args must be a list of strings")
        lanes = opts.get("lanes") or [PrivacyLane.LOCAL_ONLY.value, PrivacyLane.PRIVATE.value]
        return cls(
            [*(command or []), *args],
            sink_id=str(opts.get("sink_id") or sink.kind),
            timeout_s=float(opts.get("timeout_s", 30.0)),
            lanes=lanes,
        )

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps({"protocol": PROTOCOL, **request}, sort_keys=True, ensure_ascii=False)
        try:
            proc = subprocess.run(  # argv list, never a shell
                self.argv,
                input=line + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SinkTransientError(
                f"external sink timed out after {self.timeout_s:.0f}s",
                details={"op": request["op"]},
            ) from exc
        except OSError as exc:
            raise SinkTransientError(f"cannot start external sink: {exc}") from exc
        if proc.returncode != 0:
            raise SinkTransientError(
                f"external sink exited with status {proc.returncode}",
                details={"op": request["op"], "stderr": proc.stderr[-300:]},
            )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        try:
            response = json.loads(lines[-1]) if lines else None
        except json.JSONDecodeError:
            response = None
        if not isinstance(response, dict):
            raise SinkError("external sink did not answer with one JSON object line")
        if not response.get("ok", False):
            cls = SinkTransientError if response.get("retryable") else SinkError
            raise cls(f"external sink error: {response.get('error', 'unknown')}")
        return response

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        safe_key(delivery_key)
        chash = document_hash(document)
        out = self._call(
            {
                "op": "upsert",
                "delivery_key": delivery_key,
                "content_hash": chash,
                "document": document,
            }
        )
        status = ReceiptStatus.COMMITTED
        if str(out.get("status", "")).upper() == ReceiptStatus.ACCEPTED_ASYNC.value:
            status = ReceiptStatus.ACCEPTED_ASYNC
        return receipt(
            self.sink_id,
            delivery_key,
            status,
            str(out.get("remote_id") or remote_id_for(delivery_key)),
            str(out.get("content_hash") or chash),
        )

    def retract(self, delivery_key: str) -> SinkReceipt:
        out = self._call({"op": "retract", "delivery_key": safe_key(delivery_key)})
        return receipt(
            self.sink_id,
            delivery_key,
            ReceiptStatus.RETRACTED,
            out.get("remote_id"),
            absent=bool(out.get("absent")),
        )

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        out = self._call({"op": "lookup", "delivery_key": safe_key(delivery_key)})
        if not out.get("found"):
            return None
        return LookupMatch(delivery_key, str(out.get("remote_id")), out.get("content_hash"))

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        keys = [safe_key(k) for k in delivery_keys]
        out = self._call({"op": "verify", "delivery_keys": keys})
        missing = tuple(str(k) for k in out.get("missing") or [])
        mismatched = tuple(str(k) for k in out.get("mismatched") or [])
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(keys),
            missing=missing,
            mismatched=mismatched,
        )


__all__ = ["PROTOCOL", "ExternalExecSink"]
