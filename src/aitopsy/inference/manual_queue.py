"""File-based work queues: airlocked JSON work packs out, submitted JSON responses back.

Layout under the queue root::

    pending/<pack_id>.json    sanitized work pack waiting for a worker
    claimed/<pack_id>.json    pack leased by a worker (moved atomically)
    responses/<pack_id>.json  submitted JSON object (doubles as the replay cache)

``complete()`` returns a cached response when one exists; otherwise it enqueues
the pack and raises :class:`PullQueueWait` (exit 5, retryable) so callers can
resume once a human or host agent submits the answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import UsageError
from aitopsy.inference.openai_compat import PullQueueWait, egress_gate
from aitopsy.paths import AppPaths
from aitopsy.policy.airlock import sanitize_payload
from aitopsy.policy.taint import TaintLabel, lane_of

PACK_SCHEMA = "aitopsy.work_pack.v1"


def pack_id_for(cache_key: str) -> str:
    return hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:32]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"unreadable work queue file {path.name}: {exc}") from exc


class FileWorkQueue:
    """Shared queue mechanics for manual and host-agent pull workers."""

    queue_name = "work_queue"
    worker_hint = "aitopsy work claim"

    def __init__(
        self,
        paths: AppPaths,
        *,
        privacy: PrivacyConfig | None = None,
        lane: PrivacyLane | None = None,
        context_window: int = 200_000,
        root: Path | None = None,
    ) -> None:
        self.privacy = privacy or PrivacyConfig()
        self.root = root or paths.state_dir / self.queue_name
        self.lane = lane or lane_of(self.privacy.default_lane)
        self.context_window = context_window
        self.backend_id = f"{self.queue_name}:{self.lane.value}"

    # -- layout -------------------------------------------------------------------
    def _path(self, bucket: str, pack_id: str) -> Path:
        return self.root / bucket / f"{pack_id}.json"

    def response_path(self, cache_key: str) -> Path:
        return self._path("responses", pack_id_for(cache_key))

    # -- producer side --------------------------------------------------------------
    def build_pack(self, request: InferenceRequest, label: TaintLabel | None) -> dict[str, Any]:
        messages: Any = [dict(m) for m in request.messages]
        if self.privacy.parameterize_secrets:
            messages = sanitize_payload(messages, hosts=self.privacy.parameterize_hosts)
        egress_gate(
            destination=f"queue://{self.queue_name}",
            lane=self.lane,
            payload={"messages": messages},
            label=label,
            privacy=self.privacy,
        )
        return {
            "schema": PACK_SCHEMA,
            "pack_id": pack_id_for(request.cache_key),
            "cache_key": request.cache_key,
            "input_hash": request.input_hash,
            "prompt_version": request.prompt_version,
            "model_id": request.model_id,
            "lane": self.lane.value,
            "long_context": request.long_context,
            "max_output_tokens": request.max_output_tokens,
            "response_schema": request.response_schema,
            "messages": messages,
            "created_at": _now(),
            "instructions": "Answer with exactly one JSON object; submit it as the response.",
        }

    def enqueue(self, request: InferenceRequest, label: TaintLabel | None = None) -> Path:
        pid = pack_id_for(request.cache_key)
        for bucket in ("pending", "claimed"):
            existing = self._path(bucket, pid)
            if existing.exists():
                return existing
        target = self._path("pending", pid)
        _write_json(target, self.build_pack(request, label))
        return target

    # -- worker side ----------------------------------------------------------------
    def pending(self) -> list[dict[str, Any]]:
        folder = self.root / "pending"
        return [_read_json(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []

    def claim(self, worker: str, *, limit: int = 1) -> list[dict[str, Any]]:
        claimed: list[dict[str, Any]] = []
        folder = self.root / "pending"
        if not folder.is_dir():
            return claimed
        for src in sorted(folder.glob("*.json")):
            if len(claimed) >= limit:
                break
            dst = self._path("claimed", src.stem)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(src, dst)  # atomic hand-off; a racing worker loses cleanly
            except FileNotFoundError:
                continue
            pack = _read_json(dst)
            pack.update({"claimed_by": worker, "claimed_at": _now()})
            _write_json(dst, pack)
            claimed.append(pack)
        return claimed

    def submit(self, pack_or_cache_key: str, payload: dict[str, Any]) -> Path:
        if not isinstance(payload, dict):
            raise UsageError("a work submission must be a JSON object")
        pid = pack_or_cache_key
        if len(pid) != 32 or any(c not in "0123456789abcdef" for c in pid):
            pid = pack_id_for(pack_or_cache_key)
        known = [self._path(b, pid) for b in ("pending", "claimed")]
        if not any(p.exists() for p in known) and not self._path("responses", pid).exists():
            raise UsageError(f"no queued work pack {pid}", details={"pack_id": pid})
        target = self._path("responses", pid)
        _write_json(target, {"pack_id": pid, "payload": payload, "submitted_at": _now()})
        for path in known:
            path.unlink(missing_ok=True)
        return target

    def response(self, cache_key: str) -> dict[str, Any] | None:
        path = self.response_path(cache_key)
        if not path.exists():
            return None
        data = _read_json(path)
        if isinstance(data, dict) and isinstance(data.get("payload"), dict):
            return data["payload"]
        if isinstance(data, dict):
            return data
        raise UsageError(f"response {path.name} is not a JSON object")

    # -- InferenceBackend -----------------------------------------------------------
    def complete(
        self, request: InferenceRequest, *, label: TaintLabel | None = None
    ) -> InferenceResponse:
        cached = self.response(request.cache_key)
        if cached is not None:
            return InferenceResponse(cache_key=request.cache_key, payload=cached)
        path = self.enqueue(request, label)
        raise PullQueueWait(
            f"work pack queued for an out-of-process worker; run `{self.worker_hint}`",
            details={
                "pack_id": pack_id_for(request.cache_key),
                "queue": self.queue_name,
                "path": str(path),
                "next": self.worker_hint,
            },
        )


class ManualFileQueueBackend(FileWorkQueue):
    """Human-in-the-loop queue under ``<state_dir>/work_queue``."""

    queue_name = "work_queue"
    worker_hint = "answer the JSON pack in work_queue/pending and save it to work_queue/responses"


__all__ = ["PACK_SCHEMA", "FileWorkQueue", "ManualFileQueueBackend", "pack_id_for"]
