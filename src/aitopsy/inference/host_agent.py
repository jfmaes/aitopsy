"""Zero-external-API backend: the host coding agent works packs via ``aitopsy work``.

The kernel never calls a model here. ``complete()`` answers from the replay cache
(``responses/``) or queues an airlocked pack and raises :class:`PullQueueWait`
(exit 5). The host agent (or its subagents) then runs ``aitopsy work claim`` to
lease packs and ``aitopsy work submit`` to hand back schema-valid JSON, after
which a resumed run replays the cached answer deterministically.
"""

from __future__ import annotations

from typing import Any

from aitopsy.inference.manual_queue import FileWorkQueue


class HostAgentQueueBackend(FileWorkQueue):
    queue_name = "agent_queue"
    worker_hint = "aitopsy work claim"

    def status(self) -> dict[str, Any]:
        def count(bucket: str) -> int:
            folder = self.root / bucket
            return len(list(folder.glob("*.json"))) if folder.is_dir() else 0

        return {
            "backend_id": self.backend_id,
            "queue": str(self.root),
            "pending": count("pending"),
            "claimed": count("claimed"),
            "responses": count("responses"),
        }


__all__ = ["HostAgentQueueBackend"]
