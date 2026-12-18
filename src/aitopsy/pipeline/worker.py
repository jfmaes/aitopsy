"""Worker-side policy helpers: reader trust, pull-worker egress lane and failure backoff.

A cloud-lane pull worker (``inference.worker_lane = cloud``) receives nothing while
``privacy.allow_cloud_egress`` is off; otherwise the airlock defers any pack stricter
than the worker lane. Transient backend failures (timeouts, 429/5xx, or an
``errors.BackendTransientError`` when defined) release the lease with the attempt
refunded and back off exponentially, so a flaky backend never burns units into
permanent quarantine; hard failures count toward ``QUARANTINED``.

:func:`reader_for` names the reader a pack is rendered for when it is measured, ranked
and sized: a direct backend's own lane, else the configured worker's trust through the
predicate incremental cursors use. Plans are estimated for that reader, and every claim
re-renders and re-estimates its pack for the worker that actually takes it.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from typing import Any

from aitopsy import errors
from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import BackendError, PolicyBlockedError
from aitopsy.pipeline import pack_builder as packs
from aitopsy.pipeline.triage import reader_value
from aitopsy.policy.taint import lane_of

MAX_BACKEND_ERRORS = 20
BACKOFF_BASE_S = 0.5
BACKOFF_MAX_S = 8.0
_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_TRANSIENT_WORDS = ("timeout", "timed out", "rate limit", "temporarily", "connection reset",
                    "overloaded", "unavailable")
_sleep = time.sleep  # monkeypatched in tests


def pull_lane(config: AitopsyConfig) -> PrivacyLane:
    """Egress lane of pull workers; refuses cloud workers while cloud egress is off."""
    lane = lane_of(config.inference.worker_lane)
    if lane is PrivacyLane.CLOUD and not config.privacy.allow_cloud_egress:
        raise PolicyBlockedError(
            "pull workers are cloud-lane (inference.worker_lane) but "
            "privacy.allow_cloud_egress = false; no work can be released to them",
            details={"rule": "cloud_egress_disabled", "worker_lane": lane.value},
        )
    return lane


def submit_lane(config: AitopsyConfig) -> PrivacyLane:
    """Reader lane a pull submission is validated for (exact; never raises, never widens).

    Only the literal ``private`` worker lane is a private reader; anything else validates
    as an ordinary reader, so a typo can only hide profile turns, never reveal them.
    """
    raw = str(config.inference.worker_lane or "").strip().lower()
    known = {lane.value: lane for lane in PrivacyLane}
    return known.get(raw, PrivacyLane.LOCAL_ONLY)


def reader_for(config: AitopsyConfig, backend: Any = None) -> str:
    """Reader lane work is measured and rendered for: whoever will actually read it.

    A direct backend reads with its own lane, exactly as the map loop renders its prompts.
    Without one (planning, pull workers) the configured worker's trust decides, through
    :func:`aitopsy.pipeline.delta_sources.private_profile_reader`, the predicate that
    incremental cursors use: only an explicitly private worker is a private reader, and
    every other value is an ordinary one. A mismatch with the worker that finally claims a
    pack is settled at the claim, which renders and estimates the pack again for it.
    """
    if backend is not None:
        return reader_value(getattr(backend, "lane", None)) or PrivacyLane.LOCAL_ONLY.value
    from aitopsy.pipeline.delta_sources import private_profile_reader  # local: import weight

    if private_profile_reader(config):
        return PrivacyLane.PRIVATE.value
    return PrivacyLane.LOCAL_ONLY.value


def is_transient(exc: BackendError) -> bool:
    cls = getattr(errors, "BackendTransientError", None)
    if cls is not None and isinstance(exc, cls):
        return True
    details = exc.details or {}
    if details.get("transient") or details.get("status") in _TRANSIENT_STATUS:
        return True
    return any(w in exc.message.lower() for w in _TRANSIENT_WORDS)


def backend_failure(
    conn: sqlite3.Connection, row: sqlite3.Row, exc: BackendError, stats: Counter[str]
) -> None:
    """Transient failures back off and refund the attempt; hard ones count toward quarantine."""
    stats["backend_errors"] += 1
    if is_transient(exc):
        stats["transient_errors"] += 1
        stats["_transient_streak"] += 1
        packs.release_lease(conn, row, reason=f"backend (transient): {exc.message}", refund=True)
        if stats["_transient_streak"] >= MAX_BACKEND_ERRORS:
            raise exc
        _sleep(min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** (stats["_transient_streak"] - 1)))
        return
    packs.release_lease(conn, row, reason=f"backend: {exc.message}")
    if stats["backend_errors"] >= MAX_BACKEND_ERRORS:
        raise exc


__all__ = ["MAX_BACKEND_ERRORS", "backend_failure", "is_transient", "pull_lane", "reader_for",
           "submit_lane"]
