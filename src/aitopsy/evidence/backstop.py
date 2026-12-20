"""Cross-session recurrence backstop for user-role blocks, with bounded memory.

A user-role paragraph of at least ``min_chars`` characters seen in ``min_sessions``
distinct trusted sessions is *hot*. Recurrence alone never decides what a hot block is:

* **boilerplate** -- the block recurred inside a mixed message (next to other
  paragraphs) or with an automation signal (:func:`.authorship.automation_signal`:
  harness tags and markup, hooks, injected/hidden/meta transport, peers, slash commands,
  personal data). :meth:`BackstopTracker.hashes` lists these; classification strips them
  as harness context, the historical backstop contract;
* **repeated standalone prompt** -- the block was only ever a whole user message with no
  such signal. A user's most frequent request looks exactly like this, so it is never
  hidden: :meth:`BackstopTracker.repeated` lists it and classification keeps it visible
  but capped at ``human_pasted`` (review-tier evidence) unless the transport attests
  typed input. Repetition never grants authority.

A block's class only ever moves from *repeated* to *boilerplate* (protection wins on new
evidence). Each transition reports the chats already observed with that block
(*witnesses*), so a caller that normalized them before the transition can re-normalize
them with the final classification instead of leaving the classification inconsistent
across chunk boundaries. :meth:`signature` digests the hot blocks of one raw chat and
their class; folding it into the chat's raw digest makes any reuse of an earlier
normalization class-aware.

Memory is bounded: blocks are keyed by 32-byte digests, sessions by a stable 64-bit hash
(:func:`session_key`, identical in every process and run), at most
``min_sessions - 1`` witnesses are kept per cold block and ``witness_cap`` per hot
repeated block, and at most ``max_tracked`` cold blocks are tracked; past that the
oldest blocks seen in a single session are forgotten first (they can then no longer
become hot in this run -- a bounded, conservative degradation).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

from aitopsy.evidence.authorship import BACKSTOP_MIN_SESSIONS, text_signal, transport_signal
from aitopsy.evidence.lineage_links import is_untrusted_store

_HUMAN_ROLES = frozenset({"user", "human"})
DEFAULT_MAX_TRACKED = 250_000
DEFAULT_WITNESS_CAP = 64


def _digest(block: str) -> bytes:
    """Digest of the whitespace-normalized block (``bytes`` of :func:`.authorship.block_hash`)."""
    return hashlib.sha256(" ".join(block.split()).encode("utf-8")).digest()


def session_key(conv: Any) -> int:
    """Stable 64-bit id of a conversation's session (the same in every process and run).

    ``hash(str)`` is salted per process, so a session observed by the parent and by a
    worker, or cached by an earlier run, would count as two distinct sessions.
    """
    text = str(conv.provider_session_id or conv.conv_id)
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def user_blocks(turn: Any) -> list[str]:
    """Non-empty stripped paragraphs of one user-role turn (``[]`` for other roles)."""
    if str(getattr(turn, "role", "") or "").lower() not in _HUMAN_ROLES:
        return []
    return [p.strip() for p in str(turn.text or "").split("\n\n") if p.strip()]


class BackstopTracker:
    """Tracks user-turn paragraph digests across sessions (see module doc)."""

    def __init__(self, *, min_sessions: int = BACKSTOP_MIN_SESSIONS, min_chars: int = 80,
                 max_tracked: int = DEFAULT_MAX_TRACKED,
                 witness_cap: int = DEFAULT_WITNESS_CAP) -> None:
        self._min_sessions = max(2, int(min_sessions))
        self._min_chars = min_chars
        self._max_tracked = max(1, int(max_tracked))
        self._witness_cap = max(1, int(witness_cap))
        # cold digest -> (session hash, conv id, flagged) for a single sighting, promoted to
        # (session hashes, witness conv ids, flagged) on the next distinct one (rare)
        self._cold: dict[bytes, tuple[Any, Any, bool]] = {}
        self._boiler: set[bytes] = set()
        self._repeat: dict[bytes, list[str]] = {}  # hot standalone digest -> witnesses
        self.evicted = 0

    # -- observation -------------------------------------------------------------------
    @classmethod
    def extract_observations(
        cls, convs: Iterable[Any], *, min_chars: int = 80
    ) -> list[tuple[bytes, int, str, bool, bool]]:
        """Extract compact ``(digest, session, conv_id, flagged_turn, text_flagged)`` tuples.

        Pure function safe to run inside worker processes; parent replays the returned list
        via :meth:`replay_observations` in deterministic order.
        """
        obs: list[tuple[bytes, int, str, bool, bool]] = []
        for conv in convs:
            if is_untrusted_store(conv.store_kind):
                continue
            session = session_key(conv)
            for turn in conv.turns:
                blocks = user_blocks(turn)
                if not blocks:
                    continue
                mixed = len(blocks) > 1
                transport = getattr(turn, "transport", None) or {}
                flagged_turn = mixed or cls._transport_flag(turn, transport)
                for block in blocks:
                    if len(block) >= min_chars:
                        obs.append((
                            _digest(block),
                            session,
                            conv.conv_id,
                            flagged_turn,
                            False if flagged_turn else (text_signal(block) is not None),
                        ))
        return obs

    def replay_observations(
        self, observations: Iterable[tuple[bytes, int, str, bool, bool]]
    ) -> list[str]:
        """Replay pre-extracted observations in exact deterministic order."""
        stale: list[str] = []
        for digest, session, conv_id, flagged_turn, text_flagged in observations:
            stale.extend(
                self._see_precomputed(digest, session, conv_id, flagged_turn, text_flagged)
            )
        return stale

    def observe(self, convs: Iterable[Any]) -> list[str]:
        """Record the user blocks of ``convs``; returns chats whose block class changed."""
        stale: list[str] = []
        for conv in convs:
            if is_untrusted_store(conv.store_kind):
                continue
            session = session_key(conv)
            for turn in conv.turns:
                blocks = user_blocks(turn)
                if not blocks:
                    continue
                mixed = len(blocks) > 1
                transport = getattr(turn, "transport", None) or {}
                flagged_turn = mixed or self._transport_flag(turn, transport)
                for block in blocks:
                    if len(block) >= self._min_chars:
                        stale.extend(self._see(_digest(block), block, session, conv.conv_id,
                                               flagged_turn))
        return stale

    @staticmethod
    def _transport_flag(turn: Any, transport: Mapping[str, Any]) -> bool:
        meta = getattr(turn, "meta", None) or {}
        kind = getattr(turn, "kind", None)
        return transport_signal({**meta, **transport}, kind=kind) is not None

    def _see(self, digest: bytes, block: str, session: int, conv_id: str,
             flagged: bool) -> list[str]:
        return self._see_precomputed(digest, session, conv_id, flagged, None, block=block)

    def _see_precomputed(
        self,
        digest: bytes,
        session: int,
        conv_id: str,
        flagged: bool,
        text_flagged: bool | None,
        *,
        block: str = "",
    ) -> list[str]:
        if digest in self._boiler:
            return []
        if digest in self._repeat:
            witnesses = self._repeat[digest]
            if flagged:  # standalone-only no longer: protection wins from now on
                del self._repeat[digest]
                self._boiler.add(digest)
                return [*witnesses, conv_id]
            if len(witnesses) < self._witness_cap:
                witnesses.append(conv_id)
            return []
        entry = self._cold.get(digest)
        if entry is None:
            self._cold[digest] = (session, conv_id, flagged)
            if len(self._cold) > self._max_tracked:
                self._evict()
            return []
        sessions, witnesses, was_flagged = entry
        if isinstance(sessions, int):  # promote a single sighting
            sessions, witnesses = (sessions,), (witnesses,)
        if session not in sessions:
            sessions = (*sessions, session)
        if conv_id not in witnesses and len(witnesses) < self._witness_cap:
            witnesses = (*witnesses, conv_id)
        flagged = was_flagged or flagged
        if len(sessions) < self._min_sessions:
            self._cold[digest] = (sessions, witnesses, flagged)
            return []
        del self._cold[digest]  # hot: classification of earlier observations is now stale
        is_text_sig = (
            text_flagged if text_flagged is not None else (text_signal(block) is not None)
        )
        if flagged or is_text_sig:  # text checked once, when hot
            self._boiler.add(digest)
        else:
            self._repeat[digest] = list(witnesses[: self._witness_cap])
        return [w for w in witnesses if w != conv_id]

    def _evict(self) -> None:
        """Forget the oldest single-session cold blocks (insertion order) down to 3/4."""
        target = (self._max_tracked * 3) // 4
        doomed = []
        for digest, (sessions, _w, _f) in self._cold.items():
            if len(self._cold) - len(doomed) <= target:
                break
            if isinstance(sessions, int) or len(sessions) == 1:
                doomed.append(digest)
        for digest in doomed:
            del self._cold[digest]
        self.evicted += len(doomed)

    # -- classification inputs --------------------------------------------------------
    def hashes(self) -> frozenset[str]:
        """Hot boilerplate block hashes (``block_hash`` hex), stripped as harness context."""
        return frozenset(d.hex() for d in self._boiler)

    def repeated(self) -> frozenset[str]:
        """Hot standalone prompt hashes: visible, capped at ``human_pasted``."""
        return frozenset(d.hex() for d in self._repeat)

    @staticmethod
    def block_digests(raw: Any, *, min_chars: int = 80) -> list[bytes]:
        """Digests of the user blocks of one raw chat that :meth:`signature` looks at."""
        return [_digest(block) for turn in getattr(raw, "turns", ())
                for block in user_blocks(turn) if len(block) >= min_chars]

    def signature(self, raw: Any) -> str | None:
        """Digest of the hot blocks of one raw chat and their class (``None``: none)."""
        return self.signature_of(self.block_digests(raw, min_chars=self._min_chars))

    def signature_of(self, digests: Iterable[bytes]) -> str | None:
        """:meth:`signature` from the chat's :meth:`block_digests` (no text needed)."""
        marks = []
        for digest in digests:
            if digest in self._boiler:
                marks.append("b" + digest.hex()[:16])
            elif digest in self._repeat:
                marks.append("r" + digest.hex()[:16])
        if not marks:
            return None
        return hashlib.sha256("|".join(sorted(marks)).encode("utf-8")).hexdigest()[:32]

    def stats(self) -> dict[str, int]:
        return {"cold": len(self._cold), "boilerplate": len(self._boiler),
                "repeated": len(self._repeat), "evicted": self.evicted}


__all__ = [
    "DEFAULT_MAX_TRACKED", "DEFAULT_WITNESS_CAP", "BackstopTracker", "session_key", "user_blocks",
]
