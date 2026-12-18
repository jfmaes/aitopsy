"""Read-time proposal visibility: one rule for ``proposals list|show``, ``apply``, both
reports, compaction and (via :meth:`ProposalGuard.visible`) the MCP briefing.

A proposal is **withdrawn** -- left out of every list and report, refused by ``show`` and by
``apply --preview`` / ``--commit`` before any cached patch is loaded or compiled -- when
anything it was built from is withdrawn or ineligible:

* **suppressed or restricted evidence** (the shared :class:`~aitopsy.mcp.guard.EvidenceGuard`:
  overlapping turn ranges, whole conversations, exact refs and evidence digests,
  restricted workspaces and projects) in its evidence sample (``evidence_json``), in
  *any* friction event recorded for its group -- not only the bounded sample: a grouped
  proposal's title, score and steps may derive from every member -- including the
  observed checks a member contributes to a skill gate, or in the evidence its cached
  patch was compiled from (the patch document's ``evidence``; a legacy patch without it
  counts as compiled from the whole group);
* **concealed evidence**: a member that carries text derived from its cited turn (a claim,
  prompt, quote, steps -- not a customization finding, whose text comes from files) cites
  reasoning, ``meta``, hidden, truncated or unknown turns;
* **personal content** (:func:`~aitopsy.utilization.eligibility.personal_text`): its title or
  predicate, a member's own text, a member bucketed ``personal``, or a line its cached patch
  would add.

Nothing here writes. Withdrawal is monotonic while the recorded evidence stays: a proposal
whose group touched suppressed evidence stays withdrawn. An applied proposal remains
revertible -- ``aitopsy revert <journal>`` never reads the proposal -- and :meth:`refusal`
names the journal to revert.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.errors import PolicyBlockedError
from aitopsy.utilization.eligibility import PERSONAL_BUCKETS, personal_text
from aitopsy.utilization.project_scope import ScopeResolver
from aitopsy.utilization.scoring import (
    actuator_for,
    pattern_key,
    proposal_id_for,
    proposal_id_for_event,
    scope_of,
)

WITHDRAWN = "evidence.withdrawn"
HIDDEN = "evidence.hidden"
PERSONAL = "proposal.personal"
MALFORMED = "evidence.malformed"
_TEXT_KEYS = ("claim", "prompt", "quote", "intent", "rule_text", "text", "description")


@dataclass(frozen=True, slots=True)
class Verdict:
    withdrawn: bool
    rule: str = ""

    @property
    def visible(self) -> bool:
        return not self.withdrawn


_OK = Verdict(False)


def _refs(raw: Any) -> list[str] | None:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    return value


def _payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _event(row: sqlite3.Row) -> FrictionEvent | None:
    try:
        span = SpanRef.parse(row["span_ref"]) if row["span_ref"] else None
        return FrictionEvent(
            str(row["friction_id"]), DetectorId(row["detector_id"]), str(row["conv_id"]),
            float(row["severity"]), row["episode_id"], row["task_class"], span, row["ts"],
            _payload(row["payload_json"]),
        )
    except Exception:  # an unreadable legacy row is still a member (checked by its refs)
        return None


def _texts(payload: dict[str, Any]) -> list[str]:
    out = [str(payload[k]) for k in _TEXT_KEYS if isinstance(payload.get(k), str)]
    steps = payload.get("steps")
    if isinstance(steps, list):
        out.extend(str(s) for s in steps if isinstance(s, str))
    return out


def _added_lines(doc: dict[str, Any]) -> str:
    lines = []
    for patch in doc.get("patches") or ():
        diff = patch.get("unified_diff") if isinstance(patch, dict) else None
        for line in str(diff or "").splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                lines.append(line[1:])
    return "\n".join(lines)


@dataclass(slots=True)
class ProposalGuard:
    """Withdrawal verdicts for proposals on one board (load once per command/request)."""

    conn: sqlite3.Connection
    evidence: Any  # aitopsy.mcp.guard.EvidenceGuard
    resolver: ScopeResolver
    objects_dir: Path | None = None
    _groups: dict[str, dict[str, list[sqlite3.Row]]] = field(default_factory=dict)
    _cache: dict[str, Verdict] = field(default_factory=dict)

    @classmethod
    def load(cls, conn: sqlite3.Connection, config: Any = None,
             objects_dir: str | Path | None = None) -> ProposalGuard:
        from aitopsy.mcp.guard import EvidenceGuard

        return cls(conn, EvidenceGuard.load(conn, config, ""), ScopeResolver.from_board(conn),
                   Path(objects_dir) if objects_dir else None)

    # -- group membership --------------------------------------------------------------
    def _index(self, detector: str) -> dict[str, list[sqlite3.Row]]:
        if detector not in self._groups:
            groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
            for row in self.conn.execute(
                "SELECT * FROM friction_events WHERE detector_id = ? ORDER BY friction_id",
                (detector,),
            ):
                event = _event(row)
                if event is None:
                    continue
                ids = {proposal_id_for_event(event, self.resolver),
                       proposal_id_for(scope_of(event), event.detector, actuator_for(event),
                                       pattern_key(event))}
                for pid in ids - {None}:
                    groups[str(pid)].append(row)
            self._groups[detector] = dict(groups)
        return self._groups[detector]

    def members(self, row: sqlite3.Row, refs: list[str] | None = None) -> list[sqlite3.Row]:
        """Every friction event recorded for the proposal's group (plus its cited sample)."""
        detector = str(row["detector_id"])
        found = {str(m["friction_id"]): m for m in self._index(detector).get(
            str(row["proposal_id"]), ())}
        cited = refs if refs is not None else (_refs(row["evidence_json"]) or [])
        for start in range(0, len(cited), 400):
            batch = cited[start:start + 400]
            marks = ", ".join("?" for _ in batch)
            for m in self.conn.execute(
                f"SELECT * FROM friction_events WHERE detector_id = ? AND span_ref IN ({marks})",
                (detector, *batch),
            ):
                found.setdefault(str(m["friction_id"]), m)
        return [found[k] for k in sorted(found)]

    # -- verdicts ----------------------------------------------------------------------
    def _blocked(self, raw: object) -> bool:
        return self.evidence.ref_blocked(self.conn, raw)

    def _patch_doc(self, digest: str) -> dict[str, Any] | None:
        from aitopsy.board.objects import ObjectStore

        try:
            doc = ObjectStore(self.conn, overflow_dir=self.objects_dir).get_json(digest)
        except Exception:  # a missing patch cannot leak; apply reports it on its own
            return None
        return doc if isinstance(doc, dict) else None

    def _verdict(self, row: sqlite3.Row) -> Verdict:
        refs = _refs(row["evidence_json"])
        if refs is None:
            return Verdict(True, MALFORMED)
        project = row["project_key"] if "project_key" in row.keys() else None  # noqa: SIM118
        if project and self.evidence.matcher.match_key(str(project)):
            return Verdict(True, WITHDRAWN)
        if refs and self.evidence.refs_blocked(self.conn, refs):
            return Verdict(True, WITHDRAWN)
        if personal_text(row["title"]) or personal_text(row["opportunity_predicate"]):
            return Verdict(True, PERSONAL)
        for member in self.members(row, refs):
            conv = str(member["conv_id"])
            if self.evidence.conversation_blocked(self.conn, conv) or (
                member["span_ref"] and self._blocked(member["span_ref"])
            ):
                return Verdict(True, WITHDRAWN)
            payload = _payload(member["payload_json"])
            checks = payload.get("verified_commands")  # spans a skill gate cites
            if isinstance(checks, list) and any(
                isinstance(c, dict) and c.get(key) and self._blocked(c[key])
                for c in checks for key in ("span_ref", "call_span_ref")
            ):
                return Verdict(True, WITHDRAWN)
            texts = _texts(payload)
            if str(payload.get("bucket") or "").lower() in PERSONAL_BUCKETS or any(
                personal_text(t) for t in texts
            ):
                return Verdict(True, PERSONAL)
            derived = payload.get("source") != "customization"  # file text, not the turn's
            if texts and derived and member["span_ref"] and self.evidence.refs_hidden(
                self.conn, [str(member["span_ref"])]
            ):
                return Verdict(True, HIDDEN)
        if row["patch_hash"]:
            doc = self._patch_doc(str(row["patch_hash"]))
            if doc is not None:
                cited = doc.get("evidence")
                if isinstance(cited, list) and any(self._blocked(r) for r in cited):
                    return Verdict(True, WITHDRAWN)
                if personal_text(_added_lines(doc)):
                    return Verdict(True, PERSONAL)
        return _OK

    def verdict(self, row: sqlite3.Row) -> Verdict:
        pid = str(row["proposal_id"])
        if pid not in self._cache:
            self._cache[pid] = self._verdict(row)
        return self._cache[pid]

    def visible(self, row: sqlite3.Row) -> bool:
        return self.verdict(row).visible

    def refusal(self, row: sqlite3.Row) -> PolicyBlockedError:
        """The error ``show``/``apply`` raise for a withdrawn proposal (no proposal text)."""
        verdict = self.verdict(row)
        details: dict[str, Any] = {"rule": verdict.rule or WITHDRAWN,
                                   "proposal_id": str(row["proposal_id"]),
                                   "status": str(row["status"])}
        journal = self.conn.execute(
            "SELECT revert_bundle_hash FROM interventions WHERE proposal_id = ? "
            "AND revert_bundle_hash IS NOT NULL ORDER BY created_at DESC LIMIT 1",
            (str(row["proposal_id"]),),
        ).fetchone()
        if journal is not None:
            details["revert_hint"] = f"aitopsy revert {journal[0]}"
        return PolicyBlockedError(
            f"proposal {row['proposal_id']} is withdrawn: it rests on suppressed, restricted, "
            "concealed or personal evidence",
            details=details,
        )


def live_friction_metrics(conn: sqlite3.Connection, config: Any = None) -> dict[str, Any]:
    """Per-detector friction counts without events resting on withdrawn evidence."""
    from aitopsy.mcp.guard import EvidenceGuard

    guard = EvidenceGuard.load(conn, config, "")
    acc: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in conn.execute("SELECT detector_id, conv_id, severity, span_ref FROM friction_events"):
        if guard.conversation_blocked(conn, str(row["conv_id"])) or (
            row["span_ref"] and guard.ref_blocked(conn, row["span_ref"])
        ):
            continue
        acc[str(row["detector_id"])].append((str(row["conv_id"]), float(row["severity"])))
    out: dict[str, dict[str, Any]] = {}
    for det in DetectorId:
        rows = acc.get(det.value, [])
        out[det.value] = {
            "events": len(rows),
            "conversations": len({c for c, _ in rows}),
            "mean_severity": round(sum(v for _, v in rows) / len(rows), 4) if rows else 0.0,
        }
    return out


def visible_rows(conn: sqlite3.Connection, rows: list[sqlite3.Row], config: Any = None,
                 objects_dir: str | Path | None = None) -> list[sqlite3.Row]:
    """``rows`` minus every withdrawn proposal (order kept)."""
    guard = ProposalGuard.load(conn, config, objects_dir)
    return [r for r in rows if guard.visible(r)]


__all__ = [
    "HIDDEN",
    "MALFORMED",
    "PERSONAL",
    "WITHDRAWN",
    "ProposalGuard",
    "Verdict",
    "live_friction_metrics",
    "visible_rows",
]
