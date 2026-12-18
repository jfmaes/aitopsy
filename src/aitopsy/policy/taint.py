"""Monotonic privacy-lane lattice plus explicit project compartments.

Lanes only ever move upward when data is combined (``CLOUD < LOCAL_ONLY <
PRIVATE``). Independently, every non-cloud label is bound to a project
compartment: two ``LOCAL_ONLY``/``PRIVATE`` projects can never be mixed or read
across. Parameterized ``CLOUD`` knowledge is compartment-free by design.
Unknown provenance is fail-closed: ``PRIVATE`` inside the ``UNKNOWN_PROJECT``
compartment, which cannot be combined with any named project. Store-isolated unknown
compartments (``__unknown__:<store_id>``) are treated identically: private lane only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import PolicyBlockedError

UNKNOWN_PROJECT = "__unknown__"


def is_unknown_compartment(project: str | None) -> bool:
    """``True`` for missing, pooled (``__unknown__``) or store-isolated unknown compartments."""
    return project is None or project == UNKNOWN_PROJECT or project.startswith(
        UNKNOWN_PROJECT + ":"
    )


def lane_of(value: Any) -> PrivacyLane:
    """Coerce a stored lane value; anything unknown or missing is ``PRIVATE``."""
    if isinstance(value, PrivacyLane):
        return value
    if isinstance(value, str):
        try:
            return PrivacyLane(value.strip().lower())
        except ValueError:
            return PrivacyLane.PRIVATE
    return PrivacyLane.PRIVATE


def join_lanes(*lanes: PrivacyLane) -> PrivacyLane:
    """Lattice join (least upper bound); no lanes means unknown, i.e. ``PRIVATE``."""
    if not lanes:
        return PrivacyLane.PRIVATE
    return PrivacyLane.strictest(*lanes)


@dataclass(frozen=True, slots=True)
class TaintLabel:
    """Privacy lane + project compartment attached to every evidence item."""

    lane: PrivacyLane
    project_id: str | None = None

    @classmethod
    def from_provenance(cls, project_id: str | None, lane: Any = None) -> TaintLabel:
        resolved = lane_of(lane)
        project = (project_id or "").strip() or None
        if is_unknown_compartment(project) and resolved is not PrivacyLane.CLOUD:
            return cls(PrivacyLane.PRIVATE if lane is None else resolved,
                       project or UNKNOWN_PROJECT)
        return cls(resolved, project)

    @property
    def compartment(self) -> str | None:
        """``None`` for cloud data; otherwise the isolating project key."""
        if self.lane is PrivacyLane.CLOUD:
            return None
        return self.project_id or UNKNOWN_PROJECT

    def join(self, other: TaintLabel) -> TaintLabel:
        """Combine two labels, refusing cross-compartment mixing."""
        lane = join_lanes(self.lane, other.lane)
        mine, theirs = self.compartment, other.compartment
        if mine is not None and theirs is not None and mine != theirs:
            raise PolicyBlockedError(
                "cross-compartment combination refused",
                details={"rule": "taint.compartment_mix", "compartments": sorted({mine, theirs})},
            )
        project = mine or theirs or self.project_id or other.project_id
        if lane is not PrivacyLane.CLOUD and project is None:
            project = UNKNOWN_PROJECT
        return TaintLabel(lane, project)


def join_labels(*labels: TaintLabel) -> TaintLabel:
    if not labels:
        return TaintLabel(PrivacyLane.PRIVATE, UNKNOWN_PROJECT)
    out = labels[0]
    for label in labels[1:]:
        out = out.join(label)
    return out


def flow_violation(
    label: TaintLabel, *, destination_lane: PrivacyLane, destination_project: str | None
) -> str | None:
    """Return a rule id describing why ``label`` may not flow, else ``None``."""
    if not label.lane.allows(destination_lane):
        return "taint.lane_downgrade"
    compartment = label.compartment
    if compartment is None:
        return None
    if is_unknown_compartment(compartment) and destination_lane is not PrivacyLane.PRIVATE:
        return "taint.unknown_provenance"
    if (destination_project or UNKNOWN_PROJECT) != compartment:
        return "taint.compartment_cross"
    return None


def can_flow(
    label: TaintLabel, *, destination_lane: PrivacyLane, destination_project: str | None
) -> bool:
    return (
        flow_violation(
            label, destination_lane=destination_lane, destination_project=destination_project
        )
        is None
    )


def assert_flow(
    label: TaintLabel, *, destination_lane: PrivacyLane, destination_project: str | None
) -> None:
    """Raise :class:`PolicyBlockedError` (exit 6) when the flow is not permitted."""
    rule = flow_violation(
        label, destination_lane=destination_lane, destination_project=destination_project
    )
    if rule is not None:
        raise PolicyBlockedError(
            f"privacy flow blocked ({rule})",
            details={
                "rule": rule,
                "source_lane": label.lane.value,
                "destination_lane": destination_lane.value,
            },
        )


__all__ = [
    "UNKNOWN_PROJECT",
    "TaintLabel",
    "assert_flow",
    "can_flow",
    "flow_violation",
    "is_unknown_compartment",
    "join_labels",
    "join_lanes",
    "lane_of",
]
