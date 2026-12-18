"""An unchanged subject label and a new reading do not prove a setting update."""

from __future__ import annotations

import pytest

from aitopsy.pipeline.fold_semantics import Relation, relation, signature


@pytest.mark.parametrize("subject, first, later", [
    ("tier 2", "4.5", "8.5"),
    ("tier 2", "still 4.5", "still 9.5"),
    ("ratio 3", "4%", "10%"),
    ("latency for 10 to 20 workers", "40 ms", "90 ms"),
    ("latency for 10 to 20 workers", "at most 40 ms", "at most 90 ms"),
    ("requests for 10 to 20 projects", "0.5", "0.75"),
    ("latency in region 4 tier 2", "5 seconds", "7 seconds"),
])
def test_keep_the_measurement_name_when_only_the_reading_changes(
    subject: str, first: str, later: str,
) -> None:
    def reading(name: str, value: str):
        return signature(f"{name} {subject} when idle is {value} in src/count.py.")

    a, b = reading("Set", first), reading("Use", later)
    assert relation(a, b) == relation(b, a) == Relation.DISTINCT
    correction = reading("Set", later)
    assert relation(a, correction) == relation(correction, a) == Relation.UPDATE
    assert relation(a, a) == Relation.SAME


@pytest.mark.parametrize("earlier, later", [
    ("Set delay 10", "Configure delay 25"),
    ("Set tier 2", "Configure tier 3"),
    ("Set a timeout of 30 seconds", "Configure a timeout of 60 seconds"),
    ("Set count for 10 to 20 workers", "Configure count for 10 to 25 workers"),
    ("Set count for tier 2 to 4", "Configure count for tier 2 to 8"),
    ("Set count for tier 2 = 4", "Configure count for tier 2 = 8"),
])
def test_real_assignment_with_an_unchanged_threshold_still_updates(
    earlier: str, later: str,
) -> None:
    condition = " when load is at least 80% in src/count.py."
    a, b = signature(earlier + condition), signature(later + condition)
    assert relation(a, b) == relation(b, a) == Relation.UPDATE
