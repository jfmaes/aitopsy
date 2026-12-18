"""An ordinary check may genuinely recur even with exactly the same output."""
from __future__ import annotations

import pytest

from aitopsy.evidence import RawConversation, RawTurn, normalize_batch


def _session(name: str, when: str | None, *, tail: bool, exported: bool = False) -> RawConversation:
    rows = [
        RawTurn("user", "Check the invoice import.", "L1", ts="2026-03-01T10:00:00Z"),
        RawTurn("assistant", "I checked src/invoice.py and ran the test.", "L2", ts=when),
    ]
    if tail:
        rows.append(RawTurn("user", "Keep this fix for the next export.", "L3",
                            ts="2026-03-07T10:10:00Z"))
    return RawConversation(name, "fixture", "claude_export" if exported else "claude_code",
                           rows, project_id="fixture", native_id=name)


@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize(("when", "exported", "expected"), [
    ("2026-03-02T10:01:00Z", False, 2),
    ("2026-03-01T10:01:01Z", False, 2),
    ("2026-03-01T10:01:00Z", False, 1),
    ("2026-03-01T11:01:00+01:00", False, 1),
    (None, False, 2),
    ("2026-03-02T10:01:00Z", True, 1),
])
def test_occurrence_time_is_evidence_for_native_checks(
    tail: bool, when: str | None, exported: bool, expected: int,
) -> None:
    result = normalize_batch([
        _session("first", "2026-03-01T10:01:00Z", tail=False, exported=exported),
        _session("next", when, tail=tail, exported=exported),
    ])
    kept = [c for c in result.conversations if c.duplicate is None]
    assert len(kept) == expected
    if len(kept) == 2:
        assert all(c.lineage is None or c.lineage.shared_turns <= 1 for c in kept)
