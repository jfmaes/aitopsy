"""An adjective does not make a time-of-day restriction optional."""

from __future__ import annotations

import pytest

from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize("basis", [
    "The clerk sends signed timesheets from src/sales.py",
    "The clerk sends the recently signed timesheets from src/sales.py",
    "The clerk sends reports from src/sales.py to registered managers",
    "Send the approved sales reports from src/sales.py",
])
@pytest.mark.parametrize("suffix", [
    "at night", "in the morning", "in the evening", "in the afternoon", "during the night",
    "at dawn", "at dusk", "at sunrise", "at sunset",
])
def test_time_of_day_survives_a_participle(basis, suffix):
    full, shorter = f"{basis} {suffix}.", f"{basis}."
    assert check_support(full, [full])
    assert not check_support(shorter, [full])
    assert not fold_text_support("ADD_DECISION", shorter, [{"quote": full, "claim": full}])


@pytest.mark.parametrize("suffix", ["at night", "at dawn", "in the evening", "in the morning"])
def test_a_narrative_time_of_day_can_be_omitted(suffix):
    past = "We sent the signed export notice from src/sales.py"
    assert check_support(past + ".", [f"{past} {suffix}."])
