"""An equals sign can assign a value after a label. A clock can label a reading."""

from __future__ import annotations

import pytest

from aitopsy.pipeline.fold_semantics import Relation, relation, signature


@pytest.mark.parametrize("qualifier", ["at 09:00", "in 2024", "for 10 minutes", "at 3 PM"])
@pytest.mark.parametrize("condition", ["when idle", "if offline", "when load is 80%"])
def test_a_numbered_reading_does_not_rename_the_measurement(
    qualifier: str, condition: str,
) -> None:
    tail = f"{qualifier} {condition} is {{}} in src/stats.py."
    before = signature("Set count " + tail.format(4))
    different = signature("Use count " + tail.format(10))
    revised = signature("Set count " + tail.format(10))
    assert relation(before, different) is relation(different, before) is Relation.DISTINCT
    assert relation(before, revised) is relation(revised, before) is Relation.UPDATE


@pytest.mark.parametrize("separator", [" = ", "=", "  =  ", " to "])
@pytest.mark.parametrize("condition", ["when batching is active", "if load is 80%"])
def test_an_explicit_assignment_after_a_label_still_changes_the_setting(
    separator: str, condition: str,
) -> None:
    tail = f"delay for shard 3{separator}{{}} {condition}."
    before = signature("Configure " + tail.format(4))
    after = signature("Set " + tail.format(10))
    restated = signature("Set " + tail.format(4))
    assert relation(before, after) is relation(after, before) is Relation.UPDATE
    assert relation(before, restated) is relation(restated, before) is Relation.SAME


@pytest.mark.parametrize("setting", ["refresh at {}:00", "delay for {} minutes"])
@pytest.mark.parametrize("ending", ["when idle", "when batching is active", "if the flag is true"])
def test_a_conditional_instruction_can_still_take_a_time(setting: str, ending: str) -> None:
    before = signature(f"Set {setting.format(10)} {ending}.")
    after = signature(f"Keep {setting.format(11)} {ending}.")
    assert relation(before, after) is relation(after, before) is Relation.UPDATE
