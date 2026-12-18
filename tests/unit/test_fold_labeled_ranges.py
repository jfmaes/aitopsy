"""A range of quantities, or a label followed by a modifier, names the measured subject (synthetic).

"Set count for 10 ms to 40 ms requests when idle is 4" names a measurement whose subject
is a range of durations; "for 1.5 to 2.5 workers" is a decimal range and "tier 2 in
production when ..." is a label followed by a prepositional modifier. None of these is a
value the generic head word assigns, so "Use count for 10 ms to 40 ms requests when idle
is 9" is another measurement and both stay current. A correction of the same
measurement, an equivalent spelling, and a real assignment ("to 4", "= 4", a value
right after the verb) still update or match as before.
"""

from __future__ import annotations

import pytest

from aitopsy.pipeline import fold_semantics as fs
from aitopsy.pipeline.fold_semantics import Relation, relation, signature

# Two measurements that differ only in the head word and the reading.
MEASUREMENTS = {
    "seconds_range": ("Set latency for 5 s to 30 s jobs when idle is 4 in src/q.py.",
                      "Use latency for 5 s to 30 s jobs when idle is 7 in src/q.py."),
    "decimal_range": ("Set quota for 0.5 to 1.5 cores when busy is 3 in src/q.py.",
                      "Keep quota for 0.5 to 1.5 cores when busy is 8 in src/q.py."),
    "mixed_range": ("Set count for 10 to 40 ms requests when idle is 4 in src/q.py.",
                    "Use count for 10 to 40 ms requests when idle is 9 in src/q.py."),
    "bytes_range": ("Define limit for 1 GiB to 4 GiB uploads if busy is 40 in src/q.py.",
                    "Apply limit for 1 GiB to 4 GiB uploads if busy is 60 in src/q.py."),
    "label_modifier": ("Set tier 3 on edge nodes when idle is 6 in src/q.py.",
                       "Use tier 3 on edge nodes when idle is 11 in src/q.py."),
    "label_article_modifier": ("Set shard 4 in the eu region unless paused is 20 in src/q.py.",
                               "Keep shard 4 in the eu region unless paused is 30 in "
                               "src/q.py."),
    "label_two_modifiers": ("Set pool 5 in staging on weekdays when idle is 2 in src/q.py.",
                            "Use pool 5 in staging on weekdays when idle is 5 in src/q.py."),
}
# The same shapes measured as a quantity with a unit: kept apart through the shared labels.
UNIT_READINGS = {
    "label_modifier_unit": ("Set pool 5 in staging when idle is 30 seconds in src/q.py.",
                            "Use pool 5 in staging when idle is 45 seconds in src/q.py."),
    "decimal_range_unit": ("Set latency for 1.5 to 2.5 workers when idle is 40 ms in "
                           "src/q.py.",
                           "Use latency for 1.5 to 2.5 workers when idle is 90 ms in "
                           "src/q.py."),
    "unit_range_unit": ("Set latency for 3 kg to 6 kg parcels when idle is 2 s in src/q.py.",
                        "Use latency for 3 kg to 6 kg parcels when idle is 5 s in src/q.py."),
}
# Corrections of one measurement and real assignments: the later replaces the earlier.
UPDATES = {
    "same_range": ("Set latency for 5 s to 30 s jobs when idle is 4 in src/q.py.",
                   "Set latency for 5 s to 30 s jobs when idle is 7 in src/q.py."),
    "same_modifier": ("Set tier 3 on edge nodes when idle is 6 in src/q.py.",
                      "Set tier 3 on edge nodes when idle is 11 in src/q.py."),
    "same_unit_reading": ("Use pool 5 in staging when idle is 30 seconds in src/q.py.",
                          "Use pool 5 in staging when idle is 45 seconds in src/q.py."),
    "to_after_modifier": ("Set tier 2 in production to 4 when idle is 40 ms in src/q.py.",
                          "Configure tier 2 in production to 8 when idle is 40 ms in "
                          "src/q.py."),
    "equals_after_modifier": ("Set tier 2 in production = 4 when idle is 9 in src/q.py.",
                              "Configure tier 2 in production = 8 when idle is 9 in "
                              "src/q.py."),
    "article_to": ("Set the delay to 4 when the load is 40 ms in src/q.py.",
                   "Configure the delay to 10 when the load is 40 ms in src/q.py."),
    "changed_label_unit_threshold": ("Set delay 10 in production when load is 80% in "
                                     "src/q.py.",
                                     "Configure delay 25 in production when load is 80% in "
                                     "src/q.py."),
    "changed_range_unit_threshold": ("Set count for 10 ms to 40 ms requests when load is at "
                                     "least 80% in src/q.py.",
                                     "Configure count for 10 ms to 60 ms requests when load "
                                     "is at least 80% in src/q.py."),
    "no_measurement": ("Set tier 2 in production when batching is active.",
                       "Configure tier 3 in production when batching is active."),
    "direct_value": ("Use 4 workers in production when idle is 10 in src/q.py.",
                     "Set 8 workers in production when idle is 10 in src/q.py."),
}
# One statement spelled two ways.
EQUIVALENT = {
    "unit_words": ("Set count for 10 ms to 40 ms requests when idle is 4 in src/q.py.",
                   "Set count for 10 milliseconds to 40 milliseconds requests when idle is 4 "
                   "in src/q.py."),
    "spacing": ("Set tier 3 on edge nodes when idle is 6 in src/q.py.",
                "Set tier 3 on  edge nodes when idle is   6 in src/q.py."),
}


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_a_labelled_range_or_modified_label_is_not_a_setting_verb(case: str) -> None:
    first, second = MEASUREMENTS[case]
    a, b = signature(first), signature(second)
    assert a.verbs == b.verbs == frozenset(), case
    assert fs._swaps(a, b) == fs._swaps(b, a) == 0
    assert not fs.same_subject(a, b) and not fs.same_subject(b, a)
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize("case", sorted(UNIT_READINGS))
def test_a_unit_reading_keeps_the_shared_labels_apart(case: str) -> None:
    first, second = UNIT_READINGS[case]
    a, b = signature(first), signature(second)
    assert a.head_labels and a.head_labels == b.head_labels, case
    assert fs._swaps(a, b) == fs._swaps(b, a) == 0
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize("case", sorted(UPDATES))
def test_a_correction_or_assignment_still_updates(case: str) -> None:
    first, second = UPDATES[case]
    assert _both(first, second) == (Relation.UPDATE,) * 2, case


@pytest.mark.parametrize("case", sorted(EQUIVALENT))
def test_an_equivalent_spelling_is_the_same_statement(case: str) -> None:
    first, second = EQUIVALENT[case]
    assert _both(first, second) == (Relation.SAME,) * 2, case


@pytest.mark.parametrize("text", [
    "Set tier 2 in production.",                          # no condition
    "Set tier 2 in production when idle.",                # nothing measured
    "Set count for 10 ms to 40 ms requests.",             # no condition
    "Set count for 10 ms to 40 ms when idle is 4.",       # no noun closes the range
    "Set tier 2 in production to 4 when idle is 9.",      # "to" assigns
])
def test_without_a_labelled_measurement_the_head_stays_a_verb(text: str) -> None:
    assert signature(text).verbs == frozenset({fs.stem("set")}), text


def test_a_restatement_is_the_same_statement() -> None:
    for first, second in (*MEASUREMENTS.values(), *UNIT_READINGS.values()):
        for text in (first, second):
            assert relation(signature(text), signature(text)) == Relation.SAME, text
