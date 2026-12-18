"""A number or range inside a measurement's subject is not a value a verb assigns (synthetic).

"Set tier 2 when idle is 4" names a measurement ("Set tier 2") whose value follows a
condition. The label "2" closes the noun phrase and "for 10 to 20 workers" is a range in a
prepositional modifier: neither is a value assigned by "Set". When the condition measures a
bare count, the head word is therefore a subject word and "Use tier 2 when idle is 10" is a
different measurement, so both stay current. An explicit assignment ("to 2", "= 2"), a
value right after the verb, a quantity with a unit, a label followed by "to", a threshold
with a unit ("when load is 80%") and a condition with no numeric measurement ("when
batching is active") are still read as imperatives and still update.
"""

from __future__ import annotations

import pytest

from aitopsy.pipeline import fold_semantics as fs
from aitopsy.pipeline.fold_semantics import Relation, relation, signature

# Two measurements that differ in the generic head word and in the measured value.
MEASUREMENTS = {
    "range_for": ("Set count for 10 to 20 workers when idle is 4 in src/c.py.",
                  "Use count for 10 to 20 workers when idle is 10 in src/c.py."),
    "terminal_label": ("Set tier 2 when idle is 4 in src/c.py.",
                       "Use tier 2 when idle is 10 in src/c.py."),
    "terminal_count": ("Set count 3 when idle is 4 in src/c.py.",
                       "Use count 3 when idle is 10 in src/c.py."),
    "range_across": ("Set count across 10 to 20 workers when idle is 4 in src/c.py.",
                     "Use count across 10 to 20 workers when idle is 10 in src/c.py."),
    "range_of": ("Set count of 15 to 20 workers when idle is 4 in src/c.py.",
                 "Use count of 15 to 20 workers when idle is 10 in src/c.py."),
    "number_words": ("Set tier two when idle is four in src/c.py.",
                     "Use tier two when idle is ten in src/c.py."),
    "number_word_range": ("Define quota for ten to twenty workers if busy is 40 in src/q.py.",
                          "Keep quota for ten to twenty workers if busy is 60 in src/q.py."),
    "compound_label": ("Set region 2 tier 3 when idle is 4 in src/c.py.",
                       "Apply region 2 tier 3 when idle is 10 in src/c.py."),
    "hyphen_label": ("Set pool-size tier 2 unless paused is 40 in src/c.py.",
                     "Keep pool-size tier 2 unless paused is 60 in src/c.py."),
    "range_two_nouns": ("Set count for 10 to 20 worker nodes when idle is 4 in src/c.py.",
                        "Use count for 10 to 20 worker nodes when idle is 10 in src/c.py."),
    "qualified_measure": ("Set tier 2 when idle is at most 4 in src/c.py.",
                          "Use tier 2 when idle is at most 10 in src/c.py."),
    "equal_value": ("Set tier 2 when idle is 4 in src/c.py.",
                    "Use tier 2 when idle is 4 in src/c.py."),
    "equal_range": ("Set count for 10 to 20 workers when idle is 4 in src/c.py.",
                    "Use count for 10 to 20 workers when idle is 4 in src/c.py."),
}

# Imperatives that assign a value: the later statement is a new version of the earlier.
UPDATES = {
    "to": ("Set tier to 2 when idle is 4 in src/c.py.",
           "Configure tier to 3 when idle is 4 in src/c.py."),
    "equals": ("Set tier = 2 when idle is 4 in src/c.py.",
               "Configure tier = 3 when idle is 4 in src/c.py."),
    "no_measurement": ("Set delay 10 when batching is active.",
                       "Configure delay 25 when batching is active."),
    "label_then_to": ("Set count for shard 3 to 4 workers when idle is 10 in src/c.py.",
                      "Configure count for shard 3 to 8 workers when idle is 10 in src/c.py."),
    "direct_value": ("Use 4 workers when idle is 10 in src/c.py.",
                     "Set 8 workers when idle is 10 in src/c.py."),
    "unit_value": ("Set timeout 30s when idle is 4 in src/c.py.",
                   "Configure timeout 60s when idle is 4 in src/c.py."),
    "label_inside_to": ("Set tier 2 timeout to 30s when idle is 4 in src/c.py.",
                        "Configure tier 2 timeout to 60s when idle is 4 in src/c.py."),
    "article": ("Set the delay to 4 when the load is 40 in src/c.py.",
                "Configure the delay to 10 when the load is 40 in src/c.py."),
    # A threshold with a unit conditions an assignment; it measures no labelled subject.
    "label_unit_threshold": ("Set tier 2 when load is 80% in src/c.py.",
                             "Configure tier 3 when load is 80% in src/c.py."),
    "range_unit_threshold": ("Set count for 10 to 20 workers when load is at least 80% in "
                             "src/c.py.",
                             "Configure count for 10 to 30 workers when load is at least 80% "
                             "in src/c.py."),
}

# One measurement, one head word, another measured value: still an update.
SAME_METRIC = {
    "range": ("Set count for 10 to 20 workers when idle is 4 in src/c.py.",
              "Set count for 10 to 20 workers when idle is 10 in src/c.py."),
    "label": ("Set tier 2 when idle is 4 in src/c.py.",
              "Set tier 2 when idle is 10 in src/c.py."),
    "number_words": ("Use tier two when idle is four in src/c.py.",
                     "Use tier two when idle is ten in src/c.py."),
    "qualifier": ("Set tier 2 when idle is at most 4 in src/c.py.",
                  "Set tier 2 when idle is at least 4 in src/c.py."),
}


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize("case", sorted(MEASUREMENTS))
def test_a_numbered_subject_before_a_measured_condition_is_not_a_setting_verb(
    case: str,
) -> None:
    first, second = MEASUREMENTS[case]
    a, b = signature(first), signature(second)
    assert a.verbs == b.verbs == frozenset(), case
    assert fs._swaps(a, b) == fs._swaps(b, a) == 0
    assert not fs.same_subject(a, b) and not fs.same_subject(b, a)
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize("case", sorted(UPDATES))
def test_an_explicit_assignment_still_updates(case: str) -> None:
    first, second = UPDATES[case]
    a, b = signature(first), signature(second)
    assert a.verbs and b.verbs, case
    assert fs._swaps(a, b) == 1
    assert _both(first, second) == (Relation.UPDATE,) * 2, case


@pytest.mark.parametrize("case", sorted(SAME_METRIC))
def test_a_changed_measurement_of_the_same_subject_still_updates(case: str) -> None:
    first, second = SAME_METRIC[case]
    assert signature(first).frame == signature(second).frame
    assert _both(first, second) == (Relation.UPDATE,) * 2, case


def test_restating_a_numbered_measurement_is_the_same_statement() -> None:
    text = MEASUREMENTS["terminal_label"][0]
    assert _both(text, text.replace(" is 4", "  is   4")) == (Relation.SAME,) * 2


@pytest.mark.parametrize("text", [
    "Set tier 2 when idle in src/c.py.",          # no copula: nothing measured
    "Set tier 2 when idle is high in src/c.py.",  # a copula without a number
    "Set tier 2.",                                 # no condition at all
    "Set count for 10 to 20 workers.",
])
def test_without_a_numeric_measurement_the_head_stays_a_verb(text: str) -> None:
    assert signature(text).verbs == frozenset({fs.stem("set")}), text


def test_an_unlabelled_range_after_a_preposition_stays_an_assignment() -> None:
    """Inherent ambiguity: "for 10 to 20" with no noun may be "(for 10) to 20"; the
    assignment reading is kept, so a restatement with another verb still updates."""
    first = "Set count for 10 to 20 when idle is 4 in src/c.py."
    second = "Configure count for 10 to 25 when idle is 4 in src/c.py."
    assert signature(first).verbs and signature(second).verbs
    assert _both(first, second) == (Relation.UPDATE,) * 2
