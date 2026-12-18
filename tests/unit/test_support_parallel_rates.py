"""One cited amount may appear in several rates without lending a denominator."""

import pytest
from test_support_verb_forms import _anchor, _map

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_rates as rates
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize(("evidence", "loss"), [
    ("Allow 5 per user and 5 per team in src/upload.py.",
     "Allow 5 per user and 5 in src/upload.py."),
    ("Run once per machine and once per account in src/ci.py.",
     "Run once per machine and once in src/ci.py."),
    ("Keep one per session and one per project in src/audit.py.",
     "Keep one per session and one in src/audit.py."),
    ("Reserve one per company and one slot per region in src/cases.py.",
     "Reserve one per company and one slot in src/cases.py."),
    ("In src/request.py use two credits per user and two credits per sender.",
     "In src/request.py use two credits per user and two credits."),
    ("Use 8 MB per job and 8 MB per process in src/test.py.",
     "Use 8 MB per job and 8 MB in src/test.py."),
    ("In src/data.py allow 3 files per account and 4 files per team.",
     "In src/data.py allow 3 files per team and 4 files per account."),
])
def test_each_repeated_amount_needs_its_own_denominator(evidence, loss):
    ready = lex.analyse(evidence, evidence=True)
    assert rates.dropped(ready.text, [ready]) is None
    assert rates.dropped(loss, [ready]) is not None
    assert check_support(evidence, [evidence])
    assert not check_support(loss, [evidence])
    assert _map(evidence, evidence, _anchor(evidence))[0] is not None
    assert _map(evidence, loss, _anchor(evidence))[0] is None


def test_a_complete_individual_rate_remains_supported():
    source = "Allow 5 per user and 5 per group in src/upload.py."
    assert check_support("Allow 5 per group in src/upload.py.", [source])
    assert not check_support("Allow 5 in src/upload.py.", [source])


def test_a_repeated_denominator_does_not_explain_an_unqualified_second_number():
    source = "The quota is 3 per user and 3 per device in src/files.py."
    context = lex.analyse(source, evidence=True)
    reverse = "The quota is 3 per device and 3 per user in src/files.py."
    assert rates.dropped(reverse, [context]) is None
    assert rates.dropped("The quota is 3 per device and 3 in src/files.py.", [context])


@pytest.mark.parametrize("quantity,unit", [
    ("3 schemas", "DB"), ("two replicas", "Region"), ("40 credits", "hour"),
    ("15 attempts", "week"), ("3 files", "month"), ("4 replicas", "service"),
])
def test_a_denominator_does_not_disappear_after_a_noun_or_in_a_schedule(quantity, unit):
    source = f"Allow {quantity} per {unit} in src/api.py."
    assert check_support(source, [source])
    assert not check_support(f"Allow {quantity} in src/api.py.", [source])


def test_monthly_is_an_equivalent_rate_and_as_per_introduces_a_source():
    assert check_support("Rotate 3 keys monthly in src/keys.py.",
                         ["Rotate 3 keys per month in src/keys.py."])
    assert check_support("Reserve 2 seats in src/app.py.",
                         ["As per QA, reserve 2 seats in src/app.py."])


@pytest.mark.parametrize("spec", [
    "5 downloads per visitor per week",
    "one export per tenant per day",
    "3 transfers per hour per workspace",
])
def test_a_compound_rate_names_the_same_permission_in_either_order(spec):
    head, first, second = spec.split(" per ")
    evidence = f"In src/guest.py allow {spec}."
    reordered = f"In src/guest.py allow {head} per {second} per {first}."
    left, = states.readings(lex.analyse(evidence, evidence=True))
    right, = states.readings(lex.analyse(reordered))
    assert left.setting == right.setting
    assert len([key for key in left.setting if key.startswith("per:")]) == 2
    assert check_support(reordered, [evidence])
    assert _map(evidence, reordered, _anchor(evidence))[0] is not None
    assert not check_support(reordered.replace("allow ", "deny "), [evidence])
    for denominator in (first, second):
        assert not check_support(reordered.replace(" per " + denominator, ""), [evidence])


@pytest.mark.parametrize(("instruction", "terms", "same", "other"), [
    ("Limit 4 images", "for each artist", "per artist", "per group"),
    ("Reserve 5 desks", "for every customer", "per customer", "per room"),
    ("Allow 4 posts", "for each author per day", "per author per day", "per author"),
    ("Write 2 reports", "every week", "weekly", "monthly"),
    ("Run 3 checks", "every night", "nightly", "hourly"),
])
def test_equivalent_wording_keeps_the_bound_quantity(instruction, terms, same, other):
    source = f"{instruction} {terms} in src/limits.py."
    good = f"{instruction} {same} in src/limits.py."
    bad = f"{instruction} {other} in src/limits.py."
    for text, expected in ((good, True), (bad, False), (source.replace(terms + " ", ""), False)):
        assert bool(check_support(text, [source])) == expected
        rows = [{"quote": source, "claim": source}]
        assert bool(fold_text_support("ADD_DECISION", text, rows)) == expected
        assert (_map(source, text, _anchor(source))[0] is not None) == expected


def test_one_rate_cannot_supply_a_different_amount_with_its_denominator():
    source = "Allow 5 images for each artist and 4 prints for each customer in src/limits.py."
    assert not check_support("Allow 4 prints per artist in src/limits.py.", [source])
    assert not check_support("Allow 5 images per customer in src/limits.py.", [source])
