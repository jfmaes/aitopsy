"""A joined rule with its own condition is separate from a list of prerequisites."""

import pytest

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support


@pytest.mark.parametrize(("first", "second"), [
    ("Deploy after the tests pass", "restart after the migration finishes"),
    ("Call the porter before dinner", "ring the chef before lunch"),
    ("Close the gate if the bell rings", "open the garage if the horn sounds"),
    ("Send the invoice when the order arrives", "ship the parcel when the payment clears"),
    ("Pack after the paint dries", "unload after the courier arrives"),
])
def test_one_complete_rule_does_not_drop_a_list_member(first: str, second: str) -> None:
    context = " in src/operations.py."
    whole = f"{first} and {second}{context}"
    for part in (first, second[0].upper() + second[1:]):
        claim = part + context
        changes = force.shifts(lex.analyse(claim), lex.analyse(whole, evidence=True))
        assert not changes
        result = check_support(claim, [whole])
        assert result, result.describe()


@pytest.mark.parametrize(("whole", "part"), [
    ("Print after approval and payment.", "Print after approval."),
    ("Restart after the tests pass and the build finishes.", "Restart after the tests pass."),
    ("Wake the guard if the gate opens and the light flashes.",
     "Wake the guard if the gate opens."),
    ("Release after the tests pass and after the auditors sign.", "Release after the tests pass."),
    ("Call the chef or the porter after approval.", "Call the chef after approval."),
])
def test_an_actual_condition_or_alternative_still_matters(whole: str, part: str) -> None:
    assert not check_support(part, [whole])
