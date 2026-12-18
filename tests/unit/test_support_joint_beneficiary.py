"""Keep a beneficiary with a coordinated name when a sentence moves it."""

import pytest

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as reading
from aitopsy.policy.support import check_support


@pytest.mark.parametrize(
    "group",
    [
        "the finance and operations team",
        "the design and engineering teams",
        "the research and design team",
        "the coordinator and the director",
        "the support or sales department",
    ],
)
def test_whole_name_moves_with_the_action(group):
    front = f"For {group}, the worker in src/log.py keeps audit logs."
    end = f"The worker in src/log.py keeps audit logs for {group}."
    for quote, claim in ((front, end), (end, front)):
        assert check_support(claim, [quote])
        assert not check_support(claim.replace("keeps", "purges"), [quote])
        sentence = lex.analyse(quote, evidence=True)
        predicate, = reading.predicates(sentence)
        assert predicate.shape == "for"
        assert predicate.recipient is not None
        assert reading.role_text(sentence, predicate.recipient) == group


def test_a_second_action_does_not_become_part_of_a_team_name():
    quote = "The worker in src/log.py keeps logs for the auditor and removes stale files."
    sentence = lex.analyse(quote, evidence=True)
    first, second = reading.predicates(sentence)
    assert first.recipient is not None
    assert reading.role_text(sentence, first.recipient) == "the auditor"
    assert second.recipient is None
    assert not check_support("The auditor in src/log.py removes stale files.", [quote])


@pytest.mark.parametrize("manner", ["design", "default", "hand", "mistake", "chance"])
def test_a_manner_after_by_is_still_not_an_actor(manner):
    sentence = lex.analyse(f"Audit logs are retained by {manner}.", evidence=True)
    predicate, = reading.predicates(sentence)
    assert predicate.passive and predicate.actor is None


@pytest.mark.parametrize("length", ["one day and one night", "two hours", "now"])
def test_a_duration_is_still_not_a_recipient(length):
    sentence = lex.analyse(f"The worker keeps logs for {length}.", evidence=True)
    predicate, = reading.predicates(sentence)
    assert predicate.recipient is None


@pytest.mark.parametrize("role", ["the director", "the coordinator"])
def test_a_joint_beneficiary_cannot_take_the_action(role):
    quote = "For the coordinator and the director, the clerk in src/path.py sends a report."
    claim = f"{role.capitalize()} in src/path.py sends a report."
    assert not check_support(claim, [quote])
