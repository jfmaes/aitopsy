"""A string of time and place descriptions must not change who acted."""

import pytest
from test_support_verb_forms import _anchor, _map

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as reading
from aitopsy.policy.support import check_support


def _actor(quote):
    sentence = lex.analyse(quote, evidence=True)
    action = next(role for role in reading.predicates(sentence)
                  if sentence.tokens[role.verb.index].text == "archived")
    return " ".join(sentence.tokens[word.index].text for word in action.actor or ())


@pytest.mark.parametrize("location", [
    "in the office on Monday",
    "at the station on Tuesday",
    "near the data center in Paris",
    "on the review team in London",
    "under the stairs on Friday",
    "at the station inside the gate",
    "in the office at headquarters on Monday",
    "in the building on the third floor at headquarters on Monday",
    "in src/status.py on Tuesday",
    "at 09:00 on Monday",
    "in the office on Monday at 09:00",
    "in the office on Monday at noon",
    "in the office on Monday,",
])
def test_relative_subject_stays_with_its_own_action(location):
    quote = f"The manager emailed the operator {location} who archived src/tools.py."
    assert _actor(quote) == "the operator"
    wrong = "The manager archived src/tools.py."
    correct = "The operator archived src/tools.py."
    assert not check_support(wrong, [quote])
    assert _map(quote, wrong, _anchor(quote))[0] is None
    assert check_support(correct, [quote])
    assert _map(quote, correct, _anchor(quote))[0] is not None
    assert check_support(quote, [quote])


@pytest.mark.parametrize("join", ["to", "from", "with", "for", "of"])
def test_a_named_participant_is_not_a_location(join):
    quote = (f"The manager sent the message {join} the operator in Paris on Friday "
             "who archived src/tools.py.")
    assert _actor(quote) == "the operator"


def test_that_points_to_the_actor_even_after_two_places():
    quote = ("The scheduler notified the worker in the cluster at headquarters "
             "that archived src/tools.py.")
    assert _actor(quote) == "the worker"
    assert not check_support("The scheduler archived src/tools.py.", [quote])
    assert check_support("The worker archived src/tools.py.", [quote])


def test_relative_with_an_explicit_subject_keeps_it():
    quote = ("The manager sent the report to the operator in the office on Monday "
             "that the auditor archived in src/tools.py.")
    assert _actor(quote) == "the auditor"


def test_comma_which_can_describe_the_whole_clause():
    quote = ("The manager emailed the operator in the office on Monday, "
             "which archived src/tools.py.")
    assert _actor(quote) == ""


@pytest.mark.parametrize("source", [
    "The manager emailed the operator who archived src/tools.py.",
    "The manager notified the operator, and the operator archived src/tools.py.",
    "The manager notified the operator in Paris who archived src/tools.py.",
])
def test_a_path_is_the_only_object_but_the_verb_still_names_the_right_actor(source):
    assert not check_support("The manager archived src/tools.py.", [source])
    assert check_support("The operator archived src/tools.py.", [source])


def test_a_long_sequence_of_places_does_not_depend_on_the_recursion_limit():
    quote = ("The manager emailed the operator " + "in the office " * 1200
             + "on Monday who archived src/tools.py.")
    assert _actor(quote) == "the operator"
