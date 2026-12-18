"""An active restatement keeps the sender even if it changes the verb or adds a subject."""

import pytest
from test_support_verb_forms import _anchor, _map

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support

SOURCE = "The account officers email the warehouse managers about the checklist in src/jobs.py."


@pytest.mark.parametrize("opening", [
    "The warehouse managers write",
    "The warehouse managers send emails",
    "The warehouse managers and the account officers email",
    "The account officers and the warehouse managers email",
    "Warehouse managers write",
    "The warehouse managers regularly write",
    "The warehouse managers forward emails",
    "The warehouse managers dispatch an email",
])
def test_another_sender_is_not_supported(opening):
    claim = f"{opening} about the checklist in src/jobs.py."
    assert not check_support(claim, [SOURCE])
    assert _map(SOURCE, claim, _anchor(SOURCE))[0] is None


@pytest.mark.parametrize("verb, altered", [
    ("brief", "update"),
    ("alert", "notify"),
    ("contact", "write"),
    ("remind", "tell"),
])
def test_action_changes_cannot_reverse_a_recipient(verb, altered):
    evidence = SOURCE.replace("email", verb)
    claim = f"The warehouse managers {altered} about the checklist in src/jobs.py."
    assert not check_support(claim, [evidence])
    assert _map(evidence, claim, _anchor(evidence))[0] is None


@pytest.mark.parametrize("opening", [
    "The account officers email",
    "The warehouse managers receive emails",
    "The warehouse managers are emailed",
])
def test_keep_the_original_direction(opening):
    assert check_support(f"{opening} about the checklist in src/jobs.py.", [SOURCE])


def test_nominal_email_keeps_the_sender_but_has_a_separate_wording_check():
    # The existing modifier check still declines "send emails" for "email".
    # Test the two senders against the direction rule independently of it.
    cited = lex.analyse(SOURCE, evidence=True)
    original = "The account officers send emails about the checklist in src/jobs.py."
    wrong = original.replace("account officers", "warehouse managers")
    assert slots.exchange(lex.analyse(original), cited) is None
    assert slots.exchange(lex.analyse(wrong), cited)
    assert check_support(original, [SOURCE]).reason == "subject"


def test_a_second_clause_names_the_other_actor():
    quote = ("The account officers email the warehouse managers about the checklist, "
             "and the warehouse managers write about the checklist in src/jobs.py.")
    claim = "The warehouse managers write about the checklist in src/jobs.py."
    assert check_support(claim, [quote])


def test_genuinely_shared_subject_keeps_the_action():
    quote = ("The warehouse managers and the account officers email the vendors "
             "about the checklist in src/jobs.py.")
    claim = "The warehouse managers email about the checklist in src/jobs.py."
    assert check_support(claim, [quote])
