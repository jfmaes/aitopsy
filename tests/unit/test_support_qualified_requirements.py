"""An object and its qualifier stay with their own prerequisite."""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as settings
from aitopsy.policy.support import check_support


def _required(text):
    return {(r.axis, r.setting) for r in settings.readings(lex.analyse(text)) if r.required}


@pytest.mark.parametrize("member", [
    "the operator checks the logs in src/errors.py",
    "the board records votes at every meeting",
    "the manager signs the form for each worker",
    "the auditor sends receipts to the clerk",
    "the lead has signed the tag",
    "inspectors have checked the files in the office",
    "the editor files a claim under their name",
    "the vendor files the request in production",
    "the board has approved the review",
    "the validators do not fail",
])
@pytest.mark.parametrize("last", [True, False])
def test_keep_all_three_requirements(member, last):
    first, second = "migrations finish", "replicas catch up"
    if last:
        second, member = member, second
    source = f"When {first}, {member} and {second}, promote src/deploy.py."
    assert check_support(source, [source])
    assert len(_required(source)) == 3
    assert _required(source) == _required(
        f"When {second}, {first}, and {member}, promote src/deploy.py.")
    for rest in [(member, second), (first, member), (first, second)]:
        assert not check_support(f"When {rest[0]} and {rest[1]}, promote src/deploy.py.", [source])


@pytest.mark.parametrize("instead", ["in production", "on staging", "", "for every change"])
def test_a_different_qualifier_is_no_match(instead):
    text = "When tests pass and the auditor checks the logs in staging, release src/build.py."
    altered = text.replace(" in staging", f" {instead}".rstrip())
    assert len(_required(text)) == 2
    assert not check_support(altered, [text])


def test_a_list_of_separate_actions_is_not_a_condition():
    for source in (
        "The lead has signed the tag and the board files a report in staging.",
        "When jobs finish, review the logs in staging and promote the service.",
        "When the worker records votes at each meeting or the clerk signs, proceed.",
    ):
        assert not _required(source)


def test_the_cli_does_not_publish_a_shortened_checklist(tmp_path):
    source = ("When tests pass, the auditor sends receipts to the clerk and replicas catch up, "
              "promote src/deploy.py.")
    shortened = "When tests pass and replicas catch up, promote src/deploy.py."
    assert _deliver(tmp_path / "source", source, source)[1]
    assert not _deliver(tmp_path / "wrong", source, shortened)[1]
