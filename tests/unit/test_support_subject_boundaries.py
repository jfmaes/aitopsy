"""Binding a compound subject to its own verb, including an omitted agent."""

import pytest

from aitopsy.policy.support import check_support


@pytest.mark.parametrize(
    "thing",
    ["weekly sales test results", "regional sales audit logs", "monthly sales release notes",
     "annual sales export files", "daily sales backup copies"],
)
def test_a_verb_in_the_subject_cannot_mask_an_agentless_reversal(thing: str) -> None:
    source = f"The exporter retains {thing} in src/record.py."
    grounded = f"{thing.capitalize()} are retained in src/record.py."
    wrong = f"{thing.capitalize()} are purged in src/record.py."
    assert check_support(grounded, [source])
    assert not check_support(wrong, [source])
    assert not check_support(source, [wrong])
    named = f"{thing.capitalize()} are retained by the exporter in src/record.py."
    assert check_support(source, [named])
    assert check_support(source.replace("retains", "keeps"), [named])


@pytest.mark.parametrize("prep", ["in", "from", "at"])
def test_the_clerk_keeps_the_action_across_a_relative_clause_and_path(prep: str) -> None:
    task = f"{prep} src/path.py sent the report to the controller."
    evidence = f"The clerk, who consulted the auditor, {task}"
    assert check_support(f"The clerk {task}", [evidence])
    assert not check_support(f"The auditor {task}", [evidence])
