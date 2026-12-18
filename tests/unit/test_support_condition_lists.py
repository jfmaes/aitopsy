"""An 'and' closing a list of conditions requires every member, before or after an action."""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import Evidence, check_support, verbatim_assertion

ACTION = "archive the snapshots in src/snap.py"
TERMS = ("tracing is disabled", "mirroring is enabled", "the server is ready")


@pytest.mark.parametrize("conjunction", [" and ", ", and "])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("marker", ["when", "if", "while", "once"])
@pytest.mark.parametrize("count", [3, 4])
def test_keep_all_requirements(conjunction, trailing, marker, count):
    terms = (*TERMS, "the queue is empty")[:count]

    def render(clause):
        return (f"{ACTION} {marker} {clause}." if trailing
                else f"{marker.title()} {clause}, {ACTION}.")

    source = render(", ".join(terms[:-1]) + conjunction + terms[-1])
    assert len([r for r in states.readings(lex.analyse(source)) if r.required]) == count
    assert check_support(source, [source])
    assert check_support(render(" and ".join(terms)), [source])
    for n in range(count):
        assert not check_support(render(" and ".join(terms[:n] + terms[n + 1:])), [source])


@pytest.mark.parametrize("text", [
    "When the server is ready, mirroring is enabled and tracing is disabled.",
    "If the service is running, the queue is empty, and tracing is enabled.",
    "Tracing is disabled, mirroring is enabled, and the server is ready.",
    "When the server is ready, archive the logs. The queue is empty and tracing is enabled.",
    "When the server is ready, archive the logs; the queue is empty and tracing is enabled.",
    "When tracing is disabled, mirroring is enabled, the server is ready, archive the logs.",
    "When the server is ready, mirroring is enabled or tracing is disabled, archive the logs.",
])
def test_not_a_joint_prerequisite_list(text):
    assert not any(r.required for r in states.readings(lex.analyse(text)))


def test_cli_preserves_all_three(tmp_path):
    source = f"When {TERMS[0]}, {TERMS[1]}, and {TERMS[2]}, {ACTION}."
    faithful = f"When {' and '.join(TERMS)}, {ACTION}."
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    _, missing = _deliver(tmp_path / "dropped", source, f"When {TERMS[0]}, {ACTION}.")
    assert not missing


@pytest.mark.parametrize("opener", ["If", "Whenever", "Unless", "Assuming", "In case"])
@pytest.mark.parametrize("pause", ["", ","])
def test_conditional_outcomes_are_not_assertions(opener, pause):
    source = (f"{opener} the backup is ready, the checks pass, and the queue is empty{pause} "
              "publish the results in src/release.py.")
    quote = Evidence(source)
    assert check_support(source, [quote])
    assert not verbatim_assertion(source, [quote])
    alternative = source.replace("empty, ", "empty ") if pause else source.replace(
        "empty ", "empty, ")
    assert check_support(alternative, [quote])
    for changed in (
        source.replace("pass", "fail"),
        source.replace("publish the results", "published the results"),
        "The checks pass in src/release.py.",
        "The results in src/release.py are published.",
    ):
        assert not check_support(changed, [quote])
    assert not check_support(source, [Evidence("the checks pass", context=source)])
    assert not check_support(source, [Evidence(source, paraphrase=True), Evidence("The draft.")])


def test_preserving_a_condition_cannot_swap_outcomes():
    source = ("If checks fail, exports pass, and the cache is ready, "
              "publish the failure report in src/ci.py.")
    assert check_support(source, [source])
    assert not check_support(source.replace("checks fail, exports pass",
                                            "checks pass, exports fail"), [source])


@pytest.mark.parametrize("state", ["active", "open", "running", "on", "inactive", "closed"])
@pytest.mark.parametrize("ending", [" and ", ", and "])
@pytest.mark.parametrize("command", ["publish the results", "archive the snapshots"])
def test_predicate_before_the_command_still_closes_the_list(state, ending, command):
    terms = ["the service is ready", "tracing is disabled", f"the mirror is {state}"]
    condition = "When " + ", ".join(terms[:2]) + ending + terms[2]
    action = f" {command} in src/release.py."
    source = condition + action
    needed = [r for r in states.readings(lex.analyse(source)) if r.required]
    assert len(needed) == 3
    assert check_support(source, [source])
    assert check_support(condition + "," + action, [source])
    for n in range(3):
        fewer = " and ".join(terms[:n] + terms[n + 1:])
        assert not check_support(f"When {fewer}," + action, [source])


@pytest.mark.parametrize("ending", ["on Linux", "on the main branch", "running the tests",
                                    "running backups", "active members"])
def test_a_state_word_that_takes_an_object_stays_with_it(ending):
    text = f"When the service is ready and the workers are {ending}, publish the results."
    assert not any(r.word in {"on", "running", "active"}
                   for r in states.readings(lex.analyse(text)))


def test_conditional_wording_survives_review(tmp_path):
    source = ("If the server is ready, the checks pass, and the queue is empty, "
              "publish the results in src/release.py.")
    accepted, bodies = _deliver(tmp_path / "quoted", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    for label, changed in (("fact", "The checks pass in src/release.py."),
                           ("change", source.replace("pass", "fail"))):
        assert not _deliver(tmp_path / label, source, changed)[1]
