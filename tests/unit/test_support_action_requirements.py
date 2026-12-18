"""A list of prerequisites before one command keeps every member.

"When migrations finish, health checks pass, and replicas catch up promote the standby
node": each finite-verb prerequisite (also a phrasal verb, "catch up", "sign off") is one
requirement, like a configured state ("tracing is disabled") or a description ("the server
is ready"), and lists may mix them. A restatement that drops any member is refused,
whatever the internal commas, the comma before the command, the place of the condition,
the order of the members, an article on a subject or a repeated marker. A list that is
not one shared prerequisite (facts, consequences, alternatives, several actions) requires
nothing. Synthetic cases only.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support

POOLS = {
    "actions": ("migrations finish", "health checks pass", "replicas catch up",
                "reviewers sign off"),
    "states": ("tracing is disabled", "mirroring is enabled", "the server is ready",
               "the queue is empty"),
    "mixed": ("the tests pass", "the queue is empty", "reviewers sign off",
              "mirroring is enabled"),
    # Unseen words and roles: another command, other subjects, other particles.
    "unseen": ("backups complete", "the cache warms up", "operators approve",
               "the gateway is idle"),
}
COMMANDS = {
    "actions": "promote the standby node in src/ha.py",
    "states": "archive the snapshots in src/snap.py",
    "mixed": "release the service in src/ship.py",
    "unseen": "restart the gateway in src/gw.py",
}


def _join(terms, oxford, repeat):
    marker = "when " if repeat else ""
    terms = [terms[0], *(marker + t for t in terms[1:])]
    if len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    return ", ".join(terms[:-1]) + (", and " if oxford else " and ") + terms[-1]


def _render(terms, command, *, oxford=False, comma=True, trailing=False, repeat=False):
    clause = _join(terms, oxford, repeat)
    if trailing:
        return f"{command[0].upper()}{command[1:]} when {clause}."
    return f"When {clause}{',' if comma else ''} {command}."


def _required(text):
    return [r for r in states.readings(lex.analyse(text)) if r.required]


# Checks outside this module that refuse some reordered or comma-shifted restatements on
# their own ("When the queue is empty and the tests pass, ..." -> outcome; "When tracing
# is disabled, and mirroring is enabled release ..." -> subject) whether or not a finite
# verb is in the list. A faithful form must never be refused for a condition or a state.
_OTHER_CHECKS = frozenset({"subject", "outcome"})


def _faithful(claim, source):
    verdict = check_support(claim, [source])
    assert verdict or verdict.reason in _OTHER_CHECKS, (claim, source, verdict)
    mine = states.readings(lex.analyse(claim))
    assert not states.missing_condition(mine, lex.analyse(source)), (claim, source)


@pytest.mark.parametrize("pool", sorted(POOLS))
# Two members have no Oxford comma. A trailing condition has no following command.
@pytest.mark.parametrize(("count", "oxford"),
                         [(2, False), (3, False), (3, True), (4, False), (4, True)])
@pytest.mark.parametrize(("comma", "trailing"), [(False, False), (True, False), (True, True)])
def test_every_member_is_required(pool, count, oxford, comma, trailing):
    terms, command = POOLS[pool][:count], COMMANDS[pool]
    source = _render(terms, command, oxford=oxford, comma=comma, trailing=trailing)
    assert len(_required(source)) == count, states.readings(lex.analyse(source))
    assert check_support(source, [source])
    # The same list with other punctuation, or the condition moved, is faithful.
    for other in ({"oxford": not oxford, "comma": comma, "trailing": trailing},
                  {"oxford": oxford, "comma": not comma, "trailing": False},
                  {"oxford": oxford, "comma": True, "trailing": not trailing}):
        _faithful(_render(terms, command, **other), source)
    # Dropping the first, a middle or the last member is refused in either form.
    for n in range(count):
        rest = terms[:n] + terms[n + 1:]
        for form in ({"comma": True}, {"comma": False}, {"trailing": True}):
            if len(rest) == 1 and form.get("comma") is False:
                continue  # "When migrations finish promote ..." has no list to read
            dropped = _render(rest, command, oxford=oxford, **form)
            assert not check_support(dropped, [source]), (dropped, source)


@pytest.mark.parametrize("pool", sorted(POOLS))
def test_order_and_repeated_markers_keep_the_list(pool):
    terms, command = POOLS[pool][:3], COMMANDS[pool]
    source = _render(terms, command, comma=False)
    _faithful(_render(terms[::-1], command), source)
    _faithful(_render(terms, command, repeat=True), source)
    for n in range(3):  # reordered and shortened: still refused
        rest = (terms[:n] + terms[n + 1:])[::-1]
        assert not check_support(_render(rest, command), [source])
    repeated = _render(terms, command, repeat=True, comma=False)
    assert len(_required(repeated)) == 3
    assert not check_support(_render(terms[1:], command, repeat=True), [repeated])


def test_articles_and_requirements_read_alike():
    source = ("When the migrations finish, the health checks pass and the replicas catch up "
              "promote the standby node in src/ha.py.")
    assert {(r.axis, r.setting) for r in _required(source)} == {
        ("do:finish", frozenset({"migration"})),
        ("do:pass", frozenset({"health", "check"})),
        ("do:catch up", frozenset({"replica"})),
    }
    bare = ("When migrations finish, health checks pass and replicas catch up, promote the "
            "standby node in src/ha.py.")
    assert check_support(bare, [source])
    assert not check_support("When migrations finish and replicas catch up, promote the "
                             "standby node in src/ha.py.", [source])


def test_requirement_reads_the_verb_and_its_particle():
    source = ("When reviewers sign off, the tests pass and the queue is empty release the "
              "service in src/ship.py.")
    assert {r.axis for r in _required(source)} == {"do:sign off", "do:pass", "be:empty"}
    # Another verb on the same subject is not the cited prerequisite.
    assert not check_support("When reviewers sign up, the tests pass and the queue is "
                             "empty, release the service in src/ship.py.", [source])


@pytest.mark.parametrize("text", [
    # No command follows: the first clause may be the condition of the others.
    "When migrations finish, health checks pass and replicas catch up.",
    "When migrations finish, health checks pass, and replicas catch up.",
    # Plain facts, in one sentence or apart from the command.
    "Migrations finish, health checks pass, and replicas catch up.",
    "Migrations finish, health checks pass and replicas catch up. Promote the standby node.",
    "When migrations finish, promote the node. Health checks pass and replicas catch up.",
    # Alternatives and a single prerequisite before several actions.
    "When migrations finish or replicas catch up, promote the standby node in src/ha.py.",
    "When migrations finish, promote the standby node, archive the logs and restart workers.",
    "When migrations finish, restart the workers and clear the caches in src/ha.py.",
    # No closing 'and': each comma may open a consequence.
    "When migrations finish, health checks pass, replicas catch up, promote the node.",
    # The verb list never closes into a command.
    "When migrations finish and replicas sync restart workers and clear caches.",
])
def test_not_a_shared_prerequisite(text):
    assert not _required(text), states.readings(lex.analyse(text))


@pytest.mark.parametrize("source, claim", [
    ("Migrations finish, health checks pass, and replicas catch up.",
     "Migrations finish and replicas catch up."),
    ("When migrations finish, health checks pass and replicas catch up.",
     "When migrations finish, replicas catch up."),
    ("Migrations finish, health checks pass and replicas catch up. Promote the standby node "
     "in src/ha.py.", "Promote the standby node in src/ha.py."),
])
def test_selecting_one_fact_stays_supported(source, claim):
    assert check_support(claim, [source])


def test_secondary_material_may_go():
    source = ("When migrations finish, health checks pass, and replicas catch up promote the "
              "standby node in src/ha.py during the nightly window.")
    assert check_support("When migrations finish, health checks pass, and replicas catch up, "
                         "promote the standby node in src/ha.py.", [source])


def test_earlier_state_lists_are_unchanged():
    source = ("When tracing is disabled, mirroring is enabled and the server is ready, "
              "archive the snapshots in src/snap.py.")
    assert len(_required(source)) == 3
    assert not check_support("When tracing is enabled, mirroring is enabled and the server "
                             "is ready, archive the snapshots in src/snap.py.", [source])
    assert not _required("When tracing is disabled, mirroring is enabled, the server is "
                         "ready, archive the logs.")


def test_cli_delivers_the_whole_list_only(tmp_path):
    source = ("When migrations finish, health checks pass, and replicas catch up promote the "
              "standby node in src/ha.py.")
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = ("When migrations finish, health checks pass and replicas catch up, promote "
                "the standby node in src/ha.py.")
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    dropped = "When migrations finish and replicas catch up, promote the standby node in src/ha.py."
    _, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies
