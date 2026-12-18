"""A list of prerequisites after a temporal or conditional opener keeps every member.

"Promote X only after A, B, and C" is a rule: a restatement that names only A and B drops
a prerequisite. Reordering the complete list keeps it. A past report ("We promoted X after
A, B, and C") may be restated with a partial selection, which is still true.
"""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support

# Finite clauses and gerund action groups, each with its own actor or object.
CLAUSES = (
    ("the gateway quiesces", "the archivist notarizes the bundle", "replicas catch up"),
    ("migrations finish", "smoke tests pass", "the lead signs the tag"),
)
ACTIONS = (
    ("notarizing the bundle", "quiescing the gateway", "rotating the keys"),
    ("signing the artifact", "passing smoke tests", "tagging the commit"),
)
COMMAND = "promote the release in src/deploy.py"


def _join(members, oxford):
    if len(members) == 2:
        return " and ".join(members)
    return ", ".join(members[:-1]) + ("," if oxford else "") + " and " + members[-1]


def _render(opener, members, *, leading, oxford=True, only=False):
    lst = _join(members, oxford)
    if leading:
        return f"{opener.title()} {lst}, {COMMAND}."
    return f"{COMMAND[0].upper()}{COMMAND[1:]} {'only ' if only else ''}{opener} {lst}."


CASES = [
    (opener, members, leading, oxford, only)
    for opener in ("after", "before", "once", "when")
    for members in CLAUSES + ACTIONS
    for leading in (True, False)
    for oxford in (True, False)
    for only in ((False, True) if not leading else (False,))
    if not (opener in ("once", "when") and members in ACTIONS)
]


@pytest.mark.parametrize(("opener", "members", "leading", "oxford", "only"), CASES)
def test_every_member_is_required(opener, members, leading, oxford, only):
    source = _render(opener, members, leading=leading, oxford=oxford, only=only)
    required = [r for r in states.readings(lex.analyse(source)) if r.required]
    assert len(required) == 3, (source, required)
    assert check_support(source, [source])
    for n in range(3):
        fewer = members[:n] + members[n + 1:]
        dropped = _render(opener, fewer, leading=leading, oxford=oxford, only=only)
        assert not check_support(dropped, [source]), dropped


@pytest.mark.parametrize("opener", ["after", "before"])
@pytest.mark.parametrize("members", CLAUSES + ACTIONS)
@pytest.mark.parametrize("leading", [True, False])
def test_a_complete_reordering_is_kept(opener, members, leading):
    source = _render(opener, members, leading=leading, only=not leading)
    for order in ((2, 0, 1), (1, 2, 0)):
        moved = _render(opener, tuple(members[k] for k in order), leading=leading,
                        only=not leading)
        assert check_support(moved, [source]), moved


@pytest.mark.parametrize("members", CLAUSES)
@pytest.mark.parametrize("opener", ["after", "before", "once"])
def test_two_members_are_both_required(members, opener):
    source = _render(opener, members[:2], leading=True)
    assert check_support(source, [source])
    for kept in members[:2]:
        assert not check_support(_render(opener, (kept,), leading=True), [source])


@pytest.mark.parametrize("opener", ["after", "before"])
def test_a_changed_member_is_not_a_reordering(opener):
    source = _render(opener, ACTIONS[1], leading=False, only=True)
    for changed in (source.replace("signing the artifact", "signing the release"),
                    source.replace("tagging the commit", "reverting the commit"),
                    source.replace("passing smoke", "skipping smoke")):
        assert not check_support(changed, [source]), changed


@pytest.mark.parametrize("text", [
    "We promoted src/deploy.py after migrations finished, smoke tests passed, and the "
    "lead signed the tag.",
    "The team deployed src/deploy.py after signing the artifact, passing smoke tests, and "
    "tagging the commit.",
])
def test_a_past_report_may_select_part_of_its_list(text):
    assert not any(r.required for r in states.readings(lex.analyse(text)))
    first = text.split(", ")[0] + "."
    assert check_support(first, [text]), first


@pytest.mark.parametrize("text", [
    "Restart the worker after the queue drains and notify the lead.",
    "After lunch, the clerk signs forms and the auditor approves the report.",
    "Deploy src/app.py after the review.",
])
def test_not_a_list_of_prerequisites(text):
    assert not any(r.required for r in states.readings(lex.analyse(text)))


def test_once_list_reordering_is_kept():
    source = _render("once", CLAUSES[1], leading=True)
    moved = _render("once", tuple(CLAUSES[1][k] for k in (2, 0, 1)), leading=True)
    assert check_support(moved, [source])


def test_cli_journey_keeps_the_whole_list(tmp_path):
    source = ("Release src/deploy.py only after notarizing the bundle, quiescing the "
              "gateway, and rotating the keys.")
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = ("Release src/deploy.py only after rotating the keys, notarizing the bundle, "
                "and quiescing the gateway.")
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    dropped = "Release src/deploy.py only after notarizing the bundle and quiescing the gateway."
    _, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies
