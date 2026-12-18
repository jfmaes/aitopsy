"""A prerequisite whose verb takes a direct object stays one requirement.

"When the clerk signs forms, the auditor approves the report and the board records votes,
release src/order.py": each finite-verb prerequisite keeps its actor, its verb and its
object, whether the object is bare ("forms"), opened by an article ("the report"), several
words ("the tax return"), a path or a quoted name, or follows a particle ("hands over the
keys"). A restatement that drops any member, or moves an object or an actor to another
action, is refused; a reordered or re-punctuated restatement is faithful. Plain lists of
facts, single prerequisites, commands and alternatives require nothing. Synthetic cases
only.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support

POOLS = {
    "bare": ("the clerk signs forms", "the board records votes", "managers approve payments",
             "the team ships builds"),
    "article": ("the auditor approves the report", "the lead signs the tag",
                "the operator checks the logs", "the reviewers sign the tax return"),
    # Objects of other shapes, mixed with an intransitive verb and a state.
    "mixed": ("the clerk signs src/receipt.py", 'the editor approves "release notes"',
              "backups complete", "the queue is empty"),
    # Unseen words and roles, a phrasal verb with an object.
    "unseen": ("the registrar stamps the permit", "inspectors certify boilers",
               "the porter hands over the keys", "the cashier counts the cash"),
}
COMMANDS = {
    "bare": "release the build in src/order.py",
    "article": "promote the node in src/deploy.py",
    "mixed": "archive the snapshots in src/snap.py",
    "unseen": "open the vault in src/vault.py",
}
# Checks outside this module refuse some reordered or comma-shifted restatements on their
# own (see test_support_action_requirements), also with no verb clause read at all: "When
# the board records votes, the clerk signs forms ..." -> subject ('release', 'votes'); an
# Oxford comma before "the porter hands over the keys" -> role. A faithful form is never
# refused here for a missing condition.
_OTHER_CHECKS = frozenset({"subject", "outcome", "role"})


def _join(terms, oxford):
    if len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    return ", ".join(terms[:-1]) + (", and " if oxford else " and ") + terms[-1]


def _render(terms, command, *, oxford=False, comma=True, trailing=False):
    clause = _join(terms, oxford)
    if trailing:
        return f"{command[0].upper()}{command[1:]} when {clause}."
    return f"When {clause}{',' if comma else ''} {command}."


def _required(text):
    return {(r.axis, r.setting) for r in states.readings(lex.analyse(text)) if r.required}


def _faithful(claim, source):
    verdict = check_support(claim, [source])
    assert verdict or verdict.reason in _OTHER_CHECKS, (claim, source, verdict)
    mine = states.readings(lex.analyse(claim))
    assert not states.missing_condition(mine, lex.analyse(source)), (claim, source)


def _refused(claim, source):
    mine = states.readings(lex.analyse(claim))
    assert states.missing_condition(mine, lex.analyse(source)), (claim, source)
    assert not check_support(claim, [source]), (claim, source)


@pytest.mark.parametrize("pool", sorted(POOLS))
@pytest.mark.parametrize(("count", "oxford"),
                         [(2, False), (3, False), (3, True), (4, False), (4, True)])
@pytest.mark.parametrize(("comma", "trailing"), [(False, False), (True, False), (True, True)])
def test_every_member_with_an_object_is_required(pool, count, oxford, comma, trailing):
    terms, command = POOLS[pool][:count], COMMANDS[pool]
    source = _render(terms, command, oxford=oxford, comma=comma, trailing=trailing)
    assert len(_required(source)) == count, states.readings(lex.analyse(source))
    assert check_support(source, [source])
    for other in ({"oxford": not oxford, "comma": comma, "trailing": trailing},
                  {"oxford": oxford, "comma": True, "trailing": not trailing}):
        _faithful(_render(terms, command, **other), source)
    # Dropping the first, a middle or the last member is refused in a leading or a
    # trailing group.
    for n in range(count):
        rest = terms[:n] + terms[n + 1:]
        for form in ({"comma": True}, {"trailing": True}):
            _refused(_render(rest, command, oxford=oxford, **form), source)


@pytest.mark.parametrize("pool", sorted(POOLS))
def test_reordered_members_stay_faithful(pool):
    terms, command = POOLS[pool][:3], COMMANDS[pool]
    source = _render(terms, command)
    for order in ((2, 0, 1), (1, 2, 0), (2, 1, 0)):
        _faithful(_render([terms[i] for i in order], command), source)
    for n in range(3):  # reordered and shortened: still refused
        _refused(_render((terms[:n] + terms[n + 1:])[::-1], command), source)


def test_each_reading_keeps_its_actor_verb_and_object():
    source = ('When the clerk signs src/receipt.py, the reviewers sign the tax return, '
              'the porter hands over the keys and the board records votes, release '
              'src/order.py.')
    assert _required(source) == {
        ("do:sign path:src/receipt.py", frozenset({"clerk"})),
        ("do:sign tax return", frozenset({"reviewer"})),
        ("do:hand over key", frozenset({"porter"})),
        ("do:record vot", frozenset({"board"})),
    }
    # An article on the object, or none, reads the same requirement.
    assert _required("When the board records the votes and the clerk signs forms, release "
                     "src/order.py.") == _required("When the board records votes and the "
                                                   "clerk signs the forms, release "
                                                   "src/order.py.")


@pytest.mark.parametrize("claim", [
    # The objects swapped between the two actions.
    "When the clerk signs the report and the auditor approves forms, release src/order.py.",
    # The actors swapped.
    "When the auditor signs forms and the clerk approves the report, release src/order.py.",
    # Another object, or none.
    "When the clerk signs forms and the auditor approves the budget, release src/order.py.",
    "When the clerk signs forms and the auditor approves, release src/order.py.",
    # Another verb on the same actor and object.
    "When the clerk signs forms and the auditor rejects the report, release src/order.py.",
])
def test_changed_or_swapped_objects_are_refused(claim):
    source = "When the clerk signs forms and the auditor approves the report, release src/order.py."
    _refused(claim, source)


@pytest.mark.parametrize("text", [
    # No command follows: the clauses may state consequences of the first.
    "When the clerk signs forms, the auditor approves the report and the board records votes.",
    # Plain facts, in one sentence or apart from the command.
    "The clerk signs forms, the auditor approves the report and the board records votes.",
    "The clerk signs forms and the auditor approves the report. Release src/order.py.",
    # A single prerequisite before one or several actions, no comma or article needed.
    "When the clerk signs forms release src/order.py.",
    "When the clerk signs forms, release the build, archive the logs and restart workers.",
    "When the clerk signs the report, promote the node and archive the logs in src/order.py.",
    # Alternatives.
    "When the clerk signs forms or the auditor approves the report, release src/order.py.",
    # No closing 'and': each comma may open a consequence.
    "When the clerk signs forms, the auditor approves the report, release src/order.py.",
    # A noun list shares one verb; it is not a list of finite clauses.
    "When the clerk, the auditor and the board sign the forms, release src/order.py.",
    # A phrasal verb leading into the command keeps no invented object.
    "When the porter hands over, release src/order.py.",
])
def test_not_a_shared_prerequisite(text):
    assert not _required(text), states.readings(lex.analyse(text))


def test_consequence_clause_after_the_list_is_not_a_member():
    # "..., the auditor approves the report": the consequence of the two prerequisites.
    text = ("When the clerk signs forms and the board records votes, the auditor approves "
            "the report.")
    assert _required(text) == {("do:sign form", frozenset({"clerk"})),
                               ("do:record vot", frozenset({"board"}))}


def test_phrasal_verb_into_the_command_is_unchanged():
    source = ("When migrations finish, the lead signs the tag and replicas catch up promote "
              "the node in src/deploy.py.")
    assert _required(source) == {("do:finish", frozenset({"migration"})),
                                 ("do:sign tag", frozenset({"lead"})),
                                 ("do:catch up", frozenset({"replica"}))}
    _refused("When migrations finish and replicas catch up, promote the node in "
             "src/deploy.py.", source)


def test_secondary_material_may_go():
    source = ("When the clerk signs forms, the auditor approves the report and the board "
              "records votes, release the build in src/order.py during the nightly window.")
    assert check_support("When the clerk signs forms, the auditor approves the report and "
                         "the board records votes, release the build in src/order.py.",
                         [source])


def test_cli_delivers_the_whole_list_only(tmp_path):
    source = ("When the clerk signs forms, the auditor approves the report and the board "
              "records votes, release src/order.py.")
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = ("When the auditor approves the report, the clerk signs forms and the board "
                "records votes, release src/order.py.")
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    for wrong in ("When the clerk signs forms and the board records votes, release "
                  "src/order.py.",
                  "When the clerk signs the report, the auditor approves forms and the board "
                  "records votes, release src/order.py."):
        _, bodies = _deliver(tmp_path / str(len(wrong)), source, wrong)
        assert not bodies, wrong
