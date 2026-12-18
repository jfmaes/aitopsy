"""An opening list of requirements can move as whole clauses, including their objects."""

from itertools import permutations

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy.support import check_support

_GROUPS = (
    ("the clerk signs forms", "the auditor approves the report", "the board records votes"),
    ("the editor signs receipts", "the clerk reads the report", "the runner collects ballots"),
    ("the leads sign the document", "the reviewers check the draft",
     "the editor receives approval"),
)


def _line(items, *, command="release"):
    a, b, c = items
    return f"When {a}, {b} and {c}, {command} src/order.py."


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("parts", _GROUPS)
def test_whole_prerequisites_can_move_but_their_actions_cannot_change(parts, order):
    original = _line(parts)
    moved = tuple(parts[i] for i in order)
    assert check_support(_line(moved), [original])
    assert not check_support(_line(moved, command="delete"), [original])
    changed = _line(moved).replace("sign", "discard")
    assert not check_support(changed, [original])


def test_command_is_never_an_object_of_a_reordered_condition(tmp_path):
    original = _line(_GROUPS[0])
    moved = _line(_GROUPS[0][::-1])
    accepted, texts = _deliver(tmp_path / "reordered", original, moved)
    assert accepted and len(texts) == 1 and moved in texts[0]
    for name, before, after in (("actor", "clerk", "auditor"),
                                ("action", "release", "delete"),
                                ("object", "forms", "votes")):
        _, texts = _deliver(tmp_path / name, original, moved.replace(before, after))
        assert not texts


@pytest.mark.parametrize("count", (3, 4))
@pytest.mark.parametrize("serial", (False, True))
def test_qualification_and_command_apply_to_the_entire_list(count, serial):
    items = ("clerks sort forms", "auditors check logs", "managers record votes",
             "editors approve drafts")[:count]

    def render(parts, verb="release", opener="When"):
        head = ", ".join(parts[:-1])
        join = ", and " if serial else " and "
        return f"{opener} {head}{join}{parts[-1]}, {verb} src/archive.py."

    for moved in permutations(items):
        source = render(items)
        assert check_support(render(moved), [source])
        assert not check_support(render(moved, "delete"), [source])
        assert not check_support(render(moved, opener="Unless"), [source])
        assert not check_support(render(moved), [render(items, opener="Unless")])
        assert not check_support(render(moved[1:]), [source])
