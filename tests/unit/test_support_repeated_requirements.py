"""A prerequisite repeated with its own marker ("after A and after B") stays required.

"Ship X only after A and after B" qualifies one action twice: neither A nor B may be left
out, whether each is a time, a finite clause, a gerund or a plain phrase. The two
prerequisites say nothing about which of them comes first, so naming them in the other
order keeps the rule. Reversed precedence, a mixed "before"/"after", negation, a changed
participant, two objects with their own deadlines, an alternative and a past report keep
their current readings.
"""

import time

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support, fold_text_support

# (verb and object, marker, first requirement, second requirement)
RULES = [
    ("Ship the bundle", "after", "Friday", "the auditor reviews the ledger"),
    ("Merge src/gate.py", "after", "the linter passes", "the reviewer approves the branch"),
    ("Deploy src/edge.py", "after", "rotating the secrets", "draining the queue"),
    ("Archive src/vault.py", "after", "the quarterly audit", "the offsite backup"),
    ("Freeze src/till.py", "before", "the shift ends", "the manager locks the safe"),
]


def _rule(verb, marker, first, second, *, tail="in src/ship.py", only=True):
    place = "" if "src/" in verb else f" {tail}"
    lead = "only " if only else ""
    return f"{verb} {lead}{marker} {first} and {marker} {second}{place}."


def _single(verb, marker, kept, *, tail="in src/ship.py", only=True):
    place = "" if "src/" in verb else f" {tail}"
    lead = "only " if only else ""
    return f"{verb} {lead}{marker} {kept}{place}."


@pytest.mark.parametrize(("verb", "marker", "first", "second"), RULES)
def test_each_repeated_requirement_is_required(verb, marker, first, second):
    source = _rule(verb, marker, first, second)
    assert check_support(source, [source]), source
    for kept in (first, second):
        dropped = _single(verb, marker, kept)
        assert not check_support(dropped, [source]), dropped


@pytest.mark.parametrize(("verb", "marker", "first", "second"), RULES)
def test_a_complete_reordering_is_kept(verb, marker, first, second):
    source = _rule(verb, marker, first, second)
    moved = _rule(verb, marker, second, first)
    assert check_support(moved, [source]), moved
    assert check_support(source, [moved]), source


def test_two_common_gerunds_may_change_places():
    source = "Ship src/app.py only after testing the build and after validating the schema."
    moved = "Ship src/app.py only after validating the schema and after testing the build."
    assert check_support(moved, [source])
    assert check_support(source, [moved])
    assert not check_support("Ship src/app.py only after testing the build.", [source])


def test_after_that_points_back_and_repeats_nothing():
    source = lex.analyse("Restart src/w.py after the queue drains and after that notify the lead.")
    # The second "after" keeps its earlier reading: it is not read as a second gate on
    # the restart.
    assert lex.order_relations(source)[-1][1] & {"queue", "drain"}
    assert len([m for o, m in force._required_lists(source) if o == "after"]) == 0


@pytest.mark.parametrize(("verb", "marker", "first", "second"), RULES)
def test_the_mandatory_list_holds_both(verb, marker, first, second):
    source = lex.analyse(_rule(verb, marker, first, second))
    lists = [m for o, m in force._required_lists(source) if o == marker]
    assert lists and len(lists[0]) == 2, lists
    # Neither requirement is read as preceding the other.
    for a, b in lex.order_relations(source):
        assert not (a <= lex.analyse(first).stems() and b <= lex.analyse(second).stems())
        assert not (a <= lex.analyse(second).stems() and b <= lex.analyse(first).stems())


def test_the_shared_action_keeps_its_direction():
    source = lex.analyse(_rule(*RULES[1][:2], RULES[1][2], RULES[1][3]))
    rels = lex.order_relations(source)
    assert len(rels) == 2
    assert all("merg" in b or "merge" in b for _a, b in rels), rels


@pytest.mark.parametrize("changed", [
    # Direction reversed: the gate now precedes its prerequisites.
    "Merge src/gate.py only before the linter passes and before the reviewer approves the "
    "branch.",
    # Mixed markers.
    "Merge src/gate.py only after the linter passes and before the reviewer approves the "
    "branch.",
    # A changed participant.
    "Merge src/gate.py only after the linter passes and after the auditor approves the "
    "branch.",
    # A negated requirement.
    "Merge src/gate.py only after the linter passes and after the reviewer rejects the "
    "branch.",
    # A ban instead of a rule.
    "Never merge src/gate.py after the linter passes and after the reviewer approves the "
    "branch.",
])
def test_genuine_changes_are_rejected(changed):
    source = ("Merge src/gate.py only after the linter passes and after the reviewer approves "
              "the branch.")
    assert not check_support(changed, [source]), changed


def test_swapped_time_order_is_rejected():
    source = "Open the hatch only after Monday and after the crew boards in src/dock.py."
    swapped = "Open the hatch only before Monday and before the crew boards in src/dock.py."
    assert not check_support(swapped, [source])


def test_honest_shortening_keeps_both_requirements():
    source = ("Merge src/gate.py only after the linter passes and after the reviewer approves "
              "the branch.")
    for shorter in ("Merge src/gate.py only after the linter passes and after the reviewer "
                    "approves.",
                    "Merge src/gate.py only after the reviewer approves and after the linter "
                    "passes."):
        assert check_support(shorter, [source]), shorter


def test_objects_with_their_own_deadlines_are_no_prerequisites():
    source = "Mail the invoices before Monday and the receipts before Wednesday in src/post.py."
    assert check_support("Mail the receipts before Wednesday in src/post.py.", [source])
    assert not check_support("Mail the receipts before Monday in src/post.py.", [source])


def test_an_alternative_stays_an_alternative():
    source = ("Merge src/gate.py after the linter passes or after the reviewer approves the "
              "branch.")
    assert not any(r.required for r in states.readings(lex.analyse(source)))
    assert not force._required_lists(lex.analyse(source))
    assert check_support(source, [source])


def test_a_past_report_may_select_part():
    source = ("We merged src/gate.py after the linter passed and after the reviewer approved "
              "the branch.")
    assert check_support("We merged src/gate.py after the linter passed.", [source])


def test_a_new_subject_after_the_marker_is_its_own_clause():
    source = ("Rotate the keys after the audit, and after lunch the clerk files the report "
              "in src/k.py.")
    assert check_support("Rotate the keys after the audit in src/k.py.", [source])


def test_fold_reads_the_same_requirements():
    source = ("Deploy src/edge.py only after rotating the secrets and after draining the "
              "queue.")
    rows = [{"claim": source, "quote": source}]
    moved = "Deploy src/edge.py only after draining the queue and after rotating the secrets."
    dropped = "Deploy src/edge.py only after rotating the secrets."
    for kind in ("ADD_DECISION", "SUPERSEDE"):
        assert fold_text_support(kind, moved, rows), kind
        assert not fold_text_support(kind, dropped, rows), kind


def test_cost_is_bounded():
    gates = [f"the {w} signs" for w in (
        "clerk", "auditor", "owner", "keeper", "porter", "warden", "bursar", "steward",
        "tutor", "deacon", "curator", "marshal")]
    source = "Ship src/long.py only after " + " and after ".join(gates) + "."
    begin = time.perf_counter()
    for _ in range(3):
        assert check_support(source, [source])
        assert not check_support(source.replace(" and after the bursar signs", ""), [source])
    assert time.perf_counter() - begin < 10.0


def test_cli_journey_keeps_both_requirements(tmp_path):
    source = ("Publish src/press.py only after the editor approves the draft and after "
              "checking the citations.")
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    moved = ("Publish src/press.py only after checking the citations and after the editor "
             "approves the draft.")
    accepted, bodies = _deliver(tmp_path / "moved", source, moved)
    assert accepted and len(bodies) == 1 and moved in bodies[0]
    dropped = "Publish src/press.py only after checking the citations."
    _, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies
