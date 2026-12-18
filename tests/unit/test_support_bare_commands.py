"""Two joined instructions with bare objects keep each object with its own verb.

Synthetic cases only. "Rinse jars and seal lids" opens with an instruction whose object
has no article, and joins a second one of the same shape. A statement that gives the
first verb the second object ("Rinse lids") was read as citing the first action with a
list of two objects ("jars and seal lids"), so it kept its support; only the second verb,
when the statement itself named it, was read as an action. Each crossed statement here
is refused by the shared check, in Fold, at Map validation, in a Fold proposal and
through the real CLI, with verbs the vocabulary does not know. Each faithful restatement
keeps its support, and a noun list ("Encrypt backups and audit logs", either order, or
after a subject, a number or a place) stays a list.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# (evidence, crossed statement with the first verb, faithful statement with the first verb)
FIRST = [
    ("Rinse jars and seal lids.", "Rinse lids.", "Rinse jars."),
    ("Trim hedges and mow lawns.", "Trim lawns.", "Trim hedges."),
    ("Dust shelves and polish mirrors.", "Dust mirrors.", "Dust shelves."),
    ("Label boxes and stack crates.", "Label crates.", "Label boxes."),
    ("Sweep porches and scrub floors.", "Sweep floors.", "Sweep porches."),
    ("Switch off lamps and unplug heaters.", "Switch off heaters.", "Switch off lamps."),
    ("Please grate onions and dice peppers.", "Please grate peppers.",
     "Please grate onions."),
    ("Sweep porches and scrub floors in src/chores.py.", "Sweep floors in src/chores.py.",
     "Sweep porches in src/chores.py."),
    # a third joined instruction
    ("Wash towels and fold blankets and iron shirts.", "Wash shirts.", "Wash towels."),
    # a verb written like an irregular past
    ("Stamp folders and shred invoices.", "Stamp invoices.", "Stamp folders."),
]

# an alternative is no list either; one alternative alone is refused by the condition check
ALTERNATIVES = [("Rinse jars or seal lids.", "Rinse lids."),
                ("Trim hedges or mow lawns.", "Trim lawns.")]

# the same crossing stated in the passive
PASSIVE = [
    ("Rinse jars and seal lids.", "Lids are rinsed.", "Jars are rinsed."),
    ("Trim hedges and mow lawns.", "Lawns are trimmed.", "Hedges are trimmed."),
]

# (noun list, statements that keep a listed object)
LISTS = [
    ("Encrypt backups and audit logs.", ["Encrypt audit logs.", "Encrypt backups."]),
    ("Encrypt audit logs and backups.", ["Encrypt audit logs.", "Encrypt backups."]),
    ("Buy apples and green beans.", ["Buy green beans.", "Buy apples."]),
    ("Buy green beans and apples.", ["Buy green beans.", "Buy apples."]),
    ("Review changes and access logs.", ["Review access logs.", "Review changes."]),
    ("Stack crates and cargo nets.", ["Stack cargo nets.", "Stack crates."]),
    ("Polish mirrors and brass knobs.", ["Polish brass knobs.", "Polish mirrors."]),
    ("Polish brass knobs and mirrors.", ["Polish brass knobs.", "Polish mirrors."]),
    ("Trim hedges and lawns.", ["Trim hedges.", "Trim lawns."]),
    ("Buy apples and sliced pears.", ["Buy sliced pears.", "Buy apples.", "Buy pears."]),
    ("Buy apples and frozen peas.", ["Buy frozen peas.", "Buy apples.", "Buy peas."]),
    # after a subject, a number or a place the list is read as before
    ("We encrypt backups and audit logs.", ["We encrypt audit logs.", "We encrypt backups."]),
    ("Encrypt 3 backups and audit logs.", ["Encrypt audit logs.", "Encrypt 3 backups."]),
    ("Encrypt backups in the vault and audit logs.", ["Encrypt audit logs."]),
    ("Rotate keys every 30 days and audit logs.", ["Rotate keys every 30 days."]),
]

# a subject, a number or a place before the second stretch: each verb keeps its own object
# (evidence, crossed statement, faithful shorter statement)
UNCHANGED = [
    ("We rinse jars and seal lids.", "We rinse lids.", "We rinse jars."),
    ("Rinse 4 jars and seal lids.", "Rinse lids.", "Rinse 4 jars."),
    ("Rinse jars in the sink and seal lids.", "Rinse lids in the sink.",
     "Rinse jars in the sink."),
]


def _supported(claim: str, evidence: str) -> bool:
    return bool(check_support(claim, [evidence]))


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), FIRST + PASSIVE,
                         ids=[c[1] for c in FIRST + PASSIVE])
def test_the_first_verb_keeps_its_own_object(evidence, crossed, faithful):
    assert _supported(evidence, evidence)
    assert _supported(faithful, evidence), faithful
    assert not _supported(crossed, evidence), crossed
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", faithful, quote)
    assert not fold_text_support("ADD_DECISION", crossed, quote)


@pytest.mark.parametrize(("evidence", "crossed"), ALTERNATIVES, ids=[c[1] for c in ALTERNATIVES])
def test_an_alternative_keeps_its_own_object(evidence, crossed):
    assert _supported(evidence, evidence)
    assert not _supported(crossed, evidence), crossed


# (evidence, crossed statement with the second verb, faithful statement with it)
SECOND = [
    ("Rinse jars and seal lids.", "Seal jars.", "Seal lids."),
    ("Trim hedges and mow lawns.", "Mow hedges.", "Mow lawns."),
    ("Please grate onions and dice peppers.", "Please dice onions.", "Please dice peppers."),
    ("Wash towels and fold blankets and iron shirts.", "Iron towels.", "Iron shirts."),
]


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), SECOND,
                         ids=[c[1] for c in SECOND])
def test_the_second_verb_still_keeps_its_own_object(evidence, crossed, faithful):
    assert _supported(faithful, evidence), faithful
    assert not _supported(crossed, evidence), crossed


@pytest.mark.parametrize(("evidence", "kept"), LISTS, ids=[c[0] for c in LISTS])
def test_a_noun_list_stays_a_list(evidence, kept):
    for claim in kept:
        assert _supported(claim, evidence), claim
        assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence,
                                                           "quote": evidence}]), claim


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), UNCHANGED,
                         ids=[c[0] for c in UNCHANGED])
def test_a_subject_number_or_place_keeps_each_object_with_its_verb(evidence, crossed,
                                                                    faithful):
    assert _supported(evidence, evidence)
    assert _supported(faithful, evidence), faithful
    assert not _supported(crossed, evidence), crossed


# Unfamiliar verbs in combinations the cases above never use: (evidence, crossed
# statements, faithful statements). A clause mark, a subject (a pronoun, a noun, again
# after the joining word), an auxiliary, a third-person form, a number, a place or a
# third instruction never hands one verb the object of another.
UNSEEN = [
    ("Peel carrots, chop leeks.", ["Peel leeks.", "Chop carrots."],
     ["Peel carrots.", "Chop leeks."]),
    ("Peel carrots; chop leeks.", ["Peel leeks."], ["Peel carrots.", "Chop leeks."]),
    ("They peel carrots and chop leeks.", ["They peel leeks.", "They chop carrots."],
     ["They peel carrots.", "They chop leeks."]),
    ("They peel carrots and they chop leeks.", ["They peel leeks.", "They chop carrots."],
     ["They peel carrots.", "They chop leeks."]),
    ("The cooks peel carrots and chop leeks.", ["The cooks peel leeks."],
     ["The cooks peel carrots."]),
    ("The cook peels carrots and chops leeks.", ["The cook peels leeks.",
                                                 "The cook chops carrots."],
     ["The cook peels carrots.", "The cook chops leeks."]),
    ("The cooks must peel carrots and chop leeks.", ["The cooks must peel leeks."],
     ["The cooks must peel carrots."]),
    ("Peel carrots, chop leeks and grate cheese.", ["Peel cheese.", "Grate leeks."],
     ["Peel carrots.", "Grate cheese."]),
    ("Peel 6 carrots and chop leeks.", ["Peel leeks."], ["Peel 6 carrots."]),
    ("Peel carrots in the yard and chop leeks.", ["Peel leeks in the yard."],
     ["Peel carrots in the yard."]),
    # a sentence break: each cited sentence keeps its own action
    ("Please peel carrots. Chop leeks.", ["Please peel leeks."],
     ["Please peel carrots.", "Chop leeks."]),
    # a recipient after a number belongs to its own verb
    ("Lend 2 maps to the school and sell 4 maps to the museum.",
     ["Lend 2 maps to the museum."], ["Lend 2 maps to the school.",
                                      "Sell 4 maps to the museum."]),
]


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), UNSEEN,
                         ids=[c[0] for c in UNSEEN])
def test_unfamiliar_actions_keep_their_own_objects(evidence, crossed, faithful):
    quote = [{"claim": evidence, "quote": evidence}]
    assert _supported(evidence, evidence)
    assert fold_text_support("ADD_DECISION", evidence, quote)
    for claim in faithful:
        assert _supported(claim, evidence), claim
        assert fold_text_support("ADD_DECISION", claim, quote), claim
    for claim in crossed:
        assert not _supported(claim, evidence), claim
        assert not fold_text_support("ADD_DECISION", claim, quote), claim


# an ordinary comma list with its final joining word, after a subject too, stays a list
COMMA_LISTS = [
    ("Buy apples, green beans and pears.", ["Buy pears.", "Buy green beans.", "Buy apples."]),
    ("We buy apples, green beans and pears.", ["We buy pears.", "We buy green beans.",
                                                "We buy apples."]),
    ("Pack plates, soup bowls and cups.", ["Pack cups.", "Pack soup bowls.", "Pack plates."]),
    ("Mail books to the library and maps to the store.", ["Mail books to the library.",
                                                           "Mail maps to the store."]),
]


# a subject list or a subject before its verb opens no instruction: (evidence, refused
# statement, kept statements)
SUBJECT_LISTS = [
    ("Account officers alert warehouse managers about the checklist.",
     "Warehouse managers and account officers alert about the checklist.",
     ["Account officers alert warehouse managers."]),
    ("Warehouse managers and account officers alert clerks about the checklist.",
     "Clerks alert warehouse managers about the checklist.",
     ["Account officers alert clerks about the checklist.",
      "Warehouse managers alert clerks about the checklist."]),
    # a place between the actor and the action
    ("Account officers in src/jobs.py email warehouse managers about retry limits.",
     "Warehouse managers in src/jobs.py email about retry limits.",
     ["Account officers in src/jobs.py email warehouse managers about retry limits."]),
    ("Account officers in src/jobs.py notify warehouse managers about retry limits.",
     "Warehouse managers in src/jobs.py notify about retry limits.",
     ["Account officers in src/jobs.py notify warehouse managers about retry limits."]),
]


@pytest.mark.parametrize(("evidence", "refused", "kept"), SUBJECT_LISTS,
                         ids=[c[1] for c in SUBJECT_LISTS])
def test_a_subject_list_opens_no_instruction(evidence, refused, kept):
    assert not _supported(refused, evidence), refused
    for claim in kept:
        assert _supported(claim, evidence), claim


@pytest.mark.parametrize(("evidence", "kept"), COMMA_LISTS, ids=[c[0] for c in COMMA_LISTS])
def test_a_comma_list_stays_a_list(evidence, kept):
    quote = [{"claim": evidence, "quote": evidence}]
    for claim in kept:
        assert _supported(claim, evidence), claim
        assert fold_text_support("ADD_DECISION", claim, quote), claim


ANCHORED = [
    ("Please rinse jars and seal lids in src/kitchen.py.",
     "Please rinse lids in src/kitchen.py.", "Please rinse jars in src/kitchen.py."),
    ("Please trim hedges and mow lawns in src/garden.py.",
     "Please trim lawns in src/garden.py.", "Please trim hedges in src/garden.py."),
    ("We peel carrots and chop leeks in src/kitchen.py.",
     "We peel leeks in src/kitchen.py.", "We peel carrots in src/kitchen.py."),
    ("Please peel carrots, chop leeks in src/kitchen.py.",
     "Please peel leeks in src/kitchen.py.", "Please peel carrots in src/kitchen.py."),
    ("The cook peels carrots and chops leeks in src/kitchen.py.",
     "The cook chops carrots in src/kitchen.py.", "The cook chops leeks in src/kitchen.py."),
]


@pytest.mark.parametrize(("evidence", "altered", "faithful"), ANCHORED,
                         ids=[c[1] for c in ANCHORED])
def test_map_and_proposals_check_the_pair(evidence, altered, faithful):
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, altered, anchor)
    assert kept is None, reasons
    assert not _proposed(altered, evidence, anchor)
    kept, reasons = _map(evidence, faithful, anchor)
    assert kept is not None and kept.claim == faithful, reasons
    assert _proposed(faithful, evidence, anchor)


@pytest.mark.parametrize(("typed", "rewrite", "faithful"), ANCHORED[:1] + ANCHORED[2:3],
                         ids=[c[1] for c in ANCHORED[:1] + ANCHORED[2:3]])
def test_the_cli_delivers_the_faithful_claim_and_never_the_crossed_one(tmp_path, typed,
                                                                      rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "control", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not bodies, bodies
