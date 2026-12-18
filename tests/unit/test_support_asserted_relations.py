"""A shared person, place or path is no evidence for another relation between them.

Synthetic cases only. Each altered statement keeps the subject, the place or object and the
anchor of its evidence, but asserts another relation between them while adding or dropping
an auxiliary, a copula, a particle or a preposition around the new predicate: "lives in
Porto" -> "was born in Porto", "is allergic to peanuts" -> "likes peanuts", "was rolled
back" -> "was applied", "visited Oslo" -> "moved to Oslo", "lives in Porto" -> "is from
Porto". Each is refused by the shared check, at Map validation, in Fold and in a Fold
proposal, and a submitted rewrite is never delivered through the real CLI. Equivalent
forms, supported paraphrases, dropped asides, reordered and voice-changed restatements
keep their support.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support, fold_text_support

# -- another relation between the same words: (name, evidence, claim) ---------------------------
REFUSED = [
    ("rollback applied", "The migration in src/db.py was rolled back.",
     "The migration in src/db.py was applied."),
    ("rollback executed", "The cleanup in src/dispatch.py was rolled back.",
     "The cleanup in src/dispatch.py was executed."),
    ("residence to birth", "My colleague Ana lives in Porto in src/team.py.",
     "Ana was born in Porto in src/team.py."),
    ("work to birth", "My teammate Jo works in Lisbon in src/dispatch.py.",
     "Jo was born in Lisbon in src/dispatch.py."),
    ("residence to origin", "Our coworker Luis lives in Porto in src/dispatch.py.",
     "Luis is from Porto in src/dispatch.py."),
    ("origin to residence", "Luis is from Porto in src/dispatch.py.",
     "Luis lives in Porto in src/dispatch.py."),
    ("visit to residence", "Nora has visited Paris in src/dispatch.py.",
     "Nora lives in Paris in src/dispatch.py."),
    ("visit to move", "Lia visited Oslo according to the record in src/dispatch.py.",
     "Lia moved to Oslo according to the record in src/dispatch.py."),
    ("stay to upbringing", "Kim stayed in Berlin in src/team.py.",
     "Kim was raised in Berlin in src/team.py."),
    ("allergy to preference", "Bob is allergic to peanuts in src/team.py.",
     "Bob likes peanuts in src/team.py."),
    ("fear to preference", "My colleague Nils is afraid of dogs in src/dispatch.py.",
     "Nils likes dogs in src/dispatch.py."),
    ("adjective to trade", "Omar is fond of tea in src/team.py.",
     "Omar sells tea in src/team.py."),
    ("teaching to graduation", "Pat teaches at the university in src/dispatch.py.",
     "Pat graduated from the university in src/dispatch.py."),
    ("set aside to paid", "The receipts in src/dispatch.py were set aside.",
     "The receipts in src/dispatch.py were paid."),
    ("called off to fulfilled", "The order in src/dispatch.py was called off.",
     "The order in src/dispatch.py was fulfilled."),
    ("shut down to turned on", "The program in src/dispatch.py was shut down.",
     "The program in src/dispatch.py was turned on."),
    ("handed over to deleted", "The backup in src/db.py was handed over.",
     "The backup in src/db.py was deleted."),
    ("signed up to paid", "The vendor in src/office.py signed up for the plan.",
     "The vendor in src/office.py paid for the plan."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_another_relation_between_shared_words_is_refused_everywhere(name, evidence, claim):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict, (name, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


# -- the same relation, restated: (name, evidence, claim) ---------------------------------------
FAITHFUL = [
    ("exact", "My colleague Ana lives in Porto in src/team.py.",
     "My colleague Ana lives in Porto in src/team.py."),
    ("aside dropped", "My colleague Ana lives in Porto in src/team.py.",
     "Ana lives in Porto in src/team.py."),
    ("progressive", "Ana lives in Porto in src/team.py.",
     "Ana is living in Porto in src/team.py."),
    ("reordered", "Ana lives in Porto in src/team.py.",
     "In src/team.py, Ana lives in Porto."),
    ("allergy as a noun", "Bob is allergic to peanuts in src/team.py.",
     "Bob has an allergy to peanuts in src/team.py."),
    ("phrasal verb as its synonym", "The migration in src/db.py was rolled back.",
     "The migration in src/db.py was reverted."),
    ("phrasal stop", "The program in src/dispatch.py was shut down.",
     "The program in src/dispatch.py was stopped."),
    ("same particle verb", "The receipts in src/dispatch.py were set aside.",
     "The receipts in src/dispatch.py were set aside."),
    ("visited kept", "Lia visited Oslo according to the record in src/dispatch.py.",
     "According to the record in src/dispatch.py, Lia visited Oslo."),
    ("passive kept", "The report in src/dispatch.py was submitted.",
     "The report in src/dispatch.py has been submitted."),
    ("voice", "The worker rolled back the migration in src/db.py.",
     "The migration in src/db.py was rolled back by the worker."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_same_relation_keeps_its_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (name, reasons)


def test_the_relation_is_named_by_the_substitution():
    def swap(claim: str, evidence: str) -> tuple[str, str] | None:
        unit, sent = lex.analyse(claim), lex.analyse(evidence, evidence=True)
        return slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                                  stated=slots.Vocabulary.of([unit]))

    assert swap("Ana was born in Porto.", "Ana lives in Porto.") == ("born", "lives")
    assert swap("Bob likes peanuts.", "Bob is allergic to peanuts.") == ("likes", "allergic")
    assert swap("Luis is from Porto.", "Luis lives in Porto.") == ("from", "lives")
    assert swap("Luis lives in Porto.", "Luis is from Porto.") == ("lives", "from")
    assert swap("The job was reverted.", "The job was rolled back.") is None
    assert swap("Ana is in Porto.", "Ana lives in Porto.") is None  # the same place relation


DELIVERED = [
    ("born", "My colleague Ana lives in Porto in src/team.py.",
     "Ana was born in Porto in src/team.py."),
    ("rollback", "The migration in src/db.py was rolled back.",
     "The migration in src/db.py was applied."),
    ("moved", "Lia visited Oslo according to the record in src/dispatch.py.",
     "Lia moved to Oslo according to the record in src/dispatch.py."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite"), DELIVERED, ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_typed_relation_and_never_its_rewrite(tmp_path, name, typed,
                                                                   rewrite):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], (name, bodies)
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, bodies)
    assert not bodies, (name, bodies)


def test_the_cli_delivers_a_supported_paraphrase(tmp_path):
    typed = "The migration in src/db.py was rolled back."
    faithful = "The migration in src/db.py was reverted."
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
