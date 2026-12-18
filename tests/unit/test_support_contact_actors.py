"""A relative description without "that" credits its own subject, whatever its object.

Synthetic cases only. In "The clerk archived the safety report the auditor signed in
src/jobs.py" the auditor signed and the clerk archived: "The clerk signed the safety report"
is not supported, "The auditor signed ..." and "The clerk archived ..." are. The object
before the description may be a compound ("the safety report"), a bare plural ("reports"),
a bare compound ("audit logs") or carry a place ("the draft in src/draft.py"), and the
verb of the description may spell its past like its present ("read"). The boundary is the
one the time check reads (:func:`aitopsy.policy.support_time.contact_starts`), so a time
inside the description dates it alone. Ordinary objects, double objects, "who" clauses
and the earlier actor and clause cases keep their readings.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_time as timing
from aitopsy.policy.support import check_support, fold_text_support

PLACE = " in src/jobs.py."
# (object as the archived thing, verb of the description)
OBJECTS = ["the safety report", "reports", "records", "audit logs", "the signed invoices",
           "the draft in src/draft.py"]
VERBS = ["signed", "read", "sent", "filed", "approved", "received", "updated", "set"]
FAMILY = [(obj, verb) for obj in OBJECTS for verb in VERBS]


def _evidence(obj: str, verb: str) -> str:
    return f"The clerk archived {obj} the auditor {verb}{PLACE}"


def _refused(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert not verdict, (claim, verdict)
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is None, (claim, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, _anchor(evidence)), claim


def _kept(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


def _roles(text: str) -> list[tuple[str, str | None, str | None]]:
    sent = lex.analyse(text, evidence=True)
    return [(sent.tokens[p.verb.index].text,
             preds.role_text(sent, p.actor) if p.actor else None,
             preds.role_text(sent, p.patient) if p.patient else None)
            for p in preds.predicates(sent)]


def test_unchanged_past_actor():
    evidence = "The clerk filed the amount the accountant offset in src/office.py."
    _refused(evidence, "The clerk offset the amount in src/office.py.")
    _kept(evidence, "The accountant offset the amount in src/office.py.")
    assert timing.contact_starts(lex.analyse(evidence, evidence=True))


@pytest.mark.parametrize(("obj", "verb"), FAMILY, ids=[f"{o}|{v}" for o, v in FAMILY])
def test_the_description_keeps_its_own_actor(obj, verb):
    evidence = _evidence(obj, verb)
    assert check_support(evidence, [evidence])
    _refused(evidence, f"The clerk {verb} {obj}{PLACE}")
    _kept(evidence, f"The auditor {verb} {obj}{PLACE}")
    _kept(evidence, f"The clerk archived {obj}{PLACE}")


@pytest.mark.parametrize(("obj", "verb"), FAMILY, ids=[f"{o}|{v}" for o, v in FAMILY])
def test_both_clauses_read_their_own_roles(obj, verb):
    head = obj.split(" in ")[0]
    roles = _roles(_evidence(obj, verb))
    assert ("archived", "The clerk", head) in roles, roles
    assert (verb, "the auditor", head) in roles, roles


@pytest.mark.parametrize("obj", OBJECTS)
@pytest.mark.parametrize("verb", ["read", "set", "signed"])
def test_the_time_check_opens_the_same_description(obj, verb):
    """One boundary for roles and times: "the auditor" opens a clause of its own."""
    evidence = _evidence(obj, verb)
    sent = lex.analyse(evidence, evidence=True)
    assert timing.contact_starts(sent) == frozenset({evidence.index("the auditor")})


@pytest.mark.parametrize("text", [
    "Give the auditor the report on Monday in src/jobs.py.",
    "The clerk sent the auditor the safety report in src/jobs.py.",
    "The clerk archived the audit team in src/jobs.py.",
    "The clerk archived reports in src/jobs.py.",
    "The clerk read the report in src/jobs.py.",
    "The clerk the auditor hired archived the report in src/jobs.py.",
])
def test_no_description_without_a_verb_of_its_own(text):
    assert not timing.contact_starts(lex.analyse(text, evidence=True)), text


def test_a_time_inside_the_description_dates_it_alone():
    sent = lex.analyse("The clerk archived audit logs the auditor read on Monday in "
                       "src/jobs.py.", evidence=True)
    edges, _lead = timing._clause_edges(sent)
    assert sent.text.index("the auditor") in edges


# -- controls: the claimed speaker and verb are really the cited ones ---------------------------
CONTROLS = [
    # the clerk signed, the auditor archived
    ("swapped", "The clerk signed the safety report the auditor archived in src/jobs.py.",
     ["The clerk signed the safety report in src/jobs.py.",
      "The auditor archived the safety report in src/jobs.py."],
     ["The auditor signed the safety report in src/jobs.py.",
      "The clerk archived the safety report in src/jobs.py."]),
    ("ordinary bare object", "The clerk archived audit logs in src/jobs.py.",
     ["The clerk archived audit logs in src/jobs.py."],
     ["The auditor archived audit logs in src/jobs.py."]),
    ("ordinary compound object", "The clerk read the safety report in src/jobs.py.",
     ["The clerk read the safety report in src/jobs.py."],
     ["The auditor read the safety report in src/jobs.py."]),
    ("double object", "The clerk sent the auditor the safety report in src/jobs.py.",
     ["The clerk sent the auditor the safety report in src/jobs.py.",
      "The clerk sent the safety report to the auditor in src/jobs.py."],
     ["The auditor sent the clerk the safety report in src/jobs.py."]),
    ("who clause", "The clerk who archived the safety report signed audit logs in "
     "src/jobs.py.",
     ["The clerk signed audit logs in src/jobs.py."],
     ["The clerk archived audit logs in src/jobs.py."]),
    ("that clause", "The clerk archived reports that the auditor signed in src/jobs.py.",
     ["The auditor signed reports in src/jobs.py.",
      "The clerk archived reports in src/jobs.py."],
     ["The clerk signed reports in src/jobs.py."]),
    ("aside", "The clerk (the auditor has approved the draft) archived the report in "
     "src/archive.py.",
     ["The clerk archived the report in src/archive.py."],
     ["The auditor archived the report in src/archive.py."]),
    ("on behalf of", "The account officers email reports on behalf of the warehouse "
     "managers in src/month.py.",
     ["The account officers email reports in src/month.py."],
     ["The warehouse managers email reports in src/month.py."]),
]


@pytest.mark.parametrize(("name", "evidence", "kept", "refused"), CONTROLS,
                         ids=[c[0] for c in CONTROLS])
def test_controls_keep_their_readings(name, evidence, kept, refused):
    assert check_support(evidence, [evidence]), name
    for claim in kept:
        _kept(evidence, claim)
    for claim in refused:
        _refused(evidence, claim)


# -- through the command line ---------------------------------------------------------------------
DELIVERED = [
    ("bare compound read", "The clerk archived audit logs the auditor read in src/jobs.py.",
     "The clerk read audit logs in src/jobs.py.",
     "The auditor read audit logs in src/jobs.py."),
    ("located object", "The clerk archived the draft in src/draft.py the auditor signed in "
     "src/jobs.py.", "The clerk signed the draft in src/draft.py in src/jobs.py.",
     "The auditor signed the draft in src/draft.py in src/jobs.py."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_faithful_form_and_never_the_rewrite(tmp_path, name, typed,
                                                                 rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
