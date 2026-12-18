"""A relative description without "that" may have a pronoun or a bare plural as its subject.

Synthetic cases only. In "Send the form we reviewed on Monday in src/forms.py" we reviewed
the form on Monday; the instruction itself has no day, so "Send the form on Monday" is not
supported and "Send the form in src/forms.py" is. In "The clerk archived the safety report
auditors approved in src/jobs.py" the auditors approved and the clerk archived. The
boundary is the one the time check and the role reader share
(:func:`aitopsy.policy.support_time.contact_starts`): a nominative personal pronoun or a
bare plural noun right after the object opens a description when a verb follows it and
leaves its object out. "you" is read the same way only after a noun, never as a second
object ("Send you the form"); "it" and the object pronouns open none. A verb with its own
object after the pronoun ("Tell the clerk we approved the report"), a double object, a
compound noun with a plural modifier ("The clerks archive reports approved on Monday") and
a description of the subject keep their earlier readings.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_time as timing
from aitopsy.policy.support import check_support, fold_text_support


@pytest.mark.parametrize("verb", ["sends", "gives", "mails", "hands", "offers", "shows"])
@pytest.mark.parametrize("item", ["signed receipts", "translated forms", "approved requests"])
def test_a_participle_before_a_plural_object_never_opens_a_new_clause(verb, item):
    text = f"The billing team {verb} the accountant the {item} in src/task.py."
    target = f"The billing team {verb} the {item} to the accountant in src/task.py."
    assert check_support(target, [text])
    assert not check_support(target.replace("accountant", "vendor"), [text])
    assert not check_support(target.replace("billing team", "accountant"), [text])


@pytest.mark.parametrize(("statement", "speaker"), [
    ("Tell the clerk we approved the report", "We"),
    ("Tell the clerk I approved the report", "I"),
    ("Tell the clerk they approved the report", "They"),
])
def test_a_message_recipient_is_not_the_subject_of_its_contents(statement, speaker):
    text = statement + " in src/office.py."
    assert not check_support("The clerk approved the report in src/office.py.", [text])
    assert check_support(f"{speaker} approved the report in src/office.py.", [text])


def test_a_group_is_not_its_supervisor():
    text = "The supervisor of the payroll team reports earnings in src/payroll.py."
    assert not check_support("The payroll team reports earnings in src/payroll.py.", [text])
    assert check_support("The supervisor reports earnings in src/payroll.py.", [text])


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


def _starts(text: str) -> list[str]:
    sent = lex.analyse(text, evidence=True)
    return sorted(sent.text[k:].split()[0] for k in timing.contact_starts(sent))


# -- the date of the description is not the date of the instruction -------------------------
SPEAKERS = ["we", "I", "they", "he", "she", "you", "auditors", "the auditor", "our editors"]
DATED = [f"Send the form {who} reviewed on Monday in src/forms.py." for who in SPEAKERS]


@pytest.mark.parametrize("evidence", DATED)
def test_a_date_inside_the_description_is_not_lent_to_the_instruction(evidence):
    assert check_support(evidence, [evidence])
    _refused(evidence, "Send the form on Monday in src/forms.py.")
    _kept(evidence, "Send the form in src/forms.py.")


@pytest.mark.parametrize("evidence", [
    "Archive the invoice they had signed by Friday in src/office.py.",
    "Archive the invoice she was sent on Tuesday in src/office.py.",
    "Archive the invoice we did not sign on Tuesday in src/office.py.",
    "Archive the invoice we will sign on Tuesday in src/office.py.",
])
def test_auxiliaries_negation_and_passives_keep_the_date_inside(evidence):
    assert check_support(evidence, [evidence])
    _kept(evidence, "Archive the invoice in src/office.py.")
    when = evidence.split(" in src/")[0].split()[-2:]
    _refused(evidence, f"Archive the invoice {' '.join(when)} in src/office.py.")


def test_a_modal_past_opens_the_same_description():
    """The boundary and the date; the modal's own scope is read elsewhere."""
    evidence = "Archive the invoice we should have signed by Friday in src/office.py."
    sent = lex.analyse(evidence, evidence=True)
    assert timing.contact_starts(sent) == frozenset({evidence.index("we ")})
    _refused(evidence, "Archive the invoice by Friday in src/office.py.")


def test_the_instruction_keeps_its_own_date():
    evidence = "On Monday send the form we reviewed in src/forms.py."
    _kept(evidence, "On Monday send the form in src/forms.py.")
    _refused(evidence, "Send the form in src/forms.py.")
    evidence = "Send the form we reviewed in src/forms.py by Friday."
    assert check_support(evidence, [evidence])


# -- the description credits its own speaker ----------------------------------------------------
ACTORS = [
    ("we", "We"), ("they", "They"), ("I", "I"), ("he", "He"), ("she", "She"),
    ("auditors", "Auditors"), ("the auditors", "The auditors"),
]


@pytest.mark.parametrize(("who", "said"), ACTORS, ids=[a[0] for a in ACTORS])
def test_the_description_keeps_its_own_actor(who, said):
    evidence = f"The clerk archived the safety report {who} approved in src/jobs.py."
    assert check_support(evidence, [evidence])
    _refused(evidence, "The clerk approved the safety report in src/jobs.py.")
    _kept(evidence, f"{said} approved the safety report in src/jobs.py.")
    _kept(evidence, "The clerk archived the safety report in src/jobs.py.")


@pytest.mark.parametrize("who", ["we", "they", "auditors"])
def test_the_object_of_the_description_is_the_object_before_it(who):
    sent = lex.analyse(f"The clerk archived the safety report {who} signed in src/jobs.py.",
                       evidence=True)
    found = [(sent.tokens[p.verb.index].text, preds.role_text(sent, p.actor) if p.actor
              else None, preds.role_text(sent, p.patient) if p.patient else None)
             for p in preds.predicates(sent)]
    assert ("archived", "The clerk", "the safety report") in found, found


# -- one boundary for times and roles -----------------------------------------------------------
@pytest.mark.parametrize(("text", "starts"), [
    ("Send the form we reviewed on Monday in src/forms.py.", ["we"]),
    ("Send the form you reviewed on Monday in src/forms.py.", ["you"]),
    ("The clerk archived the safety report auditors approved in src/jobs.py.", ["auditors"]),
    ("Archive the invoice we should have signed by Friday in src/office.py.", ["we"]),
    ("Send the form the auditor reviewed on Monday in src/forms.py.", ["the"]),
])
def test_contact_starts_reads_pronouns_and_bare_plurals(text, starts):
    assert _starts(text) == starts


@pytest.mark.parametrize("text", [
    "Give them the report on Monday in src/jobs.py.",
    "Send you the form on Monday in src/forms.py.",
    "Send the clerk the form on Monday in src/forms.py.",
    "Tell the clerk we approved the report on Monday in src/jobs.py.",
    "The clerks archive reports approved on Monday in src/jobs.py.",
    "The sales reports auditors approved were archived in src/jobs.py.",
    "The form we reviewed was sent on Monday in src/forms.py.",
    "Send the form it needs on Monday in src/forms.py.",
    "After the review we merged the fix on Monday in src/jobs.py.",
    "The clerk archived the logs reviewed by the auditor in src/jobs.py.",
])
def test_no_description_opens_without_a_gap(text):
    assert not _starts(text), text


# -- controls --------------------------------------------------------------------------------
CONTROLS = [
    ("ordinary object", "Send the form on Monday in src/forms.py.",
     ["Send the form on Monday in src/forms.py."],
     ["Send the form on Tuesday in src/forms.py."]),
    ("double object", "Give them the report on Monday in src/jobs.py.",
     ["Give them the report on Monday in src/jobs.py."],
     ["Give them the report on Tuesday in src/jobs.py."]),
    ("that clause", "Send the form that we reviewed on Monday in src/forms.py.",
     ["Send the form in src/forms.py."],
     ["Send the form on Monday in src/forms.py."]),
    ("that clause actor", "The clerk archived the safety report that we approved in "
     "src/jobs.py.",
     ["We approved the safety report in src/jobs.py.",
      "The clerk archived the safety report in src/jobs.py."],
     ["The clerk approved the safety report in src/jobs.py."]),
    ("description restated", "Send the form auditors reviewed on Monday in src/forms.py.",
     ["Auditors reviewed the form on Monday in src/forms.py."],
     ["Auditors reviewed the form on Friday in src/forms.py.",
      "Auditors reviewed the form in src/forms.py."]),
    ("leading place", "In src/forms.py, send the form they reviewed on Monday.",
     ["In src/forms.py, send the form."],
     ["Send the form on Monday in src/forms.py."]),
    ("after a preposition", "Send the report to the auditor we hired on Monday in "
     "src/jobs.py.",
     ["Send the report to the auditor in src/jobs.py."],
     ["Send the report to the auditor on Monday in src/jobs.py."]),
    ("second object", "Give the clerk the form we reviewed on Monday in src/forms.py.",
     ["Give the clerk the form in src/forms.py."],
     ["Give the clerk the form on Monday in src/forms.py."]),
    ("you", "We archived the report you approved on Monday in src/jobs.py.",
     ["We archived the report in src/jobs.py."],
     ["We archived the report on Monday in src/jobs.py."]),
    # hand-curated ambiguity: a compound with a plural head, or a bare plural subject;
    # either way the date is the participle's and the whole object may be restated
    ("compound head", "Send the error logs reviewed on Monday in src/logs.py.",
     ["Send the error logs in src/logs.py."],
     ["Send the error logs on Monday in src/logs.py."]),
    ("compound head with -ers", "Archive the backup servers restarted on Monday in "
     "src/ops.py.",
     ["Archive the backup servers in src/ops.py."],
     ["Archive the backup servers on Monday in src/ops.py."]),
    ("semicolon", "Send the form we reviewed on Monday in src/forms.py; archive the "
     "invoice on Friday.",
     ["Archive the invoice on Friday."],
     ["Send the form on Friday in src/forms.py."]),
    ("swapped", "The clerk signed the safety report we archived in src/jobs.py.",
     ["The clerk signed the safety report in src/jobs.py.",
      "We archived the safety report in src/jobs.py."],
     ["The clerk archived the safety report in src/jobs.py."]),
    ("multi clause", "Send the form we reviewed on Monday in src/forms.py, and archive "
     "the invoice on Friday.",
     ["Archive the invoice on Friday."],
     ["Send the form on Friday in src/forms.py."]),
]


@pytest.mark.parametrize(("name", "evidence", "kept", "refused"), CONTROLS,
                         ids=[c[0] for c in CONTROLS])
def test_controls_keep_their_readings(name, evidence, kept, refused):
    assert check_support(evidence, [evidence]), name
    for claim in kept:
        _kept(evidence, claim)
    for claim in refused:
        _refused(evidence, claim)


# -- through the command line -----------------------------------------------------------------
DELIVERED = [
    ("pronoun date", "Send the form we reviewed on Monday in src/forms.py.",
     "Send the form on Monday in src/forms.py.", "Send the form in src/forms.py."),
    ("bare plural actor", "The clerk archived the safety report auditors approved in "
     "src/jobs.py.", "The clerk approved the safety report in src/jobs.py.",
     "Auditors approved the safety report in src/jobs.py."),
    ("pronoun actor", "The clerk archived the safety report they signed in src/jobs.py.",
     "The clerk signed the safety report in src/jobs.py.",
     "They signed the safety report in src/jobs.py."),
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
