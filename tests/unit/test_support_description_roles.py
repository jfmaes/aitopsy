"""An aside with a verb of its own never renames the subject; a description without "that"
keeps its own actor.

Synthetic cases only. "The clerk (the auditor has approved the draft) archived the report"
says nothing about the auditor archiving: an aside with its own auxiliary or verb (any
delimiter, passive, modal, negative or an omitted auxiliary) is a separate statement, not a
second name for the subject. A noun phrase between delimiters ("(a background daemon)", an
abbreviation) still names the subject. A relative description that leaves out "that"
("the report the auditor approved") credits its own subject with its verb, never the
subject of the main clause, read with the same boundary the time check uses
(:func:`aitopsy.policy.support_time.contact_starts`). Two objects ("Give the auditor the
report") and ordinary relatives keep their reading. :func:`support_main_clause.subject_span`
returns the embedded description of the subject alone, without reading any sentence again.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as mc
from aitopsy.policy import support_time as timing
from aitopsy.policy.support import check_support, fold_text_support

MAIN = "{} archived the report in src/archive.py."
CLERK = MAIN.format("The clerk")
AUDITOR = MAIN.format("The auditor")

# -- an aside that states something of its own: (name, evidence) --------------------------------
ASIDES = [
    ("parenthesis perfect", "The clerk (the auditor has approved the draft) archived the "
     "report in src/archive.py."),
    ("parenthesis passive", "The clerk (the auditor was notified) archived the report in "
     "src/archive.py."),
    ("hyphen modal", "The clerk - the auditor will review the draft - archived the report in "
     "src/archive.py."),
    ("em dash perfect", "The clerk — the auditor has signed the draft — archived the report "
     "in src/archive.py."),
    ("comma parenthetical", "The clerk, the auditor has noted, archived the report in "
     "src/archive.py."),
    ("past perfect adverb", "The clerk (the auditor had already signed it) archived the "
     "report in src/archive.py."),
    ("omitted auxiliary", "The clerk (the auditor approved the draft) archived the report in "
     "src/archive.py."),
    ("progressive", "The clerk (the auditor is reviewing the draft) archived the report in "
     "src/archive.py."),
]

# -- a description that names the subject: (evidence, alias claim) -------------------------------
ALIASES = [
    ("The exporter (a background daemon) archived the report in src/archive.py.",
     "A background daemon archived the report in src/archive.py."),
    ("The clerk, who is the auditor, archived the report in src/archive.py.", AUDITOR),
    ("The clerk — the auditor — archived the report in src/archive.py.", AUDITOR),
    ("The security operations center (SOC) archived the report in src/archive.py.",
     "The SOC archived the report in src/archive.py."),
]

# -- a relative without "that": (name, evidence, its actor) --------------------------------------
CONTACT = [
    ("single", "The clerk archived the report the auditor approved in src/jobs.py.",
     "The auditor"),
    ("two words", "The clerk archived the report the regional manager approved in "
     "src/jobs.py.", "The regional manager"),
    ("compound", "The clerk archived the report the warehouse controller approved in "
     "src/jobs.py.", "The warehouse controller"),
    ("plural", "The clerk archived the report the auditors approved in src/jobs.py.",
     "The auditors"),
]


def _refused(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "role"), (claim, verdict)
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is None and reasons & {"support.subject", "support.role"}, (claim, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, _anchor(evidence)), claim


def _kept(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


@pytest.mark.parametrize(("name", "evidence"), ASIDES, ids=[c[0] for c in ASIDES])
def test_an_aside_with_its_own_verb_is_no_second_name(name, evidence):
    assert check_support(evidence, [evidence]), name
    _refused(evidence, AUDITOR)
    _kept(evidence, CLERK)


# an aside whose negation or modal is its own, not the main clause's
SCOPED_ASIDES = [
    "The clerk (the auditor did not sign the draft) archived the report in src/archive.py.",
    "The clerk (the auditor never signed the draft) archived the report in src/archive.py.",
    "The clerk — the auditor must sign the draft — archived the report in src/archive.py.",
]


@pytest.mark.parametrize("evidence", SCOPED_ASIDES)
def test_a_negative_or_modal_aside_names_no_actor(evidence):
    """The aside's own negation or modal never makes the auditor the archiver: the
    description is one span (:func:`support_main_clause.subject_span`)."""
    sent = lex.analyse(evidence)
    found = mc.reading(sent)
    assert found is not None and found.alias is None, evidence
    assert found.core.text == CLERK
    assert not check_support(AUDITOR, [evidence])
    assert not fold_text_support("ADD_DECISION", AUDITOR,
                                 [{"claim": evidence, "quote": evidence}])


@pytest.mark.parametrize("evidence", SCOPED_ASIDES)
def test_a_negative_or_modal_aside_keeps_the_main_action(evidence):
    """The main action stays affirmative and plain (the scope of the aside's negation or
    modal is read with :func:`support_main_clause.subject_span`)."""
    _kept(evidence, CLERK)


@pytest.mark.parametrize("description", [
    " — the auditor must sign the draft —", " (the auditor must sign the draft)",
    ", who must sign the draft,", " who must sign the draft", ", who must send the report,",
    " (the auditor must sign the annual report)", " — the auditor must review the report —",
])
def test_keep_a_requirement_with_its_own_action(description):
    plain = "The clerk archives the report in src/archive.py."
    required = plain.replace("archives", "must archive")
    evidence = plain.replace("clerk", "clerk" + description)
    instruction = required.replace("clerk", "clerk" + description)
    assert check_support(plain, [evidence])
    assert not check_support(required, [evidence])
    assert check_support(required, [instruction])
    assert not check_support(plain, [instruction])


@pytest.mark.parametrize("modal", ["must", "can", "may", "should"])
@pytest.mark.parametrize("aside", [" (the auditor {} review the report)",
                                   " — the auditor {} review the report —"])
def test_shared_object_is_no_reason_to_identify_the_two_actors(modal, aside):
    plain = "The clerk archives the report in src/office.py."
    source = plain.replace("clerk", "clerk" + aside.format(modal))
    _kept(source, plain)
    assert not check_support(plain.replace("clerk", "auditor"), [source])
    assert not check_support(plain.replace("archives", "deletes"), [source])
    assert not check_support(plain.replace("archives", "must review"), [source])


@pytest.mark.parametrize(("evidence", "claim"), ALIASES, ids=[c[1] for c in ALIASES])
def test_a_real_alias_still_names_the_subject(evidence, claim):
    _kept(evidence, claim)


@pytest.mark.parametrize(("name", "evidence", "actor"), CONTACT, ids=[c[0] for c in CONTACT])
def test_a_relative_without_that_keeps_its_own_actor(name, evidence, actor):
    assert check_support(evidence, [evidence]), name
    _refused(evidence, "The clerk approved the report in src/jobs.py.")
    _kept(evidence, f"{actor} approved the report in src/jobs.py.")
    _kept(evidence, "The clerk archived the report in src/jobs.py.")
    _refused(evidence, f"{actor} archived the report in src/jobs.py.")


def test_the_relative_boundary_is_the_time_checks_boundary():
    text = "The clerk archived the report the auditor approved in src/jobs.py."
    sent = lex.analyse(text)
    assert timing.contact_starts(sent) == frozenset({text.index("the auditor")})


@pytest.mark.parametrize(("evidence", "claim"), [
    # two objects, not a relative
    ("The manager gives the auditor the report in src/m.py.",
     "The manager gives the report to the auditor in src/m.py."),
    ("Give the auditor the report in src/m.py.", "Give the report to the auditor in src/m.py."),
    # an ordinary relative
    ("The clerk archived the report that the auditor approved in src/jobs.py.",
     "The auditor approved the report in src/jobs.py."),
    ("The clerk archived the report that the auditor approved in src/jobs.py.",
     "The clerk archived the report in src/jobs.py."),
    ("The clerk who briefed the auditor archived the report in src/jobs.py.",
     "The clerk archived the report in src/jobs.py."),
])
def test_two_objects_and_ordinary_relatives_keep_their_support(evidence, claim):
    assert check_support(claim, [evidence]), claim


def test_an_ordinary_relative_still_refuses_the_wrong_actor():
    evidence = "The clerk archived the report that the auditor approved in src/jobs.py."
    _refused(evidence, "The clerk approved the report in src/jobs.py.")
    _refused("The manager gives the auditor the report in src/m.py.",
             "The auditor gives the report in src/m.py.")


# -- the description of the subject as a text span ------------------------------------------------
SPANS = [
    ("The clerk, who did not brief the auditor, sent the report in src/report.py.",
     ", who did not brief the auditor,"),
    ("The clerk (who did not brief the auditor) sent the report in src/report.py.",
     "(who did not brief the auditor)"),
    ("The clerk who did not brief the auditor sent the report in src/report.py.",
     "who did not brief the auditor"),
    ("The clerk, who is not the auditor, sent the report in src/report.py.",
     ", who is not the auditor,"),
    ("The clerk (not the auditor) sent the report in src/report.py.", "(not the auditor)"),
    ("The clerk — who did not brief the auditor — sent the report in src/report.py.",
     "— who did not brief the auditor —"),
    ("The clerk who reviewed the draft by Monday sends the report in src/notify.py.",
     "who reviewed the draft by Monday"),
    ("The clerk, who checks the queue every hour, sends the report in src/notify.py.",
     ", who checks the queue every hour,"),
    ("The clerk (who checked the draft by Friday) sends the report in src/notify.py.",
     "(who checked the draft by Friday)"),
    ("The clerk - who reviews the forms on Monday - sends the report in src/notify.py.",
     "- who reviews the forms on Monday -"),
    ("The clerk who signs the invoices twice a week sends the report in src/notify.py.",
     "who signs the invoices twice a week"),
    ("The clerk (the auditor has approved the draft) archived the report in src/archive.py.",
     "(the auditor has approved the draft)"),
]

NO_SPAN = [
    "The clerk sent the report in src/report.py.",
    "In the staging environment, the clerk sent the report in src/report.py.",
    "The officers email the reports, drafted by the managers, to the clerks in src/m.py.",
    "The clerk archived the report the auditor approved in src/jobs.py.",
    "The clerk, the auditor and the officer sign the report in src/report.py.",
]


@pytest.mark.parametrize(("text", "side"), SPANS, ids=[c[1] for c in SPANS])
def test_subject_span_is_the_embedded_description(text, side):
    sent = lex.analyse(text)  # offsets index the normalized text ("—" is read as "-")
    span = mc.subject_span(sent)
    assert span is not None, text
    found = sent.text[span[0]:span[1]]
    assert found == found.strip() and " ".join(found.split()) == side.replace("—", "-"), (
        text, found)
    assert sent.text[:span[0]].strip() == "The clerk", (text, span)


@pytest.mark.parametrize("text", NO_SPAN)
def test_no_subject_description_no_span(text):
    assert mc.subject_span(lex.analyse(text)) is None, text


def test_subject_span_reads_no_sentence_again(monkeypatch):
    sents = [lex.analyse(text) for text, _ in SPANS] + [lex.analyse(t) for t in NO_SPAN]

    def forbidden(*_a, **_k):
        raise AssertionError("subject_span must not read a sentence again")

    monkeypatch.setattr(lex, "analyse", forbidden)
    monkeypatch.setattr(mc, "reading", forbidden)
    monkeypatch.setattr(timing, "_clause_edges", forbidden)
    monkeypatch.setattr(timing, "_bounds", forbidden)
    for sent in sents:
        mc.subject_span(sent)


def test_reading_removes_the_same_span():
    for text, side in SPANS:
        sent = lex.analyse(text)
        found = mc.reading(sent)
        assert found is not None and side.strip(",-—() ") not in found.core.text, text


# -- the real CLI ---------------------------------------------------------------------------------
DELIVERED = [
    ("aside", "The clerk (the auditor has approved the draft) archived /var/log/ledger.log in "
     "src/archive.py.", "The auditor archived /var/log/ledger.log in src/archive.py.",
     "The clerk archived /var/log/ledger.log in src/archive.py."),
    ("contact relative", "The clerk archived the report the auditor approved in src/jobs.py.",
     "The clerk approved the report in src/jobs.py.",
     "The auditor approved the report in src/jobs.py."),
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
