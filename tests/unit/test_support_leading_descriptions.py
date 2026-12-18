"""A description of the subject after an opening phrase governs that description alone.

Synthetic cases only. "On Monday, the clerk, who never signed the draft, archived the report"
says the clerk archived the report: the "never" belongs to the description of the clerk, as
it does without the opening "On Monday,". The same holds after more than one opening phrase,
between brackets or dashes, and for a relative description without "that" ("The script the
reviewer did not test updated the schema"), whose subject may be a noun or a pronoun. A
rewrite that lends the description's negative or obligation to the main verb is refused; one
that leaves the description out keeps its support, with the opening phrase kept in place.
A list between commas is no description, and a negative, time or obligation of the main
clause stays bound to it.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as main
from aitopsy.policy.support import check_support

# -- (name, evidence, rewrite lending the description's force, faithful omission) ----------
LENT = [
    ("comma after a time", "On Monday, the clerk, who never signed the draft, archived the "
     "report in src/jobs.py.", "On Monday, the clerk did not archive the report in "
     "src/jobs.py.", "On Monday, the clerk archived the report in src/jobs.py."),
    ("brackets after a place", "In staging, the exporter (which did not send alerts) "
     "archived the snapshots in src/snap.py.", "In staging, the exporter did not archive the "
     "snapshots in src/snap.py.", "In staging, the exporter archived the snapshots in "
     "src/snap.py."),
    ("dashes after a place", "In staging, the clerk — who never signed the draft — archived "
     "the report in src/jobs.py.", "In staging, the clerk did not archive the report in "
     "src/jobs.py.", "In staging, the clerk archived the report in src/jobs.py."),
    ("obligation in the description", "On Monday, the clerk, who must sign the report, "
     "archived the report in src/jobs.py.", "On Monday, the clerk must archive the report in "
     "src/jobs.py.", "On Monday, the clerk archived the report in src/jobs.py."),
    ("two opening phrases", "On Friday, in production, the operator, who never rotated the "
     "keys, purged the cache in src/cache.py.", "On Friday, in production, the operator did "
     "not purge the cache in src/cache.py.", "On Friday, in production, the operator purged "
     "the cache in src/cache.py."),
    ("a one-word time", "Yesterday, the analyst, who did not review the logs, exported the "
     "metrics in src/metrics.py.", "Yesterday, the analyst did not export the metrics in "
     "src/metrics.py.", "Yesterday, the analyst exported the metrics in src/metrics.py."),
    ("pronoun inside the description", "On Monday, the vendor, whom we never paid, shipped "
     "the parts in src/parts.py.", "On Monday, the vendor never shipped the parts in "
     "src/parts.py.", "On Monday, the vendor shipped the parts in src/parts.py."),
    ("a subordinate opener", "When the import failed, the worker, which never retried the "
     "batch, closed the ticket in src/tickets.py.", "When the import failed, the worker did "
     "not close the ticket in src/tickets.py.", "When the import failed, the worker closed "
     "the ticket in src/tickets.py."),
    ("plural subject in brackets", "On Tuesday, the editors (who never approved the draft) "
     "published the notes in src/notes.py.", "On Tuesday, the editors did not publish the "
     "notes in src/notes.py.", "On Tuesday, the editors published the notes in "
     "src/notes.py."),
    # a relative description without "that"
    ("contact, noun subject", "The script the reviewer did not test updated the schema in "
     "src/db.py.", "The script did not update the schema in src/db.py.",
     "The script updated the schema in src/db.py."),
    ("contact, pronoun subject", "The script we did not test updated the schema in "
     "src/db.py.", "The script did not update the schema in src/db.py.",
     "The script updated the schema in src/db.py."),
    ("contact after a time", "On Monday, the job the operator never scheduled rebuilt the "
     "index in src/index.py.", "On Monday, the job never rebuilt the index in src/index.py.",
     "On Monday, the job rebuilt the index in src/index.py."),
    ("contact, plural pronoun subject", "The reports they never signed reached the auditor "
     "in src/audit.py.", "The reports never reached the auditor in src/audit.py.",
     "The reports reached the auditor in src/audit.py."),
]


@pytest.mark.parametrize("bullet", ["- ", "• ", "* ", "1) "])
@pytest.mark.parametrize("action", ["sends invoices to finance", "archives old payroll records"])
def test_a_list_item_keeps_its_actor_and_action(bullet, action):
    subject = "The assistant who contacts the manager (in production)"
    text = f"{bullet}{subject} {action}."
    assert check_support(text, [text])
    assert check_support(text[len(bullet):], [text])
    assert not check_support(f"The manager {action}.", [text])
    assert not check_support(f"{subject} deletes old payroll records.", [text])


def _params(rows: list[tuple]) -> list:
    return [pytest.param(*row, id=row[0]) for row in rows]


@pytest.mark.parametrize(("name", "evidence", "lent", "faithful"), _params(LENT))
def test_a_description_after_an_opening_phrase_keeps_its_force(name, evidence, lent, faithful):
    assert check_support(evidence, [evidence]), name
    assert not check_support(lent, [evidence]), name
    verdict = check_support(faithful, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("evidence", "described"), [
    ("On Monday, the clerk, who never signed the draft, archived the report in src/jobs.py.",
     ", who never signed the draft,"),
    ("In staging, the exporter (which did not send alerts) archived the snapshots.",
     "(which did not send alerts)"),
    ("On Friday, in production, the operator - who never rotated the keys - purged the cache.",
     "- who never rotated the keys -"),
    ("On Monday, the clerk who never signed the draft archived the report.",
     "who never signed the draft"),
    ("The script the reviewer did not test updated the schema in src/db.py.",
     "the reviewer did not test"),
    ("The script we did not test updated the schema in src/db.py.", "we did not test"),
    ("On Monday, the job the operator never scheduled rebuilt the index.",
     "the operator never scheduled"),
])
def test_subject_span_finds_the_description_past_opening_phrases(evidence, described):
    span = main.subject_span(lex.analyse(evidence, evidence=True))
    assert span is not None and evidence[span[0]:span[1]] == described, span


@pytest.mark.parametrize("evidence", [
    # a list between commas, after an opening phrase or not
    "On Monday, the clerk, the auditor, and the officer signed the report in src/report.py.",
    "On Monday, the clerk, the auditor and the officer signed the report in src/report.py.",
    "In staging, logs, traces, caches and dumps were archived in src/logs.py.",
    # no description at all
    "On Monday, the clerk archived the report in src/jobs.py.",
    "In staging, keep the customer invoices in src/billing.py.",
    # two objects after a verb, a contact description of the object
    "The clerk sent the auditor the report in src/report.py.",
    "The clerk archived the report the auditor approved in src/jobs.py.",
    "On Monday, the clerk archived the report the auditor approved in src/jobs.py.",
])
def test_no_subject_description_where_there_is_none(evidence):
    assert main.subject_span(lex.analyse(evidence, evidence=True)) is None


# -- the main clause keeps its own negative, time, history and obligation ---------------------
@pytest.mark.parametrize(("evidence", "kept", "refused"), [
    ("On Monday, the clerk (who never filed receipts) does not archive reports in "
     "src/report.py.", "On Monday, the clerk does not archive reports in src/report.py.",
     "On Monday, the clerk archives reports in src/report.py."),
    ("On Monday, the clerk, who signed the draft, did not archive the report in src/jobs.py.",
     "On Monday, the clerk did not archive the report in src/jobs.py.",
     "On Monday, the clerk archived the report in src/jobs.py."),
    ("In staging, the clerk, who signed the draft, must archive the report in src/jobs.py.",
     "In staging, the clerk must archive the report in src/jobs.py.",
     "In staging, the clerk may archive the report in src/jobs.py."),
    ("The team the clerk joined never archived the report in src/jobs.py.",
     "The team never archived the report in src/jobs.py.",
     "The team archived the report in src/jobs.py."),
    ("The script we tested did not update the schema in src/db.py.",
     "The script did not update the schema in src/db.py.",
     "The script updated the schema in src/db.py."),
    ("On Monday, the clerk, who never signed the draft, did not archive the report in "
     "src/jobs.py.", "On Monday, the clerk did not archive the report in src/jobs.py.",
     "On Monday, the clerk archived the report in src/jobs.py."),
])
def test_a_main_negative_or_obligation_stays_on_the_main_verb(evidence, kept, refused):
    assert check_support(evidence, [evidence])
    assert check_support(kept, [evidence]), kept
    assert not check_support(refused, [evidence]), refused


@pytest.mark.parametrize(("evidence", "claim"), [
    # the description's actor never acts in the main clause
    ("On Monday, the clerk, who briefed the auditor, archived the report in src/jobs.py.",
     "On Monday, the auditor archived the report in src/jobs.py."),
    ("The script the reviewer did not test updated the schema in src/db.py.",
     "The reviewer updated the schema in src/db.py."),
    # the main verb is not replaced
    ("In staging, the exporter (which did not send alerts) archived the snapshots in "
     "src/snap.py.", "In staging, the exporter deleted the snapshots in src/snap.py."),
    # the description's negative does not attach to the description's own verb when restated
    ("On Monday, the clerk, who never signed the draft, archived the report in src/jobs.py.",
     "The clerk signed the draft."),
])
def test_actor_and_action_checks_stay_strict(evidence, claim):
    assert not check_support(claim, [evidence]), claim


def test_a_later_clause_keeps_its_own_negative():
    evidence = ("On Monday, the clerk, who never signed the draft, archived the report in "
                "src/jobs.py, and the auditor did not sign it.")
    assert check_support(evidence, [evidence])
    assert check_support("On Monday, the clerk archived the report in src/jobs.py.", [evidence])
    assert not check_support("On Monday, the clerk did not archive the report in src/jobs.py.",
                             [evidence])


def test_the_description_restated_on_its_own_keeps_its_negative():
    evidence = ("In staging, the clerk, who never signed the draft, archived the report in "
                "src/jobs.py.")
    assert check_support("The clerk never signed the draft.", [evidence])
    assert not check_support("The clerk signed the draft.", [evidence])


# -- the real CLI: the faithful claim is delivered, the lent negative never is ----------------
DELIVERED = [LENT[0], LENT[2], LENT[3], LENT[11], LENT[9]]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), _params(DELIVERED))
def test_the_cli_delivers_the_faithful_claim_and_never_the_lent_force(tmp_path, name, typed,
                                                                     rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
