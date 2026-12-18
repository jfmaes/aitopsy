"""A description of the opening subject without "that" binds its own actor, verb and time.

Synthetic cases only. In "The script the reviewer tested updated the schema" the reviewer
tested the script and the script updated the schema: the description's verb leaves its
object out (the noun before it), with no auxiliary, with a date of its own after it
("the operator verified on Tuesday") and before a main verb with or without an object
("expired on Saturday"). A rewrite that gives the main action to the description's actor,
moves the description's date to the main verb or the main date to it is refused; one that
leaves the description out keeps its support, as does a restatement of the description's
own event. A leading time or place, a bare plural, a pronoun, adjectives and dates keep the
same boundary; two objects ("gave the nurse the signed form"), an instruction and a time
phrase after the subject open none.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause as main
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support

# -- (name, evidence, rewrite, faithful omission) ---------------------------------------------
REWRITES = [
    ("actor of a bare past", "The macro the analyst checked rebuilt src/ledger.py.",
     "The analyst rebuilt src/ledger.py.", "The macro rebuilt src/ledger.py."),
    ("inner date given to the main verb", "The tokens the admin rotated on Monday lapsed on "
     "Thursday in src/keys.py.", "The tokens lapsed on Monday in src/keys.py.",
     "The tokens lapsed on Thursday in src/keys.py."),
    ("inner actor given an intransitive main verb", "The tokens the admin rotated on Monday "
     "lapsed on Thursday in src/keys.py.", "The admin lapsed the tokens on Thursday in "
     "src/keys.py.", "The tokens lapsed on Thursday in src/keys.py."),
    ("pronoun subject, plural", "The batches they imported on Friday stalled on Sunday in "
     "src/import.py.", "The batches stalled on Friday in src/import.py.",
     "The batches stalled on Sunday in src/import.py."),
    ("pronoun actor with an object", "The worker you deployed on Friday dropped the queue "
     "in src/queue.py.", "You dropped the queue in src/queue.py.",
     "The worker dropped the queue in src/queue.py."),
    ("object kept, actor swapped", "The plugin the vendor shipped on Monday corrupted the "
     "index in src/index.py.", "The vendor corrupted the index in src/index.py.",
     "The plugin corrupted the index in src/index.py."),
    ("inner date given to a transitive main verb", "The plugin the vendor shipped on Monday "
     "corrupted the index in src/index.py.", "The plugin corrupted the index on Monday in "
     "src/index.py.", "The plugin corrupted the index in src/index.py."),
    ("both dates, the later one moved", "The patch the lead approved on Monday reset the "
     "counters on Friday in src/count.py.", "The patch reset the counters on Monday in "
     "src/count.py.", "The patch reset the counters on Friday in src/count.py."),
    ("adjectives on both nouns", "The legacy importer the senior engineer patched rewrote "
     "the manifest in src/manifest.py.", "The senior engineer rewrote the manifest in "
     "src/manifest.py.", "The legacy importer rewrote the manifest in src/manifest.py."),
    ("bare plural subject", "Snapshots the operator verified on Tuesday expired on Saturday "
     "in srv/snap.db.", "Snapshots expired on Tuesday in srv/snap.db.",
     "Snapshots expired on Saturday in srv/snap.db."),
    ("leading time", "On Friday, the job the operator scheduled purged the cache in "
     "src/cache.py.", "On Friday, the operator purged the cache in src/cache.py.",
     "On Friday, the job purged the cache in src/cache.py."),
    ("leading place, intransitive", "In production, the worker the team restarted on Monday "
     "crashed on Tuesday in src/worker.py.", "In production, the worker crashed on Monday "
     "in src/worker.py.", "In production, the worker crashed on Tuesday in src/worker.py."),
    ("negated main verb", "The script the reviewer tested never updated the schema in "
     "src/db.py.", "The reviewer never updated the schema in src/db.py.",
     "The script never updated the schema in src/db.py."),
    ("obligation of the main verb", "The service the auditor approved must purge the logs in "
     "src/logs.py.", "The auditor must purge the logs in src/logs.py.",
     "The service must purge the logs in src/logs.py."),
    ("ISO dates", "The backup the operator verified on 2026-03-02 expired on 2026-03-09 in "
     "srv/backups.db.", "The backup expired on 2026-03-02 in srv/backups.db.",
     "The backup expired on 2026-03-09 in srv/backups.db."),
]


def _params(rows: list[tuple]) -> list:
    return [pytest.param(*row, id=row[0]) for row in rows]


@pytest.mark.parametrize(("name", "evidence", "rewrite", "faithful"), _params(REWRITES))
def test_a_subject_description_keeps_its_actor_and_time(name, evidence, rewrite, faithful):
    assert check_support(evidence, [evidence]), name
    assert not check_support(rewrite, [evidence]), name
    verdict = check_support(faithful, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("evidence", "inner", "altered"), [
    ("The macro the analyst checked rebuilt src/ledger.py.",
     "The analyst checked the macro in src/ledger.py.",
     "The macro checked the analyst in src/ledger.py."),
    # the place belongs to the main clause, so the description is restated without it
    ("The tokens the admin rotated on Monday lapsed on Thursday in src/keys.py.",
     "The admin rotated the tokens on Monday.", "The admin rotated the tokens on Thursday."),
    ("The batches they imported on Friday stalled on Sunday in src/import.py.",
     "They imported the batches on Friday.", "They imported the batches on Sunday."),
])
def test_the_description_restated_alone_keeps_its_actor(evidence, inner, altered):
    assert check_support(inner, [evidence]), inner
    assert not check_support(altered, [evidence]), altered


@pytest.mark.parametrize(("evidence", "described"), [
    ("The macro the analyst checked rebuilt src/ledger.py.", "the analyst checked"),
    ("The tokens the admin rotated on Monday lapsed on Thursday in src/keys.py.",
     "the admin rotated on Monday"),
    ("The batches they imported on Friday stalled on Sunday.", "they imported on Friday"),
    ("Snapshots the operator verified on Tuesday expired on Saturday.",
     "the operator verified on Tuesday"),
    ("On Friday, the job the operator scheduled purged the cache.",
     "the operator scheduled"),
    ("The script the reviewer tested never updated the schema.", "the reviewer tested"),
    ("The legacy importer the senior engineer patched rewrote the manifest.",
     "the senior engineer patched"),
    ("The script that the reviewer tested updated the schema.", "that the reviewer tested"),
    ("The report the auditor read in src/jobs.py expired on Friday.",
     "the auditor read in src/jobs.py"),
    # the auxiliary form keeps its earlier reading
    ("The script the reviewer did not test updated the schema in src/db.py.",
     "the reviewer did not test"),
])
def test_subject_span_reads_a_description_without_that(evidence, described):
    span = main.subject_span(lex.analyse(evidence, evidence=True))
    assert span is not None and evidence[span[0]:span[1]] == described, span


@pytest.mark.parametrize("evidence", [
    # two objects after the verb, an object description, an instruction
    "The clerk gave the nurse the signed form in src/forms.py.",
    "The clerk archived the report the auditor approved in src/jobs.py.",
    "Update the cache the operator verified on Tuesday in src/jobs.py.",
    # a time phrase after the subject, a description with an object of its own
    "The job this morning failed in src/jobs.py.",
    "The nurse the clerk gave the form signed it in src/forms.py.",
    # a description without a main verb after it
    "The auditor thinks we approved the report in src/report.py.",
    "The clerk sends the auditor reports approved by the manager.",
])
def test_no_subject_description_where_there_is_none(evidence):
    sent = lex.analyse(evidence, evidence=True)
    assert main.subject_span(sent) is None
    assert preds.subject_gap(sent) is None


def test_roles_of_both_clauses():
    sent = lex.analyse("The tokens the admin rotated on Monday lapsed on Thursday.")
    found = {preds._text(sent, p.verb): (p.actor and preds.role_text(sent, p.actor),
                                         p.patient and preds.role_text(sent, p.patient))
             for p in preds.predicates(sent)}
    assert found == {"rotated": ("the admin", "The tokens"), "lapsed": ("The tokens", None)}
    sent = lex.analyse("The plugin the vendor shipped corrupted the index.")
    found = {preds._text(sent, p.verb): (p.actor and preds.role_text(sent, p.actor),
                                         p.patient and preds.role_text(sent, p.patient))
             for p in preds.predicates(sent)}
    assert found == {"shipped": ("the vendor", "The plugin"),
                     "corrupted": ("The plugin", "the index")}


@pytest.mark.parametrize(("evidence", "kept", "refused"), [
    # an ordinary sentence with two objects keeps its own roles
    ("The clerk gave the nurse the signed form in src/forms.py.",
     "The clerk gave the nurse the signed form in src/forms.py.",
     "The nurse gave the clerk the signed form in src/forms.py."),
    # the same description with "that", "which" or between commas
    ("The script that the reviewer tested updated the schema in src/db.py.",
     "The script updated the schema in src/db.py.",
     "The reviewer updated the schema in src/db.py."),
    ("The batches which they imported stalled on Sunday in src/import.py.",
     "The batches stalled on Sunday in src/import.py.",
     "They stalled on Sunday in src/import.py."),
    ("The service, which we reviewed on Friday, deleted the reservations in src/book.py.",
     "The service deleted the reservations in src/book.py.",
     "We deleted the reservations in src/book.py."),
    # an object description stays the time reader's
    ("The clerk archived the report the auditor approved on Monday in src/jobs.py.",
     "The clerk archived the report in src/jobs.py.",
     "The auditor archived the report in src/jobs.py."),
])
def test_ordinary_controls_keep_their_reading(evidence, kept, refused):
    assert check_support(kept, [evidence]), kept
    assert not check_support(refused, [evidence]), refused


def test_subject_description_reading_stays_bounded():
    nouns = " ".join(f"module{n}" for n in range(30))
    evidence = f"The {nouns} the operator verified on Tuesday expired on Saturday in src/x.py."
    start = time.perf_counter()
    for n in range(40):
        sent = lex.analyse(evidence.replace("Tuesday", f"day {n}"), evidence=True)
        main.subject_span(sent)
        preds.predicates(sent)
    check_support("The operator expired the modules in src/x.py.", [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the exact text and the omission are delivered, the rewrite never is --------
DELIVERED = [REWRITES[0], REWRITES[1], REWRITES[10]]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), _params(DELIVERED))
def test_the_cli_delivers_the_main_clause_and_never_the_rewrite(tmp_path, name, typed, rewrite,
                                                               faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
