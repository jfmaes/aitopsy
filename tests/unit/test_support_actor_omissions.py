"""An actor never moves to or from another role, even when the voice stays the same.

Synthetic cases only. Dropping a recipient or a beneficiary and promoting it to actor ("The
clerk sent the report to the auditor" -> "The auditor sent the report") keeps every word
of the evidence, the same verb and the same voice, so neither a change of voice nor a full
swap is there to notice. A relative description attached to an object or a recipient
("notified the auditor who deleted audit logs", "called the operator, who purged the
backups") names the actor of its own verb: the subject of the main clause never takes it.
A relative with its own subject ("the report that the auditor approved") and a complement
after "that" ("told the clerk that the manager approved the budget") keep their own actor.
Dropping a recipient, a beneficiary, a deadline or a purpose is a valid simplification,
and every faithful alternation keeps its support.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy.support import check_support

# -- an actor taken from another role or another clause: (name, evidence, claim) ----------------
REFUSED = [
    # a recipient or beneficiary promoted to actor in the same voice
    ("to recipient promoted", "The clerk in src/path.py sent the report to the auditor.",
     "The auditor in src/path.py sent the report."),
    ("plural to recipient promoted", "The clerks in src/mail.py forward the invoices to the "
     "managers.", "The managers in src/mail.py forward the invoices."),
    ("double object recipient promoted", "The clerk in src/path.py sent the auditor the "
     "report.", "The auditor in src/path.py sent the report."),
    ("double object, related verb", "The landlord in src/lease.py gives the tenant the keys.",
     "The tenant in src/lease.py gives the keys."),
    ("beneficiary promoted", "The clerk in src/path.py generated the report for the auditor.",
     "The auditor in src/path.py generated the report."),
    ("everyday beneficiary promoted", "The baker in src/shop.py bakes a cake for the bride.",
     "The bride in src/shop.py bakes a cake."),
    ("compound titles promoted", "The vendor manager in src/path.py sends the report to the "
     "account officer.", "The account officer in src/path.py sends the report."),
    ("compound titles, related verb", "The payroll clerk in src/pay.py mails the payslips to "
     "the branch director.", "The branch director in src/pay.py mails the payslips."),
    ("recipient promoted, actor demoted", "The manager in src/team.py introduced the operator "
     "to the director.", "The director in src/team.py introduced the operator."),
    ("imperative recipient promoted", "Send the report to the auditor in src/path.py.",
     "The auditor sends the report in src/path.py."),
    ("recipient promoted with a verb of the same action", "The clerk in src/path.py mailed "
     "the report to the auditor.", "The auditor in src/path.py sent the report."),
    ("modal recipient promoted","The worker in src/notify.py must send the alert to the "
     "on-call engineer.", "The on-call engineer in src/notify.py must send the alert."),
    # a relative attached to an object or a recipient: its actor is that noun phrase
    ("relative on object", "The clerk in src/logs.py notified the auditor who deleted audit "
     "logs.", "The clerk in src/logs.py deleted audit logs."),
    ("relative on recipient", "The clerk sent the report to the auditor who approved the "
     "budget in src/budget.py.", "The clerk approved the budget in src/budget.py."),
    ("comma relative", "The manager in src/backups.py called the operator, who purged the "
     "backups.", "The manager in src/backups.py purged the backups."),
    ("that relative", "The manager in src/backups.py called the operator that purged the "
     "backups.", "The manager in src/backups.py purged the backups."),
    ("plural relative", "The admins in src/ops.py paged the engineers who restarted the "
     "servers.", "The admins in src/ops.py restarted the servers."),
    ("relative on a thing", "The scheduler in src/jobs.py started the worker that deleted "
     "the stale caches.", "The scheduler in src/jobs.py deleted the stale caches."),
    ("relative with a passive", "The clerk in src/x.py forwarded the report that was "
     "approved by the auditor.", "The report in src/x.py was approved by the clerk."),
    ("relative with its own subject", "The clerk in src/x.py archived the report that the "
     "auditor approved.", "The clerk in src/x.py approved the report."),
    ("complement after that", "The clerk in src/x.py told the auditor that the manager "
     "approved the budget.", "The clerk in src/x.py approved the budget."),
    ("complement after that, listener", "The clerk in src/x.py told the auditor that the "
     "manager approved the budget.", "The auditor in src/x.py approved the budget."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_an_actor_never_comes_from_another_role(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict, (name, verdict)
    assert check_support(evidence, [evidence])


# -- faithful simplifications and alternations: (name, evidence, claim) ------------------------
FAITHFUL = [
    ("to recipient dropped", "The clerk in src/path.py sent the report to the auditor.",
     "The clerk in src/path.py sent the report."),
    ("double object recipient dropped", "The clerk in src/path.py sent the auditor the "
     "report.", "The clerk in src/path.py sent the report."),
    ("beneficiary dropped", "The clerk in src/path.py generated the report for the auditor.",
     "The clerk in src/path.py generated the report."),
    ("compound titles, recipient dropped", "The vendor manager in src/path.py sends the "
     "report to the account officer.", "The vendor manager in src/path.py sends the report."),
    ("plural recipient dropped", "The clerks in src/mail.py forward the invoices to the "
     "managers.", "The clerks in src/mail.py forward the invoices."),
    ("dative alternation", "The clerk in src/path.py sent the auditor the report.",
     "The clerk in src/path.py sent the report to the auditor."),
    ("passive alternation", "The clerk in src/path.py sent the report to the auditor.",
     "The report in src/path.py was sent to the auditor by the clerk."),
    ("named time dropped", "The clerk in src/path.py sent the report to the auditor by "
     "Friday.", "The clerk in src/path.py sent the report by Friday."),
    ("purpose dropped", "The clerk in src/path.py generated the report for review.",
     "The clerk in src/path.py generated the report."),
    ("actor shares a word with the recipient", "The senior clerk in src/path.py sent the "
     "report to the junior clerk.", "The senior clerk in src/path.py sent the report."),
    ("object of an imperative described by another verb", "Keep the queue depth in "
     "src/queue.py stable.", "The queue depth in src/queue.py stays stable."),
    ("fronted beneficiary without a comma", "Use the compact storage format for the report "
     "in src/cache.py.", "For the report in src/cache.py use the compact storage format."),
    ("unnamed causer","The nightly import in jobs/load.py finished without errors.",
     "jobs/load.py finished the nightly import without errors."),
    # the actor of a relative description is its antecedent
    ("relative on object", "The clerk in src/logs.py notified the auditor who deleted audit "
     "logs.", "The auditor in src/logs.py deleted audit logs."),
    ("relative on recipient", "The clerk sent the report to the auditor who approved the "
     "budget in src/budget.py.", "The auditor approved the budget in src/budget.py."),
    ("comma relative", "The manager in src/backups.py called the operator, who purged the "
     "backups.", "The operator in src/backups.py purged the backups."),
    ("that relative", "The manager in src/backups.py called the operator that purged the "
     "backups.", "The operator in src/backups.py purged the backups."),
    ("plural relative", "The admins in src/ops.py paged the engineers who restarted the "
     "servers.", "The engineers in src/ops.py restarted the servers."),
    ("main clause of a relative on object", "The clerk in src/logs.py notified the auditor "
     "who deleted audit logs.", "The clerk in src/logs.py notified the auditor."),
    ("subject relative keeps the main actor", "The clerk who briefed the auditor sent the "
     "report in src/x.py.", "The clerk sent the report in src/x.py."),
    ("subject relative keeps its own actor", "The clerk who briefed the auditor sent the "
     "report in src/x.py.", "The clerk briefed the auditor in src/x.py."),
    ("complement after that keeps its actor", "The clerk in src/x.py told the auditor that "
     "the manager approved the budget.", "The manager in src/x.py approved the budget."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_simplifications_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


# -- the predicate reading ---------------------------------------------------------------------
def _actors(text: str) -> list[tuple[str, str | None]]:
    sent = lex.analyse(text)
    return [(sent.text[p.verb.start:p.verb.end],
             preds.role_text(sent, p.actor) if p.actor else None)
            for p in preds.predicates(sent)]


@pytest.mark.parametrize(("text", "verb", "actor"), [
    ("The clerk in src/logs.py notified the auditor who deleted audit logs.", "deleted",
     "the auditor"),
    ("The manager in src/backups.py called the operator, who purged the backups.", "purged",
     "the operator"),
    ("The clerk sent the report to the auditor who approved the budget.", "approved",
     "the auditor"),
    ("The clerk in src/x.py archived the report that the auditor approved.", "approved",
     "the auditor"),
    ("The clerk in src/x.py told the auditor that the manager approved the budget.",
     "approved", "the manager"),
])
def test_a_relative_reads_its_antecedent_as_actor(text, verb, actor):
    assert (verb, actor) in _actors(text)


def test_the_reading_stays_bounded():
    evidence = ("The clerk in src/x.py notified the auditor who sent the report to the manager "
                "who forwarded it to the director, who archived the ledger" + ", and the clerk"
                " called the operator who purged the backups" * 6 + ".")
    claim = "The director in src/x.py archived the ledger."
    start = time.perf_counter()
    for _ in range(3):
        preds.predicates.cache_clear()
        check_support(claim, [evidence])
        check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a promoted actor is never delivered ------------------------------------------
DELIVERED = [
    ("recipient promoted", "The clerk in src/path.py sent the report to the auditor.",
     "The auditor in src/path.py sent the report.",
     "The clerk in src/path.py sent the report."),
    ("relative actor taken by the subject", "The manager in src/backups.py called the "
     "operator, who purged the backups.", "The manager in src/backups.py purged the backups.",
     "The operator in src/backups.py purged the backups."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_faithful_actor_only(tmp_path, name, typed, rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, bodies)
