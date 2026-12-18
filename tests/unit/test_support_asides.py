"""The main action and its actor survive an omitted description or a phrase naming someone else.

Synthetic cases only. A description set apart by commas, dashes or parentheses need not
open with a relative word or a preposition: a noun phrase ("an assistant to the
auditor"), a copula ("which is a background daemon"), a participle ("running in batch
mode", "signed by the security officer") or anything between parentheses or dashes. A
statement that drops it is held to the main clause, and an actor taken from it is refused.
A role in a phrase after any preposition ("of", "about", "under", "among", "regarding",
"beside", "on behalf of") is never the sender. A description that names the subject
itself ("who is the auditor", "(a background daemon)") may stand for it, a description
that only mentions someone else may not. Faithful shorter statements, passive, receiving,
dative and purpose controls keep their support; each refused statement is refused by the
shared check, at Map validation, in Fold, in a Fold proposal, and never delivered by the
real CLI.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, refused claim, faithful claim) ---------------------------------------------
ASIDES = [
    ("parenthesis", "The exporter (a background daemon) retains the audit logs in src/a.py.",
     "The exporter purges the audit logs in src/a.py.",
     "The exporter retains the audit logs in src/a.py."),
    ("copula", "The exporter, which is a background daemon, retains the event logs in "
     "src/b.py.", "The exporter purges the event logs in src/b.py.",
     "The exporter retains the event logs in src/b.py."),
    ("restrictive copula", "The clerk who is the auditor retained the invoices in "
     "src/billing.py.", "The clerk purged the invoices in src/billing.py.",
     "The auditor retained the invoices in src/billing.py."),
    ("original subject", "The clerk who is the auditor retained the invoices in "
     "src/billing.py.", "The auditor purged the invoices in src/billing.py.",
     "The clerk retained the invoices in src/billing.py."),
    ("restrictive assistant", "The clerk who is an assistant to the auditor retained the "
     "invoices in src/billing.py.", "The auditor retained the invoices in src/billing.py.",
     "The clerk retained the invoices in src/billing.py."),
    ("restrictive team", "The editor who was a member of the finance team removed records "
     "in src/docs.py.", "The finance team removed records in src/docs.py.",
     "The editor removed records in src/docs.py."),
    ("restrictive place", "The assistant who is a clerk at the bank signed the forms in "
     "src/forms.py.", "The bank signed the forms in src/forms.py.",
     "The assistant signed the forms in src/forms.py."),
    ("restrictive title", "The author who is the manager of the auditor approved uploads "
     "in src/checks.py.", "The auditor approved uploads in src/checks.py.",
     "The author approved uploads in src/checks.py."),
    ("participle", "The exporter, running in batch mode, retains the trace logs in src/c.py.",
     "The exporter purges the trace logs in src/c.py.",
     "The exporter retains the trace logs in src/c.py."),
    ("past participle", "The scheduler, based in the staging cluster, compresses the "
     "archives in src/arc.py.", "The scheduler deletes the archives in src/arc.py.",
     "The scheduler compresses the archives in src/arc.py."),
    ("dashes", "The scheduler — a cron wrapper — compresses the archives in src/arc.py.",
     "The scheduler deletes the archives in src/arc.py.",
     "The scheduler compresses the archives in src/arc.py."),
    ("adjective aside", "The exporter, currently idle, retains the logs in src/x.py.",
     "The exporter purges the logs in src/x.py.", "The exporter retains the logs in src/x.py."),
    # someone else named inside the description is not the actor
    ("assistant to", "The clerk, an assistant to the auditor, archived the ledger in "
     "src/ledger.py.", "The auditor archived the ledger in src/ledger.py.",
     "The clerk archived the ledger in src/ledger.py."),
    ("deputy of", "The reviewer, a deputy of the release manager, approves the deployment "
     "in src/deploy.py.", "The release manager approves the deployment in src/deploy.py.",
     "The reviewer approves the deployment in src/deploy.py."),
    ("bare appositive", "The planner (assistant to the director) signs the budgets in "
     "src/budget.py.", "The director signs the budgets in src/budget.py.",
     "The planner signs the budgets in src/budget.py."),
    ("plural appositive", "The clerks, assistants of the auditors, file the claims in "
     "src/c.py.", "The auditors file the claims in src/c.py.",
     "The clerks file the claims in src/c.py."),
    ("agent in a participle", "The importer, signed by the security officer, uploads the "
     "bundles in src/up.py.", "The security officer uploads the bundles in src/up.py.",
     "The importer uploads the bundles in src/up.py."),
    ("participle after the object", "The officers email the reports, drafted by the "
     "managers, to the clerks in src/m.py.",
     "The managers email the reports to the clerks in src/m.py.",
     "The officers email the reports to the clerks in src/m.py."),
]

# -- a role after a preposition: (preposition, refused claim's actor) ----------------------------
PREPOSITIONS = ["of", "about", "under", "among", "regarding", "within", "on behalf of",
                "beside", "against", "near", "behind", "besides", "via", "over", "like"]
PREPOSITIONAL = "The account officers email the reports {} the warehouse managers in src/mail.py."
PROMOTED = "The warehouse managers email the reports in src/mail.py."
KEPT = "The account officers email the reports in src/mail.py."

# -- (name, evidence, supported claim) -----------------------------------------------------------
EQUIVALENT = [
    ("copula names the subject", "The clerk, who is the auditor, sent the report in "
     "src/report.py.", "The auditor sent the report in src/report.py."),
    ("restrictive copula names the subject", "The clerk who is the auditor retained the "
     "invoices in src/billing.py.", "The auditor retained the invoices in src/billing.py."),
    ("parenthesis names the subject", "The exporter (a background daemon) retains the audit "
     "logs in src/a.py.", "A background daemon retains the audit logs in src/a.py."),
    ("dashes name the subject", "The scheduler — a cron wrapper — compresses the archives "
     "in src/arc.py.", "A cron wrapper compresses the archives in src/arc.py."),
    ("commas name the subject", "The exporter, the nightly job, retains the logs in "
     "src/x.py.", "The nightly job retains the logs in src/x.py."),
    ("head of the description", "The clerk, an assistant to the auditor, archived the "
     "ledger in src/ledger.py.", "An assistant archived the ledger in src/ledger.py."),
    ("description restated", "The exporter (a background daemon) retains the audit logs in "
     "src/a.py.", "The exporter is a background daemon."),
    ("participle moved", "The exporter, running in batch mode, retains the trace logs in "
     "src/c.py.", "The exporter retains the trace logs in src/c.py in batch mode."),
]

CONTROLS = [
    # lists and coordinated clauses are no description
    ("The clerk, the auditor and the officer sign the report in src/report.py.",
     "The clerk, the auditor and the officer sign the report in src/report.py."),
    ("The clerk, the auditor, and the officer sign the report in src/report.py.",
     "The clerk and the officer sign the report in src/report.py."),
    ("Keep the logs, purge the cache, and restart the job in src/x.py.",
     "Keep the logs in src/x.py."),
    ("Logs, traces, caches and dumps are kept in src/x.py.",
     "Logs and dumps are kept in src/x.py."),
    # receiving, dative, purpose and passive roles
    ("The clerks receive the reports from the managers in src/m.py.",
     "The clerks receive the reports in src/m.py."),
    ("The managers email the clerks the reports in src/m.py.",
     "The managers email the reports in src/m.py."),
    ("The clerk files the forms for the audit team in src/f.py.",
     "The clerk files the forms in src/f.py."),
    ("The reports are emailed by the warehouse managers in src/mail.py.",
     "The reports are emailed by the warehouse managers."),
    ("The officers email the reports about the managers, and the managers approve the "
     "budgets in src/mail.py.", "The managers approve the budgets in src/mail.py."),
    # a temporal clause is no preposition phrase of the main verb
    ("Submit the tax form in ops/tax.py once the director approves it.",
     "Submit the tax form in ops/tax.py after the director approves it."),
]


def _refused_everywhere(evidence: str, claim: str) -> None:
    anchor = _anchor(evidence)
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "role"), (claim, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and reasons & {"support.subject", "support.role"}, (claim, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), claim


def _kept_everywhere(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


@pytest.mark.parametrize(("name", "evidence", "wrong", "faithful"), ASIDES,
                         ids=[c[0] for c in ASIDES])
def test_the_main_clause_holds_across_any_aside(name, evidence, wrong, faithful):
    assert check_support(evidence, [evidence]), name
    _refused_everywhere(evidence, wrong)
    _kept_everywhere(evidence, faithful)


@pytest.mark.parametrize("prep", PREPOSITIONS)
def test_a_role_after_any_preposition_is_not_the_actor(prep):
    evidence = PREPOSITIONAL.format(prep)
    assert check_support(evidence, [evidence]), prep
    _refused_everywhere(evidence, PROMOTED)
    _kept_everywhere(evidence, KEPT)


def test_a_role_in_a_passive_subject_is_not_the_actor():
    evidence = "The reports of the managers are emailed by the officers in src/m.py."
    _refused_everywhere(evidence, "The managers email the reports in src/m.py.")
    assert check_support("The officers email the reports in src/m.py.", [evidence])


@pytest.mark.parametrize(("name", "evidence", "claim"), EQUIVALENT,
                         ids=[c[0] for c in EQUIVALENT])
def test_an_equivalent_description_may_stand_for_the_subject(name, evidence, claim):
    _kept_everywhere(evidence, claim)


@pytest.mark.parametrize(("evidence", "claim"), CONTROLS, ids=[c[1] for c in CONTROLS])
def test_lists_and_other_roles_keep_their_support(evidence, claim):
    assert check_support(claim, [evidence]), claim


def test_an_alias_does_not_carry_a_changed_verb():
    """The name the description gives the subject is held to the same action."""
    for evidence, claim in (
            ("The clerk, who is the auditor, sent the report in src/report.py.",
             "The auditor purged the report in src/report.py."),
            ("The exporter (a background daemon) retains the audit logs in src/a.py.",
             "A background daemon purges the audit logs in src/a.py.")):
        verdict = check_support(claim, [evidence])
        assert not verdict, (claim, verdict)


def test_aside_reading_cost_stays_bounded():
    """A short aside is read; a long one (more than one phrase) and a long run of
    prepositions are read within fixed bounds and stay fast."""
    short = "The scheduler (a helper of the auditor) retains customer invoices in src/billing.py."
    assert not check_support("The auditor retains customer invoices in src/billing.py.", [short])
    side = " ".join(f"helper{n} of the auditor{n}" for n in range(12))
    evidence = f"The scheduler ({side}) retains customer invoices in src/billing.py."
    preps = " ".join(f"about the manager{n}" for n in range(40))
    many = f"The officers email the reports {preps} in src/mail.py."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(evidence, [evidence])
        check_support("The auditor3 retains customer invoices in src/billing.py.", [evidence])
        check_support("The manager7 emails the reports in src/mail.py.", [many])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: the rewrite is never delivered, the faithful form is ----------------------
DELIVERED = [
    ("copula", "The exporter, which is a background daemon, retains /var/log/events.log in "
     "src/b.py.", "The exporter purges /var/log/events.log in src/b.py.",
     "The exporter retains /var/log/events.log in src/b.py."),
    ("assistant to", "The clerk, an assistant to the auditor, archived /var/log/ledger.log "
     "in src/ledger.py.", "The auditor archived /var/log/ledger.log in src/ledger.py.",
     "The clerk archived /var/log/ledger.log in src/ledger.py."),
    ("among", "The branch clerks approve the vouchers among the regional directors in "
     "src/pay.py.", "The regional directors approve the vouchers in src/pay.py.",
     "The branch clerks approve the vouchers in src/pay.py."),
    ("dashes", "The scheduler — a cron wrapper — compresses the archives in src/arc.py.",
     "The scheduler deletes the archives in src/arc.py.",
     "A cron wrapper compresses the archives in src/arc.py."),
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
