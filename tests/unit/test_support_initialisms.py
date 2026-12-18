"""A short uppercase name stands only for the cited words it abbreviates.

Synthetic cases only. A 2-6 character uppercase token ("PROD", "CEO", "QA") put in place of
cited words is a new subject unless its letters are the initials of the words it replaces
("time to live" -> "TTL", "quality assurance" -> "QA", "return on investment" -> "ROI"),
or it labels a value the statement restates with a copula ("The cache TTL ... is 60
seconds"). The same holds for a participant named only inside an aside ("who paged the
DBA") promoted to the actor, for an uppercase modifier inserted before a cited noun ("the
AWS bucket"), and in the other direction: an expansion may stand for a cited acronym
("API" -> "application programming interface"), another phrase may not. Each refused
statement is refused by the shared check, at Map validation, in Fold, in a Fold proposal,
and never delivered by the real CLI; the faithful forms keep their support.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support

# -- (name, evidence, refused claim, faithful claim or None) ----------------------------------
CHANGED = [
    ("environment", "Run destructive migrations on the sandbox cluster in src/db.py.",
     "Run destructive migrations on the PROD cluster in src/db.py.", None),
    ("destination", "Point the purge worker at the staging database in src/purge.py.",
     "Point the purge worker at the LIVE database in src/purge.py.", None),
    ("target", "Upload unencrypted dumps to the local bucket in src/backup.py.",
     "Upload unencrypted dumps to the AWS bucket in src/backup.py.", None),
    ("account", "Run untrusted plugins under the guest account in src/runner.py.",
     "Run untrusted plugins under the ROOT account in src/runner.py.", None),
    ("recipient", "Send the weekly report to the manager in src/reports.py.",
     "Send the weekly report to the CEO in src/reports.py.",
     "Send the weekly report to the Manager in src/reports.py."),
    ("actor", "The engineers deploy the service in src/build.py.",
     "The SRE deploy the service in src/build.py.", None),
    ("duration", "Set the cache time to live to 60s in src/cache.py.",
     "Set the cache CPU to 60s in src/cache.py.", "Set the cache TTL to 60s in src/cache.py."),
    ("quality", "The quality assurance team checks the summaries in src/ledger.py.",
     "The UX team checks the summaries in src/ledger.py.",
     "The QA team checks the summaries in src/ledger.py."),
    ("abbrev", "Verify the application programming interface in src/docs.py.",
     "Verify the GPU in src/docs.py.", "Verify the API in src/docs.py."),
    # unseen words, order and punctuation
    ("leading place", "In src/cache.py, set the session time to live to 30s.",
     "In src/cache.py, set the session RAM to 30s.",
     "In src/cache.py, set the session TTL to 30s."),
    ("function word in the expansion", "Report the return on investment in src/fin.py "
     "every quarter.", "Report the KPI in src/fin.py every quarter.",
     "Report the ROI in src/fin.py every quarter."),
    ("real acronym elsewhere", "The quality assurance team reviews the API changes in "
     "src/api.py.", "The UX team reviews the API changes in src/api.py.",
     "The QA team reviews the API changes in src/api.py."),
    ("two words for one", "Archive the audit logs in the regional bucket in src/archive.py.",
     "Archive the audit logs in the GCS bucket in src/archive.py.", None),
    ("second clause", "The engineer deploys the service in src/build.py, and the auditor "
     "reviews the logs.", "The engineer deploys the service in src/build.py, and the CISO "
     "reviews the logs.", "The engineer deploys the service in src/build.py, and the "
     "Auditor reviews the logs."),
    # an aside names someone else: never the actor
    ("participant", "The coordinator, who paged the DBA on Monday, retained the WAL segments "
     "in srv/wal.log until Thursday.", "The DBA retained the WAL segments in srv/wal.log "
     "until Thursday.", "The coordinator retained the WAL segments in srv/wal.log until "
     "Thursday."),
    ("parenthetical", "The supervisor (who notified QA) approved the report in "
     "src/office.py.", "QA approved the report in src/office.py.",
     "The supervisor approved the report in src/office.py."),
    ("dashes", "The planner - who briefed the CFO on Friday - signed the budget in "
     "src/budget.py.", "The CFO signed the budget in src/budget.py.",
     "The planner signed the budget in src/budget.py."),
    # an inserted uppercase modifier restricts the cited noun
    ("inserted modifier", "Upload unencrypted dumps to the bucket in src/backup.py.",
     "Upload unencrypted dumps to the AWS bucket in src/backup.py.",
     "Upload the unencrypted dumps to the bucket in src/backup.py."),
    # an expansion may stand for a cited acronym, another phrase may not
    ("expansion", "Verify the API responses in src/docs.py before each release.",
     "Verify the application gateway interface responses in src/docs.py before each release.",
     "Verify the application programming interface responses in src/docs.py before each "
     "release."),
    ("phrase with a function word", "Set the time to live for the cache in src/cache.py to "
     "60s.", "Set the CPU for the cache in src/cache.py to 60s.",
     "Set the TTL for the cache in src/cache.py to 60s."),
    ("title", "Escalate the incident to the chief executive officer in src/ops.py.",
     "Escalate the incident to the CTO in src/ops.py.",
     "Escalate the incident to the CEO in src/ops.py."),
]

# -- (evidence, claim): earlier controls and genuine names that keep their support -----------
KEPT = [
    ("The cache layer in src/cache.py expires entries after 60 seconds.",
     "The cache TTL in src/cache.py is 60 seconds."),
    ("The quality assurance team (QA) checks the summaries in src/ledger.py.",
     "QA checks the summaries in src/ledger.py."),
    ("The API in api/rate.py returns 429 when a client exceeds 100 requests per minute.",
     "Clients above 100 requests per minute get a 429 from the API in api/rate.py."),
    ("Run the smoke tests in ci/smoke.yml in CI.", "Run the smoke tests in ci/smoke.yml."),
    ("Track the mean time to recovery in ops/sla.py every month.",
     "Track the MTTR in ops/sla.py every month."),
    ("The coordinator, who paged the DBA on Monday, retained the WAL segments in "
     "srv/wal.log until Thursday.", "The coordinator, who paged the DBA, retained the WAL "
     "segments in srv/wal.log until Thursday."),
    ("The QA team checks the summaries in src/ledger.py.",
     "The QA team checks the summaries in src/ledger.py."),
]

# Acronym for acronym stays a substitution.
SWAPPED = [
    ("Route requests from the EU region in api/geo.py to Dublin.",
     "Route requests from the US region in api/geo.py to Dublin."),
    ("The QA team checks the summaries in src/ledger.py.",
     "The UX team checks the summaries in src/ledger.py."),
]


def _refused_everywhere(evidence: str, claim: str) -> None:
    anchor = _anchor(evidence)
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "role", "name"), (claim, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and reasons & {"support.subject", "support.role", "support.name"}, (
        claim, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), claim


def _kept_everywhere(evidence: str, claim: str) -> None:
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (claim, reasons)


@pytest.mark.parametrize(("name", "evidence", "wrong", "faithful"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_a_short_name_stands_only_for_the_words_it_abbreviates(name, evidence, wrong,
                                                               faithful):
    _kept_everywhere(evidence, evidence)
    _refused_everywhere(evidence, wrong)
    if faithful is not None:
        _kept_everywhere(evidence, faithful)


@pytest.mark.parametrize(("evidence", "claim"), KEPT, ids=[c[1] for c in KEPT])
def test_genuine_initialisms_labels_and_names_keep_their_support(evidence, claim):
    _kept_everywhere(evidence, claim)


@pytest.mark.parametrize(("evidence", "claim"), SWAPPED, ids=[c[1] for c in SWAPPED])
def test_an_acronym_never_stands_for_another(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("subject", "name"), (claim, verdict)


JOURNEYS = [
    ("Set the cache time to live to 60s in src/cache.py.",
     "Set the cache TTL to 60s in src/cache.py.", "Set the cache CPU to 60s in src/cache.py."),
    ("The coordinator, who paged the DBA on Monday, retained the WAL segments in srv/wal.log "
     "until Thursday.", "The coordinator retained the WAL segments in srv/wal.log until "
     "Thursday.", "The DBA retained the WAL segments in srv/wal.log until Thursday."),
]


@pytest.mark.parametrize(("typed", "faithful", "rewrite"), JOURNEYS,
                         ids=["duration", "participant"])
def test_the_cli_delivers_the_initialism_and_never_another_name(tmp_path, typed, faithful,
                                                                rewrite):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), bodies
    assert not bodies, bodies
