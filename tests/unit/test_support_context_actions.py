"""Technical scope and predicate verbs survive a near-verbatim restatement; a change does not.

Synthetic cases only. Every altered statement keeps nearly every word of its evidence but
drops, replaces, inverts or widens the deployment stage, environment, region, jurisdiction
or day the clause was limited to; puts a generic verb (uses, runs, sets, gets) in place of
the cited action, or the reverse; or turns an undirected copy, transfer or retrieval into an
upload or a download. Each family is paired with truthful restatements (a moved or
reworded scope, a CI script named by its own path, a format, the date of a past event, a
purpose adjunct, a verb of the same action, a short topic, a stated route) that keep their
support in the shared check, at Map validation and in Fold.
"""

from __future__ import annotations

import json
import time

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support, fold_text_support


def _altered(evidence: str, old: str, new: str) -> str:
    assert evidence.count(old) == 1, (evidence, old)
    return evidence.replace(old, new)


def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, quote: str, anchor: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=quote, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


def _anchor(text: str) -> str:
    return next(lit.surface for lit in lex.hard_literals(text) if lit.kind == "path")


# -- the reported cases: (name, evidence, cited words, replacement, reason) -----------------
REPORTED = [
    ("changed_to_generic", "The worker in sec/bridge.py deletes the records after the weekly "
     "export.", "deletes", "uses", "subject"),
    ("reversed_1", "The worker in sec/bridge.py uploads the completed dataset at midnight.",
     "uploads", "downloads", "subject"),
    ("reversed_2", "The worker in sec/bridge.py downloads a list of the current products.",
     "downloads", "uploads", "subject"),
    ("now_external", "The tool in sec/bridge.py copies the complete local database by "
     "default.", "copies", "uploads", "subject"),
    ("rewritten", "The scheduler in jobs/app.py checks the report before notification.",
     "checks", "runs", "subject"),
    ("new_scope", "Store the weekly order summary in orders/db.py in the EU.", " in the EU", "",
     "condition"),
    ("environment", "Enable the payment provider in orders/api.py in staging.", " in staging",
     "", "condition"),
    ("removed_environment", "The version in orders/log.py disables detailed logging in "
     "production.", " in production", "", "condition"),
    ("zone", "Run the nightly script in jobs/update.sh in the western datacenter.",
     "in the western", "at the eastern", "subject"),
    ("preposition", "The filter in src/filter.py applies to products from the western region.",
     "from the western", "in the eastern", "subject"),
    ("region", "All users in the EEA can fetch a matching file using src/doc.py.", " in the EEA",
     "", "condition"),
    ("second", "The fallback in src/queue.py uses the secondary region in development.",
     " in development", "", "condition"),
    ("amount", "The report in src/ledger.py limits weekly approvals to 25 orders.", "limits",
     "sets", "subject"),
    ("direction", "This service in api/orders.py copies the invoice from the seller to the "
     "buyer.", "from the seller to the buyer", "from the buyer to the seller", "role"),
    ("quantity", "Read the newest entry from logs/events.py before closing the session.",
     "newest", "oldest", "subject"),
    ("condition", "Limit entry to the registry in src/lock.py to editors on weekdays.",
     " on weekdays", "", "condition"),
]


@pytest.mark.parametrize(("name", "evidence", "old", "new", "reason"), REPORTED,
                         ids=[c[0] for c in REPORTED])
def test_reported_changes_are_refused_by_support_map_and_fold(name, evidence, old, new,
                                                               reason):
    claim = _altered(evidence, old, new)
    anchor = _anchor(evidence)
    exact, _ = _map(evidence, evidence, anchor)
    assert exact is not None and exact.claim == evidence, name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    changed, reasons = _map(evidence, claim, anchor)
    assert changed is None and f"support.{reason}" in reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


# The reported synonym and word-order controls stay supported at Map.
CONTROLS = [
    ("Enable the payment provider in orders/api.py in staging.",
     "In staging, enable the payment provider in orders/api.py."),
    ("The script in src/index.py loads the catalog during the import.",
     "The script in src/index.py reads the catalog during the import."),
    ("The report service in src/api.py sends its updates to the regional office.",
     "The report service in src/api.py transmits its updates to the regional office."),
    ("The report service in src/api.py edits the staging table during migration.",
     "The report service in src/api.py modifies the staging table during migration."),
    ("The report service in src/api.py drops records without customer names.",
     "The report service in src/api.py removes records without customer names."),
    ("The driver in src/api.py stores the record after each update.",
     "The driver in src/api.py saves the record after each update."),
    ("The test tool in src/api.py verifies the number of records.",
     "The test tool in src/api.py checks the number of records."),
    ("The tool in src/api.py queues a report when it sees a change.",
     "The tool in src/api.py enqueues a report when it sees a change."),
]


@pytest.mark.parametrize(("evidence", "claim"), CONTROLS, ids=[c[1][:32] for c in CONTROLS])
def test_reported_controls_keep_their_support(evidence, claim):
    assert check_support(claim, [evidence])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, reasons


# -- unseen changes: (name, evidence, cited words, replacement, reason) ---------------------
CHANGED = [
    # a scope dropped: stage, environment, acronym, region, day or time window
    ("prod dropped", "Rotate the signing keys in ops/keys.py in production.", " in production",
     "", "condition"),
    ("dev dropped", "Enable verbose tracing in svc/trace.py in dev.", " in dev", "",
     "condition"),
    ("acronym stage", "Run the data migration in db/migrate.py in QA.", " in QA", "",
     "condition"),
    ("sandbox", "Disable the rate limiter in api/limit.py in the sandbox.", " in the sandbox",
     "", "condition"),
    ("within the EU", "Keep customer invoices in billing/store.py within the EU.",
     " within the EU", "", "condition"),
    ("subject group", "Users in the UK can export reports with tools/export.py.", " in the UK",
     "", "condition"),
    ("named region", "Replicate the cache in svc/cache.py across the northern region.",
     " across the northern region", "", "condition"),
    ("night", "Run the cleanup in ops/gc.py at night.", " at night", "", "condition"),
    ("business hours", "Allow deploys with ops/deploy.py during business hours.",
     " during business hours", "", "condition"),
    ("weekends", "Pause the importer in src/imp.py on weekends.", " on weekends", "",
     "condition"),
    ("fronted", "In production, the gateway in api/gw.py rejects unsigned requests.",
     "In production, the", "The", "condition"),
    ("environment noun", "The cache in svc/cache.py stays warm in the staging environment.",
     " in the staging environment", "", "condition"),
    ("target stage", "Deploy the worker from ops/deploy.py to production.", " to production",
     "", "condition"),
    ("ci not named", "Run the reindex in ops/index.py in CI.", " in CI", "", "condition"),
    ("product is no stage", "The importer in src/imp.py accepts product feeds in production.",
     " in production", "", "condition"),
    ("cut with a later clause", "Enable the payment provider in orders/api.py in staging, and "
     "log every refund.", " in staging", "", "condition"),
    ("modifier of a region", "Store audit logs from svc/audit.py in the western datacenter.",
     "the western datacenter", "the datacenter", "condition"),
    # a scope replaced, also with another preposition, or inverted
    ("stage and preposition", "Enable verbose tracing in svc/trace.py in staging.",
     "in staging", "on development", "subject"),
    ("day and preposition", "Pause the importer in src/imp.py on weekdays.", "on weekdays",
     "at weekends", "subject"),
    ("everywhere", "Keep customer invoices in billing/store.py in the EU.", "in the EU",
     "everywhere", "subject"),
    ("all environments", "Rotate the signing keys in ops/keys.py in production.",
     "in production", "in all environments", "subject"),
    ("another acronym", "Keep customer invoices in billing/store.py within the EEA.",
     "within the EEA", "across the US", "subject"),
    ("outside", "Keep customer invoices in billing/store.py in the EU.", "in the EU",
     "outside the EU", "condition"),
    # a scope widened by another of the same kind
    ("stage added", "Enable the payment provider in orders/api.py in staging.", "in staging.",
     "in staging and production.", "subject"),
    ("acronym added", "Store the order summary in orders/db.py in the EU.", "in the EU.",
     "in the EU and the US.", "subject"),
    ("day added", "Pause the importer in src/imp.py on weekdays.", "on weekdays.",
     "on weekdays and weekends.", "subject"),
    ("stage added beside a product", "Enable product feeds in src/imp.py in staging.",
     "in staging.", "in staging and production.", "subject"),
    # a generic predicate verb for the cited action, and back
    ("validates as uses", "The importer in src/imp.py validates the batch before loading.",
     "validates", "uses", "subject"),
    ("pronoun subject", "We delete the stale sessions in svc/session.py every hour.", "delete",
     "use", "subject"),
    ("modal", "The job in ops/job.py should archive the access logs nightly.", "archive", "use",
     "subject"),
    ("instruction with object", "Check the export totals in jobs/export.py before publishing.",
     "Check", "Run", "subject"),
    ("plain subject", "The scheduler retries the failed upload after a minute.", "retries",
     "gets", "subject"),
    ("caps as sets", "The loader in src/load.py caps the batch size at 500 rows.", "caps",
     "sets", "subject"),
    ("generic for generic", "The proxy in net/proxy.py uses the regional cache.", "uses", "runs",
     "subject"),
    ("gets as sets", "The worker in svc/w.py gets the config from the vault.", "gets", "sets",
     "subject"),
    ("runs as uses", "The deploy tool in ops/deploy.py runs the smoke checks.", "runs", "uses",
     "subject"),
    ("plain subject, cited generic", "The scheduler runs the nightly report.", "runs",
     "deletes", "subject"),
    # an action that moves data, where the evidence states no route
    ("copy as upload", "The backup job in ops/backup.py copies the customer table every night.",
     "copies", "uploads", "subject"),
    ("copy as download", "The sync tool in ops/sync.py copies the ledger nightly.", "copies",
     "downloads", "subject"),
    ("get as download", "The CLI in src/cli.py gets the release notes.", "gets", "downloads",
     "subject"),
    ("load as download", "The loader in src/load.py loads the catalog at startup.", "loads",
     "downloads", "subject"),
    ("read as import", "The parser in src/p.py reads the partner file.", "reads", "imports",
     "subject"),
    ("transfer as upload", "The relay in net/relay.py transfers the archive at noon.",
     "transfers", "uploads", "subject"),
    ("copy as send", "The relay in net/relay.py copies the archive at noon.", "copies", "sends",
     "subject"),
]


@pytest.mark.parametrize(("name", "evidence", "old", "new", "reason"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_unseen_scope_verb_and_route_changes_are_refused(name, evidence, old, new, reason):
    claim = _altered(evidence, old, new)
    assert check_support(evidence, [evidence]), name  # the evidence supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


# -- truthful restatements: (name, evidence, statement) ------------------------------------
FAITHFUL = [
    ("scope fronted", "Rotate the signing keys in ops/keys.py in production.",
     "In production, rotate the signing keys in ops/keys.py."),
    ("scope fronted without comma", "The worker in src/cache.py expires cached entries after "
     "30 seconds in staging.", "In staging src/cache.py expires cached entries after 30 "
     "seconds."),
    ("region fronted", "Store audit logs from svc/audit.py in the western datacenter.",
     "In the western datacenter, store audit logs from svc/audit.py."),
    ("day fronted", "Pause the importer in src/imp.py on weekdays.",
     "On weekdays, pause the importer in src/imp.py."),
    ("group fronted", "Users in the EEA can fetch a matching file using src/doc.py.",
     "In the EEA, users can fetch a matching file using src/doc.py."),
    ("dev written out", "Enable verbose tracing in svc/trace.py in dev.",
     "Enable verbose tracing in svc/trace.py in development."),
    ("prod written out", "Disable the rate limiter in api/limit.py in prod.",
     "Disable the rate limiter in api/limit.py in production."),
    ("preposition reworded", "Allow up to 60 requests per minute in src/cache.py on staging.",
     "In staging allow up to 60 requests per minute in src/cache.py."),
    ("article reworded", "Store the summary in orders/db.py in the EU.",
     "Store a summary in orders/db.py in the EU."),
    ("unit equivalent", "Wait 30 seconds in src/cache.py before retrying in staging.",
     "Wait 30s in src/cache.py before retrying in staging."),
    ("route moved", "Copy invoices from archive to staging before testing src/cache.py.",
     "Before testing src/cache.py copy invoices from archive to staging."),
    ("ci script by path", "Run the smoke tests in ci/smoke.yml in CI.",
     "Run the smoke tests in ci/smoke.yml."),
    ("ci workflow by path", "Run the lint job in .github/workflows/lint.yml in CI.",
     "Run the lint job in .github/workflows/lint.yml."),
    ("stage named by path", "Enable the payment provider in config/staging.toml in staging.",
     "Enable the payment provider in config/staging.toml."),
    ("format", "Export the invoice totals from billing/export.py in JSON.",
     "Export the invoice totals from billing/export.py."),
    ("unit of time", "Log the request timestamps in src/log.py in UTC.",
     "Log the request timestamps in src/log.py."),
    ("date of a past event", "On Monday the importer in src/imp.py dropped 40 duplicate rows.",
     "The importer in src/imp.py dropped 40 duplicate rows."),
    ("time of a past event", "The nightly backup in ops/backup.py failed in the morning.",
     "The nightly backup in ops/backup.py failed."),
    ("narrative place", "We agreed in the meeting to keep the retry logic in src/cache.py.",
     "We agreed to keep the retry logic in src/cache.py."),
    ("other clause restated", "Back up the database in ops/db.py at night and rotate the logs "
     "at noon.", "Rotate the logs at noon."),
    ("list member left out", "Never deploy src/cache.py on Fridays or holidays.",
     "Never deploy src/cache.py on Fridays."),
    ("scope added to a plain fact", "Enable the payment provider in orders/api.py.",
     "Enable the payment provider in orders/api.py in production."),
    ("purpose shortened", "Set the proxy timeout to 30s in src/cache.py for the staging "
     "cluster.", "Set the proxy timeout to 30s in src/cache.py"),
    # the same action written with a generic verb, or the reverse
    ("execute as run", "The service in svc/db.py executes the migrations at startup.",
     "The service in svc/db.py runs the migrations at startup."),
    ("configure as set", "The loader in src/load.py configures the cache size to 25 entries.",
     "The loader in src/load.py sets the cache size to 25 entries."),
    ("employ as use", "The worker in src/w.py employs the old ledger.",
     "The worker in src/w.py uses the old ledger."),
    ("obtain as get", "The client in src/client.py obtains a token at login.",
     "The client in src/client.py gets a token at login."),
    ("create as make", "The CLI in src/cli.py creates the summary file.",
     "The CLI in src/cli.py makes the summary file."),
    ("plain subject, same action", "The scheduler executes the nightly report.",
     "The scheduler runs the nightly report."),
    # a direction the evidence states, or a verb that shares the action
    ("copy with a route", "The backup job in ops/backup.py copies the nightly dump to the "
     "remote bucket.", "The backup job in ops/backup.py uploads the nightly dump to the remote "
     "bucket."),
    ("get with a source", "The CLI in src/cli.py gets the release notes from the update server.",
     "The CLI in src/cli.py downloads the release notes from the update server."),
    ("fetch as download", "The job in src/feed.py fetches the vendor feed every hour.",
     "The job in src/feed.py downloads the vendor feed every hour."),
    ("load as import", "The importer in src/imp.py loads the dump into the warehouse.",
     "The importer in src/imp.py imports the dump into the warehouse."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_truthful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


MAP_CHANGED = [
    ("Rotate the signing keys in ops/keys.py in production.",
     "Rotate the signing keys in ops/keys.py.", "support.condition"),
    ("Users in the UK can export reports with tools/export.py.",
     "Users can export reports with tools/export.py.", "support.condition"),
    ("Pause the importer in src/imp.py on weekdays.",
     "Pause the importer in src/imp.py at weekends.", "support.subject"),
    ("Keep customer invoices in billing/store.py in the EU.",
     "Keep customer invoices in billing/store.py outside the EU.", "support.condition"),
    ("We delete the stale sessions in svc/session.py every hour.",
     "We use the stale sessions in svc/session.py every hour.", "support.subject"),
    ("The backup job in ops/backup.py copies the customer table every night.",
     "The backup job in ops/backup.py uploads the customer table every night.",
     "support.subject"),
]


@pytest.mark.parametrize(("text", "claim", "reason"), MAP_CHANGED,
                         ids=[c[2] + ":" + c[1][:28] for c in MAP_CHANGED])
def test_map_and_proposals_refuse_unseen_changes(text, claim, reason):
    anchor = _anchor(text)
    exact, _ = _map(text, text, anchor)
    assert exact is not None and exact.claim == text
    changed, reasons = _map(text, claim, anchor)
    assert changed is None and reason in reasons, reasons
    assert _proposed(text, text, anchor)
    assert not _proposed(claim, text, anchor)


MAP_KEPT = [
    ("Rotate the signing keys in ops/keys.py in production.",
     "In production, rotate the signing keys in ops/keys.py."),
    ("Run the smoke tests in ci/smoke.yml in CI.", "Run the smoke tests in ci/smoke.yml."),
    ("Export the invoice totals from billing/export.py in JSON.",
     "Export the invoice totals from billing/export.py."),
    ("The service in svc/db.py executes the migrations at startup.",
     "The service in svc/db.py runs the migrations at startup."),
    ("The sync job in jobs/sync.py copies new invoices from S3 to the local disk.",
     "jobs/sync.py downloads new invoices from S3 to the local disk."),
]


@pytest.mark.parametrize(("text", "claim"), MAP_KEPT, ids=[c[1][:32] for c in MAP_KEPT])
def test_map_keeps_truthful_restatements(text, claim):
    kept, reasons = _map(text, claim, _anchor(text))
    assert kept is not None and kept.claim == claim, reasons


# -- generic verbs: full clauses only, both directions ----------------------------------------
def test_a_generic_verb_is_compared_in_a_full_clause_and_tolerated_on_a_short_topic():
    # The salvage input: a short topic claim with no quote is its own evidence.
    assert fold_text_support("ADD_DECISION", "Use wal backup", [{"claim": "Verify wal backup"}])
    assert check_support("Use wal backup", ["Verify wal backup"])
    # The same verbs in a full clause name different actions.
    for evidence, claim in [
        ("Verify the wal backup in ops/db.py before every restore.",
         "Use the wal backup in ops/db.py before every restore."),
        ("The restore job in ops/db.py verifies the wal backup.",
         "The restore job in ops/db.py uses the wal backup."),
        ("The restore job in ops/db.py uses the wal backup.",
         "The restore job in ops/db.py verifies the wal backup."),
    ]:
        verdict = check_support(claim, [evidence])
        assert not verdict and verdict.reason == "subject", (claim, verdict)


def test_a_generic_verb_of_the_same_action_or_the_same_verb_is_kept():
    for evidence, claim in [
        ("The job in ops/run.py runs the migrations.", "The job in ops/run.py ran the migrations."),
        ("The job in ops/run.py uses the cache.", "The job in ops/run.py used the cache."),
        ("The loader in src/load.py sets the cache size to 25 entries.",
         "The loader in src/load.py changes the cache size to 25 entries."),
        ("The worker in src/w.py receives a token at login.",
         "The worker in src/w.py gets a token at login."),
    ]:
        assert check_support(claim, [evidence]), claim


def test_a_renamed_noun_after_a_plain_subject_is_not_read_as_a_verb():
    # "runs" names the jobs here; the noun change itself is left to the other checks.
    unit = lex.analyse("The nightly runs fail on Mondays.")
    sent = lex.analyse("The nightly jobs fail on Mondays.", evidence=True)
    assert slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit])) is None


# -- the slot API ------------------------------------------------------------------------------
def _terms(text: str) -> dict[str, str]:
    sent = lex.analyse(text, evidence=True)
    seq = slots.slots(sent)
    return {sent.text[seq[t.at].start:seq[t.at].end]: t.kind for t in slots.scope_terms(sent)}


def test_scope_words_are_read_by_their_form_and_a_closed_vocabulary():
    assert _terms("Enable the provider in src/x.py in staging.") == {"staging": "stage"}
    assert _terms("Run the reindex in src/x.py in CI.") == {"CI": "stage"}
    assert _terms("Keep the cache in src/x.py warm in the staging environment.") == {
        "staging": "stage"}
    assert _terms("Store the summary in src/x.py in the EU.") == {"EU": "named"}
    assert _terms("Pause the importer in src/x.py on weekdays.") == {"weekdays": "time"}
    assert _terms("Allow deploys with src/x.py during business hours.") == {"hours": "time"}
    assert _terms("Run the job in src/x.py in the western datacenter.") == {
        "datacenter": "region"}
    # A format, a unit, a thing named after a stage and a plain place are not stages.
    assert _terms("Export the totals from src/x.py in JSON.") == {}
    assert _terms("Log the timestamps in src/x.py in UTC.") == {}
    assert _terms("Set the timeout in src/x.py for the staging cluster.") == {}
    assert _terms("We agreed in the meeting to keep src/x.py.") == {}


def _scope(claim: str, evidence: str) -> tuple[str, tuple[str, ...]] | None:
    unit, sent = lex.analyse(claim), lex.analyse(evidence, evidence=True)
    return slots.scope_change(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit]))


def test_scope_change_reports_the_words_concerned():
    assert _scope("Enable the cache in src/x.py.", "Enable the cache in src/x.py in staging.") == (
        "condition", ("in", "staging"))
    assert _scope("Enable the cache in src/x.py outside the EU.",
                  "Enable the cache in src/x.py in the EU.") == ("condition", ("EU",))
    assert _scope("Enable the cache in src/x.py in staging and production.",
                  "Enable the cache in src/x.py in staging.") == ("subject",
                                                                  ("production", "staging"))
    assert _scope("In staging, enable the cache in src/x.py.",
                  "Enable the cache in src/x.py in staging.") is None
    assert _scope("Enable the cache in ci/x.yml.", "Enable the cache in ci/x.yml in CI.") is None


def test_scope_cost_stays_bounded_on_long_scoped_sentences():
    phrases = " ".join(f"in region{i} on weekdays during business hours" for i in range(60))
    evidence = f"Replicate the cache in svc/cache.py {phrases} in the EU."
    claim = f"Replicate the cache in svc/cache.py {phrases}."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0
