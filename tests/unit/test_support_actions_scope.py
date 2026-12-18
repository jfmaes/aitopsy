"""Action, actor, recipient and scope survive a near-verbatim restatement; a change does not.

Synthetic cases only. Every altered statement keeps nearly every word of its evidence but
names another action (a verb of another action class, a cited stop-word verb replaced, an
instruction turned into an account of another action), another actor or recipient, trades
the actor with the recipient, inserts a restriction on a cited noun, widens a named place
or group to all of them, or drops it. Each family is paired with faithful restatements
(verbs of the same action, inflections, adverbs, added head nouns, moved phrases, a change
of voice, reordered lists and clauses) that keep their support in the shared check, at Map
validation and in Fold.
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

# -- altered statements ---------------------------------------------------------------------
# (name, evidence, cited words, replacement, reason)
CHANGED = [
    # another action in place of the cited one
    ("deleted dump uploaded", "The exporter in jobs/export.py deletes the customer dump "
     "after the audit.", "deletes", "uploads", "subject"),
    ("archive purged", "The task in ops/gc.py archives inactive accounts every month.",
     "archives", "purges", "subject"),
    ("encrypted dump published", "The backup job in ops/backup.py encrypts the nightly "
     "database dump.", "encrypts", "publishes", "subject"),
    ("logged logins blocked", "The relay in net/relay.py logs failed logins from the admin "
     "portal.", "logs", "blocks", "subject"),
    ("restart for kill", "We restart the worker in svc/run.py after each deploy.", "restart",
     "kill", "subject"),
    ("modal archive", "The cron entry in ops/logs.py should archive the access logs.",
     "archive", "delete", "subject"),
    ("opening instruction", "Mask customer emails in logs/mask.py before export.", "Mask",
     "Export", "subject"),
    ("cited stop-word verb", "The worker in ops/ledger.py uses the old ledger.", "uses",
     "deletes", "subject"),
    ("cited setting cleared", "The loader in src/load.py sets the product cache to 25 entries.",
     "sets", "clears", "subject"),
    ("instruction as another act", "Keep the nightly backups in ops/backup.py for audits.",
     "Keep", "Purged", "subject"),
    # another actor or recipient
    ("approver", "Invoices in fin/pay.py must be approved by one auditor.", "auditor", "intern",
     "subject"),
    ("single approver", "Releases in ops/release.py need sign-off from a single maintainer.",
     "maintainer", "contractor", "subject"),
    ("recipient", "The relay in net/relay.py forwards alerts to the on-call engineer.",
     "on-call engineer", "whole team", "subject"),
    # actor and recipient traded
    ("traded roles", "The importer in src/imp.py notifies the exporter after each batch.",
     "importer in src/imp.py notifies the exporter",
     "exporter in src/imp.py notifies the importer", "role"),
    ("traded names", "Alice in ops/review.py approves the request from Bob.",
     "Alice in ops/review.py approves the request from Bob",
     "Bob in ops/review.py approves the request from Alice", "role"),
    ("traded paths", "Module src/a.py imports src/b.py at startup.",
     "src/a.py imports src/b.py", "src/b.py imports src/a.py", "role"),
    # a restriction inserted before a cited noun
    ("stale files", "The cleanup job in ops/gc.py deletes temp files after the review.",
     "temp files", "stale temp files", "subject"),
    ("external partners", "The importer in src/imp.py rejects records from partners.",
     "from partners", "from external partners", "subject"),
    ("signing keys", "Rotate the keys in ops/keys.py every quarter.", "the keys",
     "the signing keys", "subject"),
    ("legacy subject", "The importer in src/imp.py accepts invoices from suppliers.",
     "The importer", "The legacy importer", "subject"),
    ("regional recipients", "The exporter in jobs/export.py emails the summary to managers.",
     "to managers", "to regional managers", "subject"),
    # a named place or group widened or dropped
    ("every country", "Enable the discount in billing/rules.py for customers in Portugal.",
     "in Portugal", "in every country", "subject"),
    ("worldwide", "Enable the discount in billing/rules.py for customers in Portugal.",
     "in Portugal", "worldwide", "subject"),
    ("any region", "Store the backups from ops/snap.py in the Frankfurt region.",
     "the Frankfurt region", "any region", "subject"),
    ("all emails", "Mask customer emails in logs/mask.py before export.", "customer emails",
     "all emails", "subject"),
    ("place dropped", "Enable the discount in billing/rules.py for customers in Portugal.",
     " in Portugal", "", "condition"),
    ("all customers", "Enable the discount in billing/rules.py for customers in Portugal.",
     "customers in Portugal", "all customers", "condition"),
    ("platform dropped", "Never run the reindex in ops/index.py on Windows.", " on Windows",
     "", "condition"),
    # other languages stay strict
    ("es place widened", "Activar el descuento en billing/rules.py para clientes en Portugal.",
     "en Portugal", "en todos los países", "subject"),
]


def _altered(evidence: str, old: str, new: str) -> str:
    assert evidence.count(old) == 1, (evidence, old)
    return evidence.replace(old, new)


@pytest.mark.parametrize(("name", "evidence", "old", "new", "reason"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_a_changed_action_actor_restriction_or_place_is_refused(name, evidence, old, new,
                                                                 reason):
    claim = _altered(evidence, old, new)
    assert check_support(evidence, [evidence]), name  # the evidence supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert not fold_text_support("ADD_DECISION", claim, rows), name


# -- faithful restatements ------------------------------------------------------------------
FAITHFUL = [
    # one verb for another of the same action, as the predicate of the same subject
    ("fetch retrieve", "The job in src/feed.py fetches the vendor feed every hour.",
     "src/feed.py retrieves the vendor feed every hour."),
    ("create generate", "The script in tools/idx.py creates the search index on startup.",
     "tools/idx.py generates the search index on startup."),
    ("launch start", "The supervisor in svc/sup.py launches the worker on boot.",
     "The supervisor in svc/sup.py starts the worker on boot."),
    ("print display", "The CLI in src/cli.py prints the summary after each run.",
     "src/cli.py displays the summary after each run."),
    ("clear empty", "The job in jobs/clean.py clears the temp directory on startup.",
     "jobs/clean.py empties the temp directory on startup."),
    ("copy download", "The sync job in jobs/sync.py copies new invoices from S3 to the local "
     "disk.", "jobs/sync.py downloads new invoices from S3 to the local disk."),
    ("push upload", "The deploy script in ops/deploy.sh pushes the image to the registry.",
     "ops/deploy.sh uploads the image to the registry."),
    ("delete purge", "The cron job in ops/cron.py deletes logs older than 30 days.",
     "ops/cron.py purges logs older than 30 days."),
    ("stop-word run", "The service in svc/db.py runs the migrations at startup.",
     "The service in svc/db.py executes the migrations at startup."),
    ("stop-word set", "The loader in src/load.py sets the cache size to 25 entries.",
     "The loader in src/load.py configures the cache size to 25 entries."),
    ("opening synonym", "Delete the stale lock files in ops/locks.py before a restart.",
     "Remove the stale lock files in ops/locks.py before a restart."),
    ("past tense", "The importer in src/imp.py dropped the duplicate rows.",
     "The importer in src/imp.py removed the duplicate rows."),
    ("inflection", "The parser in lib/parse.py handles malformed input.",
     "The parser in lib/parse.py handled malformed input."),
    ("restated later clause", "We parse the file in src/p.py and then validate it.",
     "We validate the file in src/p.py."),
    # words added that restrict no cited noun
    ("adverb", "The worker in src/w.py sends the report after the review.",
     "src/w.py automatically sends the report after the review."),
    ("adverb before outcome", "The flaky test in src/flaky.py failed after the upgrade.",
     "The flaky test in src/flaky.py first failed after the upgrade."),
    ("adverb before instruction", "Delete the stale lock files in ops/locks.py before a "
     "restart.", "Immediately delete the stale lock files in ops/locks.py before a restart."),
    ("head noun", "On macOS src/cache.py sometimes completes without an error.",
     "On macOS the job in src/cache.py sometimes completes without an error."),
    ("identified referent", "Use port 3210 in svc/api.py for the admin console.",
     "Use the internal port 3210 in svc/api.py for the admin console."),
    ("linking verb", "Keep the retry counter in net/retry.py monotonic.",
     "The retry counter in net/retry.py stays monotonic."),
    ("quantifier added", "The worker in svc/w.py logs errors to stderr.",
     "svc/w.py logs all errors to stderr."),
    # moved, reordered or restructured
    ("list reordered", "Run lint and tests in ci/check.py before merging.",
     "Run tests and lint in ci/check.py before merging."),
    ("clauses reordered", "Back up the database in ops/db.py at 02:00 and rotate the logs at "
     "03:30.", "Rotate the logs at 03:30 and back up the database in ops/db.py at 02:00."),
    ("voice", "The editor in docs/rev.py reviews the batch.",
     "The batch in docs/rev.py is reviewed by the editor."),
    ("place moved", "On Windows the installer in setup/win.py requires admin rights.",
     "The installer in setup/win.py requires admin rights on Windows."),
    ("place fronted", "Enable the discount in billing/rules.py for customers in Portugal.",
     "For customers in Portugal, enable the discount in billing/rules.py."),
    ("acronym is no place", "Run the smoke tests in ci/smoke.yml in CI.",
     "Run the smoke tests in ci/smoke.yml."),
    ("generic phrase", "The parser in lib/parse.py supports Python 3.12 across all supported "
     "platforms.", "lib/parse.py supports Python 3.12."),
    ("account of a discussion", "Keep the session cache in svc/session.py small.",
     "Discussed the session cache in svc/session.py."),
    ("account of the same act", "Keep the session cache in svc/session.py small.",
     "Kept the session cache in svc/session.py small."),
    ("each for every", "Rotate the keys in ops/keys.py every quarter.",
     "Rotate the keys in ops/keys.py each quarter."),
    ("one as a digit", "Invoices in fin/pay.py must be approved by one auditor.",
     "Invoices in fin/pay.py must be approved by 1 auditor."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_a_verb_of_the_same_action_never_reverses_it():
    # Polar pairs stay refused even where a verb belongs to several classes.
    for evidence, claim in [
        ("The job in jobs/tmp.py keeps temp files older than 7 days.",
         "The job in jobs/tmp.py deletes temp files older than 7 days."),
        ("The uploader in svc/up.py uploads the nightly archive.",
         "The uploader in svc/up.py downloads the nightly archive."),
        ("The gateway in api/gw.py grants access to the reporting team.",
         "The gateway in api/gw.py revokes access to the reporting team."),
    ]:
        verdict = check_support(claim, [evidence])
        assert not verdict, (claim, verdict)


def test_a_word_cited_elsewhere_does_not_make_a_verb_exchange_a_move():
    # The cited "export" is still there: "Export" is a new action, not a moved word.
    verdict = check_support("Export customer emails in logs/mask.py before export.",
                            ["Mask customer emails in logs/mask.py before export."])
    assert not verdict and verdict.reason == "subject"
    # A cited verb of a later clause restated alone has moved.
    assert check_support("We validate the file in src/p.py.",
                         ["We parse the file in src/p.py and then validate it."])
    # Pooled evidence: another cited sentence may supply the verb.
    assert check_support("The task in ops/gc.py purges inactive accounts every month.",
                         ["The task in ops/gc.py archives inactive accounts every month.",
                          "The task in ops/gc.py purges inactive accounts every month."])


# -- slot alignment API ------------------------------------------------------------------------
def _pair(claim: str, evidence: str) -> tuple[lex.Sentence, lex.Sentence]:
    return lex.analyse(claim), lex.analyse(evidence, evidence=True)


def test_slot_edits_report_the_words_concerned():
    unit, sent = _pair("The worker in src/x.py uploads the records.",
                       "The worker in src/x.py deletes the records.")
    cited, stated = slots.Vocabulary.of([sent]), slots.Vocabulary.of([unit])
    assert slots.substitution(unit, sent, cited=cited, stated=stated) == ("uploads", "deletes")
    unit, sent = _pair("The batch in src/x.py is checked by one manager.",
                       "The batch in src/x.py is checked by one editor.")
    assert slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit])) == ("manager", "editor")
    unit, sent = _pair("The importer in src/x.py accepts bulk orders.",
                       "The importer in src/x.py accepts orders.")
    assert slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit])) == ("bulk", "orders")
    assert slots.exchange(*_pair("The exporter in src/x.py notifies the importer.",
                                 "The importer in src/x.py notifies the exporter.")) == (
        "importer", "exporter")
    assert slots.exchange(*_pair("Run tests and lint in src/x.py.",
                                 "Run lint and tests in src/x.py.")) is None
    assert slots.dropped_place(*_pair("Enable the cache in src/x.py.",
                                      "Enable the cache in src/x.py on Linux.")) == (
        "on", "Linux")
    assert slots.dropped_place(*_pair("Enable the cache in src/x.py.",
                                      "Enable the cache in src/x.py in CI.")) is None


# -- Map, proposed Fold and the truthful controls ------------------------------------------------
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


MAP_CASES = [
    ("The exporter in jobs/export.py deletes the customer dump after the audit.",
     "The exporter in jobs/export.py uploads the customer dump after the audit.",
     "jobs/export.py", "support.subject"),
    ("Invoices in fin/pay.py must be approved by one auditor.",
     "Invoices in fin/pay.py must be approved by one intern.", "fin/pay.py", "support.subject"),
    ("The importer in src/imp.py notifies the exporter after each batch.",
     "The exporter in src/imp.py notifies the importer after each batch.", "src/imp.py",
     "support.role"),
    ("The importer in src/imp.py accepts invoices from regional suppliers.",
     "The importer in src/imp.py accepts overdue invoices from regional suppliers.",
     "src/imp.py", "support.subject"),
    ("For invoices from resellers in Portugal, use src/imp.py to export the totals.",
     "For invoices from resellers in all countries, use src/imp.py to export the totals.",
     "src/imp.py", "support.subject"),
    ("Never run the reindex in ops/index.py on Windows.",
     "Never run the reindex in ops/index.py.", "ops/index.py", "support.condition"),
]


@pytest.mark.parametrize(("text", "claim", "anchor", "reason"), MAP_CASES,
                         ids=[c[3] + ":" + c[1][:24] for c in MAP_CASES])
def test_map_refuses_the_change_and_keeps_the_exact_control(text, claim, anchor, reason):
    exact, _ = _map(text, text, anchor)
    assert exact is not None and exact.claim == text
    changed, reasons = _map(text, claim, anchor)
    assert changed is None and reason in reasons, reasons
    # The proposed Fold text is held to the claim's own words as well.
    assert _proposed(text, text, anchor)
    assert not _proposed(claim, text, anchor)


@pytest.mark.parametrize(("text", "claim", "anchor"), [
    ("The importer in src/imp.py handles archived orders when loading invoices.",
     "The importer in src/imp.py processes archived orders when loading invoices.",
     "src/imp.py"),
    ("The cache in svc/cache.py stores sessions for 15 minutes.",
     "The cache in svc/cache.py keeps sessions for 15 minutes.", "svc/cache.py"),
    ("The proxy in net/proxy.py forwards requests to the upstream server.",
     "The proxy in net/proxy.py routes requests to the upstream server.", "net/proxy.py"),
])
def test_map_keeps_a_verb_of_the_same_action(text, claim, anchor):
    kept, reasons = _map(text, claim, anchor)
    assert kept is not None and kept.claim == claim, reasons
    # A Map claim already held to its quote folds as itself.
    assert fold_text_support("ADD_DECISION", claim, [{"claim": claim, "quote": text}])


def test_alignment_cost_stays_bounded_with_traded_words():
    words = " ".join(f"item{i} value{i}" for i in range(120))
    evidence = f"The loader in src/load.py sends {words} from the importer to the exporter."
    claim = f"The loader in src/load.py sends {words} from the exporter to the importer."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0
