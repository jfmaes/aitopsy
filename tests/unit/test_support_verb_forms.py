"""Actions keep their verb in every grammatical form; actors and recipients keep their word.

Synthetic cases only. Every altered statement keeps nearly every word of its evidence but
puts another action in place of the cited one where the verb is plural ("the workers in
src/x.py delete"), joined ("Clients and workers use"), after an auxiliary ("is used",
"were using", "have used", "should have been used", "was not used", "isn't used",
"doesn't use", "gets used"), inside a verb group the statement rewrites ("is using" ->
"purges"), after an adverb, joined to another verb ("reads and deletes") or opening a
clause; or replaces an actor, recipient or verb while a word of its family stays elsewhere
in the sentence ("the audit report ... to the auditor" -> "... to the customer"). Each is
refused by the shared check, at Map validation and in Fold, and a submitted rewrite is
never delivered through the real CLI. Truthful restatements stay supported: verbs of the
same action in the same positions, other forms, voices and aspects of the same verb, nouns
written like verbs ("the nightly runs fail", "the test set", "the use of") and words of
one family that keep their count.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, write_session
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support, fold_text_support


def _altered(evidence: str, old: str, new: str) -> str:
    assert evidence.count(old) == 1, (evidence, old)
    return evidence.replace(old, new)


def _anchor(text: str) -> str:
    return next(lit.surface for lit in lex.hard_literals(text) if lit.kind == "path")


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


# -- another action in place of the cited one: (name, evidence, cited words, replacement) --
PREDICATES = [
    ("possession", "The worker in src/check.py deletes the records after each import.",
     "deletes", "has"),
    ("possession reversed", "The worker in src/check.py has the original weekly reports.",
     "has", "uploads"),
    ("past possession", "The worker in src/check.py deleted the original weekly reports.",
     "deleted", "had"),
    ("possession without a setting", "The worker in src/jobs.py has the original weekly "
     "reports for 30 seconds.", "has", "uses"),
    ("intent", "The scheduler in src/check.py removes the finished jobs after each run.",
     "removes", "wants"),
    ("main verb", "The batch in src/check.py checks the pending reports after each upload.",
     "checks", "does"),
    # a plural or joined subject takes the base form
    ("irregular people", "The people in lib/office.py use the uploaded records for the "
     "nightly archive.", "use", "drop"),
    ("irregular children", "The children in lib/tree.py get the parent records before "
     "the update.", "get", "delete"),
    ("collective staff", "The support staff in lib/office.py remove the uploaded records "
     "after the weekly review.", "remove", "use"),
    ("collective team", "The shipping team in lib/office.py send the weekly receipts "
     "after the review.", "send", "use"),
    ("plural after a path", "The workers in sec/bridge.py use the records after the weekly "
     "export.", "use", "delete"),
    ("plural after a path, reversed", "The workers in sec/bridge.py delete the records after "
     "the weekly export.", "delete", "use"),
    ("plural noun phrase", "The schedulers check the report in jobs/app.py before "
     "notification.", "check", "run"),
    ("plural with a modifier", "Regional gateways limit weekly approvals in src/ledger.py to "
     "25 orders.", "limit", "set"),
    ("plural before an adjective", "The nightly workers discard duplicate receipts in "
     "src/cache.py each morning.", "discard", "use"),
    ("joined subject", "Clients and workers in lib/review.py use the records after the weekly "
     "export.", "use", "purge"),
    ("joined with both", "Both the scheduler and the importer in src/cache.py use the "
     "original rows.", "use", "purge"),
    ("bare plural", "Workers in src/cache.py get the weekly reports after export.", "get",
     "drop"),
    ("post-modifier with of", "The owners of the cache in src/x.py use the snapshots.", "use",
     "delete"),
    ("users", "Users in the EU run the export from src/x.py.", "run", "block"),
    ("bare object", "The workers in src/x.py use records nightly.", "use", "delete"),
    ("make", "The workers in src/x.py make the nightly backups.", "make", "delete"),
    # an auxiliary takes a participle or a present participle
    ("passive", "The local ledger in src/db.py is used during nightly reconciliation.",
     "used", "uploaded"),
    ("passive, plural past", "The signed reports in src/cache.py were used for annual tax "
     "checks.", "used", "uploaded"),
    ("participle written like the base", "The retention in src/x.py is set to 30 days.",
     "set", "capped"),
    ("progressive", "The background worker in src/db.py is using the archive table.",
     "using", "purging"),
    ("progressive past", "The import workers in src/cache.py were using the existing monthly "
     "invoices.", "using", "uploading"),
    ("perfect", "Workers in src/cache.py have used the same catalog rows since Monday.",
     "used", "purged"),
    ("modal perfect passive", "The stock table in src/cache.py should have been used for "
     "reconciliation.", "used", "deleted"),
    ("being", "The original financial data in src/cache.py is being used by the report.",
     "used", "uploaded"),
    ("negated", "The result from src/cache.py was not used outside the staging environment.",
     "used", "uploaded"),
    ("contracted negation", "The ledger in src/x.py isn't used after the migration.", "used",
     "uploaded"),
    ("do-support", "The worker in src/x.py does not use the old ledger.", "use", "delete"),
    ("contracted do", "The worker in src/x.py doesn't use the old ledger.", "use", "delete"),
    ("cannot", "The worker in src/x.py cannot use the old ledger.", "use", "delete"),
    ("contracted pronoun", "They're using the old ledger in src/x.py.", "using", "deleting"),
    ("passive get", "The ledger in src/x.py gets used nightly.", "used", "uploaded"),
    ("no longer", "The worker in src/x.py no longer uses the old ledger.", "uses", "deletes"),
    # a rewritten verb group, an adverb, a joined verb, a clause-opening verb
    ("progressive as simple", "The worker in src/db.py is using the archive table.",
     "is using", "purges"),
    ("perfect as past", "The workers in src/db.py have used the rows.", "have used",
     "purged"),
    ("adverb", "The worker in src/x.py silently uses the old ledger.", "uses", "deletes"),
    ("joined verb", "The worker in src/x.py reads and uses the records.", "uses", "deletes"),
    ("joined verb, reversed", "The worker in src/x.py reads and deletes the records.",
     "deletes", "uses"),
    ("joined instruction", "Validate the batch in src/x.py and use it.", "use", "delete"),
    ("joined, shared object", "The workers read and use the records in src/x.py.", "use",
     "delete"),
    ("after a clause comma", "In staging, use the old ledger in src/x.py.", "use", "delete"),
    ("please", "Please use the old ledger in src/x.py.", "use", "delete"),
    ("please dropped", "Please use the old ledger in src/x.py.", "Please use", "Delete"),
    ("opening adverb", "Just use the old ledger in src/x.py.", "use", "delete"),
    ("gerund", "Run the tests in src/x.py before using the cache.", "using", "deleting"),
    ("opening gerund", "Using the cache in src/x.py speeds up the import.", "Using",
     "Deleting"),
    ("question", "Does the worker use the cache in src/x.py?", "use", "delete"),
    ("demonstrative", "These use the archive in src/x.py.", "use", "delete"),
    ("past written like the base", "The worker in src/x.py set the limit to 25 yesterday.",
     "set", "capped"),
]
# -- a replaced word beside another word of its family --------------------------------------
PARTICIPANTS = [
    ("recipient beside its family", "The worker in src/api.py sends the audit report to the "
     "auditor.", "auditor", "customer"),
    ("recipient, reversed", "The worker in src/api.py sends the audit report to the "
     "customer.", "customer", "auditor"),
    ("vendor", "The worker in src/cache.py sends the export report to the exporter.",
     "exporter", "vendor"),
    ("actor beside its family", "The importer in src/cache.py schedules the nightly import "
     "before release.", "importer", "accountant"),
    ("actor, reversed", "The vendor in src/x.py sends the export file to the bank.", "vendor",
     "exporter"),
    ("source beside its family", "The daily report in src/cache.py goes from the regional "
     "importer to the import team.", "importer", "writer"),
    ("repeated word", "The warehouse supplies the stock list to the warehouse manager in "
     "src/cache.py.", "warehouse manager", "product manager"),
    ("repeated recipient", "The auditor sends the audit report to the lead auditor in "
     "src/x.py.", "lead auditor", "lead customer"),
    ("subject beside its family", "The auditor inspects the audit records in src/cache.py "
     "before release.", "auditor", "director"),
    ("verb beside its family", "The importer in src/x.py checks the queue.", "checks",
     "imports"),
    ("modifier from its family", "The importer in src/x.py accepts orders from regional "
     "suppliers.", "accepts orders", "accepts import orders"),
    ("verb said twice", "The worker in src/x.py exports the report and exports the log.",
     "exports the log", "deletes the log"),
]
CHANGED = PREDICATES + PARTICIPANTS


@pytest.mark.parametrize(("name", "evidence", "old", "new"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_another_action_actor_or_recipient_is_refused_everywhere(name, evidence, old, new):
    claim = _altered(evidence, old, new)
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name  # the evidence supports itself
    exact, _ = _map(evidence, evidence, anchor)
    assert exact is not None and exact.claim == evidence, name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "subject", (name, verdict)
    changed, reasons = _map(evidence, claim, anchor)
    assert changed is None and "support.subject" in reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


# -- truthful restatements: (name, evidence, statement) -------------------------------------
FAITHFUL = [
    # a verb of the same action in the positions compared above
    ("plural synonym", "The workers in src/x.py drop expired rows.",
     "The workers in src/x.py remove expired rows."),
    ("plural handle", "The workers in src/cache.py handle the invoice reports.",
     "The workers in src/cache.py process the invoice reports."),
    ("plural update", "The importers in src/cache.py update the order totals before export.",
     "The importers in src/cache.py modify the order totals before export."),
    ("plural generic synonym", "The schedulers run the nightly report.",
     "The schedulers execute the nightly report."),
    ("plural use synonym", "The importers use the stock reports each morning.",
     "The importers utilize the stock reports each morning."),
    ("passive synonym", "The rows in src/x.py are deleted nightly.",
     "The rows in src/x.py are removed nightly."),
    ("passive transmission", "The matching records in src/cache.py are sent to the team.",
     "The matching records in src/cache.py are transmitted to the team."),
    ("passive check", "The reported records in src/cache.py are checked after every sale.",
     "The reported records in src/cache.py are verified after every sale."),
    ("passive generic", "The cache in src/x.py is set to 25 entries.",
     "The cache in src/x.py is configured to 25 entries."),
    ("progressive synonym", "The worker in src/x.py is fetching the vendor feed.",
     "The worker in src/x.py is retrieving the vendor feed."),
    ("perfect synonym", "The workers in src/x.py have dropped the rows.",
     "The workers in src/x.py have removed the rows."),
    ("negated synonym", "The worker in src/x.py does not delete the rows.",
     "The worker in src/x.py does not remove the rows."),
    ("joined synonym", "The worker in src/x.py reads and deletes the records.",
     "The worker in src/x.py reads and removes the records."),
    ("clause-opening synonym", "In staging, delete the old ledger in src/x.py.",
     "In staging, remove the old ledger in src/x.py."),
    # the same verb in another form, voice or aspect
    ("plural past", "The workers in src/x.py use the records.",
     "The workers in src/x.py used the records."),
    ("progressive as simple", "The worker in src/x.py is using the ledger.",
     "The worker in src/x.py uses the ledger."),
    ("simple as progressive", "The worker in src/x.py uses the ledger.",
     "The worker in src/x.py is using the ledger."),
    ("passive tense", "The ledger in src/x.py is used nightly.",
     "The ledger in src/x.py was used nightly."),
    ("perfect as past", "The workers in src/x.py have used the rows.",
     "The workers in src/x.py used the rows."),
    ("irregular past", "Workers in src/x.py run the migrations.",
     "Workers in src/x.py ran the migrations."),
    ("past written like the base", "The worker in src/x.py set the limit to 25.",
     "The worker in src/x.py configured the limit to 25."),
    ("negation kept", "The worker in src/x.py no longer uses the old ledger.",
     "The worker in src/x.py no longer used the old ledger."),
    ("voice", "The editor in docs/rev.py reviews the batch.",
     "The batch in docs/rev.py is reviewed by the editor."),
    ("adverb before a plural verb", "The workers send the report after the review.",
     "The workers automatically send the report after the review."),
    ("adverb in a verb group", "The worker in src/x.py is deleting the rows.",
     "The worker in src/x.py is quietly deleting the rows."),
    # nouns written like verbs are not read as the clause's verb
    ("renamed noun subject", "The nightly jobs fail on Mondays.",
     "The nightly runs fail on Mondays."),
    ("noun set", "The test set covers 40 cases.", "The test suite covers 40 cases."),
    ("noun use", "The use of src/x.py is limited to the importer.",
     "The use of src/x.py is restricted to the importer."),
    ("noun object", "The workers send jobs to the queue.", "The workers send runs to the queue."),
    # words of one family that keep their count
    ("derived noun", "Deploy the service with the deployment script.",
     "Deploy the service with the deploy script."),
    ("head noun from its family", "The exporter writes the report.",
     "The export job writes the report."),
    ("voice with a family", "The auditor reviews the audit report.",
     "The audit report is reviewed by the auditor."),
    ("recipient by its family", "Send the report to the auditor in src/x.py.",
     "Send the report to the audit team in src/x.py."),
    ("cognate dropped", "The worker in src/api.py sends the audit report to the auditor.",
     "The worker in src/api.py sends the report to the auditor."),
]


@pytest.mark.parametrize(("source", "change"), [
    ("The worker in src/jobs.py has a timeout of 30 seconds.", ("has", "uses")),
    ("The worker in src/jobs.py uses a 30s timeout.", ("uses", "has")),
    ("The report in src/jobs.py has another column for taxes.", ("has", "includes")),
    ("The report in src/jobs.py contains a copy of the receipt.", ("contains", "has")),
    ("The worker in src/jobs.py has deleted the temporary copy.", ("has deleted", "deleted")),
    ("The workers in src/jobs.py have checked each attachment.", ("have checked", "checked")),
])
def test_possession_and_auxiliary_restatements(source, change):
    assert check_support(source.replace(*change), [source])


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_truthful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    if any(lit.kind == "path" for lit in lex.hard_literals(evidence)):
        kept, reasons = _map(evidence, claim, _anchor(evidence))
        assert kept is not None and kept.claim == claim, (name, reasons)


# -- the slot API -------------------------------------------------------------------------------
def _swap(claim: str, evidence: str) -> tuple[str, str] | None:
    unit, sent = lex.analyse(claim), lex.analyse(evidence, evidence=True)
    return slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit]))


def test_substitution_names_the_verbs_and_the_replaced_word():
    assert _swap("The workers in src/x.py delete the records.",
                 "The workers in src/x.py use the records.") == ("delete", "use")
    assert _swap("The worker in src/db.py purges the archive table.",
                 "The worker in src/db.py is using the archive table.") == ("purges", "using")
    assert _swap("The ledger in src/db.py is uploaded nightly.",
                 "The ledger in src/db.py is used nightly.") == ("uploaded", "used")
    assert _swap("The worker in src/api.py sends the audit report to the customer.",
                 "The worker in src/api.py sends the audit report to the auditor.") == (
        "customer", "auditor")
    # A noun written like a verb is not compared as one.
    assert _swap("The nightly runs fail on Mondays.", "The nightly jobs fail on Mondays.") is None
    assert _swap("The test suite covers 40 cases.", "The test set covers 40 cases.") is None


def test_vocabulary_counts_the_words_of_a_family_once_per_sentence():
    sent = lex.analyse("The worker sends the audit report to the auditor.", evidence=True)
    auditor = lex.analyse("auditor").tokens[0]
    vocab = slots.Vocabulary.of([sent])
    assert vocab.knows(auditor, "auditor") and vocab.count(auditor) == 2
    assert slots.Vocabulary.of([sent, sent]).count(auditor) == 2  # one sentence cited twice
    other = lex.analyse("The auditor approves it.", evidence=True)
    assert slots.Vocabulary.of([sent, other]).count(auditor) == 3
    assert slots.Vocabulary.of([lex.analyse("Send it to the team.")]).count(auditor) == 0


def test_pooled_evidence_may_still_supply_the_verb():
    # Another cited sentence that says the statement's verb as often supports it.
    assert check_support("The task in ops/gc.py purges inactive accounts every month.",
                         ["The task in ops/gc.py archives inactive accounts every month.",
                          "The task in ops/gc.py purges inactive accounts every month."])
    assert check_support("We validate the file in src/p.py.",
                         ["We parse the file in src/p.py and then validate it."])


def test_verb_reading_cost_stays_bounded():
    tail = " ".join(f"and then the importers read table{i} before batch{i}" for i in range(80))
    evidence = f"The workers in src/x.py use the records {tail}."
    claim = evidence.replace("use the records", "delete the records")
    adverbs = " ".join(["also"] * 40)
    joined = " and ".join(f"the worker{i}" for i in range(40))
    long_subject = f"{joined} in src/x.py {adverbs} use the archive."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        check_support(long_subject.replace(" use ", " purge "), [long_subject])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a rewritten submission is never delivered ------------------------------------
def _deliver(tmp_path: Path, typed: str, claim: str) -> tuple[bool, list[str]]:
    """One synthetic session through plan-run, a pull worker's Map answer stating ``claim``
    for the typed ``typed``, run, verify and sync into a local SQLite knowledge base:
    ``(submission accepted, delivered knowledge bodies)``."""
    home, workspace = tmp_path / "profile", tmp_path / "app"
    write_session(home, 1, workspace, typed, "I will check the configuration first.")
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      '[sink]\nkind = "sqlite"\ndestination = '
                      + json.dumps(str(tmp_path / "kb.sqlite"))
                      + "\n[sink.options]\naccept_private = true\n", encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "verb-forms", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    answer = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the module behaviour", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": typed,
                        "anchors": [_anchor(typed)], "bucket": "general_dev"}]}]}
    path = tmp_path / "answer.json"
    path.write_text(json.dumps(answer), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    accepted = code == 0 and reply["data"].get("accepted", True)
    if code == 0:
        result = cli("run", "--plan", plan)
        assert result["status"] == "COMPLETED", result
        assert cli("verify", "--run", plan, "--level", "all")["ok"]
        assert cli("sync")["ok"]
    kb = tmp_path / "kb.sqlite"
    if not kb.exists():
        return accepted, []
    with contextlib.closing(sqlite3.connect(kb.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as conn:
        bodies = [str(b) for (b,) in conn.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]
    return accepted, bodies


DELIVERED = [
    ("plural", "The workers in sec/bridge.py use the records after the weekly export.", "use",
     "delete"),
    ("passive", "The local ledger in src/db.py is used during nightly reconciliation.",
     "used", "uploaded"),
    ("progressive", "The background worker in src/db.py is using the archive table.", "using",
     "purging"),
    ("recipient", "The worker in src/api.py sends the audit report to the auditor.", "auditor",
     "customer"),
]


@pytest.mark.parametrize(("name", "typed", "old", "new"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_typed_statement_and_never_its_rewrite(tmp_path, name, typed, old,
                                                                    new):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], (name, bodies)
    rewrite = _altered(typed, old, new)
    _accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, bodies)
    assert not bodies, (name, bodies)
