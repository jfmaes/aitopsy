"""Actions, actors and recipients survive a change of voice or of the order of objects.

Synthetic cases only. A rewrite that turns an active clause into a passive one (or back),
or a double-object clause into a "to" phrase (or back), moves the verb and its noun
phrases apart, so a positional alignment sees a deletion and an insertion rather than a
replaced action. Each altered statement here keeps the words of its evidence but names
another action ("retains" -> "are purged by"), inverts the actor and the recipient ("the
vendor manager notifies the account officer" -> "the vendor manager is notified by the
account officer") or brings in a recipient or actor the evidence never names ("sends the
auditor the monthly report" -> "sends the monthly report to the customer"). Each is
refused by the shared check, at Map validation, in Fold and in a Fold proposal, and a
submitted rewrite is never delivered through the real CLI. Faithful active and passive
forms, dative alternations, synonyms of the same action, agentless passives of the same
action, deadlines after "by" and multi-clause restatements keep their support.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import check_support, fold_text_support

# -- another action, actor or recipient: (name, evidence, claim, reason) ------------------------
REFUSED = [
    # the action changes while the clause changes voice, in both directions
    ("active to passive reversal", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are purged by the exporter in src/cache.py.", "subject"),
    ("active to passive discard", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are discarded by the exporter in src/cache.py.", "subject"),
    ("agentless passive reversal", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are discarded in src/cache.py.", "subject"),
    ("active to passive other action", "The gateway service encrypts customer payloads in "
     "src/gw.py.", "Customer payloads are uploaded by the gateway service in src/gw.py.",
     "subject"),
    ("passive to active reversal", "The monthly invoices are retained by the exporter in "
     "src/cache.py.", "The exporter purges the monthly invoices in src/cache.py.", "subject"),
    ("modal passive to active", "The audit logs must be kept by the worker in src/audit.py.",
     "The worker must delete the audit logs in src/audit.py.", "subject"),
    ("agentless passive to active", "Customer invoices are retained in src/cache.py.",
     "The exporter discards customer invoices in src/cache.py.", "subject"),
    ("imperative to passive", "Keep the audit logs in src/audit.py.",
     "The audit logs are deleted in src/audit.py.", "outcome"),  # refused before roles
    # ordinary verbs outside the known classes are compared strictly
    ("unknown verbs active to passive", "The clerk shreds the paper ledgers in src/office.py.",
     "The paper ledgers are photocopied by the clerk in src/office.py.", "subject"),
    ("unknown verbs passive to active", "The paper ledgers are laminated by the clerk in "
     "src/office.py.", "The clerk shreds the paper ledgers in src/office.py.", "subject"),
    # short subjects and objects with an auxiliary
    ("short progressive to passive", "Workers are deleting records in src/jobs.py.",
     "Records are being kept by workers in src/jobs.py.", "subject"),
    ("short passive to progressive", "Records are kept by workers in src/jobs.py.",
     "Workers are deleting records in src/jobs.py.", "subject"),
    ("short progressive outside the opposites", "Workers are archiving records in "
     "src/jobs.py.", "Records are being shredded by workers in src/jobs.py.", "subject"),
    # the actor and the recipient trade places through the voice
    ("passive inverts actor and recipient", "The vendor manager notifies the account officer "
     "in src/notify.py.", "The vendor manager is notified by the account officer in "
     "src/notify.py.", "role"),
    ("active inverts passive roles", "The vendor manager is notified by the account officer "
     "in src/notify.py.", "The vendor manager notifies the account officer in "
     "src/notify.py.", "role"),
    ("agentless subject becomes the actor", "The account officer is notified in "
     "src/notify.py.", "The account officer notifies the vendor manager in src/notify.py.",
     "role"),
    ("dative recipient becomes the object", "The billing service sends the auditor the "
     "monthly report in src/notify.py.", "The billing service sends the monthly report to "
     "the auditor team lead in src/notify.py.", "subject"),
    # a recipient replaced or brought in through a "to" or double-object phrase
    ("dative to prepositional recipient", "The billing service sends the auditor the monthly "
     "report in src/notify.py.", "The billing service sends the monthly report to the "
     "customer in src/notify.py.", "subject"),
    ("prepositional to dative recipient", "The billing service sends the monthly report to "
     "the auditor in src/notify.py.", "The billing service sends the customer the monthly "
     "report in src/notify.py.", "subject"),
    ("recipient added in a to phrase", "The billing service sends the monthly report in "
     "src/notify.py.", "The billing service sends the monthly report to the customer in "
     "src/notify.py.", "subject"),
    ("recipient through the passive", "The billing service sends the auditor the monthly "
     "report in src/notify.py.", "The monthly report is sent to the customer by the billing "
     "service in src/notify.py.", "subject"),
    ("actor added after by", "Customer invoices are retained in src/cache.py.",
     "Customer invoices are retained by the auditor in src/cache.py.", "subject"),
    ("actor replaced through the voice", "The exporter retains customer invoices in "
     "src/cache.py.", "Customer invoices are retained by the auditor in src/cache.py.",
     "subject"),
    # one clause of several
    ("second clause reversal", "The exporter retains customer invoices in src/cache.py and "
     "the cleaner purges the temp files.", "Customer invoices are purged by the exporter in "
     "src/cache.py and the temp files are purged by the cleaner.", "subject"),
]


@pytest.mark.parametrize(("name", "evidence", "claim", "reason"), REFUSED,
                         ids=[c[0] for c in REFUSED])
def test_changed_action_actor_or_recipient_is_refused_everywhere(name, evidence, claim,
                                                                 reason):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name  # the evidence supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, (name, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and f"support.{reason}" in reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


# -- faithful restatements: (name, evidence, statement) -----------------------------------------
FAITHFUL = [
    ("active to passive", "The exporter retains the monthly invoices in src/cache.py.",
     "The monthly invoices are retained by the exporter in src/cache.py."),
    ("passive to active", "The monthly invoices are retained by the exporter in src/cache.py.",
     "The exporter retains the monthly invoices in src/cache.py."),
    ("passive synonym", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are kept by the exporter in src/cache.py."),
    ("active synonym", "The monthly invoices are retained by the exporter in src/cache.py.",
     "The exporter keeps the monthly invoices in src/cache.py."),
    ("agentless passive", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are retained in src/cache.py."),
    ("modal passive", "The audit logs must be kept by the worker in src/audit.py.",
     "The worker must keep the audit logs in src/audit.py."),
    ("modal active", "The worker must keep the audit logs in src/audit.py.",
     "The audit logs must be kept by the worker in src/audit.py."),
    ("voice keeps the roles", "The vendor manager notifies the account officer in "
     "src/notify.py.", "The account officer is notified by the vendor manager in "
     "src/notify.py."),
    ("voice keeps passive roles", "The account officer is notified by the vendor manager in "
     "src/notify.py.", "The vendor manager notifies the account officer in src/notify.py."),
    ("dative to prepositional", "The billing service sends the auditor the monthly report in "
     "src/notify.py.", "The billing service sends the monthly report to the auditor in "
     "src/notify.py."),
    ("prepositional to dative", "The billing service sends the monthly report to the auditor "
     "in src/notify.py.", "The billing service sends the auditor the monthly report in "
     "src/notify.py."),
    ("dative to passive", "The billing service sends the auditor the monthly report in "
     "src/notify.py.", "The monthly report is sent to the auditor by the billing service in "
     "src/notify.py."),
    ("recipient dropped", "The billing service sends the auditor the monthly report in "
     "src/notify.py.", "The billing service sends the monthly report in src/notify.py."),
    ("unknown verb kept", "The clerk shreds the paper ledgers in src/office.py.",
     "The paper ledgers are shredded by the clerk in src/office.py."),
    ("imperative as passive", "Keep the audit logs in src/audit.py.",
     "The audit logs are kept in src/audit.py."),
    ("short progressive as passive", "Workers are archiving records in src/jobs.py.",
     "Records are being archived by workers in src/jobs.py."),
    ("deadline after by", "The exporter uploads the invoices in src/cache.py by Friday.",
     "The invoices are uploaded in src/cache.py by Friday."),
    ("by default", "The exporter retains the invoices in src/cache.py by default.",
     "The invoices are retained in src/cache.py by default."),
    ("two clauses", "The exporter retains customer invoices in src/cache.py and the cleaner "
     "purges the temp files.", "Customer invoices are retained by the exporter in "
     "src/cache.py and the temp files are purged by the cleaner."),
    ("one clause of two", "The exporter retains customer invoices in src/cache.py and the "
     "cleaner purges the temp files.", "The temp files are purged by the cleaner in "
     "src/cache.py."),
    ("family in the passive", "The auditor reviews the audit report in src/audit.py.",
     "The audit report is reviewed by the auditor in src/audit.py."),
    ("generic verb in the passive", "The importer uses the stock reports in src/stock.py.",
     "The stock reports are used by the importer in src/stock.py."),
    ("transfer verbs in one class", "The billing service sends the monthly report to the "
     "auditor in src/notify.py.", "The monthly report is delivered to the auditor by the "
     "billing service in src/notify.py."),
    ("action named as a noun", "The vendor manager notifies the account officer in "
     "src/notify.py.", "The vendor manager sends a notification to the account officer in "
     "src/notify.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_voice_and_dative_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (name, reasons)


@pytest.mark.parametrize(("claim", "source", "other", "proof"), [
    ("Customer invoices are retained by the exporter in src/cache.py.",
     "Customer invoices are retained in src/cache.py.",
     "The exporter in src/cache.py runs every night.",
     "The exporter retains customer invoices in src/cache.py."),
    ("The billing service sends the monthly report to the customer in src/notify.py.",
     "The billing service sends the monthly report in src/notify.py.",
     "The customer in src/notify.py reads every report.",
     "The billing service sends the customer the monthly report in src/notify.py."),
])
def test_another_mention_does_not_assign_a_role(claim, source, other, proof):
    assert not check_support(claim, [source, other])
    assert check_support(claim, [source, proof])


@pytest.mark.parametrize(("actor", "verb", "passive"), [
    ("regional sales teams", "have already retained", "have already been"),
    ("human resources director", "retained", "were"),
    ("monthly exports service", "retains", "are"),
    ("banking operations division", "must retain", "must be"),
])
def test_inflected_noun_in_the_subject_preserves_the_main_verb(actor, verb, passive):
    active = f"The {actor} {verb} the daily receipts in src/export.py."
    frame = f"The daily receipts {passive} {{}} by the {actor} in src/export.py."
    assert check_support(frame.format("retained"), [active])
    assert not check_support(frame.format("discarded"), [active])
    assert not check_support(active, [frame.format("discarded")])


def test_one_action_cannot_borrow_the_object_of_another():
    evidence = "The scheduler retains the hourly logs and uploads the audit file in src/logs.py."
    assert not check_support("The hourly logs are uploaded by the scheduler in src/logs.py.",
                             [evidence])
    assert check_support("The audit file is uploaded by the scheduler in src/logs.py.",
                         [evidence])


@pytest.mark.parametrize(("frame", "when", "same", "other"), [
    ("The help desk team in src/calendar.py sends status updates {}.",
     "twice a week", "twice every week", "once every week"),
    ("The stock clerk in tasks/load.py must check the count {}.",
     "after the truck arrives", "once the truck arrives", "before the truck arrives"),
])
def test_time_phrases_do_not_add_a_second_object(frame, when, same, other):
    source = frame.format(when)
    target = frame.format(same)
    assert check_support(target, [source])
    assert check_support(source, [target])
    assert not check_support(frame.format(other), [source])
    first = _read(target)[0]
    assert first.recipient is None


def test_every_can_still_describe_a_recipient():
    source = "The office sends every auditor the report every week in src/calendar.py."
    assert _read(source)[0].recipient
    assert not check_support("The office sends every vendor the report every week in "
                             "src/calendar.py.", [source])


@pytest.mark.parametrize("source", [
    "The office sends the ambassador the translator in src/visits.py.",
    "The office sends the translator to the ambassador in src/visits.py.",
])
def test_two_named_participants_cannot_trade_their_places(source):
    correct = "The translator is sent to the ambassador by the office in src/visits.py."
    wrong = "The ambassador is sent to the translator by the office in src/visits.py."
    assert check_support(correct, [source])
    assert not check_support(wrong, [source])
    assert not check_support("The office sends the ambassador to the translator in src/visits.py.",
                             [source])


# -- the predicate API --------------------------------------------------------------------------
def _read(text: str, *, evidence: bool = False) -> tuple[preds.Predicate, ...]:
    return preds.predicates(lex.analyse(text, evidence=evidence))


def _roles(sent: lex.Sentence, pred: preds.Predicate) -> dict[str, str | None]:
    return {name: (None if role is None else preds.role_text(sent, role))
            for name, role in (("actor", pred.actor), ("patient", pred.patient),
                               ("recipient", pred.recipient))}


def test_predicates_read_actor_patient_and_recipient_in_every_voice():
    active = lex.analyse("The billing service sends the auditor the monthly report.")
    (pred,) = preds.predicates(active)
    assert not pred.passive and pred.shape == "double"
    assert _roles(active, pred) == {"actor": "The billing service", "patient":
                                    "the monthly report", "recipient": "the auditor"}
    passive = lex.analyse("The monthly report is sent to the auditor by the billing service.")
    (pred,) = preds.predicates(passive)
    assert pred.passive and pred.shape == "to"
    assert _roles(passive, pred) == {"actor": "the billing service", "patient":
                                     "The monthly report", "recipient": "the auditor"}
    agentless = lex.analyse("Customer invoices must be discarded in src/cache.py.")
    (pred,) = preds.predicates(agentless)
    assert pred.passive and pred.actor is None
    assert _roles(agentless, pred)["patient"] == "Customer invoices"
    deadline = lex.analyse("The invoices are uploaded by Friday.")
    (pred,) = preds.predicates(deadline)
    assert pred.passive and pred.actor is None


def test_compared_only_where_voice_or_dative_framing_changes():
    def changed(claim: str, evidence: str) -> tuple[str, str] | None:
        unit, sent = lex.analyse(claim), lex.analyse(evidence, evidence=True)
        return preds.changed(unit, sent, cited=slots.Vocabulary.of([sent]))

    def inverted(claim: str, evidence: str) -> tuple[str, str] | None:
        return preds.inverted(lex.analyse(claim), lex.analyse(evidence, evidence=True))

    assert changed("Customer invoices are purged by the exporter.",
                   "The exporter retains customer invoices.") == ("purged", "retains")
    assert changed("The billing service sends the monthly report to the customer.",
                   "The billing service sends the auditor the monthly report.") == (
        "customer", "the auditor")
    assert inverted("The vendor manager is notified by the account officer.",
                    "The vendor manager notifies the account officer.") == (
        "the account officer", "The vendor manager")
    # The same voice and framing is left to the positional checks.
    assert changed("The exporter purges customer invoices.",
                   "The exporter retains customer invoices.") is None
    # A negation that changes beside the verb is left to the polarity check.
    assert changed("Customer invoices are not purged by the exporter.",
                   "The exporter retains customer invoices.") is None


def test_negation_overlap_stays_with_the_polarity_check():
    verdict = check_support("Customer invoices are not retained by the exporter in "
                            "src/cache.py.", ["The exporter retains customer invoices in "
                                              "src/cache.py."])
    assert not verdict and verdict.reason == "polarity", verdict


@pytest.mark.parametrize(
    ("name", "source", "changed", "faithful"),
    [
        ("recipient after",
         "The clerk sends the report to the analyst after the administrator leaves in "
         "src/tasks.py.",
         "The clerk sends the report to the administrator in src/tasks.py.",
         "The clerk sends the report to the analyst in src/tasks.py."),
        ("participant ending in ly",
         "The neighbour waters the plants while the family travels.",
         "The family waters the plants while the family travels.",
         "The neighbour waters the plants while the family travels."),
        ("earlier witness",
         "While the auditor watches, the clerk sends audit logs to the controller in "
         "src/path.py.",
         "The clerk sends the auditor audit logs in src/path.py.",
         "While the auditor watches, the clerk sends the controller audit logs in "
         "src/path.py."),
        ("bare beneficiary",
         "While the auditor watches, the clerk prepares the controller audit logs in "
         "src/path.py.",
         "The clerk prepares audit logs for the auditor in src/path.py.",
         "While the auditor watches, the clerk prepares audit logs for the controller in "
         "src/path.py."),
        ("gets as action",
         "When the manager calls, the clerk gets the contractor a new report in "
         "src/records.py.",
         "The clerk gets a new report for the manager in src/records.py.",
         "When the manager calls, the clerk gets a new report for the contractor in "
         "src/records.py."),
        ("cognate object",
         "The worker encrypts encrypted backups in src/activity.py.",
         "Encrypted backups are uploaded by the worker in src/activity.py.",
         "Encrypted backups are encrypted by the worker in src/activity.py."),
        ("negative adjective",
         "The worker retains rejected receipts in src/activity.py.",
         "Rejected receipts are purged by the worker in src/activity.py.",
         "Rejected receipts are retained by the worker in src/activity.py."),
        ("negative past",
         "The worker is retaining rejected receipts in src/activity.py.",
         "The worker purges rejected receipts in src/activity.py.",
         "The worker retains rejected receipts in src/activity.py."),
        ("period adjective",
         "The worker retains weekly progress reports in src/activity.py.",
         "Weekly progress reports are purged by the worker in src/activity.py.",
         "Weekly progress reports are retained by the worker in src/activity.py."),
        ("unclassified verb",
         "The worker quarantines audit logs in src/site.py.",
         "Audit logs are discarded by the worker in src/site.py.",
         "Audit logs are quarantined by the worker in src/site.py."),
        ("for witness",
         "The analyst prepares the report for the manager when the coordinator calls in "
         "src/pay.py.",
         "The analyst prepares the report for the coordinator in src/pay.py.",
         "The analyst prepares the report for the manager in src/pay.py."),
        ("follow witness",
         "The payroll team sends the auditor the budget summary while the director watches "
         "in src/tax.py.",
         "The payroll team sends the director the budget summary in src/tax.py.",
         "The payroll team sends the auditor the budget summary in src/tax.py."),
    ],
)
def test_context_and_object_words_cannot_lend_an_action_or_actor(name, source, changed,
                                                                 faithful):
    assert check_support(source, [source]), name
    assert check_support(faithful, [source]), name
    verdict = check_support(changed, [source])
    assert not verdict and verdict.reason == "subject", (name, verdict)
    if "src/" in source:
        kept, reasons = _map(source, changed, _anchor(source))
        assert kept is None and "support.subject" in reasons, (name, reasons)
        assert not fold_text_support("ADD_DECISION", changed, [{"claim": source, "quote": source}])


def test_predicate_reading_cost_stays_bounded():
    tail = " ".join(f"and then the importers read table{i} before batch{i}" for i in range(80))
    evidence = f"The workers in src/x.py retain the records {tail}."
    claim = f"The records are purged by the workers in src/x.py {tail}."
    start = time.perf_counter()
    for _ in range(3):
        preds.predicates.cache_clear()
        check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a rewritten submission is never delivered ------------------------------------
DELIVERED = [
    ("voice reversal", "The exporter retains customer invoices in src/cache.py.",
     "Customer invoices are purged by the exporter in src/cache.py.",
     "Customer invoices are retained by the exporter in src/cache.py."),
    ("actor inversion", "The vendor manager notifies the account officer in src/notify.py.",
     "The vendor manager is notified by the account officer in src/notify.py.",
     "The account officer is notified by the vendor manager in src/notify.py."),
    ("recipient fabrication", "The billing service sends the auditor the monthly report in "
     "src/notify.py.", "The billing service sends the monthly report to the customer in "
     "src/notify.py.", "The billing service sends the monthly report to the auditor in "
     "src/notify.py."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_faithful_voice_and_never_the_rewrite(tmp_path, name, typed, rewrite,
                                                               faithful):
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not accepted or not any(rewrite in body for body in bodies), (name, bodies)
    assert not any(rewrite in body for body in bodies), (name, bodies)
