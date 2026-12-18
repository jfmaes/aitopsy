"""A discontinued practice is not a practice that never happened, and the reverse.

Synthetic cases only. "We no longer use X" says that X was used and has stopped; "X was
never used" denies that it ever happened. Neither restates the other, whatever the voice,
the order of subject and object, the verb synonym, a contraction or a split form ("does
not ... anymore", "isn't ... any longer", "did not ever"). The check reads each clause
of the cited sentence and compares only the clauses a statement restates, so an
unrelated clause keeps its own negation. Controls: the temporal comparator "no longer
than", the passive "no longer needed", faithful restatements in either voice, and a
version or path moved before the negated verb of a faithful passive ("We no longer
support TLS 1.0" -> "TLS 1.0 is no longer supported"). Every change is refused by the
shared check, at Map validation and in Fold, and a submitted rewrite is never delivered
or retrieved through the real CLI.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import sqlite3
import time
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy.support import check_support, fold_text_support

# (subject, base verb, third person, participle, object, place)
VERBS = [
    ("The worker", "use", "uses", "used", "the legacy ledger", "src/cache.py"),
    ("The gateway", "allow", "allows", "allowed", "guest tokens", "src/auth.py"),
    ("The archiver", "retain", "retains", "retained", "the nightly backups", "src/backup.py"),
    ("The exporter", "store", "stores", "stored", "the signed receipts", "src/export.py"),
]
# Each form restates "{S} {verb} {O} in {P}" in another voice, order or split.
STOPPED = {
    "no longer": "{S} no longer {v3} {O} in {P}.",
    "does not ... anymore": "{S} does not {v} {O} anymore in {P}.",
    "doesn't ... any longer": "{S} doesn't {v} {O} any longer in {P}.",
    "passive no longer": "{Ou} is no longer {pp} in {P}.",
    "passive not ... anymore": "{Ou} is not {pp} anymore in {P}.",
    "passive isn't ... any longer": "{Ou} isn't {pp} any longer in {P}.",
}
NEVER = {
    "never": "{S} never {v3} {O} in {P}.",
    "has never": "{S} has never {pp} {O} in {P}.",
    "did not ever": "{S} did not ever {v} {O} in {P}.",
    "passive was never": "{Ou} was never {pp} in {P}.",
    "passive has not ever been": "{Ou} has not ever been {pp} in {P}.",
    "passive wasn't ever": "{Ou} wasn't ever {pp} in {P}.",
}


def _fill(form: str, row: tuple[str, ...]) -> str:
    subject, v, v3, pp, obj, place = row
    return form.format(S=subject, v=v, v3=v3, pp=pp, O=obj, Ou=obj[0].upper() + obj[1:],
                       P=place)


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


CROSS = [(f"{a} -> {b}", row, STOPPED[a], NEVER[b])
         for row in VERBS for a, b in itertools.product(STOPPED, NEVER)]


@pytest.mark.parametrize(("name", "row", "stopped", "never"), CROSS,
                         ids=[f"{r[1][1]}: {r[0]}" for r in CROSS])
@pytest.mark.parametrize("reverse", [False, True], ids=["stopped->never", "never->stopped"])
def test_discontinued_and_never_do_not_restate_each_other(name, row, stopped, never, reverse):
    quote, claim = _fill(stopped, row), _fill(never, row)
    if reverse:
        quote, claim = claim, quote
    assert check_support(quote, [quote]), quote
    verdict = check_support(claim, [quote])
    assert not verdict, (name, quote, claim)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": quote, "quote": quote}])


# The same history after a pronoun subject, in either voice: the subject of the passive
# moves before its negation ("We no longer use the ledger" -> "The ledger is no longer
# used") and the negation of every cited word still holds.
WE = {
    "no longer": "We no longer {v} {O} in {P}.",
    "passive no longer": "{Ou} is no longer {pp} in {P}.",
    "have never": "We have never {pp} {O} in {P}.",
    "did not ever": "We did not ever {v} {O} in {P}.",
    "passive was never": "{Ou} was never {pp} in {P}.",
    "passive has not ever been": "{Ou} has not ever been {pp} in {P}.",
    "passive wasn't ever": "{Ou} wasn't ever {pp} in {P}.",
}
SAME = [
    ("no longer", "passive no longer"),
    *itertools.permutations(["have never", "passive was never", "passive has not ever been",
                             "passive wasn't ever"], 2),
    ("did not ever", "have never"), ("did not ever", "passive was never"),
    ("did not ever", "passive wasn't ever"), ("did not ever", "passive has not ever been"),
]


@pytest.mark.parametrize(("row", "pair"), [(r, p) for r in VERBS for p in SAME],
                         ids=[f"{r[1]}: {p[0]} -> {p[1]}" for r in VERBS for p in SAME])
def test_the_same_history_in_another_form_keeps_its_support(row, pair):
    quote, claim = (_fill(WE[form], row) for form in pair)
    verdict = check_support(claim, [quote])
    assert verdict, (quote, claim, verdict)


@pytest.mark.parametrize(("quote", "claim"), [
    ("We no longer use the legacy ledger in src/cache.py.",
     "We do not use the legacy ledger anymore in src/cache.py."),
    ("We don't keep the receipts any longer in src/x.py.",
     "We do not keep the receipts anymore in src/x.py."),
    ("The worker never uses the legacy ledger in src/cache.py.",
     "The legacy ledger was never used in src/cache.py."),
    ("The vendor does not keep the daily reports in src/a.py.",
     "The daily reports are not kept by the vendor in src/a.py."),
    ("The clerk does not send the daily reports in src/a.py.",
     "The daily reports are not sent by the clerk in src/a.py."),
])
def test_equivalent_history_survives_alignment(quote: str, claim: str):
    verdict = check_support(claim, [quote])
    assert verdict, verdict


@pytest.mark.parametrize(("quote", "claim"), [
    ("We don't have any more tickets in src/queue.py.",
     "We never have tickets in src/queue.py."),
    ("The clerk does not send the daily reports in src/a.py.",
     "The daily reports were never sent by the clerk in src/a.py."),
    ("We no longer use the legacy ledger in src/cache.py.",
     "We do not delete the legacy ledger anymore in src/cache.py."),
    ("The worker never uses the legacy ledger in src/cache.py.",
     "The legacy ledger was used in src/cache.py."),
    ("The clerk does not send the daily reports in src/a.py.",
     "The daily reports are not stored by the clerk in src/a.py."),
    ("The daily reports are not sent by the clerk in src/a.py.",
     "The clerk sends the daily reports in src/a.py."),
])
def test_negative_rephrasing_cannot_change_history_or_action(quote: str, claim: str):
    assert not check_support(claim, [quote])


# A present negative describes no prior practice. Keep the action even when the
# auxiliary moves from the verb to the negative or the writer uses a contraction.
SPLIT = [
    ("The exporter does not upload invoices", "The exporter no longer uploads invoices"),
    ("The exporter doesn't upload invoices", "The exporter no longer uploads invoices"),
    ("We don't use the legacy ledger", "We no longer use the legacy ledger"),
    ("They did not upload invoices", "They no longer uploaded invoices"),
    ("The exporter is not uploading invoices", "The exporter is no longer uploading invoices"),
    ("TLS 1.0 is not supported", "TLS 1.0 is no longer supported"),
    ("The legacy ledger isn't used", "The legacy ledger is no longer used"),
    ("Legacy ledgers aren't used", "Legacy ledgers are no longer used"),
    ("Legacy data wasn't sent by the exporter", "Legacy data was no longer sent by the exporter"),
    ("Legacy data sets were not used", "Legacy data sets were no longer used"),
]


@pytest.mark.parametrize(("plain", "ended"), SPLIT)
@pytest.mark.parametrize("suffix", ["anymore", "any longer", "any more"])
def test_split_negation_needs_the_same_history_in_both_directions(plain, ended, suffix):
    tail = " in src/ledger.py for new uploads."
    split = f"{plain} {suffix}{tail}"
    for source, claim in ((plain + tail, split), (split, plain + tail)):
        assert check_support(source, [source])
        assert not check_support(claim, [source])
        assert not fold_text_support("ADD_DECISION", claim, [{"quote": source, "claim": claim}])
    for source, claim in ((split, ended + tail), (ended + tail, split)):
        verdict = check_support(claim, [source])
        assert verdict, verdict


@pytest.mark.parametrize(("source", "claim"), [
    ("The exporter no longer uploads invoices in src/ledger.py.",
     "The exporter does not delete invoices anymore in src/ledger.py."),
    ("The exporter does not upload invoices anymore in src/ledger.py.",
     "The exporter no longer deletes invoices in src/ledger.py."),
    ("The exporter does not upload invoices in src/ledger.py.",
     "The exporter no longer uploads invoices in src/ledger.py."),
    ("We do not upload invoices in src/ledger.py; we do not send receipts anymore.",
     "We do not upload invoices anymore in src/ledger.py."),
    ("We do not upload invoices anymore in src/ledger.py; we do not send receipts.",
     "We do not upload invoices in src/ledger.py."),
    ("The exporter does not upload invoices in src/ledger.py.",
     "Invoices are no longer uploaded by the exporter in src/ledger.py."),
])
def test_another_action_cannot_supply_a_stopped_history(source, claim):
    assert not check_support(claim, [source])
    assert _map(source, claim, "src/ledger.py")[0] is None
    assert not _proposed(claim, source, "src/ledger.py")


@pytest.mark.parametrize("join", [" and we", " and", " because we", ", and we", "; we"])
def test_a_second_negated_predicate_gets_its_own_history(join):
    first = "We do not upload invoices in src/ledger.py"
    source = f"{first}{join} do not send drafts anymore."
    assert check_support(first + ".", [source])
    assert not check_support(first + " anymore.", [source])
    assert not check_support(first + " any longer.", [source])
    assert check_support(source, [source])


@pytest.mark.parametrize("text", [
    "We do not upload invoices and receipts anymore.",
    "We do not upload invoices or detailed tax receipts any longer.",
    "We do not upload invoices or itemised tax receipts anymore.",
    "We do not upload invoices or tax reports any longer.",
    "We do not upload invoices or customer support records any more.",
])
def test_one_history_still_applies_to_a_list_of_objects(text):
    assert len(scope.history_clauses(lex.analyse(text))) == 1
    assert check_support(text, [text])


@pytest.mark.parametrize("aside", [
    ", who no longer files the forms,", " (who never filed receipts)",
    " who no longer files the forms", " (who does not send files anymore)",
])
def test_an_aside_keeps_its_own_history(aside):
    source = f"The clerk{aside} does not archive reports in src/report.py."
    assert check_support(source, [source])
    assert check_support("The clerk does not archive reports in src/report.py.", [source])
    for action in ("never archives", "no longer archives"):
        claim = f"The clerk {action} reports in src/report.py."
        assert not check_support(claim, [source])


@pytest.mark.parametrize("clause", [
    "while the auditor is away", "because the scanners are offline",
    "and the regional office was closed", "when the forms were missing",
])
def test_a_second_subject_with_a_copula_ends_the_negative(clause):
    sent = lex.analyse(f"We do not upload invoices {clause} in src/jobs.py.")
    assert sent.content()[lex.stem("invoices")]
    assert not sent.literal_negated[-1]


@pytest.mark.parametrize("join", [" and we", ", and we", " and", " while we", " because we",
                                  " but we", "; we", " and the auditors"])
@pytest.mark.parametrize("negative", ["do not", "don't", "never", "no longer"])
def test_a_second_negative_cannot_cancel_the_first(join, negative):
    source = f"We do not upload invoices{join} {negative} send drafts in src/ledger.py."
    subject = "The auditors" if "auditors" in join else "We"
    yes = f"{subject} send drafts in src/ledger.py."
    no = f"{subject} {negative} send drafts in src/ledger.py."
    assert not check_support(yes, [source])
    assert check_support(no, [source])
    assert check_support(source, [source])


@pytest.mark.parametrize("join", ["and we", ", and we", "while we", "and", "because we"])
def test_a_second_negative_cannot_borrow_the_first_actions_history(join):
    source = f"We never upload invoices {join} do not send drafts in src/ledger.py."
    assert not check_support("We never send drafts in src/ledger.py.", [source])
    assert check_support("We do not send drafts in src/ledger.py.", [source])
    assert check_support(source, [source])


@pytest.mark.parametrize("join", ["and we", ", and we", "because we", "while we", "but we"])
def test_new_subject_can_affirm_another_action(join):
    source = f"We do not upload invoices {join} send drafts in src/ledger.py."
    assert check_support("We send drafts in src/ledger.py.", [source])
    assert not check_support("We do not send drafts in src/ledger.py.", [source])


@pytest.mark.parametrize("join", ["and", "or"])
def test_implicit_continuation_can_still_share_a_negative(join):
    source = f"We do not upload invoices {join} send drafts in src/ledger.py."
    assert check_support("We do not send drafts in src/ledger.py.", [source])
    assert not check_support("We send drafts in src/ledger.py.", [source])


@pytest.mark.parametrize("sep", [", ", ": ", "; "])
@pytest.mark.parametrize("last", ["it didn't finish", "it did not finish", "it never finished"])
@pytest.mark.parametrize("join", ["and", "or"])
def test_a_later_negative_past_the_joined_action_cannot_turn_failure_into_success(sep, last, join):
    source = f"- We did not finish {join} pass in src/checks.py{sep}{last} on Linux."
    assert check_support(source, [source])
    assert check_support(source.removeprefix("- "), [source])
    assert not check_support(source.replace("did not finish", "did finish", 1), [source])
    assert lex.outcome_terms(lex.analyse(source))[:2] == (False, True)


ASIDES = [
    ", who did not brief the auditor,",
    " (who did not brief the auditor)",
    " who did not brief the auditor",
    ", who is not the auditor,",
    " (not the auditor)",
    ", not the auditor,",
    " — who did not brief the auditor —",
    " (who never filed the invoice)",
    " (who did not brief the auditor in src/team.py)",
]


@pytest.mark.parametrize("aside", ASIDES)
@pytest.mark.parametrize(("main", "false_main"), [
    ("sent", "did not send"), ("did not send", "sent"),
])
def test_the_side_description_cannot_negate_the_main_action(aside, main, false_main):
    tail = "the report in src/report.py."
    quote = f"The clerk{aside} {main} {tail}"
    faithful = f"The clerk {main} {tail}"
    wrong = f"The clerk {false_main} {tail}"
    assert check_support(quote, [quote])
    assert check_support(faithful, [quote])
    assert not check_support(wrong, [quote])
    assert _map(quote, faithful, "src/report.py")[0]
    assert not _map(quote, wrong, "src/report.py")[0]
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": quote, "quote": quote}])
    sent = lex.analyse(quote)
    assert sent.literal_negated[-1] == (main != "sent")
    if len(sent.literals) == 2:
        assert sent.literal_negated[0]


@pytest.mark.parametrize("join", ["and", "while", "because"])
@pytest.mark.parametrize(("actor", "verb", "changed"), [
    ("the exporter", "archives", "does not archive"),
    ("the worker", "retains", "does not retain"),
    ("the regional manager", "sends", "does not send"),
    ("auditors", "archive", "do not archive"),
    ("payroll clerks", "send", "do not send"),
    ("the service", "will archive", "will not archive"),
])
def test_an_explicit_subject_starts_its_own_action(join, actor, verb, changed):
    tail = "snapshots in src/backup.py."
    quote = f"We do not upload invoices {join} {actor} {verb} {tail}"
    faithful = f"{actor.capitalize()} {verb} {tail}"
    wrong = f"{actor.capitalize()} {changed} {tail}"
    assert check_support(quote, [quote])
    assert check_support(faithful, [quote])
    assert not check_support(wrong, [quote])
    assert _map(quote, faithful, "src/backup.py")[0]
    assert not _map(quote, wrong, "src/backup.py")[0]
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": quote, "quote": quote}])
    sent = lex.analyse(quote)
    assert not sent.literal_negated[-1]
    assert sent.content()[lex.stem("invoices")]


@pytest.mark.parametrize("join", [
    "and then", "then", "so", "and now", "before", "after", "where", "unless",
    "when", "while", "because", "since", "or else",
])
@pytest.mark.parametrize("actor", ["the clerk", "we"])
def test_a_sequenced_subject_has_a_separate_polarity(join, actor):
    verb, wrong = ("send", "do not send") if actor == "we" else ("sends", "does not send")
    tail = "invoices in src/jobs.py."
    quote = f"We do not archive the logs {join} {actor} {verb} {tail}"
    assert check_support(quote, [quote])
    assert not check_support(f"{actor.capitalize()} {wrong} {tail}", [quote])
    sent = lex.analyse(quote)
    assert sent.content()[lex.stem("logs")]
    assert not sent.literal_negated[-1]


@pytest.mark.parametrize("description", [
    "was not approved", "was never notified", "was not invited", "has not been notified",
    "did not sign", "has not finished", "was not signing", "will not attend", "never visits",
    "is not the auditor", "is not ready", "is not on duty",
])
def test_a_description_without_an_object_ends_at_the_main_action(description):
    faithful = "The clerk archives the report in src/jobs.py."
    claim = "The clerk does not archive the report in src/jobs.py."
    quote = f"The clerk who {description} archives the report in src/jobs.py."
    assert check_support(quote, [quote])
    assert check_support(faithful, [quote])
    assert not check_support(claim, [quote])
    assert not lex.analyse(quote).literal_negated[-1]


@pytest.mark.parametrize("continuation", [
    "and the receipts", "or the monthly reports", "and signed forms", "and send reports",
    "or file reports", "and test code", "or backup files", "and the export logs",
    "or customer support records",
    "and then file the receipts", "and then send reports", "or then archive the files",
])
def test_a_coordinated_list_retains_its_polarity(continuation):
    quote = f"We do not upload invoices {continuation} in src/backup.py."
    assert lex.analyse(quote).literal_negated[-1]
    assert check_support(quote, [quote])
    assert not check_support(quote.replace("do not ", ""), [quote])


def test_a_description_cannot_change_negation_outside_its_bounds():
    sent = lex.analyse("The clerk, who did not file reports in src/a.py, sent forms in src/b.py.")
    assert sent.literal_negated == (True, False)
    assert sent.content()[lex.stem("reports")]
    assert not sent.content()[lex.stem("forms")]
    assert not sent.negated[-1]


def test_one_split_for_a_new_subject_after_and_then():
    sentence = "We do not send requests and then we archive the snapshots in src/backup.py."
    sent = lex.analyse(sentence)
    assert len(sent.joins) == 1
    assert sent.literal_negated == (False,)


@pytest.mark.parametrize("ban", [
    "is prohibited from sending", "is forbidden to send", "is forbidden from sending",
    "is disallowed from sending", "is prohibited to send", "was forbidden to send",
])
@pytest.mark.parametrize("verb", ["sends", "may send", "is permitted to send"])
def test_a_prohibition_governs_the_action_after_to_or_from(ban, verb):
    source = f"The clerk {ban} the report in src/office.py."
    altered = f"The clerk {verb} the report in src/office.py."
    for left, right in ((source, altered), (altered, source)):
        assert check_support(left, [left])
        assert not check_support(right, [left])
        assert _map(left, right, "src/office.py")[0] is None
        assert not fold_text_support("ADD_DECISION", right, [{"claim": left, "quote": left}])
    assert lex.analyse(source).literal_negated == (True,)


@pytest.mark.parametrize("modal", ["must", "may", "should", "can"])
@pytest.mark.parametrize("aside", [
    "", " (the auditor {} review the draft)", ", who {} review the invoices,",
    " — the auditor {} review the draft —", " who {} read the draft",
])
def test_a_rule_for_one_action_cannot_supply_a_rule_for_another(aside, modal):
    source = f"The clerk{aside.format(modal)} sends the report in src/office.py."
    plain = "The clerk sends the report in src/office.py."
    statement = plain.replace("sends", f"{modal} send")
    assert check_support(plain, [source])
    assert check_support(statement, [statement])
    assert not check_support(statement, [source])
    if modal == "must":
        assert not check_support(plain.replace("sends", "is required to send"), [source])
    if aside:
        assert check_support(statement, [source.replace("sends", f"{modal} send")])


def test_governing_words_are_read_once_across_many_literals():
    class Counted(list):
        visited = 0

        def __iter__(self):
            for value in super().__iter__():
                self.visited += 1
                yield value

        def __getitem__(self, pos):
            self.visited += 1
            return super().__getitem__(pos)

    text = "The clerk (who did not write in src/q.py) sends files in " + " and ".join(
        f"src/report{i}.py" for i in range(80))
    literals = lex.hard_literals(text)
    masked = lex.mask_literals(text, literals)
    tokens = Counted(lex.tokens(masked))
    flags = lex._literal_flags(masked, tokens, [0] * len(tokens), literals,
                               (text.index("("), text.index(")") + 1))
    assert not any(flags)
    assert len(flags) == 81
    assert tokens.visited < 5 * (len(tokens) + len(literals))


def test_a_separate_action_can_keep_its_own_negative():
    source = "We do not upload invoices in src/ledger.py; we do not send receipts anymore."
    assert check_support("We do not upload invoices in src/ledger.py.", [source])
    assert check_support("We do not send receipts anymore.", [source])


# -- short clauses, pronoun subjects and synonyms ---------------------------------------------
SHORT = [
    ("We no longer use SHA-1 in src/cache.py.", "SHA-1 is never used in src/cache.py."),
    ("We no longer allow guest tokens in src/cache.py.",
     "Guest tokens were never allowed in src/cache.py."),
    ("No longer allow SHA-1. Check src/auth.py.", "Never permit SHA-1."),
    ("Stop accepting SHA-1; no longer allow MD5.", "Never allow MD5."),
    ("Redis is no longer used.", "Redis was never utilized."),
    ("Redis is no longer used.", "We have never used Redis."),
    ("We do not retain legacy backups anymore in src/cache.py.",
     "We never retain legacy backups in src/cache.py."),
    ("We don't keep the audit copies any longer.", "We have not ever kept the audit copies."),
    ("They aren't storing the receipts anymore.", "The receipts weren't ever stored."),
    ("We will never again load the plugin.", "We have never loaded the plugin."),
    ("The flag is no longer needed in src/x.py.", "The flag was never needed in src/x.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SHORT)
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_short_clauses_and_synonyms_keep_the_history(quote: str, claim: str, reverse: bool):
    if reverse:
        quote, claim = claim, quote
    verdict = check_support(claim, [quote])
    assert not verdict, (quote, claim)


def test_the_refusal_names_both_forms():
    verdict = check_support("SHA-1 is never used in src/cache.py.",
                            ["We no longer use SHA-1 in src/cache.py."])
    assert not verdict and verdict.reason == "subject"
    assert verdict.detail == ("never", "no longer")
    verdict = check_support("We no longer retain the backups in src/cache.py.",
                            ["The backups were never retained in src/cache.py."])
    assert not verdict and verdict.detail == ("no longer", "never")


# -- controls -----------------------------------------------------------------------------------
FAITHFUL = [
    ("We no longer support TLS 1.0 in src/tls.py.",
     "TLS 1.0 is no longer supported in src/tls.py."),
    ("TLS 1.0 is no longer supported in src/tls.py.",
     "We no longer support TLS 1.0 in src/tls.py."),
    ("We no longer accept version 2.4 in src/api.py.",
     "Version 2.4 is no longer accepted in src/api.py."),
    ("The proxy no longer forwards port 8080 in src/proxy.py.",
     "Port 8080 is no longer forwarded in src/proxy.py."),
    ("We have never supported TLS 1.0 in src/tls.py.",
     "TLS 1.0 was never supported in src/tls.py."),
    ("We no longer use SHA-1 in src/cache.py.", "SHA-1 is no longer used in src/cache.py."),
    ("We never retain legacy backups in src/cache.py.",
     "Legacy backups are never retained in src/cache.py."),
    ("The meeting lasts no longer than 30 minutes.",
     "The meeting lasts no longer than 30 minutes."),
    ("The flag is no longer needed in src/x.py.", "The flag is no longer needed in src/x.py."),
    ("We no longer use SHA-1 in src/cache.py; we never log tokens.", "We never log tokens."),
    ("We no longer use SHA-1 in src/cache.py; we never log tokens.",
     "We no longer use SHA-1 in src/cache.py."),
    ("No longer allow SHA-1. Check src/auth.py.", "No longer allow SHA-1."),
    ("Never permit SHA-1.", "Never allow SHA-1."),
    ("We don't have any more tickets in src/queue.py.",
     "We do not have any more tickets in src/queue.py."),
]


@pytest.mark.parametrize(("quote", "claim"), FAITHFUL)
def test_controls_keep_their_support(quote: str, claim: str):
    verdict = check_support(claim, [quote])
    assert verdict, (quote, claim, verdict)


NEGATIVE = [  # still refused, for the reason the earlier checks give
    ("We no longer support TLS 1.0 in src/tls.py.", "TLS 1.0 is supported in src/tls.py.",
     "polarity"),
    ("TLS 1.0 is supported in src/tls.py.", "We no longer support TLS 1.0 in src/tls.py.",
     "polarity"),
    ("We no longer support TLS 1.0 in src/tls.py.",
     "TLS 1.2 is no longer supported in src/tls.py.", "literal"),
    # the value of the kept clause is not the subject of the negated one
    ("We support TLS 1.0 but no longer support SSL in src/tls.py.",
     "TLS 1.0 is no longer supported in src/tls.py.", "polarity"),
    ("We no longer support TLS 1.0 in src/tls.py.",
     "TLS 1.0 is no longer blocked in src/tls.py.", "polarity"),
    ("The worker never deletes the legacy ledger in src/x.py.",
     "The legacy ledger was never used in src/x.py.", "polarity"),
    ("We no longer support TLS 1.0 in src/tls.py.",
     "TLS 1.0 was never supported in src/tls.py.", "subject"),
    ("The meeting lasts no longer than 30 minutes.", "The meeting never lasts 30 minutes.",
     "polarity"),
    ("We no longer use SHA-1 in src/cache.py; we never log tokens.",
     "We no longer log tokens.", "subject"),
    ("We no longer use SHA-1 in src/cache.py; we never log tokens.",
     "We never use SHA-1 in src/cache.py.", "subject"),
]


@pytest.mark.parametrize(("quote", "claim", "reason"), NEGATIVE)
def test_negation_and_values_stay_strict(quote: str, claim: str, reason: str):
    verdict = check_support(claim, [quote])
    assert not verdict and verdict.reason == reason, (quote, claim, verdict)


def test_history_marks_are_clause_scoped():
    sent = lex.analyse("We no longer use SHA-1 in src/cache.py; we never log tokens.")
    marks = [c.marks for c in scope.history_clauses(sent)]
    assert marks == [frozenset({"stopped"}), frozenset({"never"})]
    for text in ("The meeting lasts no longer than 30 minutes.",
                 "We don't have any more tickets.", "Never mind the cache.",
                 "Is there any longer queue?"):
        assert not any(c.marks for c in scope.history_clauses(lex.analyse(text))), text
    for text in ("It isn't used anymore.", "We don't use it any longer.",
                 "We will never again load it."):
        assert [c.marks for c in scope.history_clauses(lex.analyse(text))] == [
            frozenset({"stopped"})], text


def test_map_and_fold_refuse_the_rewrite_and_keep_the_faithful_passive():
    quote = "We no longer support TLS 1.0 in src/tls.py."
    anchor = "src/tls.py"
    exact, _ = _map(quote, quote, anchor)
    assert exact is not None and exact.claim == quote
    faithful = "TLS 1.0 is no longer supported in src/tls.py."
    kept, reasons = _map(quote, faithful, anchor)
    assert kept is not None and kept.claim == faithful, reasons
    # Fold's shared support check keeps it; a model-written Fold text is further held to
    # the claim's own word order (fold_semantics), so there Fold keeps the exact claim.
    assert fold_text_support("ADD_DECISION", faithful, [{"claim": quote, "quote": quote}])
    assert _proposed(quote, quote, anchor)
    for claim in ("TLS 1.0 was never supported in src/tls.py.",
                  "We have never supported TLS 1.0 in src/tls.py."):
        changed, reasons = _map(quote, claim, anchor)
        assert changed is None and "support.subject" in reasons, (claim, reasons)
        assert not _proposed(claim, quote, anchor), claim


def test_reading_history_stays_bounded():
    tail = "; ".join(f"the worker{i} no longer reads table{i} in src/t{i}.py" for i in range(80))
    quote = f"We no longer use SHA-1 in src/cache.py; {tail}."
    claim = quote.replace("We no longer use", "We never use", 1)
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [quote])
        assert check_support(quote, [quote])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> run -> verify -> sync -> search -> show ---------------
JOURNEY = {  # a typed sentence -> the worker's rewrite with another history
    "We no longer use SHA-1 hashes in src/cache.py.":
        "SHA-1 hashes are never used in src/cache.py.",
    "We do not retain legacy backups anymore in src/backup.py.":
        "We never retain legacy backups in src/backup.py.",
    "The gateway has never allowed guest tokens in src/auth.py.":
        "Guest tokens are no longer allowed in src/auth.py.",
}
CONTROL = ("We no longer support TLS 1.0 in src/tls.py.",
           "TLS 1.0 is no longer supported in src/tls.py.")


def test_the_cli_prunes_each_rewrite_and_reopens_only_the_typed_sentence(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "security"
    for n, typed in enumerate([*JOURNEY, CONTROL[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the hashing rule {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "history")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact]
            else:
                assert exact["quote"] == CONTROL[0]
                exact["claim"] = CONTROL[1]
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    assert sorted((p["candidate_index"], p["reason"]) for p in pruned) == [
        (0, "support.subject")] * len(JOURNEY), pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    for typed, rewrite in JOURNEY.items():
        assert typed in bodies and rewrite not in bodies, typed
    assert CONTROL[1] in bodies

    key = project_key_for_path(str(workspace))
    found = cli("search", "legacy backups SHA-1 guest tokens", "--project", key)
    listed = json.dumps(found)
    assert not any(rewrite in listed for rewrite in JOURNEY.values()), found
    opened = {o["text"] for o in (cli("show", r["span_ref"]) for r in found["results"]
                                  if r["source"] == "kb" and r["span_ref"])
              if o["verified"] and o["project_id"] == key}
    assert opened and opened <= {*JOURNEY, CONTROL[0]}, (opened, found)
