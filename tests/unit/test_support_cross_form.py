"""An action keeps its verb when a rewrite moves it into or out of a verb group.

Synthetic cases only. Every altered statement keeps nearly every word of its evidence after
an ordinary noun subject but puts another action in place of the cited one while it
changes the verb's form: a verb group restated as a single verb or the reverse ("is
retaining" -> "purges", "purges" -> "is retaining", "has retained" -> "purged", "will
archive" -> "discards", "has repeatedly been storing" -> "discards"), however long the
group, in any tense, aspect or mood, after a singular, plural, compound, collective or
irregular subject, with an adverb or a negation in the rewritten words ("already purges",
"never deletes"), in a passive, a question or a clause opened by a comma, a semicolon or
"and". An auxiliary, adverb or negator among the rewritten words no longer hides the new
action: each rewrite is refused by the shared check, at Map validation and in Fold, and a
submitted rewrite is never delivered or retrieved through the real CLI. The evidence still
supports itself, and so do verbs of the same action and the same verb in another form ("is
keeping" -> "retains", "are deleting" -> "remove", "has stored" -> "saved"), and nouns
written like verbs ("the nightly runs fail").
"""

from __future__ import annotations

import contextlib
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


def _swap(claim: str, evidence: str) -> tuple[str, str] | None:
    unit, sent = lex.analyse(claim), lex.analyse(evidence, evidence=True)
    return slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                              stated=slots.Vocabulary.of([unit]))


# -- the reported cases: an ordinary subject, a verb group <-> a single verb, both ways ------
_TAIL = "customer invoices in src/cache.py."
_REPORTED = [
    ("retention", "The exporter", "is retaining", "purges"),
    ("store", "The daily workers", "are keeping", "delete"),
    ("perfect", "The exporter", "has retained", "purged"),
    ("billing", "The gateway service", "is encrypting", "uploads"),
    ("modal", "The accounting worker", "will archive", "discards"),
    ("plural", "The workers in staging", "have stored", "discarded"),
    ("past", "The compliance team", "was saving", "deleted"),
    ("delegates", "The importer and the scheduler", "were keeping", "discarded"),
    ("group", "The billing clerks", "have been keeping", "delete"),
    ("recovered", "The filter", "will be saving", "deletes"),
    ("adverb", "The current billing service", "is already retaining", "purges"),
    ("frequency", "The billing worker", "has been discarding", "archives"),
]
REPORTED = [(f"{name} {side}", f"{subject} {old} {_TAIL}", old, new)
            for name, subject, was, now in _REPORTED
            for side, old, new in (("forward", was, now), ("reverse", now, was))]
# -- the same change around it: (name, evidence, cited words, replacement) -------------------
ADJACENT = [
    # tenses and aspects
    ("past progressive", f"The exporter was retaining {_TAIL}", "was retaining", "purged"),
    ("future progressive", f"The exporter will be keeping {_TAIL}", "will be keeping",
     "deletes"),
    ("perfect progressive", f"The exporters have been retaining {_TAIL}",
     "have been retaining", "purge"),
    ("past perfect", f"The exporter had kept {_TAIL}", "had kept", "deleted"),
    ("future perfect", f"The exporter will have stored {_TAIL}", "will have stored",
     "discards"),
    # verb groups longer than three words
    ("perfect progressive with an adverb", f"The administrator has just been retaining {_TAIL}",
     "has just been retaining", "purges"),
    ("future perfect progressive", f"The service will have been keeping {_TAIL}",
     "will have been keeping", "deletes"),
    ("adverb between auxiliaries", f"The courier has repeatedly been storing {_TAIL}",
     "has repeatedly been storing", "discards"),
    ("long group as the rewrite", f"The warehouse worker deletes {_TAIL}", "deletes",
     "will already have been keeping"),
    ("modal perfect progressive", f"The support agent must have been actively keeping {_TAIL}",
     "must have been actively keeping", "deletes"),
    # subjects
    ("bare plural", f"Exporters are keeping {_TAIL}", "are keeping", "delete"),
    ("collective", f"The billing staff are retaining {_TAIL}", "are retaining", "purge"),
    ("irregular plural", f"The people in billing are keeping {_TAIL}", "are keeping",
     "delete"),
    ("joined with both", f"Both the importer and the exporter are keeping {_TAIL}",
     "are keeping", "delete"),
    ("joined with or", f"The importer or the exporter is retaining {_TAIL}", "is retaining",
     "purges"),
    ("modified subject", f"The nightly billing worker is storing {_TAIL}", "is storing",
     "discards"),
    # adverbs
    ("adverb before the new verb", f"The exporter retains {_TAIL}", "retains",
     "already purges"),
    ("adverb before the cited verb", f"The exporter still keeps {_TAIL}", "still keeps",
     "deletes"),
    ("adverb inside the group", f"The exporter has always been keeping {_TAIL}",
     "has always been keeping", "deletes"),
    ("adverb on both sides", f"The exporter is just retaining {_TAIL}", "is just retaining",
     "just purges"),
    # negations
    ("negated group", f"The exporter is not retaining {_TAIL}", "is not retaining",
     "never purges"),
    ("negated do", f"The exporter does not keep {_TAIL}", "does not keep", "never deletes"),
    ("contracted negation", f"The exporter isn't keeping {_TAIL}", "isn't keeping",
     "never deletes"),
    ("negated perfect", f"The exporters have not stored {_TAIL}", "have not stored",
     "never discarded"),
    # moods
    ("modal", f"The exporter would retain {_TAIL}", "would retain", "purges"),
    ("modal reversed", f"The exporter purges {_TAIL}", "purges", "might retain"),
    ("modal progressive", f"The exporter should be keeping {_TAIL}", "should be keeping",
     "deletes"),
    # passives
    ("passive auxiliaries", "Customer invoices are being kept in src/cache.py by the "
     "exporter.", "are being kept", "get deleted"),
    ("passive perfect", "Customer invoices have been retained in src/cache.py by the "
     "exporter.", "have been retained", "were purged"),
    # surroundings
    ("after a comma", f"In staging, the exporter is retaining {_TAIL}", "is retaining",
     "purges"),
    ("after a subordinate clause", f"Before the export, the daily workers are keeping {_TAIL}",
     "are keeping", "delete"),
    ("after a semicolon", f"The importer reads the ledger; the exporter is retaining {_TAIL}",
     "is retaining", "purges"),
    ("joined verb", f"The exporter reads and is keeping {_TAIL}", "is keeping", "deletes"),
    ("relative clause", "The exporter that is keeping customer invoices runs in src/cache.py.",
     "is keeping", "deletes"),
    ("question", "Is the exporter keeping customer invoices in src/cache.py?",
     "Is the exporter keeping", "Does the exporter delete"),
    ("object pronoun", "The exporter is keeping them in src/cache.py.", "is keeping",
     "deletes"),
    ("article object", "The exporter is keeping the customer invoices in src/cache.py.",
     "is keeping", "deletes"),
    ("value object", "The exporter is keeping 30 invoices in src/cache.py.", "is keeping",
     "deletes"),
    ("quantified object", "The exporter is keeping all customer invoices in src/cache.py.",
     "is keeping", "deletes"),
]
CHANGED = REPORTED + ADJACENT
# A check that runs before the slot check reports these first (a reported completion).
FIRST_REASON = {"past forward": "outcome", "past perfect": "outcome",
                "passive auxiliaries": "outcome"}


@pytest.mark.parametrize(("name", "evidence", "old", "new"), CHANGED,
                         ids=[c[0] for c in CHANGED])
def test_another_action_in_another_verb_form_is_refused_everywhere(name, evidence, old, new):
    claim = _altered(evidence, old, new)
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name  # the evidence supports itself
    exact, _ = _map(evidence, evidence, anchor)
    assert exact is not None and exact.claim == evidence, name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == FIRST_REASON.get(name, "subject"), (name, verdict)
    # The slot check names both verbs, whichever check reports the claim first.
    swap = _swap(claim, evidence)
    assert swap is not None and swap[0] in new.split() and swap[1] in old.split(), (name, swap)
    changed, reasons = _map(evidence, claim, anchor)
    assert changed is None and f"support.{verdict.reason}" in reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert _proposed(evidence, evidence, anchor), name
    assert not _proposed(claim, evidence, anchor), name


# -- truthful restatements: (name, evidence, statement) -------------------------------------
FAITHFUL = [
    # a verb of the same action in another form, both ways
    ("is keeping as retains", f"The exporter is keeping {_TAIL}", f"The exporter retains {_TAIL}"),
    ("are deleting as remove", f"The daily workers are deleting {_TAIL}",
     f"The daily workers remove {_TAIL}"),
    ("has stored as saved", f"The exporter has stored {_TAIL}", f"The exporter saved {_TAIL}"),
    ("retains as is keeping", f"The exporter retains {_TAIL}", f"The exporter is keeping {_TAIL}"),
    ("remove as are deleting", f"The daily workers remove {_TAIL}",
     f"The daily workers are deleting {_TAIL}"),
    ("saved as has stored", f"The exporter saved {_TAIL}", f"The exporter has stored {_TAIL}"),
    ("perfect as past", f"The exporter has retained {_TAIL}", f"The exporter kept {_TAIL}"),
    ("progressive past as past", f"The workers were keeping {_TAIL}",
     f"The workers kept {_TAIL}"),
    ("joined subject", f"The importer and the scheduler were keeping {_TAIL}",
     f"The importer and the scheduler retained {_TAIL}"),
    ("modal kept", f"The exporter will be keeping {_TAIL}", f"The exporter will retain {_TAIL}"),
    ("passive", "Customer invoices are being kept in src/cache.py.",
     "Customer invoices get retained in src/cache.py."),
    ("negation kept", f"The exporter is not retaining {_TAIL}",
     f"The exporter does not keep {_TAIL}"),
    ("adverb kept", f"The exporter is already retaining {_TAIL}",
     f"The exporter already is keeping {_TAIL}"),
    ("adverb dropped", f"The exporter still keeps {_TAIL}", f"The exporter retains {_TAIL}"),
    ("adverb added", f"The exporter keeps {_TAIL}", f"The exporter still retains {_TAIL}"),
    ("long group as a synonym", f"The administrator has just been keeping {_TAIL}",
     f"The administrator retains {_TAIL}"),
    ("synonym as a long group", f"The courier removes {_TAIL}",
     f"The courier has repeatedly been deleting {_TAIL}"),
    ("long group kept", f"The service will have been storing {_TAIL}",
     f"The service will have been saving {_TAIL}"),
    # the same verb in another form
    ("progressive as simple", f"The exporter is retaining {_TAIL}",
     f"The exporter retains {_TAIL}"),
    ("encrypting as encrypts", f"The gateway service is encrypting {_TAIL}",
     f"The gateway service encrypts {_TAIL}"),
    ("perfect progressive as plural", f"The billing clerks have been discarding {_TAIL}",
     f"The billing clerks discard {_TAIL}"),
    ("modal as future progressive", f"The accounting worker will archive {_TAIL}",
     f"The accounting worker will be archiving {_TAIL}"),
    # nouns written like verbs stay nouns
    ("noun runs", "The nightly jobs are failing on Mondays.", "The nightly runs fail on Mondays."),
    ("noun set", "The test set is covering 40 cases.", "The test suite covers 40 cases."),
    ("noun use", "The use of src/x.py is being limited to the importer.",
     "The use of src/x.py is restricted to the importer."),
    ("noun object", "The workers are sending jobs to the queue.",
     "The workers are sending runs to the queue."),
    ("noun logs", "The exporter is keeping the audit logs in src/cache.py.",
     "The exporter retains the audit logs in src/cache.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_same_action_and_nouns_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert _swap(claim, evidence) is None, name
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    if any(lit.kind == "path" for lit in lex.hard_literals(evidence)):
        kept, reasons = _map(evidence, claim, _anchor(evidence))
        assert kept is not None and kept.claim == claim, (name, reasons)


# -- the slot API -------------------------------------------------------------------------------
def test_substitution_names_the_verbs_across_a_verb_group():
    cited = f"The exporter is retaining {_TAIL}"
    assert _swap(f"The exporter purges {_TAIL}", cited) == ("purges", "retaining")
    assert _swap(cited, f"The exporter purges {_TAIL}") == ("retaining", "purges")
    assert _swap(f"The exporter never purges {_TAIL}",
                 f"The exporter is not retaining {_TAIL}") == ("purges", "retaining")
    assert _swap(f"The exporter already purges {_TAIL}",
                 f"The exporter retains {_TAIL}") == ("purges", "retains")
    assert _swap(f"The exporter retains {_TAIL}", f"The exporter is keeping {_TAIL}") is None
    assert _swap(f"The exporter never keeps {_TAIL}", cited.replace("is ", "is not ")) is None


def test_reading_verb_groups_stays_bounded():
    tail = " ".join(f"and the worker{i} is reading table{i} before batch{i}" for i in range(80))
    evidence = f"The exporter is keeping customer invoices in src/cache.py {tail}."
    claim = evidence.replace("is keeping customer", "deletes customer")
    joined = " and ".join(f"the importer{i}" for i in range(40))
    long_subject = f"{joined} are already keeping customer invoices in src/cache.py."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
        check_support(long_subject.replace("are already keeping", "delete"), [long_subject])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> run -> verify -> sync -> search -> show ---------------
JOURNEY = {  # a typed sentence -> the worker's rewrite with another action
    "The exporter is retaining customer invoices in src/cache.py.":
        "The exporter purges customer invoices in src/cache.py.",
    "The daily workers delete customer invoices in src/ledger.py.":
        "The daily workers are keeping customer invoices in src/ledger.py.",
    "The accounting worker will archive customer invoices in src/archive.py.":
        "The accounting worker discards customer invoices in src/archive.py.",
    "The importer and the scheduler were keeping customer invoices in src/sched.py.":
        "The importer and the scheduler discarded customer invoices in src/sched.py.",
}
CONTROL = ("The billing clerks are deleting expired invoices in src/billing.py.",
           "The billing clerks remove expired invoices in src/billing.py.")


def test_the_cli_prunes_each_rewrite_and_reopens_only_the_typed_sentence(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "billing"
    for n, typed in enumerate([*JOURNEY, CONTROL[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the invoice rule {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    # Each typed sentence comes with the worker's rewrite first and itself as the control;
    # the control sentence comes as a faithful rewrite only.
    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "cross-form")["lease"]:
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

    # The reader finds the typed sentences, never a rewrite, and each citation reopens the
    # exact typed sentence in its own project.
    key = project_key_for_path(str(workspace))
    found = cli("search", "customer invoices", "--project", key)
    listed = json.dumps(found)
    assert not any(rewrite in listed for rewrite in JOURNEY.values()), found
    opened = {o["text"] for o in (cli("show", r["span_ref"]) for r in found["results"]
                                  if r["source"] == "kb" and r["span_ref"])
              if o["verified"] and o["project_id"] == key}
    assert set(JOURNEY) <= opened, (opened, found)
