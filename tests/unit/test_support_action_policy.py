"""What someone did is not what they may, must, can or are forbidden to do (synthetic).

"The clerk does not send the report" reports an action that did not happen; "the clerk
cannot send the report" reports an inability or a ban, and "the clerk is forbidden to send
the report" a ban. A ban does not prove the action never happened either, and "the clerk
sends the report" grants no permission or ability ("is free to", "is able to", "peut",
"darf"). Each altered statement below keeps every content word of its evidence and moves
it between those readings, in either direction and in each supported language; the shared
support check, Map validation and the real CLI refuse it as ``modality``. The absence of an
obligation ("does not have to") is not a ban, and a granted permission is not a ban either.
Faithful restatements (another spelling of the same ban, a secondary clause left out, a
hedge, the evidence itself) keep their support. Synthetic data only.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session

from aitopsy.policy import support_force as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

# (name, evidence, statement): the statement moves the action between a report, a ban, a
# permission, an ability or an obligation. Roles, order and punctuation vary.
MOVED = [
    # a negative report is not a ban or an inability
    ("not -> cannot", "The courier does not deliver the parcels in src/depot.py.",
     "The courier cannot deliver the parcels in src/depot.py."),
    ("not -> can't", "In src/depot.py, the courier doesn't deliver the parcels.",
     "In src/depot.py, the courier can't deliver the parcels."),
    ("not -> forbidden", "The intern does not sign the ledger in src/audit.py.",
     "The intern is forbidden to sign the ledger in src/audit.py."),
    ("not -> prohibited", "Our nurses do not share the rota in src/ward.py.",
     "Our nurses are prohibited from sharing the rota in src/ward.py."),
    ("not -> disallowed", "The tenant does not sublet the flat in src/lease.py.",
     "The tenant is disallowed from subletting the flat in src/lease.py."),
    ("not -> not allowed", "The intern does not sign the ledger in src/audit.py.",
     "The intern is not allowed to sign the ledger in src/audit.py."),
    ("did not -> was forbidden", "The driver did not unload the van in src/yard.py.",
     "The driver was forbidden to unload the van in src/yard.py."),
    ("did not -> couldn't", "The driver did not unload the van in src/yard.py.",
     "The driver couldn't unload the van in src/yard.py."),
    # a ban is not a report that the action never happened
    ("cannot -> not", "The courier cannot deliver the parcels in src/depot.py.",
     "The courier does not deliver the parcels in src/depot.py."),
    ("forbidden -> not", "The intern is forbidden to sign the ledger in src/audit.py.",
     "The intern does not sign the ledger in src/audit.py."),
    ("prohibited -> not", "Our nurses are prohibited from sharing the rota in src/ward.py.",
     "Our nurses do not share the rota in src/ward.py."),
    ("disallowed -> not", "The tenant is disallowed from subletting the flat in "
     "src/lease.py.", "The tenant does not sublet the flat in src/lease.py."),
    ("was forbidden -> did not", "The driver was forbidden to unload the van in src/yard.py.",
     "The driver did not unload the van in src/yard.py."),
    ("fronted prohibited -> not", "In src/ward.py, our nurses are prohibited from sharing "
     "the rota.", "In src/ward.py, our nurses do not share the rota."),
    # an action is not a permission or an ability, nor the reverse
    ("does -> free to", "The auditor archives the receipts in src/audit.py.",
     "The auditor is free to archive the receipts in src/audit.py."),
    ("does -> able to", "The auditor archives the receipts in src/audit.py.",
     "The auditor is able to archive the receipts in src/audit.py."),
    ("did -> was able to", "The driver unloaded the van in src/yard.py.",
     "The driver was able to unload the van in src/yard.py."),
    ("free to -> does", "The auditor is free to archive the receipts in src/audit.py.",
     "The auditor archives the receipts in src/audit.py."),
    ("able to -> does", "The auditor is able to archive the receipts in src/audit.py.",
     "The auditor archives the receipts in src/audit.py."),
    # the absence of an obligation, a permission not to act and an inability are no ban
    ("not have to -> must not", "The clerk does not have to stamp the forms in "
     "src/forms.py.", "The clerk must not stamp the forms in src/forms.py."),
    ("not have to -> forbidden", "The clerk does not have to stamp the forms in "
     "src/forms.py.", "The clerk is forbidden to stamp the forms in src/forms.py."),
    ("allowed not to -> must not", "The clerk is allowed not to stamp the forms in "
     "src/forms.py.", "The clerk must not stamp the forms in src/forms.py."),
    ("forbidden -> cannot", "The clerk is forbidden to stamp the forms in src/forms.py.",
     "The clerk cannot stamp the forms in src/forms.py."),
    # other languages: their own permission and ability modals
    ("fr peut", "Le stagiaire envoie le rapport dans src/rapport.py.",
     "Le stagiaire peut envoyer le rapport dans src/rapport.py."),
    ("fr peut -> does", "Le stagiaire peut envoyer le rapport dans src/rapport.py.",
     "Le stagiaire envoie le rapport dans src/rapport.py."),
    ("fr interdit", "Le stagiaire n'envoie pas le rapport dans src/rapport.py.",
     "Il est interdit au stagiaire d'envoyer le rapport dans src/rapport.py."),
    ("es puede", "La enfermera comparte el turno en src/turno.py.",
     "La enfermera puede compartir el turno en src/turno.py."),
    ("pt pode", "A enfermeira partilha o turno em src/turno.py.",
     "A enfermeira pode partilhar o turno em src/turno.py."),
    ("it può", "L'infermiera condivide il turno in src/turno.py.",
     "L'infermiera può condividere il turno in src/turno.py."),
    ("de darf", "Die Pflegerin teilt den Dienstplan in src/plan.py.",
     "Die Pflegerin darf den Dienstplan in src/plan.py teilen."),
    ("de kann", "Die Pflegerin teilt den Dienstplan in src/plan.py.",
     "Die Pflegerin kann den Dienstplan in src/plan.py teilen."),
    ("de darf nicht", "Die Pflegerin teilt den Dienstplan in src/plan.py nicht.",
     "Die Pflegerin darf den Dienstplan in src/plan.py nicht teilen."),
    # several clauses: only the restated clause is compared, but it is compared
    ("second clause ban", "The auditor signs the ledger in src/audit.py; the intern does "
     "not sign it.", "The auditor signs the ledger in src/audit.py; the intern is "
     "forbidden to sign it."),
    ("first clause ability", "The courier loads the van in src/yard.py, and the driver "
     "checks the seals.", "The courier is able to load the van in src/yard.py, and the "
     "driver checks the seals."),
]

# (name, evidence, statement): the same reading in other words, or a part left out.
KEPT = [
    ("must not -> forbidden", "Our nurses must not share the rota in src/ward.py.",
     "Our nurses are forbidden to share the rota in src/ward.py."),
    ("forbidden -> not permitted", "Our nurses are forbidden to share the rota in "
     "src/ward.py.", "Our nurses are not permitted to share the rota in src/ward.py."),
    ("must not -> shall not", "Our nurses must not share the rota in src/ward.py.",
     "Our nurses shall not share the rota in src/ward.py."),
    ("negative imperative from a ban", "The intern is forbidden to sign the ledger in "
     "src/audit.py.", "Do not sign the ledger in src/audit.py."),
    ("ban from a negative imperative", "Do not sign the ledger in src/audit.py.",
     "The intern is forbidden to sign the ledger in src/audit.py."),
    ("secondary clause left out", "The intern is forbidden to sign the ledger in "
     "src/audit.py, and the auditor keeps the stamps.",
     "The intern is forbidden to sign the ledger in src/audit.py."),
    ("secondary permission left out", "The auditor archives the receipts in src/audit.py "
     "and is free to shred the copies.", "The auditor archives the receipts in "
     "src/audit.py."),
    ("a hedge is not a permission", "The auditor archives the receipts in src/audit.py.",
     "The auditor might archive the receipts in src/audit.py."),
    ("free of charge is no permission", "The courier delivers the parcels in src/depot.py "
     "free of charge.", "The courier delivers the parcels in src/depot.py free of charge."),
    ("peut-être is a hedge", "Le stagiaire envoie le rapport dans src/rapport.py.",
     "Le stagiaire envoie peut-être le rapport dans src/rapport.py."),
    ("the month May", "The auditor archives the receipts in src/audit.py in May.",
     "In May, the auditor archives the receipts in src/audit.py."),
]

EARLIER_REFUSALS = [  # refusals that held before this change and must still hold
    ("The clerk may stamp the forms in src/forms.py.",
     "The clerk stamps the forms in src/forms.py."),
    ("The clerk stamps the forms in src/forms.py.",
     "The clerk may stamp the forms in src/forms.py."),
    ("The clerk must not stamp the forms in src/forms.py.",
     "The clerk does not have to stamp the forms in src/forms.py."),
    ("The clerk is allowed to stamp the forms in src/forms.py.",
     "The clerk is forbidden to stamp the forms in src/forms.py."),
    ("The clerk is forbidden to stamp the forms in src/forms.py.",
     "The clerk is allowed to stamp the forms in src/forms.py."),
    ("The clerk must stamp the forms in src/forms.py.",
     "The clerk stamps the forms in src/forms.py."),
]


@pytest.mark.parametrize(("name", "evidence", "statement"), MOVED, ids=[r[0] for r in MOVED])
def test_an_action_does_not_move_between_report_ban_permission_and_ability(
        name, evidence, statement):
    assert check_support(evidence, [evidence]), evidence
    verdict = check_support(statement, [evidence])
    assert not verdict, (name, statement)
    # Force words are compared last: an earlier check (polarity, role) may name it first.
    assert verdict.reason in ("modality", "polarity", "role"), (name, verdict.reason)


@pytest.mark.parametrize(("name", "evidence", "statement"), KEPT, ids=[r[0] for r in KEPT])
def test_a_faithful_restatement_keeps_its_support(name, evidence, statement):
    assert check_support(evidence, [evidence]), evidence
    verdict = check_support(statement, [evidence])
    assert verdict, (name, verdict.describe())


@pytest.mark.parametrize("old", ["must not delete", "are prohibited from deleting",
                                 "are forbidden to delete", "are not allowed to delete",
                                 "are not permitted to delete"])
@pytest.mark.parametrize("new", ["must not share", "are prohibited from sharing",
                                 "are forbidden to share", "are not allowed to share",
                                 "are not permitted to share"])
def test_a_ban_keeps_its_action(old, new):
    evidence = f"Our nurses {old} the rota in src/ward.py."
    assert not check_support(f"Our nurses {new} the rota in src/ward.py.", [evidence])


@pytest.mark.parametrize("text", [
    "The queue limit in src/queue.py must not be zero when caching is active.",
    "The clerk in src/reports.py must not be twice as slow as the auditor.",
    "The ratio in src/finance.py must not be thrice the original value.",
    "The default value in src/config.py must not be zero.",
    "The total in src/schedule.py must not be zero minutes.",
    "The duration in src/job.py must not be twice the previous value.",
])
def test_a_verbatim_ban_keeps_its_quantity(text):
    # Only evidence turns certain ordinary words into numbers. That difference
    # in the readings cannot change what an identical sentence forbids.
    assert check_support(text, [text])
    assert not sf.shifts(lex.analyse(text), lex.analyse(text, evidence=True))
    assert not check_support(text.replace("must not", "must"), [text])
    assert not check_support(text.replace("must not be", "must not exceed"), [text])


def test_a_quoted_ban_keeps_its_condition_and_value():
    from aitopsy.policy.support import Evidence

    text = "The queue limit in src/queue.py must not be zero when caching is active."
    clipped = text.split(" when")[0]
    assert not check_support(clipped, [Evidence(clipped, context=text, offset=0)])
    assert not check_support(text.replace("zero", "37"), [text])


def test_a_ban_cannot_supply_a_different_clause_or_reverse_a_transfer():
    assert not check_support("The clerk must delete the logs in src/audit.py.", [
        "The clerk is forbidden to publish the logs and deletes them in src/audit.py."])
    assert not check_support("The clerk must not copy logs from beta to alpha.", [
        "The clerk is forbidden to copy logs from alpha to beta."])


@pytest.mark.parametrize(("evidence", "statement"), [
    ("Our nurses are prohibited from sharing the rota in src/ward.py.",
     "Our nurses are forbidden to share the rota in src/ward.py."),
    ("Our nurses are forbidden to share the rota in src/ward.py.",
     "Our nurses must not share the rota in src/ward.py."),
])
def test_the_same_ban_in_other_words(evidence, statement):
    assert check_support(statement, [evidence])
    assert not sf.shifts(lex.sentences(statement)[0], lex.sentences(evidence)[0])


@pytest.mark.parametrize(("evidence", "statement"), EARLIER_REFUSALS)
def test_earlier_refusals_still_hold(evidence, statement):
    assert not check_support(statement, [evidence]), statement


def _modal_classes(text: str) -> list[tuple[str, str, bool]]:
    (sent,) = lex.sentences(text)
    return [(m.word, m.cls, m.ban) for m in sf.marks(sent) if m.family == "modal"]


def test_bans_permissions_obligations_and_abilities_are_read_apart():
    assert _modal_classes("The intern is forbidden to sign the ledger.") == [
        ("forbidden to", "ban", True)]
    assert _modal_classes("The intern is prohibited from signing the ledger.") == [
        ("prohibited from", "ban", True)]
    assert _modal_classes("The intern must not sign the ledger.") == [("must", "must", True)]
    assert _modal_classes("The intern mustn't sign the ledger.") == [
        ("mustn't", "must", True)]
    assert _modal_classes("The intern is not allowed to sign the ledger.") == [
        ("allowed", "may", True)]
    # the absence of an obligation, a permission not to act and an inability are not bans
    assert _modal_classes("The intern does not have to sign the ledger.") == [
        ("have to", "must", False)]
    assert _modal_classes("The intern is allowed not to sign the ledger.") == [
        ("allowed", "may", False)]
    assert _modal_classes("The intern cannot sign the ledger.") == [("cannot", "may", False)]
    assert _modal_classes("The intern is able to sign the ledger.") == [
        ("able to", "may", False)]
    # "forbidden" alone describes a state (support_states compares it), not a modal
    assert _modal_classes("Uploads to the ledger are forbidden.") == []


def test_ban_reading_is_linear_in_sentence_length():
    clause = "the intern is forbidden to sign ledger {n} in src/audit.py"
    text = "; ".join(clause.format(n=n) for n in range(60)) + "."
    (sent,) = lex.sentences(text)
    assert len([m for m in sf.marks(sent) if m.cls == "ban"]) == 60


# -- the real CLI: pull worker -> map -> run -> verify -> sync ------------------------------
JOURNEY = {  # a typed sentence -> the worker's rewrite with another modal reading
    "The courier does not deliver the parcels in src/depot.py.":
        "The courier cannot deliver the parcels in src/depot.py.",
    "The intern is forbidden to sign the ledger in src/audit.py.":
        "The intern does not sign the ledger in src/audit.py.",
    "The auditor archives the receipts in src/receipts.py.":
        "The auditor is free to archive the receipts in src/receipts.py.",
    "Le stagiaire envoie le rapport dans src/rapport.py.":
        "Le stagiaire peut envoyer le rapport dans src/rapport.py.",
}
CONTROL = ("Our nurses are prohibited from sharing the rota in src/ward.py, and the matron "
           "keeps the keys.", "Our nurses are prohibited from sharing the rota in "
           "src/ward.py.")


def test_the_cli_prunes_each_modal_rewrite_and_delivers_the_typed_sentence(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([*JOURNEY, CONTROL[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the office rule {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    # Each typed sentence comes with the worker's rewrite first and itself as the control;
    # the control sentence comes as a faithful rewrite (its secondary clause left out).
    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "action-policy")["lease"]:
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
        (0, "support.modality")] * len(JOURNEY), pruned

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
