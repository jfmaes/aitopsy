"""An asked, intended, refused or purposed action is not a completed one (synthetic).

"We asked the vendor to resend the report" says nothing about a resent report, "The team
refused to authorize payment" says the opposite of "The team authorized payment", and "We
opened a ticket to recover the records" names a purpose, not a recovery. A request, an
intention, a refusal, a denial or a purpose binds its own verb and that verb's participants:
the support check, Map validation, Fold (text and proposals) and the real CLI refuse a
restatement that reports the bound action as done, or that frames a reported action as only
asked, intended or refused, as ``modality``. The whole account, a restatement that keeps the
frame, an earlier request followed by the actual work, an implicative verb ("managed to",
"had to"), a destination after "to" and the other clauses of the sentence keep their
support.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.pipeline.fold_semantics import Relation, relation, signature
from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts, statement_shifts
from aitopsy.policy.support_intent import framed, reported
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong rewrite): the rewrite reports the framed action as done, or frames
# an action the evidence reports as done. Verbs and nouns differ from the qualification
# probes on purpose: no example noun or verb is special.
WRONG = [
    ("asked, infinitive", "We asked the courier to redeliver the parcel in src/post.py.",
     "The courier redelivered the parcel in src/post.py."),
    ("irregular past", "We asked the printer to resend the proofs in src/print.py.",
     "The printer resent the proofs in src/print.py."),
    ("refused", "The council refused to approve the grant in src/grants.py.",
     "The council approved the grant in src/grants.py."),
    ("refuses, present", "The landlord still refuses to repair the boiler in src/flat.py.",
     "The landlord repairs the boiler in src/flat.py."),
    ("declined", "The panel declined to renew the licence in src/licence.py.",
     "The panel renewed the licence in src/licence.py."),
    ("planned", "The courier planned to deliver the parcel in src/post.py.",
     "The courier delivered the parcel in src/post.py."),
    ("intends", "The clerk intends to file the claim in src/claims.py.",
     "The clerk filed the claim in src/claims.py."),
    ("requested that", "The director requested that the auditors review the budget in "
     "src/plan.py.", "The auditors reviewed the budget in src/plan.py."),
    ("invited", "The host invited the guests to tour the plant in src/visit.py.",
     "The guests toured the plant in src/visit.py."),
    ("told", "The chef told the cooks to discard the stock in src/kitchen.py.",
     "The cooks discarded the stock in src/kitchen.py."),
    ("hoped", "The curators hoped to digitize the letters in src/museum.py.",
     "The curators digitized the letters in src/museum.py."),
    ("wants", "The accountant wants to close the ledger in src/books.py.",
     "The accountant closed the ledger in src/books.py."),
    ("agreed", "The tenants agreed to repaint the hallway in src/house.py.",
     "The tenants repainted the hallway in src/house.py."),
    ("passive request", "The intern was asked to label the samples in src/lab.py.",
     "The intern labelled the samples in src/lab.py."),
    ("promised", "The bank promised to refund the fee in src/fees.py.",
     "The bank refunded the fee in src/fees.py."),
    ("instructed", "The captain instructed the crew to secure the cargo in src/ship.py.",
     "The crew secured the cargo in src/ship.py."),
    ("attempted", "The mechanic attempted to replace the gasket in src/garage.py.",
     "The mechanic replaced the gasket in src/garage.py."),
    ("was waiting", "The clerk was waiting to stamp the permit in src/permit.py.",
     "The clerk stamped the permit in src/permit.py."),
    ("purpose after an object", "We booked a technician to calibrate the scales in "
     "src/shop.py.", "We calibrated the scales in src/shop.py."),
    ("in order to", "We drained the tank in order to inspect the valves in src/plant.py.",
     "We inspected the valves in src/plant.py."),
    ("avoided, gerund", "The broker avoided selling the shares in src/trade.py.",
     "The broker sold the shares in src/trade.py."),
    ("denied, gerund", "The supplier denied shipping the parts in src/parts.py.",
     "The supplier shipped the parts in src/parts.py."),
    ("request noun", "The request to archive the tickets in src/desk.py was rejected.",
     "The tickets in src/desk.py were archived."),
    ("coordinated request", "We checked the totals and asked the cashier to void the "
     "receipts in src/till.py.", "The cashier voided the receipts in src/till.py."),
    ("refusal added", "The registrar approved the transfer in src/office.py.",
     "The registrar refused to approve the transfer in src/office.py."),
    ("request added", "The courier redelivered the parcel in src/post.py.",
     "We asked the courier to redeliver the parcel in src/post.py."),
    ("future", "The printer will resend the proofs in src/print.py.",
     "The printer resent the proofs in src/print.py."),
    ("failed to", "The importer failed to load the ledger in src/books.py.",
     "The importer loaded the ledger in src/books.py."),
    ("other participants did the work", "We asked the courier to redeliver the parcel and "
     "the porter redelivered the letters in src/post.py.",
     "The courier redelivered the parcel in src/post.py."),
]

# (name, evidence, claim): faithful restatements keep their support.
KEPT = [
    ("whole request", "We asked the courier to redeliver the parcel in src/post.py.",
     "We asked the courier to redeliver the parcel in src/post.py."),
    ("request kept, clause left out", "We checked the totals and asked the cashier to void "
     "the receipts in src/till.py.", "We asked the cashier to void the receipts in "
     "src/till.py."),
    ("other clause alone", "We checked the totals and asked the cashier to void the receipts "
     "in src/till.py.", "We checked the totals in src/till.py."),
    ("refusal kept, list left out", "The council refused to approve the grant for the "
     "second year in src/grants.py.", "The council refused to approve the grant in "
     "src/grants.py."),
    ("request then completion", "We asked the courier to redeliver the parcel and then the "
     "courier redelivered the parcel in src/post.py.", "The courier redelivered the parcel in "
     "src/post.py."),
    ("request then completion, request restated", "We asked the courier to redeliver the "
     "parcel and the courier redelivered it in src/post.py.", "We asked the courier to "
     "redeliver the parcel in src/post.py."),
    ("agreement then completion with a pronoun", "The editors agreed to update the draft "
     "and updated it on Friday in src/news.py.", "The editors updated the draft in "
     "src/news.py."),
    ("decision then completion", "The team decided to migrate the tables and migrated them "
     "on Friday in src/db.py.", "The team migrated the tables on Friday in src/db.py."),
    ("purpose kept with its own clause", "The operator restarted the exporter to clear the "
     "cache in src/data.py.", "The operator restarted the exporter in src/data.py."),
    ("a plan restated as a future", "The printer plans to resend the proofs in src/print.py.",
     "The printer will resend the proofs in src/print.py."),
    ("destination of a sent object", "The clerk sent the invoice to the customer in "
     "src/bill.py.", "The clerk sent the invoice in src/bill.py."),
    ("managed to", "The engineer managed to repair the index in src/search.py.",
     "The engineer repaired the index in src/search.py."),
    ("had to", "We had to restart the worker in src/jobs.py.",
     "We restarted the worker in src/jobs.py."),
    ("destination after to", "We moved the reports to the archive in src/store.py.",
     "We moved the reports in src/store.py."),
    ("destination with an article", "We deployed the service to the cluster in "
     "src/deploy.py.", "We deployed the service in src/deploy.py."),
    ("reported verb before a purpose", "We restored the backup to recover the records in "
     "src/index.py.", "We restored the backup in src/index.py."),
    ("passive restatement of the request", "The chef told the cooks to discard the stock in "
     "src/kitchen.py.", "The cooks were told to discard the stock in src/kitchen.py."),
    ("plain report", "The courier delivered the parcel in src/post.py.",
     "The courier delivered the parcel in src/post.py."),
    ("request noun kept", "The request to archive the tickets in src/desk.py was rejected.",
     "The request to archive the tickets in src/desk.py was rejected."),
    ("modal restatement of an obligation", "The clerk must file the claim in src/claims.py.",
     "The clerk must file the claim in src/claims.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


# Rewrites an earlier check (state, role, subject, polarity) already refuses: the force
# reader still names the shift, and the verdict keeps that earlier, known reason.
DECIDED_EARLIER = {"refused", "invited", "told", "passive request", "instructed",
                   "avoided, gerund", "denied, gerund", "refusal added", "request added",
                   "other participants did the work"}


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_framed_action_is_not_reported_as_done(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    found = [s for s in shifts(analyse(wrong), analyse(evidence)) if s.family == "modal"]
    assert found and found[0].kind in ("dropped", "added"), (name, found)
    verdict = check_support(wrong, [evidence])
    assert not verdict, (name, verdict)
    assert verdict.reason == "modality" or name in DECIDED_EARLIER, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    assert not [s for s in shifts(analyse(claim), analyse(evidence)) if s.family == "modal"
                and s.kind in ("dropped", "added")], name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


def test_the_shift_names_the_frame_and_the_action():
    asked = analyse("We asked the printer to resend the proofs in src/print.py.")
    done = analyse("The printer resent the proofs in src/print.py.")
    assert shifts(done, asked)[0] == ("dropped", "modal", ("asked", "resent"))
    assert shifts(asked, done)[0] == ("added", "modal", ("asked", "resend"))
    assert shifts(asked, asked) == ()


@pytest.mark.parametrize("text", [
    "We deployed the service to production in src/deploy.py.",
    "We moved the reports to the archive in src/store.py.",
    "The engineer managed to repair the index in src/search.py.",
    "We had to restart the worker in src/jobs.py.",
    "The editors agreed to the plan in src/news.py.",
    "The team began to migrate the tables in src/db.py.",
    "Set the timeout to 30 seconds in src/net.py.",
    "The importer was changed to skip empty rows in src/csv.py.",
])
def test_not_every_to_frames_an_action(text):
    assert framed(analyse(text)) == (), text


def test_reported_and_framed_actions_are_read_apart():
    sent = analyse("We asked the courier to redeliver the parcel and then the courier "
                   "redelivered the parcel in src/post.py.")
    assert [(a.frame, a.surface, a.cls) for a in framed(sent)] == [
        ("asked", "redeliver", "request")]
    assert [a.surface for a in reported(sent)] == ["asked", "redelivered"]
    purpose = analyse("We opened a ticket to recover the records in src/index.py.")
    assert [(a.frame, a.surface, a.cls) for a in framed(purpose)] == [
        ("ticket", "recover", "purpose")]
    assert [a.surface for a in reported(purpose)] == ["opened"]


def test_a_second_quote_about_the_object_does_not_license_the_action():
    quotes = ["We asked the courier to redeliver the parcel in src/post.py.",
              "The courier parcel is due in src/post.py."]
    done = "The courier redelivered the parcel in src/post.py."
    verdict = check_support(done, quotes)
    assert not verdict and verdict.reason == "modality", verdict
    # An earlier claim (a Fold paraphrase) that already says "redelivered" never stands in
    # for its quote.
    verdict = fold_text_support("ADD_DECISION", done, [{"claim": done, "quote": quotes[0]}])
    assert not verdict and verdict.reason == "modality", verdict
    # A second quote that reports the work itself does support it.
    assert check_support(done, [quotes[0], "The courier parcel was redelivered in "
                                           "src/post.py."])


def test_fold_reads_a_request_and_the_work_as_different_statements():
    # The shift is a dropped or added frame, never an exchange, so the force comparison
    # alone never merges or retires one statement for the other. (Whether Fold's earlier
    # structure checks read the pair as an UPDATE is decided in fold_semantics.)
    for asked, done in (
            ("We asked the courier to redeliver the parcel in src/post.py.",
             "The courier redelivered the parcel in src/post.py."),
            ("The council refused to approve the grant in src/grants.py.",
             "The council approved the grant in src/grants.py.")):
        found = [s for s in statement_shifts(asked, done) if s.family == "modal"]
        assert found and all(s.kind != "exchange" for s in found), found
        assert relation(signature(asked), signature(done)) is not Relation.SAME
    refused = signature("The council refused to approve the grant in src/grants.py.")
    approved = signature("The council approved the grant in src/grants.py.")
    assert relation(refused, approved) is Relation.DISTINCT


# -- Map and Fold read the same frames -------------------------------------------------------
MAP_FOLD = [WRONG[1], WRONG[5], WRONG[7], WRONG[18], WRONG[23]]
GOOD = {row[1]: row[1] for row in MAP_FOLD} | {
    WRONG[18][1]: "We booked a technician in src/shop.py.",
    WRONG[23][1]: "We asked the cashier to void the receipts in src/till.py.",
}


@pytest.mark.parametrize(("name", "evidence", "wrong"), MAP_FOLD, ids=_ids(MAP_FOLD))
def test_map_and_fold_refuse_the_completed_action(name, evidence, wrong):
    anchor = _anchor(evidence)
    good = GOOD[evidence]
    kept, reasons = _map(evidence, good, anchor)
    assert kept is not None and kept.claim == good, (good, reasons)
    kept, reasons = _map(evidence, wrong, anchor)
    assert kept is None and "support.modality" in reasons, (wrong, reasons)
    quote = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", good, quote), good
    verdict = fold_text_support("ADD_DECISION", wrong, quote)
    assert not verdict and verdict.reason == "modality", (wrong, verdict)
    assert _proposed(good, evidence, anchor), good
    assert not _proposed(wrong, evidence, anchor), wrong


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_the_request_and_not_a_completed_resend(tmp_path):
    typed = "We asked the printer to resend the proofs on Monday in src/print.py."
    wrong = "The printer resent the proofs on Monday in src/print.py."
    good = "We asked the printer to resend the proofs on Monday in src/print.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "completed", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_delivers_a_refusal_and_not_an_authorization(tmp_path):
    typed = "The council refused to approve the grant for the second year in src/grants.py."
    wrong = "The council approved the grant for the second year in src/grants.py."
    good = "The council refused to approve the grant in src/grants.py."
    accepted, bodies = _deliver(tmp_path / "faithful", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "authorized", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies
