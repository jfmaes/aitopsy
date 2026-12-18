"""A mandatory list keeps every whole member, even where no verb reading parses it.

"The import requires A, B, and C" and "Publish X only after A, B, C" name requirements:
a restatement that keeps the requirement and some of its members but leaves out another
member drops a requirement, whether the members are noun phrases, gerunds, clauses
joined after "both" or commas alone. A complete reordering keeps the list, a trailing
command ("... and notify the lead") is no member, and a report may still select part of
what happened.
"""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import Evidence, check_support

# (cited, a restatement leaving out one whole member)
DROPPED = [
    ("The job in src/run.py requires a code and a ticket to continue.",
     "The job in src/run.py requires a code to continue."),
    ("Access in src/router.py requires a badge and an escort to enter the room.",
     "Access in src/router.py requires a badge to enter the room."),
    ("The export in src/run.py needs a receipt and a signature to finish.",
     "The export in src/run.py needs a receipt to finish."),
    ("The user must present both a ticket and a voucher to get a refund in src/shop.py.",
     "The user must present a ticket to get a refund in src/shop.py."),
    ("The worker in src/r.py needs the right to publish and the right to withdraw.",
     "The worker in src/r.py needs the right to publish."),
    ("Never publish src/jobs.py before both reviewers sign the invoice and the clerk checks "
     "the purchase record.",
     "Never publish src/jobs.py before both reviewers sign the invoice."),
    ("The import requires the schema file, the lookup table, and the signing key in "
     "src/csv.py.",
     "The import requires the schema file and the signing key in src/csv.py."),
    ("The rollout for src/cd.py requires an approved build, owner consent and a valid "
     "signature.",
     "The rollout for src/cd.py requires owner consent and a valid signature."),
    ("The rollout for src/cd.py requires an approved build, owner consent and a valid "
     "signature.",
     "The rollout for src/cd.py requires an approved build and owner consent."),
    ("Verify src/bundle.py after running all tests, confirming the payment and notifying "
     "both reviewers.",
     "Verify src/bundle.py after running all tests and notifying both reviewers."),
    ("Publish src/site.py after checking the ledger, scanning the records, updating the "
     "form.",
     "Publish src/site.py after scanning the records, updating the form."),
    ("Open src/sales.py only after both reviewers sign off and the supplier confirms the "
     "price.",
     "Open src/sales.py only after the supplier confirms the price."),
    ("Promote src/deploy.py after both tests pass and the lead approves the release for "
     "production.",
     "Promote src/deploy.py after both tests pass."),
    ("The release requires a signed build, a clean log and a test run for src/deploy.py.",
     "The release requires a signed build and a test run for src/deploy.py."),
    ("The release requires a signed build, a clean log and a test run for src/deploy.py.",
     "The release requires a signed build for src/deploy.py."),
    ("Publish src/web.py only after running the checks, signing the package, verifying the "
     "hash.",
     "Publish src/web.py only after running the checks, verifying the hash."),
    ("Never release src/build.py before both the tests pass and the owner signs off.",
     "Never release src/build.py before the tests pass."),
    ("The job in src/job.py requires signed builds, clean logs and test runs.",
     "The job in src/job.py requires signed builds and test runs."),
]


@pytest.mark.parametrize(("cited", "stated"), DROPPED)
def test_a_dropped_required_member_is_not_supported(cited, stated):
    assert check_support(cited, [cited])
    assert not check_support(stated, [cited]), stated
    found = force.shifts(lex.analyse(stated), lex.analyse(cited))
    assert any(s.kind == "dropped" and s.family == "choice" for s in found), found


@pytest.mark.parametrize(("cited", "stated"), [
    ("The import requires the schema file, the lookup table, and the signing key in "
     "src/csv.py.",
     "The import requires the signing key, the schema file and the lookup table in "
     "src/csv.py."),
    ("Never release src/build.py before both the tests pass and the owner signs off.",
     "Never release src/build.py before the owner signs off and the tests pass."),
    ("Promote src/deploy.py after both tests pass and the lead approves the release for "
     "production.",
     "Promote src/deploy.py after the lead approves the release for production and both "
     "tests pass."),
    ("Publish src/web.py only after running the checks, signing the package, verifying the "
     "hash.",
     "Publish src/web.py only after signing the package, verifying the hash, running the "
     "checks."),
])
def test_a_complete_reordering_is_kept(cited, stated):
    assert check_support(stated, [cited]), stated
    assert not force.shifts(lex.analyse(stated), lex.analyse(cited))


@pytest.mark.parametrize(("cited", "stated"), [
    # A trailing command is a second instruction, not a prerequisite.
    ("Restart the worker after the queue drains and notify the lead.",
     "Restart the worker after the queue drains."),
    ("Verify src/bundle.py after running all tests, then publish the notes and tag the "
     "commit.",
     "Verify src/bundle.py after running all tests."),
    # Reports may select part of what happened.
    ("In src/pay.py we checked invoices, reviewed the totals and signed the form.",
     "In src/pay.py we signed the form."),
    ("The importer in src/csv.py reads the schema file, the lookup table and the signing "
     "key.",
     "The importer in src/csv.py reads the schema file and the signing key."),
    ("After lunch, the clerk filed a report and called the bank in src/schedule.py.",
     "After lunch, the clerk called the bank in src/schedule.py."),
    # A clause of its own after a requirement is not a required item.
    ("The import in src/csv.py requires the schema file and the export writes the log.",
     "The import in src/csv.py requires the schema file."),
    # A fronted prerequisite ends at its comma: the command after it is no member.
    ("After the scan finishes, publish src/site.py and notify the lead.",
     "After the scan finishes, publish src/site.py."),
])
def test_not_a_required_member(cited, stated):
    assert check_support(stated, [cited]), stated


def test_a_statement_without_the_requirement_is_not_compared():
    cited = "The release requires a signed build, a clean log and a test run for src/deploy.py."
    stated = lex.analyse("The release for src/deploy.py has a signed build.")
    assert not [s for s in force.shifts(stated, lex.analyse(cited)) if s.family == "choice"]


@pytest.mark.parametrize(("marker", "early", "late"), [
    ("before", "Monday", "Thursday"),
    ("after", "Tuesday", "Friday"),
    ("until", "Saturday", "Sunday"),
    ("before", "noon", "midnight"),
])
def test_separately_timed_objects_do_not_form_a_prerequisite_list(marker, early, late):
    pair = f"Hold the keys {marker} {early} and the cards {marker} {late} in src/desk.py."
    for item, own, other in (("keys", early, late), ("cards", late, early)):
        statement = f"Hold the {item} {marker} {own} in src/desk.py."
        assert check_support(statement, [pair])
        assert not force.shifts(lex.analyse(statement), lex.analyse(pair, evidence=True))
        assert not check_support(statement.replace(own, other), [pair])
        assert not check_support(f"Hold the {item} in src/desk.py.", [pair])


@pytest.mark.parametrize(("source", "dropped"), [
    ("Deliver the boxes and the bags before Friday", "Deliver the bags"),
    ("Wait until Monday and Friday before restarting", "Wait until Friday before restarting"),
    ("Publish the report only after the inspection and the audit",
     "Publish the report only after the audit"),
    ("Publish the report only after Monday and the auditor signs",
     "Publish the report only after Monday"),
    ("Send the letter before Monday and before Friday", "Send the letter before Friday"),
])
def test_a_shared_limit_or_joint_requirement_cannot_be_dropped(source, dropped):
    suffix = " in src/office.py."
    assert check_support(source + suffix, [source + suffix])
    assert not check_support(dropped + suffix, [source + suffix])


@pytest.mark.parametrize(("lead", "first", "second", "tail"), [
    ("Ship the package only", "Tuesday", "the auditor reviews the forms", " in src/work.py"),
    ("Ship src/app.py only", "testing the build", "validating the schema", ""),
    ("Start the job", "the lead signs off", "the reviewer signs off", " in src/jobs.py"),
    ("Print the notice", "Friday", "work", " in src/tasks.py"),
])
def test_complete_repeated_prerequisites_in_either_order(lead, first, second, tail):
    source = f"{lead} after {first} and after {second}{tail}."
    moved = f"{lead} after {second} and after {first}{tail}."
    for stated, cited in ((moved, source), (source, moved)):
        assert check_support(stated, [cited])
        assert check_support(stated, [cited], summary=True)
        assert not check_support(stated.replace(" after ", " before "), [cited])
        assert not check_support(stated, [Evidence(cited, contested=True)])


def test_repeated_prerequisites_still_need_their_participants_and_direction():
    source = "Ship src/mail.py only after the clerk signs and after the manager pays."
    for wrong in (
        "Ship src/mail.py only after the manager signs and after the clerk pays.",
        "Ship src/mail.py only before the manager pays and after the clerk signs.",
        "Ship src/mail.py only after the manager pays.",
        "Ship src/mail.py only after the clerk signs.",
    ):
        assert not check_support(wrong, [source])


@pytest.mark.parametrize("heading", ["Set the exact label", "Set the name of the tab to"])
def test_an_exact_name_is_not_a_reorderable_list(heading):
    source = f"{heading} after Tuesday and after Wednesday in src/operations.py."
    changed = f"{heading} after Wednesday and after Tuesday in src/operations.py."
    assert check_support(source, [source])
    assert not check_support(changed, [source])


def test_a_clipped_quotation_cannot_complete_a_requirement_from_the_context():
    full = "Ship the package only after Friday and after the board meets in src/release.py."
    short = full.split(" and after ")[0]
    moved = "Ship the package only after the board meets and after Friday in src/release.py."
    assert not check_support(moved, [Evidence(short, context=full, offset=0)])


def test_the_cli_keeps_both_complete_orders_of_the_same_requirements(tmp_path):
    source = ("Release the reports after Friday and after the auditor signs the forms "
              "in src/office.py.")
    moved = ("Release the reports after the auditor signs the forms and after Friday "
             "in src/office.py.")
    accepted, bodies = _deliver(tmp_path / "moved", source, moved)
    assert accepted and len(bodies) == 1 and moved in bodies[0]
    dropped = "Release the reports after Friday in src/office.py."
    denied, bodies = _deliver(tmp_path / "missing", source, dropped)
    assert not denied and not bodies


def test_shared_purpose_cannot_take_the_place_of_a_required_item(tmp_path):
    source = "The job in src/log.py requires both a code and a ticket to continue."
    reordered = source.replace("a code and a ticket", "a ticket and a code")
    shortened = source.replace("both a code and a ticket", "a code")
    for label, text in (("typed", source), ("same", reordered), ("lost", shortened)):
        accepted, bodies = _deliver(tmp_path / label, source, text)
        if label == "lost":
            assert not accepted and not bodies
        else:
            assert accepted and len(bodies) == 1 and text in bodies[0]


def test_cli_journey_keeps_every_required_member(tmp_path):
    source = ("The import requires the schema file, the lookup table, and the signing key "
              "in src/csv.py.")
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = ("The import requires the signing key, the schema file and the lookup table "
                "in src/csv.py.")
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    dropped = "The import requires the schema file and the signing key in src/csv.py."
    _, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies
