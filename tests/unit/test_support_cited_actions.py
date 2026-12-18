"""A statement's action keeps an object that the quoted text gives that action.

Synthetic cases only. Separate cited sentences ("Load the dishwasher. Empty the trash."),
separate quotes, or two actions on files ("Delete src/old.py and keep src/current.py") put
every word of a crossed statement ("Empty the dishwasher.", "Keep src/old.py.") in the
cited text. The positional alignment then sees no replaced word because the other sentence
cites it. A path can be the object of a command as well as a shared location ("... in
src/home.py"). Each crossed statement here is refused by the shared check, at Map
validation, in Fold, in a Fold proposal and through the real CLI. A faithful restatement of
one action, a multi-claim summary, a shared list, an object named again with "it", a
synonym, an omission and a shared location keep their support. A derived Fold paraphrase
never licenses a pairing its quote does not state.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import Evidence, check_support, fold_text_support

# -- the verb of one cited action with the object of another: (evidence, crossed, faithful) --
CROSSED = [
    # separate imperative sentences with a shared location
    ("Renew the permit in src/site.py. Cancel the membership in src/site.py.",
     "Renew the membership in src/site.py.", "Cancel the membership in src/site.py."),
    ("Load the dishwasher in src/home.py. Empty the trash in src/home.py.",
     "Empty the dishwasher in src/home.py.", "Load the dishwasher in src/home.py."),
    ("Update the README in src/project.py. Archive the memo in src/project.py.",
     "Archive the README in src/project.py.", "Update the README in src/project.py."),
    ("Water the ferns in src/garden.py. Prune the roses in src/garden.py.",
     "Prune the ferns in src/garden.py.", "Water the ferns in src/garden.py."),
    # finite statements with a repeated subject
    ("I sent the deposit in src/pay.py. I cancelled the debit in src/pay.py.",
     "I cancelled the deposit in src/pay.py.", "I sent the deposit in src/pay.py."),
    ("We kept the old router in src/setup.py. We replaced the modem in src/setup.py.",
     "We replaced the old router in src/setup.py.", "We kept the old router in src/setup.py."),
    ("The caretaker washed the towels in src/house.py. The caretaker folded the sheets in "
     "src/house.py.", "The caretaker folded the towels in src/house.py.",
     "The caretaker folded the sheets in src/house.py."),
    ("The clerk stamped the invoices in src/desk.py. The clerk shredded the envelopes in "
     "src/desk.py.", "The clerk shredded the invoices in src/desk.py.",
     "The clerk stamped the invoices in src/desk.py."),
    ("You must paint the fence in src/yard.py. You must replace the gate in src/yard.py.",
     "You must paint the gate in src/yard.py.", "You must replace the gate in src/yard.py."),
    # a path as the object of the command, in one sentence or in two
    ("Delete src/old.py and keep src/current.py.", "Keep src/old.py.", "Delete src/old.py."),
    ("Compile src/io.py and archive src/account.py.", "Compile src/account.py.",
     "Archive src/account.py."),
    ("Load src/bootstrap.py. Refresh src/data.py.", "Refresh src/bootstrap.py.",
     "Load src/bootstrap.py."),
    ("We changed src/full.py and retained src/prior.py.", "We retained src/full.py.",
     "We changed src/full.py."),
    ("We removed src/first.py. We renamed src/later.py.", "We renamed src/first.py.",
     "We removed src/first.py."),
    ("Lint src/views.py and vendor src/third.py.", "Vendor src/views.py.",
     "Lint src/views.py."),
]


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), CROSSED,
                         ids=[c[1] for c in CROSSED])
def test_a_crossed_action_is_refused_everywhere(evidence, crossed, faithful):
    anchor = _anchor(evidence)
    verdict = check_support(crossed, [evidence])
    assert not verdict, crossed
    assert verdict.reason == "subject" and verdict.detail, verdict
    assert not fold_text_support("ADD_DECISION", crossed, [{"claim": evidence,
                                                            "quote": evidence}])
    assert _map(evidence, crossed, anchor)[0] is None
    assert not _proposed(crossed, evidence, anchor)
    # the exact quote and one faithful action keep their support
    assert check_support(evidence, [evidence])
    assert check_support(faithful, [evidence]), faithful
    assert fold_text_support("ADD_DECISION", faithful, [{"claim": evidence, "quote": evidence}])
    assert _map(evidence, faithful, anchor)[0] is not None
    assert _proposed(evidence, evidence, anchor)


@pytest.mark.parametrize(("evidence", "keep", "reject"), [
    ("Print the label Category: Fragile. Send the label Category: Priority.",
     "Print the fragile label.", "Send the fragile label."),
    ("Send the header Format: Postal. Print the header Format: Digital.",
     "Send the postal header.", "Print the postal header."),
    ("Send the header Format: Postal and print the label Category: Fragile.",
     "Print the fragile label.", "Send the fragile label."),
    ("The renderer must print the label Category: Priority now; I updated src/labels.py.",
     "The renderer must print the priority label.", "The renderer must update the label."),
])
def test_a_field_and_its_value_are_one_object(evidence, keep, reject):
    assert check_support(keep, [evidence])
    assert not check_support(reject, [evidence])


def test_the_diagnostic_names_both_actions():
    verdict = check_support("Keep src/old.py.", ["Delete src/old.py and keep src/current.py."])
    assert verdict.reason == "subject"
    assert {d.casefold() for d in verdict.detail} == {"keep", "delete"}
    verdict = check_support("Empty the dishwasher in src/home.py.",
                            ["Load the dishwasher in src/home.py. Empty the trash in src/home.py."])
    assert {d.casefold() for d in verdict.detail} == {"empty", "load"}


def test_separate_quotes_do_not_lend_each_other_their_objects():
    first = Evidence("Load the dishwasher in src/home.py.")
    second = Evidence("Empty the trash in src/home.py.")
    assert not check_support("Empty the dishwasher in src/home.py.", [first, second])
    assert not check_support("Load the trash in src/home.py.", [first, second])
    assert check_support("Load the dishwasher in src/home.py.", [first, second])
    rows = [{"claim": first.text, "quote": first.text},
            {"claim": second.text, "quote": second.text}]
    assert not fold_text_support("ADD_DECISION", "Empty the dishwasher in src/home.py.", rows)
    assert fold_text_support("ADD_DECISION", "Empty the trash in src/home.py.", rows)


def test_a_derived_paraphrase_never_licenses_a_pairing_its_quote_lacks():
    quote = "Load the dishwasher in src/home.py. Empty the trash in src/home.py."
    rows = [{"claim": "Empty the dishwasher in src/home.py.", "quote": quote}]
    assert not fold_text_support("ADD_DECISION", "Empty the dishwasher in src/home.py.", rows)
    rows = [{"claim": "Keep src/old.py.", "quote": "Delete src/old.py and keep src/current.py."}]
    assert not fold_text_support("ADD_DECISION", "Keep src/old.py.", rows)


# -- faithful restatements: (evidence, claim) ---------------------------------------------------
FAITHFUL = [
    # a multi-claim summary of both sentences, in one sentence or two
    ("Load the dishwasher in src/home.py. Empty the trash in src/home.py.",
     "Load the dishwasher and empty the trash in src/home.py."),
    ("Load the dishwasher in src/home.py. Empty the trash in src/home.py.",
     "Load the dishwasher in src/home.py. Empty the trash in src/home.py."),
    ("Delete src/old.py and keep src/current.py.", "Keep src/current.py."),
    ("Delete src/old.py and keep src/current.py.", "Delete src/old.py and keep src/current.py."),
    # a shared list of objects
    ("Archive the invoices and the receipts in src/books.py. Delete the drafts in src/books.py.",
     "Archive the receipts in src/books.py."),
    ("Archive src/a.py and src/b.py. Delete src/c.py.", "Archive src/b.py."),
    # an earlier noun named again with "it", a bare verb sharing the next object
    ("Write the report in src/out.py. Then email it to the manager.",
     "Email the report to the manager."),
    ("Review and approve the budget in src/plan.py. Reject the proposal in src/plan.py.",
     "Review the budget in src/plan.py."),
    # the same thing described another way, a synonym and an omitted modifier
    ("We kept the old router in src/setup.py. We replaced the modem in src/setup.py.",
     "We kept the router in src/setup.py."),
    ("Delete the drafts in src/books.py. Keep the receipts in src/books.py.",
     "Remove the drafts in src/books.py."),
    # one object, two cited actions on it
    ("Lint src/views.py. Compile src/views.py and archive src/old.py.",
     "Lint src/views.py."),
    ("Lint src/views.py. Compile src/views.py and archive src/old.py.",
     "Compile src/views.py."),
    # a shared location is not an object
    ("Renew the permit in src/site.py. Cancel the membership in src/site.py.",
     "Renew the permit in src/site.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), FAITHFUL, ids=[c[1] for c in FAITHFUL])
def test_a_faithful_restatement_keeps_its_support(evidence, claim):
    assert check_support(claim, [evidence]), check_support(claim, [evidence])
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert _map(evidence, claim, _anchor(evidence))[0] is not None


def test_a_cropped_quote_gives_no_bypass():
    turn = "Delete src/old.py and keep src/current.py."
    cropped = Evidence("Delete src/old.py", context=turn, offset=0)
    assert not check_support("Keep src/old.py.", [cropped])
    assert check_support("Delete src/old.py.", [cropped])
    turn = "Load the dishwasher in src/home.py. Empty the trash in src/home.py."
    second = turn.index("Empty")
    for quote in (Evidence(turn[second:], context=turn, offset=second),
                  Evidence(turn[:second].strip(), context=turn, offset=0)):
        assert not check_support("Empty the dishwasher in src/home.py.", [quote]), quote
    assert check_support("Empty the trash in src/home.py.",
                         [Evidence(turn[second:], context=turn, offset=second)])


# -- neither a rate, a place after a verb nor a bare second sentence is an object -------------
NOT_OBJECTS = [
    ("Build in src/app.py. Test the parser in src/app.py.", "Build in src/app.py."),
    ("Water the ferns daily in src/garden.py. Prune the roses in src/garden.py.",
     "Water the ferns daily in src/garden.py."),
    ("Rotate src/app.log every week. Compress src/old.log.", "Rotate src/app.log every week."),
    ("Keep 6 drafts per author in src/doc.py. Archive the comments in src/doc.py.",
     "Keep 6 drafts per author in src/doc.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), NOT_OBJECTS, ids=[c[1] for c in NOT_OBJECTS])
def test_rates_and_places_name_no_object(evidence, claim):
    assert check_support(claim, [evidence]), check_support(claim, [evidence])


# -- an object keeps the recipient or place its own action gives it -----------------------------
COMPLEMENTS = [
    # one verb with two object + complement pairs
    ("Mail the letter to the bank and the form to the office in src/mail.py.",
     "Mail the letter to the office in src/mail.py.",
     "Mail the letter to the bank in src/mail.py."),
    ("File the invoices in the drawer and the letters in the cabinet in src/admin.py.",
     "File the invoices in the cabinet in src/admin.py.",
     "File the invoices in the drawer in src/admin.py."),
    ("Ship the chairs to Leeds and the tables to York in src/freight.py.",
     "Ship the tables to Leeds in src/freight.py.", "Ship the tables to York in src/freight.py."),
    # one verb repeated in separate sentences
    ("Leave the backpack at the office in src/travel.py. Leave the suitcase at the airport in "
     "src/travel.py.", "Leave the backpack at the airport in src/travel.py.",
     "Leave the backpack at the office in src/travel.py."),
    ("Send the schedule to the school in src/mail.py. Send the invoice to the clinic in "
     "src/mail.py.", "Send the schedule to the clinic in src/mail.py.",
     "Send the schedule to the school in src/mail.py."),
    ("We stored the bikes in the shed in src/home.py. We stored the skis in the attic in "
     "src/home.py.", "We stored the skis in the shed in src/home.py.",
     "We stored the skis in the attic in src/home.py."),
    # file destinations, after "and" or in separate sentences
    ("Export the accounts to reports/current.csv and the orders to orders/new.csv.",
     "Export the accounts to orders/new.csv.", "Export the accounts to reports/current.csv."),
    ("Copy src/main.py to new/main.py and src/utils.py to old/utils.py.",
     "Copy src/main.py to old/utils.py.", "Copy src/main.py to new/main.py."),
    ("Copy src/main.py to new/main.py. Copy src/utils.py to old/utils.py.",
     "Copy src/main.py to old/utils.py.", "Copy src/main.py to new/main.py."),
    ("Upload src/a.py to host/one and src/b.py to host/two.", "Upload src/b.py to host/one.",
     "Upload src/b.py to host/two."),
    # objects told apart by a number
    ("Store the 2024 report in the attic and the 2025 report in the garage in src/records.py.",
     "Store the 2024 report in the garage in src/records.py.",
     "Store the 2024 report in the attic in src/records.py."),
    ("Ship crate 7 to Leeds and crate 9 to York in src/freight.py.",
     "Ship crate 7 to York in src/freight.py.", "Ship crate 7 to Leeds in src/freight.py."),
    # a recipient and a gift taken from two coordinated pairs
    ("Give the librarian the catalogue and the accountant the ledger in src/records.py.",
     "Give the librarian the ledger in src/records.py.",
     "Give the accountant the ledger in src/records.py."),
    ("Hand the porter the keys and the guard the badge in src/desk.py.",
     "Hand the guard the keys in src/desk.py.", "Hand the porter the keys in src/desk.py."),
]


# The action is written only once. The destination, including a filename,
# distinguishes its objects even when their nouns are identical.
NUMBERED = [
    ("Ship ", "crate 7 to Leeds", "crate 9 to York"),
    ("Store ", "the 2024 report in the attic", "the 2025 report in the garage"),
    ("Print ", "two copies for the tenant", "three copies for the owner"),
    ("Give ", "3 tokens to the registrar", "2 tokens to the dealer"),
    ("Mail ", "invoice 21 to the tenant", "invoice 22 to the owner"),
    ("We sent ", "3 books to Sam", "4 books to Mary"),
    ("Mark ", "invoice 231 in Berlin", "invoice 44 in Munich"),
    ("Deliver ", "5 packets to the post office", "7 packets to the hotel"),
    ("Copy ", "the 2026 log to old/archive.txt", "the 2027 log to new/archive.txt"),
    ("Send ", "the 12th revision to the main office", "the 14th revision to the main desk"),
    ("Send ", "the first document to old/archive.txt", "the second document to new/archive.txt"),
]


@pytest.mark.parametrize(("verb", "left", "right"), NUMBERED)
@pytest.mark.parametrize("reverse", [False, True])
def test_one_action_can_keep_either_numbered_object(verb, left, right, reverse):
    if reverse:
        left, right = right, left
    suffix = " in src/records.py."
    source = verb + left + " and " + right + suffix
    other, number = next((a, b) for a, b in zip(left.split(), right.split(), strict=False)
                         if a != b)
    faithful = verb + right + suffix
    crossed = verb + right.replace(number, other, 1) + suffix
    quote = [{"claim": source, "quote": source}]
    assert check_support(source, [source])
    assert not check_support(crossed, [source]), crossed
    assert not fold_text_support("ADD_DECISION", crossed, quote)
    assert _map(source, crossed, "src/records.py")[0] is None
    assert check_support(faithful, [source]), check_support(faithful, [source])
    assert fold_text_support("ADD_DECISION", faithful, quote)
    assert _map(source, faithful, "src/records.py")[0] is not None


@pytest.mark.parametrize(("evidence", "right", "wrong"), [
    ("Ship box 4 to Oslo, box 8 to London and box 10 to Cardiff.",
     "Ship box 8 to London.", "Ship box 4 to London."),
    ("We sent 3 signed forms to the tenant and 5 signed forms to the owner.",
     "We sent 5 signed forms to the owner.", "We sent 3 signed forms to the owner."),
    ("Print 2 copies for the tenant, 3 copies for Sue, and 4 copies for the accountant.",
     "Print 4 copies for the accountant.", "Print 2 copies for the accountant."),
    ("Ship 3 books to the local public school and 6 books to the local public library.",
     "Ship 6 books to the local public library.", "Ship 3 books to the local public library."),
    ("Send 5 forms to the clerk and 6 forms to the other clerk.",
     "Send 6 forms to the other clerk.", "Send 5 forms to the other clerk."),
    ("Mail invoice 21 and invoice 22 to the owner.",
     "Mail invoice 22 to the owner.", "Mail invoice 23 to the owner."),
    ("Mail invoice 21 to the tenant and invoice 22 to the owner for 3 days.",
     "Mail invoice 22 to the owner for 3 days.", "Mail invoice 21 to the owner for 3 days."),
])
def test_a_number_belongs_to_the_whole_corresponding_phrase(evidence, right, wrong):
    assert check_support(evidence, [evidence])
    assert not check_support(wrong, [evidence])
    assert check_support(right, [evidence]), check_support(right, [evidence])


def test_another_verb_does_not_share_the_first_ones_recipients():
    quote = "Mail 3 books to the library and return 5 books to the store in src/records.py."
    assert not check_support("Mail 5 books to the store in src/records.py.", [quote])
    assert not check_support("Mail 5 books to the library in src/records.py.", [quote])
    assert check_support("Return 5 books to the store in src/records.py.", [quote])


def test_one_numbered_shipment_through_delivery(tmp_path):
    quote = "Mail invoice 21 to the tenant and invoice 22 to the owner in src/records.py."
    good = "Mail invoice 22 to the owner in src/records.py."
    bad = "Mail invoice 21 to the owner in src/records.py."
    for label, claim in (("original", quote), ("second", good), ("moved", bad)):
        accepted, bodies = _deliver(tmp_path / label, quote, claim)
        if label == "moved":
            assert not bodies
        else:
            assert accepted and any(claim in body for body in bodies)


# -- a list of objects is still a list, and a clause in a list proves nothing -------------------
LISTS = [
    ("Order the paper, the tape, and the glue in src/shop.py. Cancel the paint in src/shop.py.",
     "Cancel the glue in src/shop.py.", "Order the tape in src/shop.py."),
    ("Archive src/a.py and src/b.py. Delete src/c.py.", "Delete src/b.py.",
     "Archive src/b.py."),
]


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), LISTS, ids=[c[1] for c in LISTS])
def test_a_listed_object_keeps_its_own_action(evidence, crossed, faithful):
    verdict = check_support(crossed, [evidence])
    assert not verdict and verdict.reason == "subject", verdict
    assert check_support(faithful, [evidence]), check_support(faithful, [evidence])


EQUIVALENT = [
    # an equivalent value, a scope path the statement keeps and two true assignments
    ("Copy src/main.py to new/main.py and src/utils.py to old/utils.py.",
     "Copy src/main.py to new/main.py and src/utils.py to old/utils.py."),
    ("Ship crate 7 to Leeds and crate 9 to York in src/freight.py.",
     "Ship crate 7 to Leeds in src/freight.py."),
    ("Give the librarian the catalogue and the accountant the ledger in src/records.py.",
     "Give the librarian the catalogue in src/records.py."),
    ("Export the accounts to reports/current.csv in src/export.py. Export the orders to "
     "orders/new.csv in src/export.py.", "Export the accounts to reports/current.csv in "
     "src/export.py."),
    ("Archive the reports for 30 days in src/keep.py. Delete the drafts in src/keep.py.",
     "Archive the reports for 30 days in src/keep.py."),
    ("Copy src/main.py and src/utils.py to backup/ in src/sync.py.",
     "Copy src/utils.py to backup/ in src/sync.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), EQUIVALENT, ids=[c[1] for c in EQUIVALENT])
def test_equivalent_values_and_true_assignments_keep_support(evidence, claim):
    assert check_support(claim, [evidence]), check_support(claim, [evidence])


@pytest.mark.parametrize(("evidence", "crossed", "faithful"), COMPLEMENTS,
                         ids=[c[1] for c in COMPLEMENTS])
def test_an_object_keeps_its_own_complement(evidence, crossed, faithful):
    anchor = _anchor(evidence)
    verdict = check_support(crossed, [evidence])
    assert not verdict and verdict.reason == "subject", verdict
    assert not fold_text_support("ADD_DECISION", crossed, [{"claim": evidence,
                                                            "quote": evidence}])
    assert _map(evidence, crossed, anchor)[0] is None
    assert not _proposed(crossed, evidence, anchor)
    assert check_support(faithful, [evidence]), check_support(faithful, [evidence])
    assert _map(evidence, faithful, anchor)[0] is not None
    assert _proposed(evidence, evidence, anchor)


SHARED_COMPLEMENTS = [
    # a complement written once for a list of objects
    ("Mail the letter and the form to the office in src/mail.py.",
     "Mail the letter to the office in src/mail.py."),
    ("Mail the letter and the form to the office in src/mail.py.", "Mail the form in src/mail.py."),
    # a shared source path and an omitted complement
    ("Mail the letter to the bank and the form to the office in src/mail.py.",
     "Mail the form to the office in src/mail.py."),
    ("Mail the letter to the bank and the form to the office in src/mail.py.",
     "Mail the letter in src/mail.py."),
    ("Leave the backpack at the office in src/travel.py. Leave the suitcase at the airport in "
     "src/travel.py.", "Leave the suitcase in src/travel.py."),
    # a second phrase of the same action and one place for both sentences
    ("Send the schedule to the school by courier in src/mail.py. Send the invoice to the "
     "clinic in src/mail.py.", "Send the schedule to the school in src/mail.py."),
    ("Store the bikes in the shed in src/home.py. Store the skis in the shed in src/home.py.",
     "Store the skis in the shed in src/home.py."),
]


@pytest.mark.parametrize(("evidence", "claim"), SHARED_COMPLEMENTS,
                         ids=[c[1] for c in SHARED_COMPLEMENTS])
def test_a_shared_or_omitted_complement_keeps_support(evidence, claim):
    assert check_support(claim, [evidence]), check_support(claim, [evidence])
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_a_reordered_list_of_clauses_proves_no_crossing():
    source = ("When clerks sort forms, auditors check logs, managers record votes and editors "
              "approve drafts, release src/archive.py.")
    claim = ("When clerks sort forms, auditors check logs, editors approve drafts and managers "
             "record votes, release src/archive.py.")
    assert check_support(claim, [source]), check_support(claim, [source])
    source = ("Promote the release in src/deploy.py only after the gateway quiesces, the "
              "archivist notarizes the bundle, and replicas catch up.")
    claim = ("Promote the release in src/deploy.py only after the archivist notarizes the "
             "bundle, replicas catch up, and the gateway quiesces.")
    assert check_support(claim, [source]), check_support(claim, [source])


def test_a_moved_date_stays_a_time_defect():
    source = "The driver visited the warehouse on Monday and visited the factory on Thursday " \
             "in src/route.py."
    verdict = check_support("The driver visited the factory on Monday in src/route.py.", [source])
    assert not verdict and verdict.reason == "condition", verdict


def test_the_cli_never_delivers_a_moved_recipient(tmp_path):
    typed = "Mail the letter to the bank and the form to the office in src/mail.py."
    crossed = "Mail the letter to the office in src/mail.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "crossed", typed, crossed)
    assert not any(crossed in body for body in bodies), bodies


DELIVERED = [
    ("Load the dishwasher in src/home.py. Empty the trash in src/home.py.",
     "Empty the dishwasher in src/home.py."),
    ("Delete src/old.py and keep src/current.py.", "Keep src/old.py."),
]


@pytest.mark.parametrize(("typed", "crossed"), DELIVERED, ids=[c[1] for c in DELIVERED])
def test_the_cli_delivers_the_typed_command_and_never_its_crossed_rewrite(tmp_path, typed,
                                                                          crossed):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    accepted, bodies = _deliver(tmp_path / "crossed", typed, crossed)
    assert not any(crossed in body for body in bodies), bodies


def test_cited_action_reading_stays_bounded():
    sentences = " ".join(f"Archive the ledger{n} in src/books.py." for n in range(60))
    evidence = Evidence(sentences + " Delete the drafts in src/books.py.")
    start = time.perf_counter()
    assert not check_support("Delete the ledger7 in src/books.py.", [evidence])
    assert check_support("Archive the ledger7 in src/books.py.", [evidence])
    assert time.perf_counter() - start < 5.0
