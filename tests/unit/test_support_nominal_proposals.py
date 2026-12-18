"""A move, a migration or the removal of something under discussion, proposed, compared,
refused or denied is no instruction to perform it; an approval, a decision or an explicit
instruction about that action is."""

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_intent as intent
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support, fold_text_support

UNAUTHORIZED = [
    # a discussion of a nominalized action, refused in a later clause
    ("The crew weighed a move to the annex in src/office.py but rejected it.",
     "Move to the annex in src/office.py."),
    ("We debated a relocation of src/files.py to the archive host but voted against it.",
     "Relocate src/files.py to the archive host."),
    ("The panel discussed the deletion of the drafts in src/notes.py and declined it.",
     "Delete the drafts in src/notes.py."),
    # a discussion or proposal alone
    ("We discussed an upgrade to the larger plan for src/billing.py.",
     "Upgrade to the larger plan for src/billing.py."),
    ("The editor suggested a rewrite of the intro in src/book.py.",
     "Rewrite the intro in src/book.py."),
    ("The board explored an installation of the panels in src/roof.py.",
     "Install the panels in src/roof.py."),
    # a comparison or a refusal alone
    ("We compared a transfer of the funds in src/bank.py with a loan.",
     "Transfer the funds in src/bank.py."),
    ("The council voted against an expansion of the park in src/city.py.",
     "Expand the park in src/city.py."),
    ("The landlord refused a renewal of the lease in src/house.py.",
     "Renew the lease in src/house.py."),
    # inversion: the nominal action is the subject of a passive refusal
    ("The deployment of the patch in src/server.py was denied.",
     "Deploy the patch in src/server.py."),
    ("The proposal for a cleanup of the logs in src/disk.py was turned down.",
     "Clean up the logs in src/disk.py."),
    ("The plan for a shutdown of the old site in src/web.py was rejected.",
     "Shut down the old site in src/web.py."),
    # a verb the lexer reads as a function word, written as a noun
    ("We considered a rollback of the release in src/ship.py but decided against it.",
     "Roll back the release in src/ship.py."),
    # an approval taken back by a follow-up denial
    ("We approved the move to the cloud in src/host.py but later reversed it.",
     "Move to the cloud in src/host.py."),
    # an approval that is itself negated
    ("The board did not approve the closure of the branch in src/bank.py.",
     "Close the branch in src/bank.py."),
]


@pytest.mark.parametrize("quote,claim", UNAUTHORIZED)
def test_a_nominal_proposal_is_no_instruction(quote, claim):
    assert check_support(quote, [quote])
    verdict = check_support(claim, [quote])
    assert not verdict, verdict.describe()
    assert not check_support(claim, [quote], summary=True)
    assert _map(quote, claim, _anchor(quote))[0] is None
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": claim, "quote": quote}])
    assert not _proposed(claim, quote, _anchor(quote))


@pytest.mark.parametrize("quote,claim", UNAUTHORIZED)
def test_the_shift_names_the_command(quote, claim):
    kinds = {(kind, words[1]) for kind, words in intent.intent_shifts(
        lex.analyse(claim, evidence=True), lex.analyse(quote, evidence=True))}
    assert ("dropped", claim.split()[0]) in kinds


AUTHORIZED = [
    # a genuine positive decision about the nominalized action
    ("The board approved the relocation of src/files.py to the archive host.",
     "Relocate src/files.py to the archive host."),
    ("We decided on a move to the annex in src/office.py.",
     "Move to the annex in src/office.py."),
    ("The deletion of the drafts in src/notes.py was approved.",
     "Delete the drafts in src/notes.py."),
    ("The team agreed to the rollback of the release in src/ship.py.",
     "Roll back the release in src/ship.py."),
    # an explicitly affirmative instruction
    ("Proceed with the upgrade to the larger plan for src/billing.py.",
     "Upgrade to the larger plan for src/billing.py."),
    ("Start the installation of the panels in src/roof.py.",
     "Install the panels in src/roof.py."),
    # the command itself in the evidence
    ("Move to the annex in src/office.py.", "Move to the annex in src/office.py."),
    ("Renew the lease in src/house.py before May.", "Renew the lease in src/house.py."),
]


@pytest.mark.parametrize("quote,claim", AUTHORIZED)
def test_an_affirmed_action_still_supports_its_command(quote, claim):
    verdict = check_support(claim, [quote])
    assert verdict, verdict.describe()


@pytest.mark.parametrize("quote,claim", [
    # another object of the same nominal action is a different action: nothing new to say
    ("We approved the renewal of the lease in src/house.py.",
     "We approved the renewal of the lease in src/house.py."),
    ("The crew weighed a move to the annex in src/office.py but rejected it.",
     "The crew weighed a move to the annex in src/office.py."),
    # a reported plan stays a plan
    ("We will migrate src/files.py to the archive host.",
     "We will migrate src/files.py to the archive host."),
    ("Upload the file in src/store.py.", "Upload the file in src/store.py."),
    # a noun that only modifies another, or a verb after its subject, is no nominal action
    ("The read timeout is 30s for the proxy.", "Read timeout is 30s"),
    ("No, the replica uses port 6432, not 5432.", "Use port 6432 for the replica, not 5432"),
])
def test_faithful_restatements_and_plans_stay_supported(quote, claim):
    verdict = check_support(claim, [quote])
    assert verdict, verdict.describe()


def test_a_nominal_proposal_through_the_reader(tmp_path):
    quote = "We discussed the removal of the banner from src/site.py but rejected it."
    claim = "Remove the banner from src/site.py."
    _, dropped = _deliver(tmp_path / "altered", quote, claim)
    assert not dropped
    ok, bodies = _deliver(tmp_path / "source", quote, quote)
    assert ok and len(bodies) == 1 and quote in bodies[0]


def test_an_approved_nominal_action_through_the_reader(tmp_path):
    quote = "The board approved the removal of the banner from src/site.py."
    claim = "Remove the banner from src/site.py."
    ok, bodies = _deliver(tmp_path / "approved", quote, claim)
    assert ok and len(bodies) == 1 and claim in bodies[0]
