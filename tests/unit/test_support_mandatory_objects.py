"""Mandatory objects and repeated actions keep every member and every count.

A requirement ("requires", "needs"), an obligation over a shared action ("must validate A
and B") or "both" in a rule makes each object of the list mandatory: a restatement that
keeps the requirement and one member but leaves out another drops a requirement. A
trailing place ("in src/x.py") or prepositional scope ("for the account") belongs to the
whole list, so it never proves the last member on its own. An instruction opening with a
verb written as a function word ("Try", "Use") still counts its repetitions. Complete
reorderings, independent observations, negated lists and reports keep their support.
Synthetic cases only.
"""

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_force as force
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

# (cited, a restatement leaving out one mandatory object)
DROPPED_MEMBER = [
    ("The import requires the data file and the schema in src/input.py.",
     "The import requires the data file in src/input.py."),
    ("The release needs a signature and a timestamp in src/time.py.",
     "The release needs a timestamp in src/time.py."),
    ("The importer must validate the filename and the checksum in src/index.py.",
     "The importer must validate the filename in src/index.py."),
    ("Use both the primary key and the tenant ID in src/id.py.",
     "Use the primary key in src/id.py."),
    ("Require the approver name and contact address in src/approval.py.",
     "Require the approver name in src/approval.py."),
    ("The transfer requires approval and a signature for the account in src/fund.py.",
     "The transfer requires approval for the account in src/fund.py."),
    # new shapes: another inflection, another modal phrase, a first member dropped
    ("The upload in src/store.py needs a token and the bucket name.",
     "The upload in src/store.py needs the bucket name."),
    ("Operators must sign the ledger and the delivery receipt for each pallet in "
     "src/shop.py.",
     "Operators must sign the ledger for each pallet in src/shop.py."),
    ("Keep both the audit log and the staging key in src/keys.py.",
     "Keep the staging key in src/keys.py."),
    ("Requests to src/gate.py require a session cookie, a CSRF token and the client "
     "certificate from the vault.",
     "Requests to src/gate.py require a session cookie and a CSRF token from the vault."),
]

# (cited, a restatement leaving out a repetition count)
DROPPED_COUNT = [
    ("Try the file transfer twice before logging a missing receipt in src/ship.py.",
     "Try the file transfer before logging a missing receipt in src/ship.py."),
    ("Try the file transfer twice in src/download.py.",
     "Try the file transfer in src/download.py."),
    ("Use the spare printer three times in src/print.py.",
     "Use the spare printer in src/print.py."),
    ("Try the record upload twice after midnight in src/sync.py.",
     "Try the record upload after midnight in src/sync.py."),
]

# (cited, a faithful restatement)
KEPT = [
    # complete reorderings and moved places keep every member and count
    ("The import requires the data file and the schema in src/input.py.",
     "The import requires the schema and the data file in src/input.py."),
    ("The release needs a signature and a timestamp in src/time.py.",
     "In src/time.py, the release needs a timestamp and a signature."),
    ("The importer must validate the filename and the checksum in src/index.py.",
     "The importer must validate the checksum and the filename in src/index.py."),
    ("Use both the primary key and the tenant ID in src/id.py.",
     "In src/id.py, use both the tenant ID and the primary key."),
    ("Try the file transfer twice in src/download.py.",
     "In src/download.py, try the file transfer twice."),
    ("Try the file transfer twice in src/download.py.",
     "Try the file transfer 2 times in src/download.py."),
    # two independent observations: a report may select one
    ("The importer validated the filename and the checksum in src/index.py.",
     "The importer validated the filename in src/index.py."),
    ("Both the parser and the writer failed in src/run.py.",
     "The parser failed in src/run.py."),
    # a clause of its own after the requirement is no member
    ("The import requires the data file, and the schema lists the fields in "
     "src/input.py.",
     "The import requires the data file in src/input.py."),
    # a negated list may be shortened ("neither")
    ("The importer must not log the filename and the checksum in src/index.py.",
     "The importer must not log the filename in src/index.py."),
    # an optional detail of one member may go; the member stays
    ("The import requires the data file from the nightly export and the schema in "
     "src/input.py.",
     "The import requires the data file and the schema in src/input.py."),
    # a trailing command is a second instruction, not an object
    ("The worker must rotate the key in src/keys.py and notify the lead.",
     "The worker must rotate the key in src/keys.py."),
    # a report's count may go; "Then" opens no instruction
    ("Then the file transfer ran twice in src/download.py.",
     "Then the file transfer ran in src/download.py."),
    # "needs" as a noun opens no requirement
    ("The needs of the billing team and the support desk are listed in src/plan.py.",
     "The needs of the billing team are listed in src/plan.py."),
]


def _choice_drop(stated: str, cited: str) -> bool:
    found = force.shifts(lex.analyse(stated), lex.analyse(cited))
    return any(s.kind == "dropped" and s.family == "choice" for s in found)


def _count_drop(stated: str, cited: str) -> bool:
    found = force.shifts(lex.analyse(stated), lex.analyse(cited))
    return any(s.kind == "dropped" and s.family == "quantifier" for s in found)


@pytest.mark.parametrize(("cited", "stated"), DROPPED_MEMBER)
def test_a_dropped_mandatory_object_is_not_supported(cited, stated):
    assert check_support(cited, [cited])
    assert not check_support(stated, [cited]), stated
    assert _choice_drop(stated, cited), stated


@pytest.mark.parametrize(("cited", "stated"), DROPPED_COUNT)
def test_a_dropped_repetition_is_not_supported(cited, stated):
    assert check_support(cited, [cited])
    assert not check_support(stated, [cited]), stated
    assert _count_drop(stated, cited), stated


@pytest.mark.parametrize(("cited", "stated"), KEPT)
def test_a_faithful_restatement_is_kept(cited, stated):
    assert check_support(stated, [cited]), stated
    assert not _choice_drop(stated, cited), stated
    assert not _count_drop(stated, cited), stated


def test_the_trailing_place_does_not_prove_the_last_member():
    cited = lex.analyse("The import requires the data file and the schema in src/input.py.")
    ((opener, members),) = force._required_lists(cited)
    assert opener == "requires"
    assert [m.words for m in members] == ["the data file", "the schema"]


def test_cli_journey_keeps_every_mandatory_object(tmp_path):
    source = "The import requires the data file and the schema in src/input.py."
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = "The import requires the schema and the data file in src/input.py."
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    dropped = "The import requires the data file in src/input.py."
    accepted, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies and not any(dropped in b for b in bodies)


def test_cli_journey_keeps_the_repetition_count(tmp_path):
    source = "Try the file transfer twice in src/download.py."
    accepted, bodies = _deliver(tmp_path / "exact", source, source)
    assert accepted and len(bodies) == 1 and source in bodies[0]
    faithful = "In src/download.py, try the file transfer twice."
    accepted, bodies = _deliver(tmp_path / "faithful", source, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0]
    dropped = "Try the file transfer in src/download.py."
    _, bodies = _deliver(tmp_path / "dropped", source, dropped)
    assert not bodies
