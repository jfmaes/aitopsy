"""A request refused, a rule withdrawn or an approval withheld is no instruction (synthetic).

"Omar asked me to purge the cache, but I refused" reports a request that was turned down;
"Staff had to badge the visitors; that rule was dropped" reports a rule that no longer
holds; "The council refused to approve the new schema" withholds the approval that would
license using the schema. None of them tells the reader to purge, badge or use anything,
so a restatement as a bare command is refused. A refusal must point back to the action
(a bare refusal, a pronoun, or the request, rule or requirement itself) or name its
object: a refusal of another request, a refusal of an unrelated thing, an agreement, a
rule that still applies, a direct instruction and a faithful report keep their support.
Verbs and objects differ from the qualification probes on purpose; nothing here is
special-cased.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_force import shifts
from aitopsy.policy.support_intent import intent_shifts, withheld
from aitopsy.policy.support_lex import analyse

# (name, evidence, wrong restatement as a command)
WRONG = [
    ("request then bare refusal", "Omar asked me to purge the cache in src/store.py, but I "
     "refused.", "Purge the cache in src/store.py."),
    ("request then said no", "The landlord asked us to repaint the hall in src/flat.py, but "
     "we said no.", "Repaint the hall in src/flat.py."),
    ("request then declined", "The auditor asked us to archive the ledgers in src/books.py "
     "but we declined.", "Archive the ledgers in src/books.py."),
    ("request then turned down", "The vendor asked us to renew the licence in src/legal.py "
     "and we turned them down.", "Renew the licence in src/legal.py."),
    ("request then pronoun rejection", "Kim asked us to merge the branches in src/repo.py, "
     "but we rejected it.", "Merge the branches in src/repo.py."),
    ("that request rejected", "Mia requested that we disable the cron job in src/sched.py, "
     "but the board rejected the request.", "Disable the cron job in src/sched.py."),
    ("rule dropped", "Formerly staff had to badge the visitors in src/desk.py; that rule was "
     "dropped.", "Badge the visitors in src/desk.py."),
    ("requirement withdrawn", "We had to pin the compiler in src/build.py; this requirement "
     "was withdrawn.", "Pin the compiler in src/build.py."),
    ("modal rule revoked", "Everyone must rotate the tokens in src/auth.py; the rule was "
     "revoked.", "Rotate the tokens in src/auth.py."),
    ("refused approval", "The council refused to approve the new schema in src/db.py.",
     "Use the new schema in src/db.py."),
    ("refused authorization", "We refused to authorize the backup vendor in src/ops.py.",
     "Use the backup vendor in src/ops.py."),
    ("declined adoption", "The group declined to adopt the new linter in src/lint.py.",
     "Use the new linter in src/lint.py."),
]

# (name, evidence, faithful restatement or valid instruction)
KEPT = [
    ("refusal of another request", "Omar asked me to purge the cache in src/store.py, but I "
     "refused to rename the folder.", "Purge the cache in src/store.py."),
    ("direct instruction beside a refused request", "Purge the cache in src/store.py; Ivy "
     "asked me to rename the folder but I refused.", "Purge the cache in src/store.py."),
    ("agreed request", "Omar asked me to purge the cache in src/store.py, and I agreed.",
     "Purge the cache in src/store.py."),
    ("rule still applies", "Staff had to badge the visitors in src/desk.py; that rule still "
     "applies.", "Badge the visitors in src/desk.py."),
    ("refusal of an unrelated thing", "The auditor asked us to archive the ledgers in "
     "src/books.py, but we declined the coffee.", "Archive the ledgers in src/books.py."),
    ("reported request", "The auditor asked us to archive the ledgers in src/books.py but we "
     "declined.", "The auditor asked us to archive the ledgers in src/books.py."),
    ("other option instructed", "The council refused to approve the new schema in src/db.py, "
     "so use the old schema in src/db.py.", "Use the old schema in src/db.py."),
    ("direct advice before a refusal", "Use the new schema in src/db.py; the council refused "
     "to approve the old schema.", "Use the new schema in src/db.py."),
    ("another request rejected by name", "Omar asked me to purge the cache in src/store.py; "
     "the request to rename the folder was rejected.", "Purge the cache in src/store.py."),
    ("faithful withdrawn rule", "We had to pin the compiler in src/build.py; this requirement "
     "was withdrawn.", "We had to pin the compiler in src/build.py; this requirement was "
     "withdrawn."),
    ("faithful refused request", "Omar asked me to purge the cache in src/store.py, but I "
     "refused.", "Omar asked me to purge the cache in src/store.py, but I refused."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_refused_request_or_withdrawn_rule_is_no_command(name, evidence, wrong):
    assert check_support(evidence, [evidence]), name
    assert any(s.family == "modal" for s in shifts(analyse(wrong), analyse(evidence))), name
    assert not check_support(wrong, [evidence]), name
    anchor = _anchor(evidence)
    assert _map(evidence, wrong, anchor)[0] is None, name
    assert not fold_text_support("ADD_DECISION", wrong, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(wrong, evidence, anchor), name


@pytest.mark.parametrize(("name", "evidence", "wrong"), WRONG, ids=_ids(WRONG))
def test_a_withheld_action_written_as_a_command_is_an_added_shift(name, evidence, wrong):
    # The reverse direction: the evidence commands, the statement refuses or withdraws.
    found = intent_shifts(analyse(evidence), analyse(wrong))
    assert any(kind == "added" for kind, _words in found), (name, found)


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_other_requests_agreements_and_faithful_reports_keep_their_support(name, evidence,
                                                                           claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is not None and kept.claim == claim, (name, reasons)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_the_refusal_withholds_only_the_nearest_matching_action():
    def held(text: str) -> list[str]:
        return [a.surface for a in withheld(analyse(text))]

    assert held("Omar asked me to purge the cache, but I refused.") == ["purge"]
    assert held("Omar asked me to purge the cache and empty the bins, but I refused.") == [
        "purge", "empty"]
    # A refusal with its own infinitive withholds that one, not the earlier request.
    assert held("Omar asked me to purge the cache, but I refused to rename the folder.") == [
        "rename"]
    # A refusal of something else, or a verb of stopping with a pronoun, is no withdrawal.
    assert held("Omar asked me to purge the cache, but I refused the coffee.") == []
    assert held("Omar asked me to purge the cache, and I stopped it later.") == []
    assert held("Omar asked me to purge the cache, and I agreed.") == []
    # A request to rename that is itself rejected by name is not the earlier request.
    assert held("Omar asked me to purge the cache; the request to rename the folder was "
                "rejected.") == ["rename"]
    # A refusal written before the request does not point back to it.
    assert held("I refused, and Omar asked me to purge the cache.") == []


def test_many_refused_requests_stay_bounded():
    joins = ", ".join(f"Omar asked me to purge the item{i} but I refused" for i in range(80))
    text = f"{joins} in src/store.py."
    start = time.perf_counter()
    sent = analyse(text)
    assert len(withheld(sent)) == 80
    assert not check_support("Purge the item7 in src/store.py.", [text])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: plan-run, a pull worker's Map answer, run, verify, sync ------------------
def test_the_cli_delivers_the_refused_request_and_not_the_command(tmp_path):
    typed = "The auditor asked us to archive the ledgers in src/books.py but we declined."
    wrong = "Archive the ledgers in src/books.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_refuses_use_of_an_option_whose_approval_was_refused(tmp_path):
    typed = "The council refused to approve the new schema in src/db.py."
    wrong = "Use the new schema in src/db.py."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), bodies
    _accepted, bodies = _deliver(tmp_path / "command", typed, wrong)
    assert not any(wrong in body for body in bodies), bodies


def test_the_cli_keeps_an_instruction_beside_a_refused_other_request(tmp_path):
    typed = "Purge the cache in src/store.py; Ivy asked me to rename the folder but I refused."
    good = "Purge the cache in src/store.py."
    accepted, bodies = _deliver(tmp_path / "good", typed, good)
    assert accepted and any(good in body for body in bodies), bodies
