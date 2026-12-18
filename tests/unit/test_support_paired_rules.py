"""A trigger or time phrase keeps its own consequence when two cited rules stand together.

"When the auditor signs src/gate.py, promote the node. When the auditor locks the vault,
halt the worker." never supports "When the auditor signs src/gate.py, halt the worker":
every word is cited, but the action belongs to the other rule. Synthetic text only.
"""

from __future__ import annotations

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy.support import check_support

SIGN = "When the auditor signs src/gate.py, promote the node."
LOCK = "When the auditor locks the vault, halt the worker."
BACKUP = "When the nightly backup finishes in src/gate.py, rotate the archive."
DISK = "If disk space drops, purge the database."
DEPLOY = "After every normal deploy in src/gate.py, warm the cache."
REVOKE = "During emergency revocation, delete the keys."
ACTORS = ("After every normal deploy in src/gate.py, the operator warms the cache. "
          "During emergency revocation, the admin deletes the keys.")
TRAILING = ("The operator warms the cache after every normal deploy in src/gate.py. "
            "The admin deletes the keys during emergency revocation.")


def _layouts(first: str, second: str) -> list[list[str]]:
    """One span in both orders and two separate spans."""
    return [[f"{first} {second}"], [f"{second} {first}"], [first, second]]


@pytest.mark.parametrize("evidence", _layouts(SIGN, LOCK))
@pytest.mark.parametrize("claim", [
    "When the auditor signs src/gate.py, halt the worker.",
    "Halt the worker when the auditor signs src/gate.py.",
    "Once the auditor signs src/gate.py, halt the worker.",
    "The worker is halted when the auditor signs src/gate.py.",
    "When the auditor signs src/gate.py, the operator halts the worker.",
    "When the auditor signs src/gate.py, the auditor halts the worker.",
    "When the auditor signs src/gate.py, promote the node and halt the worker.",
    "Promote the node when the auditor locks src/gate.py.",
])
def test_a_trigger_never_takes_the_consequence_of_another_rule(
        evidence: list[str], claim: str) -> None:
    assert not check_support(claim, evidence)


@pytest.mark.parametrize("evidence", _layouts(SIGN, LOCK))
@pytest.mark.parametrize("claim", [
    SIGN,
    f"{SIGN} {LOCK}",
    "Promote the node when the auditor signs src/gate.py.",
    "Once the auditor signs src/gate.py, promote the node.",
    "When the auditor signs src/gate.py, promote it.",
    "The node is promoted when the auditor signs src/gate.py.",
    "When the auditor signs src/gate.py, the node is promoted.",
])
def test_the_rule_itself_and_its_paraphrases_stay_supported(
        evidence: list[str], claim: str) -> None:
    assert check_support(claim, evidence), check_support(claim, evidence).describe()


@pytest.mark.parametrize("evidence", _layouts(BACKUP, DISK))
def test_a_condition_with_a_different_trigger_word(evidence: list[str]) -> None:
    assert check_support(BACKUP, evidence)
    assert check_support(
        "Rotate the archive when the nightly backup finishes in src/gate.py.", evidence)
    assert not check_support(
        "When the nightly backup finishes in src/gate.py, purge the database.", evidence)
    assert not check_support(
        "Purge the database when the nightly backup finishes in src/gate.py.", evidence)


@pytest.mark.parametrize("evidence", _layouts(DEPLOY, REVOKE))
def test_a_time_phrase_keeps_its_own_action(evidence: list[str]) -> None:
    assert check_support(DEPLOY, evidence)
    assert check_support("Warm the cache after every normal deploy in src/gate.py.", evidence)
    assert check_support("After each normal deploy in src/gate.py, warm the cache.", evidence)
    assert not check_support("After every normal deploy in src/gate.py, delete the keys.",
                             evidence)
    assert not check_support("Delete the keys after every normal deploy in src/gate.py.",
                             evidence)


@pytest.mark.parametrize("evidence", [[ACTORS], [TRAILING]])
def test_different_actors_and_a_condition_that_closes_the_sentence(evidence: list[str]) -> None:
    assert check_support(
        "After every normal deploy in src/gate.py, the operator warms the cache.", evidence)
    assert check_support(
        "The operator warms the cache after every normal deploy in src/gate.py.", evidence)
    assert not check_support(
        "The admin deletes the keys after every normal deploy in src/gate.py.", evidence)
    assert not check_support(
        "After every normal deploy in src/gate.py, the admin deletes the keys.", evidence)


def test_two_statement_sentences_each_with_its_own_rule() -> None:
    evidence = [f"{DEPLOY} {REVOKE}"]
    assert check_support(f"{DEPLOY} {REVOKE}", evidence)
    assert check_support("Warm the cache after every normal deploy in src/gate.py. "
                         "Delete the keys during emergency revocation.", evidence)
    assert not check_support("Delete the keys after every normal deploy in src/gate.py. "
                             "Warm the cache during emergency revocation.", evidence)


def test_equivalent_actions_and_shortened_consequences() -> None:
    rules = ["When the auditor signs src/gate.py, stop the worker. "
             "When the vault locks, halt the queue."]
    # "halt" is cited by the other rule, yet names the same action as "stop".
    assert check_support("When the auditor signs src/gate.py, halt the worker.", rules)
    assert not check_support("When the auditor signs src/gate.py, halt the queue.", rules)
    joined = ["When the auditor signs src/gate.py, delete the stale keys and rotate the vault."]
    assert check_support("When the auditor signs src/gate.py, rotate the vault.", joined)
    assert check_support("When the auditor signs src/gate.py, remove the stale keys.", joined)


def test_two_rules_with_the_same_trigger_may_be_joined() -> None:
    rules = ["When the auditor signs src/gate.py, promote the node. "
             "When the auditor signs src/gate.py, notify the clerk."]
    assert check_support(
        "When the auditor signs src/gate.py, promote the node and notify the clerk.", rules)


def test_an_object_named_by_an_earlier_cited_sentence() -> None:
    rules = ["The primary node stores the ledger. "
             "When the auditor signs src/gate.py, promote it."]
    assert check_support("When the auditor signs src/gate.py, promote the primary node.", rules)


@pytest.mark.parametrize("claim,ok", [
    (SIGN, True),
    ("Promote the node when the auditor signs src/gate.py.", True),
    ("When the auditor signs src/gate.py, halt the worker.", False),
])
def test_map_validation_keeps_only_the_rule_the_quote_states(claim: str, ok: bool) -> None:
    quote = f"{SIGN} {LOCK}"
    view = _view([("human_typed", quote)])
    disp = _disposition(view, [{**_cand("knowledge_doc", claim, quote, ["src/gate.py"]),
                                "quote_turn": 0}])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    assert result.ok is ok, result.violations
