"""An instruction with a bare plural object keeps its own trigger (plan item 140).

"Order parts after the quote arrives and book movers after the lease starts" holds two
rules: "parts" is the object of "order", not the verb of a subject "order". Neither
action takes the other's prerequisite, and neither is restated without its own. Polite
openers ("Please ..."), verbs the tokenizer reads as stop words ("Run the linter", "Back
up the ledger"), gerund events ("before migrating") and "until" read the same. A
statement about a subject and its verb ("Traffic spikes after ...", "Customer orders
ship after ..."), one shared prerequisite, a list of conditions and a past report keep
their ordinary shortenings. Every session, state directory, config and sink is synthetic
and under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_support_field_pairs import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support
from aitopsy.policy.support_main_clause import trigger_joins

P = "in src/orders.py."
PARTS = f"Order parts after the quote arrives and book movers after the lease starts {P}"
POLITE = f"Please ship parcels after approval and file claims after payment {P}"
PAIRED = f"Stamp invoices when accounts close and print labels when stock arrives {P}"
SETUP = f"Set up the cluster before migrating and email Ravi before deploying {P}"
BACKUP = f"Back up the ledger before upgrading and alert Ana before restarting {P}"
UNTIL = f"Wait until docking and phone the harbor after unloading {P}"
SINGLE = f"Order parts after the quote arrives {P}"
GERUNDS = f"Label crates after packing and load trucks after weighing {P}"
REPEATED = f"Order parts after the estimate and order tools after the samples arrive {P}"
GAPPED = f"Email receipts when the card clears and warnings when the card declines {P}"

SWAPS = [
    (PARTS, f"Order parts after the lease starts {P}"),
    (PARTS, f"Book movers after the quote arrives {P}"),
    (POLITE, f"Please file claims after approval {P}"),
    (POLITE, f"Ship parcels after payment {P}"),
    (PAIRED, f"Print labels when accounts close {P}"),
    (PAIRED, f"Stamp invoices when stock arrives {P}"),
    (SETUP, f"Email Ravi before migrating {P}"),
    (SETUP, f"Set up the cluster before deploying {P}"),
    (BACKUP, f"Alert Ana before upgrading {P}"),
    (UNTIL, f"Phone the harbor after docking {P}"),
    (SINGLE, f"Order parts {P}"),
    (GERUNDS, f"Load trucks after packing {P}"),
    (GERUNDS, f"Label crates after weighing {P}"),
    (REPEATED, f"Order tools after the estimate {P}"),
    (REPEATED, f"Order parts after the samples arrive {P}"),
    (GAPPED, f"Email receipts when the card declines {P}"),
    (GAPPED, f"Email warnings when the card clears {P}"),
]

KEPT = [
    (PARTS, f"Order parts after the quote arrives {P}"),
    (PARTS, f"Book movers after the lease starts {P}"),
    (POLITE, f"Please file claims after payment {P}"),
    (POLITE, f"Please ship parcels after approval {P}"),
    (PAIRED, f"Print labels when stock arrives {P}"),
    (PAIRED, f"Stamp invoices when accounts close {P}"),
    (SETUP, f"Set up the cluster before migrating {P}"),
    (SETUP, f"Email Ravi before deploying {P}"),
    (BACKUP, f"Back up the ledger before upgrading {P}"),
    (BACKUP, f"Alert Ana before restarting {P}"),
    (UNTIL, f"Phone the harbor after unloading {P}"),
    (SINGLE, SINGLE),
    (GERUNDS, f"Load trucks after weighing {P}"),
    (GERUNDS, f"Label crates after packing {P}"),
    (REPEATED, f"Order parts after the estimate {P}"),
    (REPEATED, f"Order tools after the samples arrive {P}"),
    (GAPPED, f"Email receipts when the card clears {P}"),
    (GAPPED, f"Email warnings when the card declines {P}"),
]

# Statements, one shared prerequisite, a list of conditions, a past report: unchanged.
CONTROLS = [
    (f"Traffic spikes after the deploy finishes {P}", f"Traffic spikes {P}"),
    (f"Traffic spikes after the deploy finishes and latency drops after the cache warms {P}",
     f"Latency drops after the cache warms {P}"),
    (f"Customer orders ship after payment and refunds post after review {P}",
     f"Customer orders ship after payment {P}"),
    (f"Order parts and book movers after the lease starts {P}",
     f"Book movers after the lease starts {P}"),
    (f"Order parts and book movers after the lease starts {P}",
     f"Order parts after the lease starts {P}"),
    (f"Order parts after the quote arrives and the lease starts {P}",
     f"Order parts after the quote arrives and the lease starts {P}"),
    (f"We ordered parts after the quote arrived {P}", f"We ordered parts {P}"),
    (f"Pay the vendor after approval and refund the client after review {P}",
     f"Refund the client after review {P}"),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_an_action_never_takes_another_trigger_or_drops_its_own(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT + CONTROLS)
def test_each_rule_and_ordinary_statements_stay_supported(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT + CONTROLS}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


@pytest.mark.parametrize(("text", "joins"), [
    # Two actions, each with its own trigger: the "and" between them opens a rule.
    (f"Prepare invoices after receiving and pay suppliers after checking {P}", 1),
    (f"Draft memos after meeting and stamp parcels after weighing {P}", 1),
    (f"Mail letters when accounts settle and print badges when registration closes {P}", 1),
    (f"Send invoices when the bank approves and reminders when the charge fails {P}", 1),
    # Statements, one shared prerequisite, a list of conditions.
    (f"Traffic spikes after the deploy and latency drops after the restart {P}", 0),
    (f"Order parts and book movers after the lease starts {P}", 0),
    (f"Order parts after the quote arrives and the lease starts {P}", 0),
])
def test_the_join_between_two_rules_is_shared_with_the_condition_check(
        text: str, joins: int) -> None:
    assert len(trigger_joins(lex.analyse(text, evidence=True))) == joins


def test_two_independent_sentences_keep_their_own_triggers() -> None:
    quote = f"Order parts after the quote arrives. Book movers after the lease starts {P}"
    assert check_support(f"Book movers after the lease starts {P}", [quote])
    assert not check_support(f"Book movers after the quote arrives {P}", [quote])


def test_reading_a_long_joined_rule_is_bounded() -> None:
    quote = " and ".join(f"order parts{i} after review{i}" for i in range(200)) + f" {P}"
    quote = quote[0].upper() + quote[1:]
    assert check_support(f"Order parts3 after review3 {P}", [quote]) is not None


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
@pytest.mark.parametrize(("quote", "claim"), [
    (PARTS, f"Order parts after the lease starts {P}"),
    (POLITE, f"Please file claims after approval {P}"),
    (SETUP, f"Email Ravi before migrating {P}"),
    (SINGLE, f"Order parts {P}"),
    (GERUNDS, f"Load trucks after packing {P}"),
    (REPEATED, f"Order tools after the estimate {P}"),
    (GAPPED, f"Email receipts when the card declines {P}"),
])
def test_cli_refuses_a_borrowed_or_dropped_trigger(tmp_path: Path, quote: str,
                                                   claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (POLITE, f"Please file claims after payment {P}"),
    (PAIRED, f"Print labels when stock arrives {P}"),
    (SETUP, f"Set up the cluster before migrating {P}"),
    (f"Traffic spikes after the deploy finishes {P}", f"Traffic spikes {P}"),
    (GAPPED, f"Email receipts when the card clears {P}"),
])
def test_cli_delivers_each_rule_and_controls(tmp_path: Path, quote: str, claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
