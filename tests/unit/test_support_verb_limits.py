"""The action and the time when it stopped both belong to the cited claim."""

import pytest

from aitopsy.policy.support import check_support


@pytest.mark.parametrize(("subject", "was", "now", "objects"), [
    ("The sender", "is no longer keeping", "never deletes", "the invoices"),
    ("The sender", "no longer uploads", "never uploads", "the invoices"),
    ("The sender", "is no longer keeping", "isn't deleting", "the receipts"),
    ("The exporters", "no longer store", "don't encrypt", "the orders"),
    ("The team", "no longer uploads", "hasn't uploaded", "the invoices"),
    ("The team", "has never retained", "no longer retains", "the earlier copies"),
    ("The team", "is no longer retaining", "does not purge", "the invoice history"),
    ("The editors", "no longer archive", "never discard", "the receipts"),
    ("The clerks", "no longer store", "never store", "the tax reports"),
    ("The assistant", "is no longer keeping", "is not keeping", "the archived data"),
    ("The workers", "are no longer deleting", "never keep", "the files"),
    ("The scanner", "is no longer encrypting", "never uploads", "the custom orders"),
    ("The courier", "is reconciling", "balances", "the invoice files"),
    ("The office manager", "is shredding", "photocopies", "the receipts"),
    ("The desk clerks", "are itemizing", "misplace", "the expenses"),
    ("The scheduler", "has postponed", "accelerated", "the review"),
    ("The scanner", "is itemizing", "is shredding", "the damaged orders"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_changed_action_or_cessation(subject: str, was: str, now: str, objects: str,
                                     reverse: bool) -> None:
    quote = f"{subject} {was} {objects} in src/cache.py."
    claim = f"{subject} {now} {objects} in src/cache.py."
    if reverse:
        quote, claim = claim, quote
    assert check_support(quote, [quote]).supported
    assert not check_support(claim, [quote]).supported


@pytest.mark.parametrize(("source", "change"), [
    ("Exporter is keeping invoices.", "Exporter deletes invoices."),
    ("Workers are deleting records.", "Workers keep records."),
    ("Importer retained documents.", "Importer is purging documents."),
])
def test_short_explicit_reversal(source: str, change: str) -> None:
    assert not check_support(change, [source]).supported
    assert not check_support(source, [change]).supported


@pytest.mark.parametrize(("source", "claim"), [
    ("The exporter no longer retains the copies in src/cache.py.",
     "The exporter no longer keeps the copies in src/cache.py."),
    ("The sender never retains the order history in src/cache.py.",
     "The sender never keeps the order history in src/cache.py."),
    ("The agent is reconciling the expenses in src/cache.py.",
     "The agent reconciles the expenses in src/cache.py."),
    ("The agents are itemizing the credit slips in src/cache.py.",
     "The agents itemize the credit slips in src/cache.py."),
    ("The meeting lasts no longer than 30 minutes.",
     "The meeting lasts no longer than 30 minutes."),
    ("The weekly report is available to the auditors.",
     "The weekly report is available to the auditors."),
    ("The library has tools for shipping orders.",
     "The library has tools for shipping orders."),
])
def test_compatible_wording(source: str, claim: str) -> None:
    assert check_support(claim, [source]).supported


@pytest.mark.parametrize(("source", "change"), [
    ("Exporters are archiving invoices.", "Exporters discard invoices."),
    ("Workers are validating records.", "Workers purge records."),
    ("Billing has validated invoices.", "Billing deletes invoices."),
    ("Gateways encrypt payloads.", "Gateways have uploaded payloads."),
    ("Clerks validated receipts.", "Clerks are sending receipts."),
    ("Couriers are already processing payments.", "Couriers cancel payments."),
    ("Billing is reviewing purchases.", "Billing accepts purchases."),
    ("Staff are shipping packages.", "Staff discard packages."),
    ("Editors have archived records.", "Editors publish records."),
    ("Clerks are itemizing invoices.", "Clerks shred invoices."),
    ("Exporters archive invoices.", "Exporters discard invoices."),
    ("Billing validates invoices.", "Billing deletes invoices."),
    ("Workers are keeping records.", "Workers upload records."),
    ("Exporters have stored invoices.", "Exporters send invoices."),
    ("Exporters are encrypting payloads.", "Exporters uploaded payloads."),
    ("Operators already filtered messages.", "Operators send messages."),
])
def test_short_predicates_need_the_same_action(source: str, change: str) -> None:
    for quote, claim in ((source, change), (change, source)):
        assert check_support(quote, [quote]).supported
        assert not check_support(claim, [quote]).supported


@pytest.mark.parametrize(("source", "claim"), [
    ("Workers are keeping records.", "Workers retain records."),
    ("Exporters have stored invoices.", "Exporters have saved invoices."),
    ("We are archiving invoices.", "We archive invoices."),
    ("The records are missing.", "The records are missing."),
])
def test_short_compatible_predicates(source: str, claim: str) -> None:
    assert check_support(claim, [source]).supported
