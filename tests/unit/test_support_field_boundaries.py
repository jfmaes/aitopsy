"""Field boundaries across separators, compact fields, stopword labels and tables (plan 139).

"Budget: $800 | Paid: $200" never supports "Budget: $200": a value stays with its own
label whether the fields are joined by ``|``, a tab, a bullet, a spaced dash or slash,
written compactly (``Owner:Elle``), labelled with ordinary words ("Used", "In use") or
pasted as a two-cell table row. Delimiters inside a literal, path, URL, time, quotation
or ordinary sentence keep their meaning, and a field's quote offsets cover only its own
text. Every session, state directory, config and sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_support_field_pairs import _deliver

from aitopsy.policy import support_fields as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

PIPE = "Budget: $800 | Paid: $200 in src/ledger.py."
THREE = "Reserved: 100 | Sold: 40 | Remaining: 60 in src/ledger.py."
COMPACT = "Owner:Elle. Reviewer:Max in src/ledger.py."
DISK = "Limit: 40 GB. Used: 25 GB in src/disk.py."
IN_USE = "Available: 70 GB. In use: 60 GB in src/disk.py."
TABLE = "| Owner | Rosa |\n| Reviewer | Sam in src/ledger.py |"
LEADS = "The lead for support is Ivy and the lead for payroll is Leo in src/ledger.py."
SHORT = "A: $20. B: $30 in src/ledger.py."
GATES = "Gate A: 10:00 | Gate B: 21:00 in src/ledger.py."

SWAPS = [
    (PIPE, "Budget: $200 in src/ledger.py."),
    (PIPE, "Paid: $800 in src/ledger.py."),
    ("Owner: Rosa | Reviewer: Sam in src/ledger.py.", "Owner: Sam in src/ledger.py."),
    (THREE, "Reserved: 60 in src/ledger.py."),
    ("Plan: $30 | Deposit: $15 | Tax: $3 in src/ledger.py.", "Tax: $30 in src/ledger.py."),
    ("Budget: $800 — Paid: $200 in src/ledger.py.", "Budget: $200 in src/ledger.py."),
    ("Budget: $800 - Paid: $200 in src/ledger.py.", "Budget: $200 in src/ledger.py."),
    (COMPACT, "Owner: Max in src/ledger.py."),
    (COMPACT, "Owner:Max in src/ledger.py."),
    ("Budget: $900\tPaid: $400 in src/ledger.py.", "Budget: $400 in src/ledger.py."),
    ("Charged: $30 • Received: $18 in src/ledger.py.", "Charged: $18 in src/ledger.py."),
    ("Owner: Pedro / Reviewer: Vince in src/ledger.py.", "Owner: Vince in src/ledger.py."),
    ("PRICE: $35 | FEE: $4 in src/ledger.py.", "PRICE: $4 in src/ledger.py."),
    ("Opening: Monday | Cutoff: Thursday in src/ledger.py.",
     "Opening: Thursday in src/ledger.py."),
    (DISK, "Used: 40 GB in src/disk.py."),
    (DISK, "Limit: 25 GB in src/disk.py."),
    (IN_USE, "In use: 70 GB in src/disk.py."),
    ("Use: 6 hours. Plan: 8 hours in src/disk.py.", "Use: 8 hours in src/disk.py."),
    ("Used: 25 GB | Limit: 40 GB in src/disk.py.", "Used: 40 GB in src/disk.py."),
    (TABLE, "Owner: Sam in src/ledger.py."),
    ("Primary host: alpha.internal | Backup host: beta.internal in src/ledger.py.",
     "Primary host: beta.internal in src/ledger.py."),
    ("**Owner:** Kim | **Reviewer:** Terry in src/ledger.py.", "Owner: Terry in src/ledger.py."),
    ("**Owner**: Kim | **Reviewer**: Terry in src/ledger.py.", "Owner: Terry in src/ledger.py."),
    (LEADS, "The lead for support is Leo in src/ledger.py."),
    (LEADS, "The lead for payroll is Ivy in src/ledger.py."),
    # Colon fields are independent of case; a one-letter label is a label, not an article.
    ("limit: 40 GB. used: 25 GB in src/disk.py.", "used: 40 GB in src/disk.py."),
    ("limit: 40 GB | used: 25 GB in src/disk.py.", "used: 40 GB in src/disk.py."),
    ("Limit: 40 GB | Used: 25 GB in src/disk.py.", "used: 40 GB in src/disk.py."),
    (SHORT, "A: $30 in src/ledger.py."),
    (GATES, "Gate B: 10:00 in src/ledger.py."),
]

KEPT = [
    (PIPE, "Budget: $800 in src/ledger.py."),
    (PIPE, "Paid: $200 in src/ledger.py."),
    (THREE, "Remaining: 60 in src/ledger.py."),
    (COMPACT, "Owner: Elle in src/ledger.py."),
    (COMPACT, "Reviewer: Max in src/ledger.py."),
    ("Budget: $900\tPaid: $400 in src/ledger.py.", "Budget: $900 in src/ledger.py."),
    ("Owner: Pedro / Reviewer: Vince in src/ledger.py.", "Owner: Pedro in src/ledger.py."),
    ("PRICE: $35 | FEE: $4 in src/ledger.py.", "PRICE: $35 in src/ledger.py."),
    (DISK, "Used: 25 GB in src/disk.py."),
    (DISK, "Limit: 40 GB in src/disk.py."),
    (IN_USE, "In use: 60 GB in src/disk.py."),
    ("Use: 6 hours. Plan: 8 hours in src/disk.py.", "Use: 6 hours in src/disk.py."),
    (TABLE, "Owner: Rosa in src/ledger.py."),
    ("**Owner:** Kim | **Reviewer:** Terry in src/ledger.py.", "Owner: Kim in src/ledger.py."),
    (LEADS, "The lead for payroll is Leo in src/ledger.py."),
    (LEADS, "The lead for support is Ivy in src/ledger.py."),
    ("limit: 40 GB | used: 25 GB in src/disk.py.", "used: 25 GB in src/disk.py."),
    (SHORT, "B: $30 in src/ledger.py."),
    # Another qualifier is another field: the shared head word never stands for it.
    ("The lead for support is Ivy in src/ledger.py.", "The lead is Ivy in src/ledger.py."),
    # Delimiters inside literals, paths, URLs, times and sentences keep their meaning.
    ("Docs: https://example.test:8080/a|b. Owner: Ana in src/ledger.py.",
     "Owner: Ana in src/ledger.py."),
    ("Owner: Ana / Ravi in src/ledger.py.", "Owner: Ravi in src/ledger.py."),
    ("Mode: read/write. Owner: Ana in src/ledger.py.", "Mode: read/write in src/ledger.py."),
    ("The build passed - Ana checked it in src/ledger.py.", "Ana checked it in src/ledger.py."),
]


@pytest.mark.parametrize(("quote", "claim"), SWAPS)
def test_a_value_stays_with_its_label_across_separators(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert not verdict, claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_faithful_field_is_kept(quote: str, claim: str) -> None:
    assert check_support(claim, [quote]).supported, check_support(claim, [quote]).describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in SWAPS + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_the_swap_is_reported_as_a_value_binding() -> None:
    assert check_support("Budget: $200 in src/ledger.py.", [PIPE]).reason == "value_binding"
    assert check_support("Used: 40 GB in src/disk.py.", [DISK]).reason == "value_binding"


def _fields(text: str) -> list[tuple[str, list[str], str]]:
    (sent,) = lex.sentences(text, evidence=True)
    return [(f.label_text, [a.word for a in f.value], sent.text[f.start:f.end])
            for f in sf.fields(sent)]


def test_field_values_and_quote_offsets_end_at_the_separator() -> None:
    assert _fields("Opening: Monday | Cutoff: Thursday in src/ledger.py.") == [
        ("Opening", ["monday"], "Opening: Monday"),
        ("Cutoff", ["thursday"], "Cutoff: Thursday in src/ledger.py"),
    ]
    assert _fields("Budget: $900\tPaid: $400 in src/ledger.py.")[0] == (
        "Budget", ["$900"], "Budget: $900")
    assert _fields("In use: 60 GB in src/disk.py.") == [
        ("In use", ["60 gb"], "In use: 60 GB in src/disk.py")]
    assert _fields("| Owner | Rosa |") == [("Owner", ["rosa"], "Owner | Rosa")]
    # A time keeps its colon; the field ends at the table separator.
    assert _fields("Window: 10:30 | Owner: Ana in src/ledger.py.")[0] == (
        "Window", ["10:30"], "Window: 10:30")
    assert _fields("Owner:Elle, Reviewer:Max in src/ledger.py.")[0] == (
        "Owner", ["elle"], "Owner:Elle")
    assert _fields("**Owner:** Kim | **Reviewer:** Terry in src/ledger.py.")[0] == (
        "Owner", ["kim"], "Owner:** Kim")
    assert [f[:2] for f in _fields(GATES)] == [("Gate A", ["10:00"]), ("Gate B", ["21:00"])]
    assert _fields("A: $20.") == [("A", ["$20"], "A: $20")]
    assert _fields("The owner: Ana.")[0][:2] == ("owner", ["ana"])
    assert [f[:2] for f in _fields(LEADS)] == [
        ("lead for support", ["ivy"]), ("lead for payroll", ["leo"])]


@pytest.mark.parametrize("text", [
    "Meet at 10:30 in room four.",
    "See https://example.test:8080/a|b for details.",
    'The "Owner: Ana" header is kept in src/ledger.py.',
    "Mix the ratio 3:1 here.",
    "Use read/write mode for src/a/b.py.",
    "ns:pod:name stays put.",
    "The build passed - all checks ran.",
])
def test_delimiters_inside_literals_and_sentences_open_no_field(text: str) -> None:
    assert _fields(text) == []


def test_field_reading_is_bounded_on_hostile_separators() -> None:
    quote = " | ".join(f"Label{i}:v{i}" for i in range(400)) + " in src/ledger.py."
    assert check_support("Label3: v3 in src/ledger.py.", [quote]) is not None
    assert len(sf.fields(lex.analyse(quote, evidence=True))) <= 24


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
def _orders(text: str) -> str:  # the shared journey anchors its candidate on src/orders.py
    return text.replace("src/ledger.py", "src/orders.py").replace("src/disk.py", "src/orders.py")


@pytest.mark.parametrize(("quote", "claim"), [
    (PIPE, "Budget: $200 in src/ledger.py."),
    (COMPACT, "Owner: Max in src/ledger.py."),
    (DISK, "Used: 40 GB in src/disk.py."),
    ("**Owner:** Kim | **Reviewer:** Terry in src/ledger.py.", "Owner: Terry in src/ledger.py."),
    (LEADS, "The lead for support is Leo in src/ledger.py."),
])
def test_cli_refuses_a_value_moved_across_a_separator(tmp_path: Path, quote: str,
                                                      claim: str) -> None:
    assert _deliver(tmp_path, _orders(quote), _orders(claim)) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (PIPE, "Budget: $800 in src/ledger.py.", "chat_extract"),
    (DISK, "Used: 25 GB in src/disk.py.", "human_verified"),  # a whole cited sentence
])
def test_cli_delivers_a_faithful_field(tmp_path: Path, quote: str, claim: str,
                                       authority: str) -> None:
    quote, claim = _orders(quote), _orders(claim)
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]
