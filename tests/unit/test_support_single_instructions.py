"""A single instruction with a bare plural object keeps the event it waits for (plan item 144).

"Deliver packages after signing the register" is not "Deliver packages": a gerund event
with its own object ("signing the register", "loading trucks") is as material as an
event with its own subject. An instruction whose verb the lexicon does not know ("Mail
letters ...", "Ring bells ...") is read as one when the sentence confirms it: a polite
opener, or an event named by a gerund without a subject (its actor is the one
addressed). A statement about a subject and its verb ("Traffic spikes after ..."), a
past or third-person account and a bare gerund without an object ("after packing")
keep their ordinary shortenings. Every session, state directory, config and sink is
synthetic and under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_support_field_pairs import _deliver

from aitopsy.policy.support import check_support

P = "in src/orders.py."
DELIVER = f"Deliver packages after signing the register {P}"
MAIL = f"Mail letters after signing the register {P}"
POLITE = f"Please mail letters after the director approves {P}"

DROPPED = [
    (DELIVER, f"Deliver packages {P}"),
    (f"Deliver packages before locking the depot {P}", f"Deliver packages {P}"),
    (MAIL, f"Mail letters {P}"),
    (f"Ring bells before opening the gates {P}", f"Ring bells {P}"),
    (f"Label crates before loading trucks {P}", f"Label crates {P}"),
    (f"Turn off pumps after closing the valve {P}", f"Turn off pumps {P}"),
    (POLITE, f"Mail letters {P}"),
    (f"Please book tickets after payment clears {P}", f"Book tickets {P}"),
    (MAIL, f"Please mail letters {P}"),
]

# Reports, past and third-person accounts, a bare gerund: their shortenings stay.
CONTROLS = [
    (f"Traffic spikes after the deploy finishes {P}", f"Traffic spikes {P}"),
    (f"We delivered packages after signing the register {P}", f"We delivered packages {P}"),
    (f"We mailed letters after the director approved {P}", f"We mailed letters {P}"),
    (f"The courier delivers packages after signing the register {P}",
     f"The courier delivers packages {P}"),
    (f"Order parts after packing {P}", f"Order parts {P}"),
    (f"Mail letters after packing {P}", f"Mail letters {P}"),
]


@pytest.mark.parametrize(("quote", "claim"), DROPPED)
def test_a_single_instruction_never_drops_its_event(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim


@pytest.mark.parametrize(("quote", "claim"), CONTROLS)
def test_reports_and_incidental_times_keep_their_shortenings(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in DROPPED + CONTROLS}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_another_gerund_object_is_not_the_cited_event() -> None:
    assert not check_support(f"Deliver packages after signing the form {P}", [DELIVER])


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
@pytest.mark.parametrize(("quote", "claim"), [
    (DELIVER, f"Deliver packages {P}"),
    (MAIL, f"Mail letters {P}"),
    (POLITE, f"Mail letters {P}"),
])
def test_cli_refuses_a_dropped_event(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (DELIVER, DELIVER),
    (MAIL, MAIL),
    (f"Traffic spikes after the deploy finishes {P}", f"Traffic spikes {P}"),
    (f"We delivered packages after signing the register {P}", f"We delivered packages {P}"),
])
def test_cli_delivers_faithful_rules_and_reports(tmp_path: Path, quote: str,
                                                 claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]


# -- an opening base form and a bare plural object, the event with its own subject ----------
# "Mail letters after the director approves" is an instruction even though the lexicon
# does not know "mail" as a verb; "Latency drops after ..." is a measurement changing.
APPROVES = f"Mail letters after the director approves {P}"

UNCONFIRMED = [
    (APPROVES, f"Mail letters {P}"),
    (f"Ring bells once the parade starts {P}", f"Ring bells {P}"),
    (f"Book tickets after payment clears {P}", f"Book tickets {P}"),
    (f"Label crates before the carrier arrives {P}", f"Label crates {P}"),
    (f"Water plants after the gardener leaves {P}", f"Water plants {P}"),
    (f"Shelve books after the librarian returns {P}", f"Shelve books {P}"),
    (f"1. Mail letters after the director approves {P}", f"Mail letters {P}"),
    (f"Please ring bells once the parade starts {P}", f"Ring bells {P}"),
]

MEASURES = [
    (f"Latency drops after the cache warms {P}", f"Latency drops {P}"),
    (f"Memory climbs after the import starts {P}", f"Memory climbs {P}"),
    (f"Revenue grows after the campaign launches {P}", f"Revenue grows {P}"),
    (f"Snow falls before the sun rises {P}", f"Snow falls {P}"),
    (f"Traffic spikes after the deploy finishes {P}", f"Traffic spikes {P}"),
    (f"Bells rang once the parade started {P}", f"Bells rang {P}"),
    (f"We booked tickets after payment cleared {P}", f"We booked tickets {P}"),
    (f"The clerk labels crates before the carrier arrives {P}",
     f"The clerk labels crates {P}"),
    (APPROVES, APPROVES),
]


@pytest.mark.parametrize(("quote", "claim"), UNCONFIRMED)
def test_an_unlisted_verb_with_a_plural_object_keeps_its_event(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim


@pytest.mark.parametrize(("quote", "claim"), MEASURES)
def test_measurements_and_accounts_keep_their_shortenings(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


def test_cli_refuses_an_unlisted_instruction_without_its_event(tmp_path: Path) -> None:
    assert _deliver(tmp_path, APPROVES, f"Mail letters {P}") == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (APPROVES, APPROVES),
    (f"Latency drops after the cache warms {P}", f"Latency drops {P}"),
])
def test_cli_delivers_the_instruction_and_a_measurement(tmp_path: Path, quote: str,
                                                        claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]


# -- an event whose verb the tokenizer reads as a stop word (plan item 147) ------------------
# "after the sun sets", "after inspectors run the checks": a stop-grammar verb that agrees
# with its subject in person and number is the event's verb all the same.
SUN = f"Water plants after the sun sets {P}"
INSPECTORS = f"Store receipts after inspectors run the checks {P}"

STOP_EVENTS = [
    (SUN, f"Water plants {P}"),
    (f"Pack boxes after the train goes by {P}", f"Pack boxes {P}"),
    (f"Label samples once the manager makes a decision {P}", f"Label samples {P}"),
    (f"Mail receipts after the report runs {P}", f"Mail receipts {P}"),
    (f"Notify customers after engineers try the new tool {P}", f"Notify customers {P}"),
    (f"Reserve tickets once the office gets approval {P}", f"Reserve tickets {P}"),
    (INSPECTORS, f"Store receipts {P}"),
    (f"Lock doors after guests use the showers {P}", f"Lock doors {P}"),
    (f"Call the porter once the rooms get warm {P}", f"Call the porter {P}"),
    (f"Please water plants after the sun sets {P}", f"Water plants {P}"),
]

# Past and third-person accounts, a noun phrase ("the test run", "the run"), a subject
# that the stop verb does not agree with, and a measurement: their shortenings stay.
STOP_CONTROLS = [
    (f"We watered plants after the sun set {P}", f"We watered plants {P}"),
    (f"The gardener waters plants after the sun sets {P}", f"The gardener waters plants {P}"),
    (f"We stored receipts after inspectors ran the checks {P}", f"We stored receipts {P}"),
    (f"Pack boxes after the test run {P}", f"Pack boxes {P}"),
    (f"Pack boxes after the run {P}", f"Pack boxes {P}"),
    (f"Store receipts after the dry run {P}", f"Store receipts {P}"),
    (f"Lock doors after the guest use {P}", f"Lock doors {P}"),
    (f"Traffic spikes after the job runs {P}", f"Traffic spikes {P}"),
]


@pytest.mark.parametrize(("quote", "claim"), STOP_EVENTS)
def test_a_stop_verb_still_names_the_event(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim


@pytest.mark.parametrize(("quote", "claim"), STOP_CONTROLS)
def test_stop_verb_reports_and_noun_phrases_keep_their_shortenings(quote: str,
                                                                    claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in STOP_EVENTS + STOP_CONTROLS}))
def test_the_exact_stop_verb_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


@pytest.mark.parametrize(("quote", "claim"), [
    (SUN, f"Water plants {P}"),
    (INSPECTORS, f"Store receipts {P}"),
])
def test_cli_refuses_an_event_dropped_with_its_stop_verb(tmp_path: Path, quote: str,
                                                         claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (SUN, SUN),
    (INSPECTORS, INSPECTORS),
    (f"We watered plants after the sun set {P}", f"We watered plants {P}"),
    (f"Pack boxes after the test run {P}", f"Pack boxes {P}"),
])
def test_cli_delivers_stop_verb_events_and_their_controls(tmp_path: Path, quote: str,
                                                          claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
