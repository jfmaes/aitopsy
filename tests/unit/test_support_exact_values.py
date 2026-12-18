"""Exact values, ordinals and outcome words in the claim-support check.

Synthetic, independent wording. Every evidence sentence is paired with restatements an
honest worker writes (another unit, spacing or spelling of the same value) and with
restatements that change one value: a precise quantity off by one unit of its last digit,
seconds turned into hours, a release number shortened, an ordinal or an outcome word
swapped. The first must keep their support, the second must lose it with a stable reason.
"""

from __future__ import annotations

import time
from fractions import Fraction

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import quantities as qty
from aitopsy.policy.support import Evidence, check_support, verbatim_assertion
from aitopsy.policy.support_lex import analyse, hard_literals, instructs, literal_matches


def _ev(text: str, author: str = "human_typed") -> Evidence:
    return Evidence(text, author=author)


def _cut(context: str, quote: str) -> Evidence:
    return Evidence(quote, context=context, offset=context.index(quote), author="human_typed")


# (evidence, [accepted restatements], [(altered restatement, reason)])
VALUES = [
    ("Cap the snapshot buffer in src/store.py at 16 GiB.",
     ["Cap the snapshot buffer in src/store.py at 17179869184 bytes.",
      "Cap the snapshot buffer in src/store.py at 16384 MiB."],
     [("Cap the snapshot buffer in src/store.py at 17179869185 bytes.", "literal"),
      ("Cap the snapshot buffer in src/store.py at 16 GB.", "literal")]),
    ("Set the probe deadline in src/probe.py to 0.2500000001 seconds.",
     ["Set the probe deadline in src/probe.py to 250.0000001 ms."],
     [("Set the probe deadline in src/probe.py to 250 ms.", "literal"),
      ("Set the probe deadline in src/probe.py to 0.25 seconds.", "literal")]),
    ("Use a 5 ns tick in src/clock.py.",
     ["Use a 0.005 microsecond tick in src/clock.py."],
     [("Use a 6 ns tick in src/clock.py.", "literal"),
      ("Use a 4 ns tick in src/clock.py.", "literal")]),
    ("Use a 45 s grace period in src/drain.py.",
     ["Use a 45 second grace period in src/drain.py.", "Use a 45s grace period in src/drain.py.",
      "Use a 45000 ms grace period in src/drain.py."],
     [("Use a 45 h grace period in src/drain.py.", "literal"),
      ("Use a 45 min grace period in src/drain.py.", "literal"),
      ("Use a 45 grace period in src/drain.py.", "literal")]),
    ("Keep the audit trail in src/audit.py for 21 d.",
     ["Keep the audit trail in src/audit.py for 21 days.",
      "Keep the audit trail in src/audit.py for 3 weeks."],
     [("Keep the audit trail in src/audit.py for 21 h.", "literal")]),
    ("Apply a clock skew of -1.5 s in src/clock.py.",
     ["Apply a clock skew of -1.5 seconds in src/clock.py.",
      "Apply a clock skew of -1500 ms in src/clock.py."],
     [("Apply a clock skew of 1.5 seconds in src/clock.py.", "literal")]),
    ("Set the learning rate in src/train.py to 3e-4.",
     ["Set the learning rate in src/train.py to 0.0003.",
      "Set the learning rate in src/train.py to 3E-4."],
     [("Set the learning rate in src/train.py to 3e-5.", "literal"),
      ("Set the learning rate in src/train.py to 0.003.", "literal")]),
    ("Batch 12,500 rows per insert in src/load.py.",
     ["Batch 12500 rows per insert in src/load.py."],
     [("Batch 12,050 rows per insert in src/load.py.", "literal"),
      ("Batch 12.500 rows per insert in src/load.py.", "literal")]),
    ("Bump the schema in src/schema.py to 1.20 before the import.",
     ["Bump the schema in src/schema.py to 1.20 before the import."],
     [("Bump the schema in src/schema.py to 1.2 before the import.", "literal")]),
    ("Pin the client in src/deps.py to release 2.10.0.",
     ["Pin the client in src/deps.py to release v2.10.0."],
     [("Pin the client in src/deps.py to release 2.1.0.", "literal")]),
    ("Throttle uploads in src/upload.py to 4 Gbps.",
     ["Throttle uploads in src/upload.py to 4000 Mbps."],
     [("Throttle uploads in src/upload.py to 4 MB/s.", "literal")]),
    ("Retain the nightly snapshots in src/snap.py for a month.",
     ["Retain the nightly snapshots in src/snap.py for 1 month.",
      "Retain the nightly snapshots in src/snap.py for one month."],
     [("Retain the nightly snapshots in src/snap.py for a week.", "literal"),
      ("Retain the nightly snapshots in src/snap.py for 2 months.", "literal")]),
    ("Retain the nightly snapshots in src/snap.py for a year.",
     ["Retain the nightly snapshots in src/snap.py for 12 months."],
     [("Retain the nightly snapshots in src/snap.py for 365 days.", "literal")]),
    ("Rotate the signing key in src/keys.py once a week.",
     ["Rotate the signing key in src/keys.py once per week."],
     [("Rotate the signing key in src/keys.py once a day.", "literal"),
      ("Rotate the signing key in src/keys.py once per month.", "literal")]),
    ("Hold the deploy lock in src/lock.py for an hour.",
     ["Hold the deploy lock in src/lock.py for 60 minutes.",
      "Hold the deploy lock in src/lock.py for one hour."],
     [("Hold the deploy lock in src/lock.py for two hours.", "literal")]),
    ("Pause the crawler in src/crawl.py for half an hour.",
     ["Pause the crawler in src/crawl.py for half an hour."],
     [("Pause the crawler in src/crawl.py for an hour.", "literal")]),
    ("Promote the build to the third ring in src/ring.py.",
     ["Promote the build to the 3rd ring in src/ring.py."],
     [("Promote the build to the second ring in src/ring.py.", "literal"),
      ("Promote the build to the first ring in src/ring.py.", "literal")]),
    ("Start a second worker in src/pool.py for the backfill.",
     ["Start a 2nd worker in src/pool.py for the backfill."],
     [("Start a third worker in src/pool.py for the backfill.", "literal")]),
    ("Wait a second before polling src/poll.py again.",
     ["Wait 1 s before polling src/poll.py again.",
      "Wait one second before polling src/poll.py again."],
     [("Wait 2 s before polling src/poll.py again.", "literal")]),
    ("Use the second retry budget for imports in src/retry.py.",
     ["Use the second retry budget for imports in src/retry.py."],
     [("Use the first retry budget for imports in src/retry.py.", "literal")]),
    ("Keep the 4 failing snapshot tests in tests/test_snap.py quarantined.",
     ["Keep the four failing snapshot tests in tests/test_snap.py quarantined."],
     [("Keep the 4 passing snapshot tests in tests/test_snap.py quarantined.",
       "outcome_conflict")]),
    ("Use 12 passing parser fixtures from tests/fixtures.json for the smoke run.",
     ["Use 12 parser fixtures that pass from tests/fixtures.json for the smoke run."],
     [("Use 12 failing parser fixtures from tests/fixtures.json for the smoke run.",
       "outcome_conflict")]),
    ("If the canary in deploy/canary.sh fails, stop the rollout.",
     ["Stop the rollout if the canary in deploy/canary.sh fails."],
     [("If the canary in deploy/canary.sh passes, stop the rollout.", "outcome_conflict")]),
]


@pytest.mark.parametrize(("evidence", "accepted", "altered"), VALUES,
                         ids=[row[0][:40] for row in VALUES])
def test_equivalent_values_keep_support_and_changed_values_lose_it(
        evidence: str, accepted: list[str], altered: list[tuple[str, str]]) -> None:
    ev = _ev(evidence)
    assert check_support(evidence, [ev]), evidence
    plain = analyse(evidence)
    assert verbatim_assertion(evidence, [ev]) is not (plain.question or plain.hedged
                                                      or plain.conditional)
    for text in accepted:
        verdict = check_support(text, [ev])
        assert verdict, (text, verdict.describe())
    for text, reason in altered:
        verdict = check_support(text, [ev])
        assert not verdict and verdict.reason == reason, (text, verdict.describe())
        assert not verbatim_assertion(text, [ev])


def test_an_equivalent_paraphrase_is_supported_but_never_verbatim() -> None:
    """Tier grading: a converted unit is a supported paraphrase (secondary), not exact."""
    ev = _ev("Use a 45 s grace period in src/drain.py.")
    assert verbatim_assertion("Use a 45 s grace period in src/drain.py.", [ev])
    paraphrase = "Use a 45000 ms grace period in src/drain.py."
    assert check_support(paraphrase, [ev])
    assert not verbatim_assertion(paraphrase, [ev])
    assert not verbatim_assertion("Use a 45 h grace period in src/drain.py.", [ev])


def test_values_cited_inside_a_longer_turn_compare_the_same_way() -> None:
    context = ("We tried several values last week. Set the drain timeout in src/drain.py to "
               "45 s for staging. That one held up under load.")
    ev = _cut(context, "Set the drain timeout in src/drain.py to 45 s for staging")
    assert check_support("Set the drain timeout in src/drain.py to 45000 ms for staging.", [ev])
    bad = check_support("Set the drain timeout in src/drain.py to 45 h for staging.", [ev])
    assert not bad and bad.reason == "literal"
    withdrawn = ("Set the drain timeout in src/drain.py to 45 s for staging. That value was "
                 "wrong.")
    ev = _cut(withdrawn, "Set the drain timeout in src/drain.py to 45 s for staging")
    verdict = check_support("Set the drain timeout in src/drain.py to 45 seconds for staging.",
                            [ev])
    assert not verdict and verdict.reason == "retracted"


def test_values_stay_bound_to_their_own_subject() -> None:
    ev = _ev("In src/io.py use a 5 s timeout for reads and a 30 s timeout for writes.")
    assert check_support("In src/io.py use a 5000 ms timeout for reads.", [ev])
    swapped = check_support("In src/io.py use a 30 s timeout for reads.", [ev])
    assert not swapped and swapped.reason in ("subject", "value_binding")
    ev = _ev("In src/q.py use the first queue for imports and the second queue for exports.")
    assert check_support("In src/q.py use the first queue for imports.", [ev])
    swapped = check_support("In src/q.py use the second queue for imports.", [ev])
    assert not swapped and swapped.reason in ("subject", "value_binding")


def test_ordinal_adverbs_and_prose_with_isolated_letters_are_not_values() -> None:
    ev = _ev("Run the schema check in src/schema.py before the import.")
    assert check_support("Run the schema check in src/schema.py first, before the import.", [ev])
    ev = _ev("The flaky test in src/flaky.py failed after the upgrade.")
    assert check_support("The flaky test in src/flaky.py first failed after the upgrade.", [ev])
    for prose in ("Use option b for the retry policy in src/retry.py.",
                  "Store 3 b-tree indexes in src/index.py for lookups.",
                  "Keep plan B for the failover in src/fail.py with 2 h of slack.",
                  "Set FIRST mode in src/mode.py for the importer.",
                  "I second that proposal for src/plan.py."):
        assert check_support(prose, [_ev(prose)]), prose
    assert check_support("Keep plan B for the failover in src/fail.py with 2 hours of slack.",
                         [_ev("Keep plan B for the failover in src/fail.py with 2 h of slack.")])
    letters = [lit.kind for lit in hard_literals("Use option 3 b and grade 4 g in src/x.py")]
    assert letters.count("quantity") == 0
    assert [lit.kind for lit in hard_literals("Wait 3 s, then 4 h, then 5 d.")] == [
        "quantity", "quantity", "quantity"]
    assert not [lit for lit in hard_literals("Wait 3 S then 4 H.") if lit.kind == "quantity"]


def test_a_testing_instruction_is_not_a_reported_result() -> None:
    use = _ev("Use 4 failing snapshot tests in tests/test_snap.py as fixtures.")
    verdict = check_support("4 snapshot tests in tests/test_snap.py failed.", [use])
    assert not verdict and verdict.reason == "outcome"
    make = _ev("Make the snapshot tests in tests/test_snap.py pass.")
    assert check_support("Make the snapshot tests in tests/test_snap.py pass.", [make])
    verdict = check_support("The snapshot tests in tests/test_snap.py passed.", [make])
    assert not verdict and verdict.reason == "outcome"
    # Reports that open like an instruction keep their reading.
    assert check_support("The snapshot test in tests/test_snap.py failed on Linux.",
                         [_ev("Test failed on Linux for tests/test_snap.py.")])
    assert check_support("2 snapshot tests in tests/test_snap.py failed.",
                         [_ev("Only 2 snapshot tests in tests/test_snap.py failed.")])
    assert check_support("3 tests failed in tests/test_snap.py.",
                         [_ev("Run 12 passed, 3 failed in tests/test_snap.py.")])
    assert instructs(analyse("Make the snapshot tests pass."))
    assert not instructs(analyse("Make failed with exit code 2."))


def test_reversed_outcomes_in_questions_and_hedges_lose_support() -> None:
    ev = _ev("Should we quarantine the 4 failing snapshot tests in tests/test_snap.py?")
    ok = "Should we quarantine the four failing snapshot tests in tests/test_snap.py?"
    assert check_support(ok, [ev], allow_question=True)
    bad = check_support("Should we quarantine the 4 passing snapshot tests in "
                        "tests/test_snap.py?", [ev], allow_question=True)
    assert not bad and bad.reason == "outcome_conflict"


# -- Map validation -----------------------------------------------------------------------
def _map(turns: list[tuple[str, str]], claim: str, quote: str, anchors: list[str]):
    view = _view(turns)
    disp = _disposition(view, [_cand("knowledge_doc", claim, quote, anchors)])
    sub = {"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]}
    return view, validate_submission(sub, [view], pack_id=PACK, prune_invalid=True)


@pytest.mark.parametrize(("claim", "kept"), [
    ("Set the drain timeout in src/drain.py to 45000 ms for staging", True),
    ("Set the drain timeout in src/drain.py to 45 s for staging", True),
    ("Set the drain timeout in src/drain.py to 45 h for staging", False),
    ("Set the drain timeout in src/drain.py to 46 s for staging", False),
])
def test_map_keeps_converted_units_and_prunes_changed_ones(claim: str, kept: bool) -> None:
    text = "Set the drain timeout in src/drain.py to 45 s for staging after the outage."
    view, result = _map([("human_typed", text)], claim, text, ["src/drain.py"])
    assert bool(result.decisions[view.unit_id].candidates) is kept, result.violations


@pytest.mark.parametrize(("claim", "kept"), [
    ("Promote the canary build to the third ring in src/ring.py", True),
    ("Promote the canary build to the first ring in src/ring.py", False),
    ("Keep the 4 failing snapshot tests in tests/test_snap.py quarantined", False),
])
def test_map_prunes_invented_ordinals_and_reversed_outcomes(claim: str, kept: bool) -> None:
    text = ("Promote the canary build to the third ring in src/ring.py and keep the 4 passing "
            "snapshot tests in tests/test_snap.py quarantined.")
    view, result = _map([("human_typed", text)], claim, text, ["src/ring.py"])
    assert bool(result.decisions[view.unit_id].candidates) is kept, result.violations


# -- the shared exact reader ----------------------------------------------------------------
def test_decimals_are_exact_and_bounded() -> None:
    assert qty.decimal("40.00") == (4, 1)
    assert qty.decimal("4,294,967,296") == (4294967296, 0)
    assert qty.decimal("0.1000000001") == (1000000001, -10)
    assert qty.decimal("1", "e-5") == (1, -5)
    assert qty.decimal("0") == (0, 0)
    assert qty.decimal("1,23") is None and qty.decimal("1.2.3") is None
    assert qty.decimal("9" * (qty.MAX_DIGITS + 1)) is None
    assert qty.decimal("1", "e" + str(qty.MAX_EXPONENT + 1)) is None
    assert qty.exact("8", None, qty.UNITS["gib"][1]) == Fraction(8 * 2 ** 30)
    assert qty.text(Fraction(3, 10)) == "0.3" and qty.text(Fraction(-16, 5)) == "-3.2"
    assert qty.text(Fraction(1, 3)) == "1/3"
    assert qty.plain("3", "e-4") == "0.0003" and qty.plain("1", "e400") == "1e400"


def test_calendar_units_never_equal_a_count_of_days() -> None:
    year = next(lit for lit in hard_literals("for 1 year") if lit.kind == "quantity")
    months = next(lit for lit in hard_literals("for 12 months") if lit.kind == "quantity")
    days = next(lit for lit in hard_literals("for 365 days") if lit.kind == "quantity")
    assert literal_matches(year, months) and not literal_matches(year, days)


def test_long_numbers_and_huge_exponents_cost_linear_time_and_never_crash() -> None:
    digits = "7" * 6000
    text = f"Set the ledger cap in src/ledger.py to {digits} bytes."
    started = time.perf_counter()
    lits = hard_literals(text)
    assert check_support(text, [_ev(text)])
    changed = text.replace(digits, digits[:-1] + "8")
    assert not check_support(changed, [_ev(text)])
    sixty = f"Use 1{'0' * 59} bytes in src/a.py."
    assert check_support(sixty, [_ev(sixty)])
    assert not check_support(sixty.replace(" bytes", "1 bytes"), [_ev(sixty)])
    for exp in ("e9999", "e400", "E-400"):
        claim = f"Set the scale in src/a.py to 1{exp} seconds."
        assert check_support(claim, [_ev(claim)])
    assert not check_support("Set the scale in src/a.py to 1e401 seconds.",
                             [_ev("Set the scale in src/a.py to 1e400 seconds.")])
    assert time.perf_counter() - started < 5.0
    assert any(lit.kind == "quantity" for lit in lits)
