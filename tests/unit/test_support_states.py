"""The state that governs an instruction keeps its setting and its sense.

Synthetic cases only. "Keep weekly reports in src/cache.py only when retries are enabled"
never supports "... only when retries are disabled": "disabled" is read as a negator, so the
reversed condition left no content word behind and the condition matched on "retries"
alone. The same held for set/unset, allowed/denied, included/excluded and
permitted/forbidden, fronted or trailing, after "while", "with", "because" or "states
that", with intervening adverbs and alongside another setting. Nor may the state of one
setting authorize the same state of another setting. Each altered statement is refused by
the shared check, at Map validation, in Fold and in a Fold proposal, and a submitted
rewrite is never delivered through the real CLI. Exact quotes, moved conditions and
restatements that keep each setting's state stay supported.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support, fold_text_support

KEEP = "keep weekly reports in src/cache.py"
KEPT = "Keep weekly reports in src/cache.py"

# -- a reversed or borrowed state: (name, evidence, claim) --------------------------------------
REFUSED = [
    ("trailing enabled to disabled", f"{KEPT} only when retries are enabled.",
     f"{KEPT} only when retries are disabled."),
    ("trailing disabled to enabled", f"{KEPT} only when retries are disabled.",
     f"{KEPT} only when retries are enabled."),
    ("fronted enabled to disabled", f"Only when retries are enabled, {KEEP}.",
     f"Only when retries are disabled, {KEEP}."),
    ("fronted disabled to enabled", f"Only when retries are disabled, {KEEP}.",
     f"Only when retries are enabled, {KEEP}."),
    ("moved to the front", f"{KEPT} only when retries are enabled.",
     f"Only when retries are disabled, {KEEP}."),
    ("moved to the end", f"Only when retries are disabled, {KEEP}.",
     f"{KEPT} only when retries are enabled."),
    ("set to unset", f"{KEPT} only when the flag is set.",
     f"{KEPT} only when the flag is unset."),
    ("unset to set", f"{KEPT} only when the flag is unset.",
     f"{KEPT} only when the flag is set."),
    ("allowed to denied", f"{KEPT} only when uploads are allowed.",
     f"{KEPT} only when uploads are denied."),
    ("included to excluded", f"{KEPT} only when exports are included.",
     f"{KEPT} only when exports are excluded."),
    ("permitted to forbidden", f"{KEPT} only when uploads are permitted.",
     f"{KEPT} only when uploads are forbidden."),
    ("while", f"{KEPT} while retries are enabled.", f"{KEPT} while retries are disabled."),
    ("plain when", f"{KEPT} when retries are disabled.", f"{KEPT} when retries are enabled."),
    ("postpositive with", f"{KEPT} with retries enabled.", f"{KEPT} with retries disabled."),
    ("fronted with and no comma", "With this policy enabled keep the imports in src/imp.py.",
     "Keep the imports in src/imp.py with this policy disabled."),
    ("intervening adverb", f"{KEPT} only when retries are currently enabled.",
     f"{KEPT} only when retries are currently disabled."),
    ("explanation", f"{KEPT} because retries are enabled.",
     f"{KEPT} because retries are disabled."),
    ("states that", f"The runbook states that retries are enabled, so {KEEP}.",
     f"The runbook states that retries are disabled, so {KEEP}."),
    ("both settings swapped", f"{KEPT} only when retries are enabled and caching is disabled.",
     f"{KEPT} only when retries are disabled and caching is enabled."),
    ("shared noun", "Use src/cache.py only when email alerts are enabled and text alerts "
     "are disabled.", "Use src/cache.py only when email alerts are disabled and text alerts "
     "are enabled."),
    ("shared modifier", "Use src/cache.py only when file uploads are allowed and file "
     "downloads are denied.", "Use src/cache.py only when file uploads are denied and file "
     "downloads are allowed."),
    ("identical last word", "Use src/cache.py only when local transfers are enabled and "
     "remote transfers are disabled.", "Use src/cache.py only when local transfers are "
     "disabled and remote transfers are enabled."),
    ("one conflicting state", "Use src/cache.py only when incoming requests are accepted and "
     "outgoing requests are rejected.", "Use src/cache.py only when incoming requests are "
     "rejected and outgoing requests are rejected."),
    ("one of two settings reversed",
     f"{KEPT} only when retries are enabled and caching is disabled.",
     f"{KEPT} only when retries are enabled and caching is enabled."),
    ("state borrowed by another setting", f"{KEPT} only when retries are enabled.",
     f"{KEPT} only when caching is enabled."),
    ("state borrowed from the other setting",
     f"{KEPT} only when retries are enabled and caching is disabled.",
     f"{KEPT} only when retries are disabled."),
    ("state from another clause", f"Caching is disabled, and {KEEP} only when retries are "
     "enabled.", f"{KEPT} only when retries are disabled."),
    ("accepted to rejected", "For src/cache.py, delivery is accepted but archiving is "
     "rejected.", "For src/cache.py, delivery is rejected but archiving is accepted."),
    ("remain running to stopped", f"{KEPT} when retries remain running.",
     f"{KEPT} when retries remain stopped."),
    ("active to inactive", f"{KEPT} when updates are active.",
     f"When updates are inactive, {KEEP}."),
    ("on to off", f"{KEPT} when retries are on.", f"When retries are off, {KEEP}."),
    ("pronoun subject", "It is disabled in src/cache.py for weekly reports.",
     "It is enabled in src/cache.py for weekly reports."),
    ("single worker", "The single import worker is disabled in src/cache.py for local checks.",
     "The single import worker is enabled in src/cache.py for local checks."),
    ("zero copy", "In src/cache.py the zero copy feature is enabled by default.",
     "In src/cache.py the zero copy feature is disabled by default."),
    ("quantity in object", "The service in src/cache.py accepts a single signed invoice.",
     "The service in src/cache.py rejects a single signed invoice."),
    ("count in condition", f"{KEPT} only when a single account is enabled.",
     f"{KEPT} only when a single account is disabled."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=[c[0] for c in REFUSED])
def test_a_reversed_or_borrowed_state_is_refused_everywhere(name, evidence, claim):
    anchor = _anchor(evidence)
    assert check_support(evidence, [evidence]), name  # the exact quote supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict, (name, verdict)
    kept, reasons = _map(evidence, claim, anchor)
    assert kept is None and reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(claim, evidence, anchor), name


def test_prior_claim_cannot_overrule_its_quoted_setting():
    original = f"{KEPT} only when retries are enabled."
    altered = f"{KEPT} only when retries are disabled."
    rows = [{"quote": original, "claim": altered}]
    assert not fold_text_support("ADD_DECISION", altered, rows)
    assert fold_text_support("ADD_DECISION", original, rows)
    assert fold_text_support("ADD_DECISION", original, [{"claim": original}])


# The reversal the earlier checks never saw is refused for its state, with its own reason.
STATE_REASON = frozenset({
    "trailing enabled to disabled", "trailing disabled to enabled", "fronted enabled to "
    "disabled", "fronted disabled to enabled", "moved to the front", "moved to the end",
    "set to unset", "unset to set", "allowed to denied", "included to excluded",
    "permitted to forbidden", "while", "plain when", "postpositive with",
    "intervening adverb", "explanation", "state borrowed by another setting",
})


@pytest.mark.parametrize(("name", "evidence", "claim"),
                         [c for c in REFUSED if c[0] in STATE_REASON],
                         ids=[c[0] for c in REFUSED if c[0] in STATE_REASON])
def test_the_reversed_state_carries_the_state_reason(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "state", (name, verdict)
    _kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert "support.state" in reasons, (name, reasons)


# -- the same state, moved or restated: (name, evidence, statement) -----------------------------
FAITHFUL = [
    ("moved to the front", f"{KEPT} only when retries are enabled.",
     f"Only when retries are enabled, {KEEP}."),
    ("moved to the end", f"Only when retries are disabled, {KEEP}.",
     f"{KEPT} only when retries are disabled."),
    ("set kept", f"{KEPT} only when the flag is set.", f"Only when the flag is set, {KEEP}."),
    ("unset kept", f"{KEPT} only when the flag is unset.",
     f"Only when the flag is unset, {KEEP}."),
    ("denied kept", f"{KEPT} only when uploads are denied.",
     f"Only when uploads are denied, {KEEP}."),
    ("two settings reordered", f"{KEPT} only when retries are enabled and caching is "
     "disabled.", f"{KEPT} only when caching is disabled and retries are enabled."),
    ("explanation kept", f"{KEPT} because retries are enabled.",
     f"Because retries are enabled, {KEEP}."),
    ("shorter statement", "Retries are enabled, and the exporter keeps weekly reports in "
     "src/cache.py.", "The exporter keeps weekly reports in src/cache.py."),
    ("setting instruction", "Set the limit in src/cache.py to 18 retries when the queue is "
     "empty.", "When the queue is empty, set the limit in src/cache.py to 18 retries."),
    ("enable instruction", "Enable retries in src/cache.py before the weekly export.",
     "Before the weekly export, enable retries in src/cache.py."),
    ("coordinated settings", "Enable retries and caching in src/cache.py.",
     "Enable caching and retries in src/cache.py."),
    ("assignment is no state", "In src/cache.py set the proxy timeout to 30s.",
     "Set the proxy timeout in src/cache.py to 30s."),
    ("negation in another form", "We did not ever allow guest tokens in src/auth.py.",
     "Guest tokens were never allowed in src/auth.py."),
    ("negated state restated", f"{KEPT} only when retries are not enabled.",
     f"Only when retries are not enabled, {KEEP}."),
    # a state read as a negator describes its setting; it no longer negates the action
    ("disabled condition moved", f"If retries are disabled, {KEEP}.",
     f"{KEPT} when retries are disabled."),
    ("denied condition moved", f"{KEPT} only when uploads are denied.",
     f"Only when uploads are denied, {KEEP}."),
    ("two states moved", "For src/cache.py, delivery is enabled but archiving is disabled.",
     "Delivery is enabled but archiving is disabled for src/cache.py."),
    ("with but no comma", "With this policy enabled split src/shard.py into groups.",
     "Split src/shard.py into groups with this policy enabled."),
    ("with before subject", "The worker deletes pending jobs in src/main.py with this "
     "policy enabled.", "With this policy enabled the worker deletes pending jobs in src/main.py."),
    ("two similar names", "Use src/cache.py only when email alerts are enabled and text "
     "alerts are disabled.", "Only when email alerts are enabled and text alerts are "
     "disabled, use src/cache.py."),
    ("pronoun for its setting", "The export in src/cache.py is disabled for weekly reports.",
     "It is disabled in src/cache.py for weekly reports."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_the_same_state_keeps_its_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    kept, reasons = _map(evidence, claim, _anchor(evidence))
    assert kept is not None and kept.claim == claim, (name, reasons)


@pytest.mark.parametrize("evidence", [evidence for _n, evidence, _c in REFUSED + FAITHFUL])
def test_every_exact_quote_keeps_its_support(evidence):
    assert check_support(evidence, [evidence]), evidence


# -- the reading itself -------------------------------------------------------------------------
@pytest.mark.parametrize("word", ["single", "one", "zero", "twice", "thrice"])
def test_number_words_in_a_setting_have_one_reading(word):
    text = f"The {word} verified worker in src/cache.py is still disabled."
    claim = states.readings(lex.analyse(text))
    assert claim and claim == states.readings(lex.analyse(text, evidence=True))


@pytest.mark.parametrize(("text", "expected"), [
    (f"{KEPT} only when retries are enabled.", {("enable", True, "retry")}),
    (f"{KEPT} only when retries are disabled.", {("enable", False, "retry")}),
    (f"{KEPT} only when retries are not enabled.", {("enable", False, "retry")}),
    (f"{KEPT} with retries disabled.", {("enable", False, "retry")}),
    ("With retries now enabled the clerk saves the report.", {("enable", True, "retry")}),
    ("With enabled retries the job runs.", {("enable", True, "retry")}),
    (f"{KEPT} only when the flag is unset.", {("set", False, "flag")}),
    ("Disable retries in src/cache.py.", {("enable", False, "retry")}),
    (f"{KEPT} only when retries are enabled and caching is disabled.",
     {("enable", True, "retry"), ("enable", False, "cach")}),
    (f"{KEPT} only when uploads are forbidden.", {("allow", False, "upload")}),
    (f"{KEPT} when retries are on.", {("on", True, "retry")}),
    ("Run the checks on the main branch.", set()),
    ("Set the limit in src/cache.py to 18 retries.", set()),
    ("Guests are denied access to src/cache.py.", {("allow", False, "guest")}),
    (f"{KEPT}.", set()),
])
def test_each_state_is_read_with_its_own_setting(text, expected):
    found = {(r.axis, r.positive, min(r.setting)) for r in states.readings(lex.analyse(text))}
    assert found == expected, found


def test_a_described_state_negates_nothing_but_a_state_with_an_object_still_does():
    negated = dict(zip((t.text for t in lex.analyse(f"If retries are disabled, {KEEP}.").tokens),
                       lex.analyse(f"If retries are disabled, {KEEP}.").negated, strict=True))
    assert not negated["keep"] and not negated["reports"]
    denied = lex.analyse("Guests are denied access to src/cache.py.")
    assert dict(zip((t.text for t in denied.tokens), denied.negated, strict=True))["access"]
    assert not check_support("Guests have access to src/cache.py.",
                             ["Guests are denied access to src/cache.py."])


def test_state_reading_cost_stays_bounded():
    pairs = " and ".join(f"option{n} is {'enabled' if n % 2 else 'disabled'}"
                         for n in range(60))
    evidence = f"{KEPT} only when {pairs}."
    claim = f"{KEPT} only when {pairs.replace('option59 is enabled', 'option59 is disabled')}."
    start = time.perf_counter()
    for _ in range(3):
        states.readings.cache_clear()
        assert not check_support(claim, [evidence])
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: a rewritten submission is never delivered ------------------------------------
DELIVERED = [
    ("condition", f"{KEPT} only when retries are enabled.",
     f"{KEPT} only when retries are disabled.", f"Only when retries are enabled, {KEEP}."),
    ("fronted reversed", f"Only when retries are disabled, {KEEP}.",
     f"{KEPT} only when retries are enabled.", f"{KEPT} only when retries are disabled."),
    ("set and unset", f"{KEPT} only when the flag is set.",
     f"{KEPT} only when the flag is unset.", f"Only when the flag is set, {KEEP}."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_the_kept_state_and_never_the_reversal(tmp_path, name, typed,
                                                                rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
