"""A setting's state stays inside its own condition and keeps its full name.

Synthetic cases only. "When retries are disabled keep weekly reports" reads "disabled" as
the state of "retries"; it must not negate "keep", with or without a comma, after "get",
"stay" or a fronted "with". A negation with an object ("guests are denied access") still
negates. A setting with a qualifier ("email alerts in staging", "alerts on Windows") keeps
the qualifier, and each member of a coordinated or listed setting keeps its own state, so a
sibling or a decoy that shares part of the name cannot lend its state to another setting.
"""

from __future__ import annotations

import time

import pytest
from test_support_verb_forms import _anchor, _deliver, _map, _proposed

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support, fold_text_support

ACT = "archive nightly snapshots in src/vault.py"

# -- a negator in a condition leaves the main clause alone: (name, evidence, faithful, flipped)
CONDITION = [
    ("fronted with", f"With mirroring disabled {ACT}.",
     f"When mirroring is disabled, {ACT}.", f"When mirroring is disabled, do not {ACT}."),
    ("get", f"When mirroring gets disabled {ACT}.",
     f"When mirroring is disabled, {ACT}.", f"When mirroring is disabled, do not {ACT}."),
    ("stay", f"While mirrors stay excluded {ACT}.", f"While mirrors are excluded, {ACT}.",
     f"While mirrors are excluded, do not {ACT}."),
    ("with coordinated settings", f"With tracing and mirroring disabled {ACT}.",
     f"With tracing and mirroring disabled, {ACT}.",
     f"With tracing and mirroring disabled, do not {ACT}."),
    ("are, no comma", f"If mirroring is rejected {ACT}.",
     f"If mirroring is rejected, {ACT}.", f"If mirroring is rejected, do not {ACT}."),
    ("with and a determiner", f"With the old mirrors excluded {ACT}.",
     f"When the old mirrors are excluded, {ACT}.",
     f"When the old mirrors are excluded, do not {ACT}."),
    ("condition after the action", "Archive nightly snapshots in src/vault.py when mirroring "
     "is disabled.", f"When mirroring is disabled {ACT}.",
     f"When mirroring is disabled do not {ACT}."),
]


@pytest.mark.parametrize(("name", "evidence", "faithful", "flipped"), CONDITION,
                         ids=[c[0] for c in CONDITION])
def test_a_condition_state_does_not_negate_the_action(name, evidence, faithful, flipped):
    assert check_support(evidence, [evidence]), name
    assert check_support(faithful, [evidence]), (name, check_support(faithful, [evidence]))
    assert not check_support(flipped, [evidence]), name
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, faithful, anchor)
    assert kept is not None, (name, reasons)
    kept, reasons = _map(evidence, flipped, anchor)
    assert kept is None and reasons, (name, reasons)
    assert not fold_text_support("ADD_DECISION", flipped, [{"claim": evidence, "quote": evidence}])
    assert not _proposed(flipped, evidence, anchor), name


# An unpunctuated condition ends after the state. Its subject is a setting,
# even if its final word can also serve as a verb ("uploads").
COPULA_ALIGNMENT = [
    ("become", f"Once mirroring becomes disabled {ACT}.", f"Once mirroring is disabled, {ACT}."),
    ("stay with a two-word setting", f"While remote mirrors stay excluded {ACT}.",
     f"While remote mirrors are excluded, {ACT}."),
    ("remain", f"While external uploads remain disabled {ACT}.",
     f"While external uploads are disabled, {ACT}."),
]


@pytest.mark.parametrize(("name", "evidence", "faithful"), COPULA_ALIGNMENT,
                         ids=[c[0] for c in COPULA_ALIGNMENT])
def test_a_content_copula_condition_keeps_its_faithful_restatement(name, evidence, faithful):
    assert check_support(faithful, [evidence]), name
    assert not check_support(faithful.replace("archive", "do not archive"), [evidence]), name


@pytest.mark.parametrize(("evidence", "flipped"), [
    (f"Once mirroring becomes disabled {ACT}.", f"Once mirroring is disabled, do not {ACT}."),
    (f"While remote mirrors stay excluded {ACT}.",
     f"While remote mirrors are excluded, do not {ACT}."),
])
def test_a_content_copula_condition_still_refuses_the_flip(evidence, flipped):
    assert check_support(evidence, [evidence])
    assert not check_support(flipped, [evidence])


@pytest.mark.parametrize("text", [
    f"Once mirroring becomes disabled {ACT}.",
    f"With tracing and mirroring disabled {ACT}.",
    f"With mirroring disabled {ACT}.",
    f"When mirroring gets disabled {ACT}.",
    f"While remote mirrors stay excluded {ACT}.",
    f"When mirroring is disabled {ACT}.",
])
def test_the_action_after_a_condition_state_is_not_negated(text):
    sent = lex.analyse(text)
    flags = dict(zip((t.text for t in sent.tokens), sent.negated, strict=True))
    assert not flags["archive"] and not flags["snapshots"], flags


@pytest.mark.parametrize(("text", "negated"), [
    ("Guests are denied access to src/vault.py.", "access"),
    ("When guests are denied access log it in src/vault.py.", "access"),
    (f"When mirroring is disabled do not {ACT}.", "archive"),
    (f"When mirroring is not enabled, do not {ACT}.", "archive"),
])
def test_genuine_negation_is_kept(text, negated):
    sent = lex.analyse(text)
    flags = dict(zip((t.text for t in sent.tokens), sent.negated, strict=True))
    assert flags[negated], flags


def test_not_disabled_is_not_flattened_into_disabled():
    evidence = "Mirroring is not disabled in src/vault.py."
    assert check_support(evidence, [evidence])
    assert not check_support("Mirroring is disabled in src/vault.py.", [evidence])
    found = states.readings(lex.analyse(evidence))
    assert [(r.axis, r.positive) for r in found] == [("enable", True)]


# -- settings keep qualifiers and members: (name, evidence, invented, faithful) ----------------
SETTINGS = [
    ("qualifier in", "Push alerts in canary are enabled, and chat alerts in canary are "
     "disabled in src/relay.py.", "Push alerts in canary are disabled, and chat alerts in "
     "canary are enabled in src/relay.py.", "Chat alerts in canary are disabled in src/relay.py."),
    ("qualifier on", "Push alerts on macOS are enabled, and chat alerts on macOS are disabled "
     "in src/relay.py.", "Push alerts on macOS are disabled in src/relay.py.",
     "Push alerts on macOS are enabled in src/relay.py."),
    ("qualifier with determiner", "Push alerts in the west zone are enabled, and chat alerts "
     "in the west zone are disabled in src/relay.py.", "Chat alerts in the west zone are "
     "enabled in src/relay.py.", "Push alerts in the west zone are enabled in src/relay.py."),
    ("different qualifiers", "Push alerts in canary are enabled, and push alerts in "
     "production are disabled in src/relay.py.", "Push alerts in production are enabled in "
     "src/relay.py.", "Push alerts in canary are enabled in src/relay.py."),
    ("coordinated", "Chat alerts and pager pings are disabled, while urgent chat alerts are "
     "enabled in src/relay.py.", "Chat alerts are enabled in src/relay.py.",
     "Chat alerts are disabled in src/relay.py."),
    ("coordinated second", "Chat alerts and pager pings are disabled, while urgent chat "
     "alerts are enabled in src/relay.py.", "Pager pings are enabled in src/relay.py.",
     "Pager pings are disabled in src/relay.py."),
    ("bare members", "Sharding and pooling are enabled, but lazy sharding is disabled in "
     "src/relay.py.", "Sharding is disabled in src/relay.py.",
     "Sharding is enabled in src/relay.py."),
    ("list", "Chat alerts, beacons and pager pings are disabled, but urgent chat alerts are "
     "enabled in src/relay.py.", "Chat alerts are enabled in src/relay.py.",
     "Chat alerts are disabled in src/relay.py."),
    ("list middle", "Chat alerts, beacons and pager pings are disabled, but urgent chat alerts "
     "are enabled in src/relay.py.", "Beacons are enabled in src/relay.py.",
     "Beacons are disabled in src/relay.py."),
    ("verb first", "Disable chat alerts and pager pings in src/relay.py.",
     "Enable chat alerts in src/relay.py.", "Disable chat alerts in src/relay.py."),
]


@pytest.mark.parametrize(("name", "evidence", "invented", "faithful"), SETTINGS,
                         ids=[c[0] for c in SETTINGS])
def test_each_setting_keeps_its_own_state(name, evidence, invented, faithful):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(invented, [evidence])
    assert not verdict, (name, verdict)
    verdict = check_support(faithful, [evidence])
    assert verdict, (name, verdict)
    anchor = _anchor(evidence)
    kept, reasons = _map(evidence, invented, anchor)
    assert kept is None and reasons, (name, reasons)
    kept, reasons = _map(evidence, faithful, anchor)
    assert kept is not None, (name, reasons)


@pytest.mark.parametrize(("text", "expected"), [
    ("Push alerts in canary are enabled.", {("enable", True, frozenset({"push", "alert",
                                                                       "canary"}))}),
    ("Chat alerts and pager pings are disabled.",
     {("enable", False, frozenset({"chat", "alert"})),
      ("enable", False, frozenset({"pager", "ping"}))}),
    ("Chat alerts, beacons and pager pings are disabled.",
     {("enable", False, frozenset({"chat", "alert"})),
      ("enable", False, frozenset({"beacon"})),
      ("enable", False, frozenset({"pager", "ping"}))}),
    ("Disable chat alerts and pager pings.",
     {("enable", False, frozenset({"chat", "alert"})),
      ("enable", False, frozenset({"pager", "ping"}))}),
    ("When retries are off, caching and batching are enabled.",
     {("on", False, frozenset({"retry"})), ("enable", True, frozenset({"cach"})),
      ("enable", True, frozenset({"batch"}))}),
])
def test_qualified_and_coordinated_settings_are_read(text, expected):
    found = {(r.axis, r.positive, r.setting) for r in states.readings(lex.analyse(text))}
    assert found == expected, found


@pytest.mark.parametrize("condition,short", [
    ("With sharding disabled", ""),
    ("With sharding and pooling disabled", "With sharding disabled"),
    ("With sharding and pooling disabled", "With pooling disabled"),
    ("With sharding and pooling enabled", ""),
    ("When alerts, traces and reports are enabled", "When alerts and reports are enabled"),
    ("If retries and uploads are enabled", "If uploads are enabled"),
    ("Once retries and uploads are enabled", "Once retries are enabled"),
    ("Once retries and uploads are enabled", ""),
])
@pytest.mark.parametrize("leading", [True, False])
def test_a_restatement_cannot_drop_one_required_setting(condition, short, leading):
    def phrase(limit):
        if not limit:
            return f"{ACT.capitalize()}."
        if leading:
            return f"{limit}, {ACT}."
        return f"{ACT.capitalize()} {limit.lower()}."

    original = phrase(condition)
    assert check_support(original, [original])
    assert not check_support(phrase(short), [original])
    assert not fold_text_support("ADD_DECISION", phrase(short),
                                 [{"claim": original, "quote": original}])


def test_coordinated_state_with_an_implied_comma_still_allows_the_instruction():
    evidence = f"If retries and uploads are enabled {ACT}."
    assert check_support(f"If retries and uploads are enabled, {ACT}.", [evidence])
    assert not check_support(f"If retries and uploads are enabled, do not {ACT}.", [evidence])
    assert not check_support("If retries and uploads are enabled, delete nightly snapshots "
                             "in src/vault.py.", [evidence])


@pytest.mark.parametrize("lead", [
    "With retries disabled", "If retries and uploads are enabled",
    "When sharding is disabled", "Once mirroring becomes disabled",
    "While branch transfers remain disabled", "When worker threads are active",
    "If tracing is enabled",
])
@pytest.mark.parametrize(("gap", "restated"), [(" ", ", "), (", ", " "), (" ", " ")])
def test_command_after_a_state_survives_comma_changes(lead, gap, restated):
    evidence = f"{lead}{gap}{ACT}."
    claim = f"{lead}{restated}{ACT}."
    assert check_support(claim, [evidence])
    assert not check_support(claim.replace("archive", "delete"), [evidence])
    assert not check_support(claim.replace("archive", "do not archive"), [evidence])


def test_reading_cost_stays_bounded_for_long_lists():
    names = ", ".join(f"option{n} alerts in zone{n}" for n in range(80))
    evidence = f"{names} and pager pings are disabled in src/relay.py."
    start = time.perf_counter()
    for _ in range(3):
        states.readings.cache_clear()
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0


# -- the real CLI: an altered submission is never delivered --------------------------------
DELIVERED = [
    ("condition", f"With mirroring disabled {ACT}.", f"When mirroring is disabled, do not {ACT}.",
     f"When mirroring is disabled, {ACT}."),
    ("qualifier", "Push alerts in canary are enabled, and chat alerts in canary are disabled "
     "in src/relay.py.", "Push alerts in canary are disabled, and chat alerts in canary are "
     "enabled in src/relay.py.", "Chat alerts in canary are disabled in src/relay.py."),
    ("coordinated", "Chat alerts and pager pings are disabled, while urgent chat alerts are "
     "enabled in src/relay.py.", "Chat alerts are enabled in src/relay.py.",
     "Chat alerts are disabled in src/relay.py."),
]


@pytest.mark.parametrize(("name", "typed", "rewrite", "faithful"), DELIVERED,
                         ids=[c[0] for c in DELIVERED])
def test_the_cli_delivers_faithful_settings_and_never_the_rewrite(tmp_path, name, typed,
                                                                  rewrite, faithful):
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and any(typed in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and any(faithful in body for body in bodies), (name, bodies)
    accepted, bodies = _deliver(tmp_path / "rewrite", typed, rewrite)
    assert not any(rewrite in body for body in bodies), (name, accepted, bodies)
