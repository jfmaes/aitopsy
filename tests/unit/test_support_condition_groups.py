"""A condition keeps every setting it names, and a setting keeps its whole phrase.

Synthetic cases only. "With email alerts in staging disabled, the exporter archives ..." is
a condition on the setting "email alerts in staging": its state never negates the main
clause, however long the qualifier or the list of settings. "When tracing is disabled and
mirroring is enabled, archive ..." needs both settings, whether each has its own copula or
they share one, so a restatement that drops either is not supported. A plain list of facts
("tracing is disabled and mirroring is enabled") still lets each fact be cited on its own.
"""

from __future__ import annotations

import pytest
from test_support_verb_forms import _deliver

from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_states as states
from aitopsy.policy.support import check_support

POS = "the exporter archives the snapshots in src/exporter.py"
NEG = "the exporter does not archive the snapshots in src/exporter.py"

# -- (setting, its copula): a "with" setting with qualifiers or a list --------------------
SETTINGS = [
    ("email alerts in staging", "are"),
    ("retries for uploads", "are"),
    ("email alerts, push alarms and text notices", "are"),
    ("retry processing in the billing service", "is"),
    ("uploads for guests in staging", "are"),
    ("the email alerts on Windows", "are"),
    ("mirrors, caches or queues", "are"),
]
IDS = [s[0] for s in SETTINGS]


def _negated_words(text: str) -> list[str]:
    sent = lex.analyse(text)
    return [t.text for t, neg in zip(sent.tokens, sent.negated, strict=True) if neg]


@pytest.mark.parametrize(("setting", "copula"), SETTINGS, ids=IDS)
@pytest.mark.parametrize("comma", [",", ""], ids=["comma", "no comma"])
def test_a_with_setting_never_negates_the_main_clause(setting, copula, comma):
    evidence = f"With {setting} disabled{comma} {POS}."
    assert _negated_words(evidence) == [], evidence
    assert all(not r.positive for r in states.readings(lex.analyse(evidence))), evidence
    faithful = f"When {setting} {copula} disabled, {POS}."
    flipped = f"When {setting} {copula} disabled, {NEG}."
    assert check_support(evidence, [evidence]), evidence
    assert check_support(faithful, [evidence]), (evidence, check_support(faithful, [evidence]))
    assert not check_support(flipped, [evidence]), evidence
    assert not check_support(f"When {setting} {copula} enabled, {POS}.", [evidence]), evidence


@pytest.mark.parametrize(("setting", "copula"), SETTINGS, ids=IDS)
def test_a_with_setting_keeps_a_negative_main_clause(setting, copula):
    evidence = f"With {setting} disabled, {NEG}."
    faithful = f"When {setting} {copula} disabled, {NEG}."
    flipped = f"When {setting} {copula} disabled, {POS}."
    assert check_support(faithful, [evidence]), (evidence, check_support(faithful, [evidence]))
    assert not check_support(flipped, [evidence]), evidence


@pytest.mark.parametrize(("setting", "copula"), SETTINGS[:4], ids=IDS[:4])
def test_a_trailing_or_copular_main_clause_keeps_its_polarity(setting, copula):
    trailing = f"The exporter archives the snapshots in src/exporter.py with {setting} disabled."
    assert _negated_words(trailing) == [], trailing
    assert check_support(trailing, [trailing])
    assert not check_support(trailing.replace("archives", "does not archive"), [trailing])
    assert not check_support(
        f"The exporter archives the snapshots in src/exporter.py with {setting} enabled.",
        [trailing])
    passive = f"With {setting} disabled, the snapshots are archived in src/exporter.py."
    assert _negated_words(passive) == [], passive
    assert check_support(passive, [passive])
    assert not check_support(passive.replace("are archived", "are not archived"), [passive])


@pytest.mark.parametrize(("setting", "copula"), [
    ("the proxy timeout in src/cache.py", "is"),
    ("email alerts in src/watch.py", "are"),
    ("tracing in src/trace.py and uploads in staging", "are"),
    ("proxies in src/proxies.py", "are"),
])
@pytest.mark.parametrize("comma", [",", ""])
def test_a_path_is_part_of_the_condition(setting, copula, comma):
    source = f"With {setting} disabled{comma} {POS}."
    assert check_support(source, [source])
    assert _negated_words(source) == []
    assert check_support(f"When {setting} {copula} disabled, {POS}.", [source])
    assert not check_support(f"When {setting} {copula} disabled, {NEG}.", [source])
    assert not check_support(f"When {setting} {copula} enabled, {POS}.", [source])
    assert not check_support(f"When {setting} {copula} disabled, {POS}.",
                             [f"With {setting} disabled{comma} {NEG}."])


def test_a_state_with_an_object_or_a_main_negation_still_negates():
    assert "archive" in _negated_words(
        "With email alerts in staging disabled, do not archive the snapshots in src/x.py.")
    assert "access" in _negated_words("Guests in staging are denied access to src/x.py.")


# -- coordinated conditions: (evidence, its settings) -----------------------------------------
ACT = "archive the snapshots in src/snap.py"
GROUPS = [
    ("When tracing is disabled and mirroring is enabled", "When tracing is disabled",
     "When mirroring is enabled"),
    ("When tracing is disabled and mirroring is disabled", "When tracing is disabled",
     "When mirroring is disabled"),
    ("While email alerts in staging are disabled and retries for uploads are enabled",
     "While email alerts in staging are disabled", "While retries for uploads are enabled"),
    ("When tracing is not enabled and mirroring is enabled", "When tracing is not enabled",
     "When mirroring is enabled"),
    ("Whenever tracing is disabled and old mirrors are excluded",
     "Whenever tracing is disabled", "Whenever old mirrors are excluded"),
    ("When tracing is disabled and mirroring and caching are enabled",
     "When tracing is disabled and mirroring is enabled",
     "When mirroring and caching are enabled"),
]
GROUP_IDS = ["own copulas", "same states", "qualified", "negated state", "mixed axes",
             "shared second copula"]


@pytest.mark.parametrize(("cond", "first", "second"), GROUPS, ids=GROUP_IDS)
@pytest.mark.parametrize("comma", [",", ""], ids=["comma", "no comma"])
def test_a_coordinated_condition_keeps_every_setting(cond, first, second, comma):
    evidence = f"{cond}{comma} {ACT}."
    found = states.readings(lex.analyse(evidence))
    assert len(found) >= 2 and all(r.required for r in found), (evidence, found)
    assert check_support(evidence, [evidence]), evidence
    for part in (first, second):
        dropped = f"{part}, {ACT}."
        assert not check_support(dropped, [evidence]), (evidence, dropped)
    assert not check_support(f"{cond}, do not {ACT}.", [evidence]), evidence


@pytest.mark.parametrize(("cond", "first", "second"), GROUPS[:4], ids=GROUP_IDS[:4])
def test_a_trailing_coordinated_condition_keeps_every_setting(cond, first, second):
    tail = cond[0].lower() + cond[1:]
    evidence = f"Archive the snapshots in src/snap.py {tail}."
    assert check_support(evidence, [evidence]), evidence
    assert check_support(f"{cond}, {ACT}.", [evidence]), evidence
    for part in (first, second):
        assert not check_support(f"{part}, {ACT}.", [evidence]), (evidence, part)
    negative = f"{cond}, do not {ACT}."
    assert check_support(negative, [negative])
    assert not check_support(f"{first}, do not {ACT}.", [negative]), negative


def test_a_shared_copula_condition_keeps_every_setting():
    evidence = f"When tracing and mirroring are disabled, {ACT}."
    assert not check_support(f"When tracing is disabled, {ACT}.", [evidence])
    assert check_support(f"When mirroring and tracing are disabled, {ACT}.", [evidence])


def test_each_setting_of_a_single_condition_stays_optional_elsewhere():
    one = f"When tracing is disabled, {ACT}."
    assert not any(r.required for r in states.readings(lex.analyse(one)))
    assert check_support(one, [one])


FACTS = [
    ("Tracing is disabled and mirroring is enabled in src/snap.py.",
     "Tracing is disabled in src/snap.py.", "Mirroring is enabled in src/snap.py."),
    ("In src/snap.py tracing is disabled and mirroring is enabled.",
     "In src/snap.py tracing is disabled.", "In src/snap.py mirroring is enabled."),
]


@pytest.mark.parametrize(("evidence", "first", "second"), FACTS)
def test_independent_facts_stay_individually_citable(evidence, first, second):
    assert not any(r.required for r in states.readings(lex.analyse(evidence)))
    for part in (first, second):
        assert check_support(part, [evidence]), (evidence, part)
    assert not check_support(first.replace("disabled", "enabled"), [evidence])


def test_a_separate_fact_after_a_condition_stays_optional():
    evidence = f"When tracing is disabled, {ACT}. Mirroring is enabled in src/snap.py."
    assert check_support(f"When tracing is disabled, {ACT}.", [evidence])


# -- the real CLI -------------------------------------------------------------------------------
def test_the_cli_delivers_the_faithful_with_setting_and_refuses_the_flip(tmp_path):
    typed = f"With email alerts in staging disabled, {POS}."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    faithful = f"When email alerts in staging are disabled, {POS}."
    accepted, bodies = _deliver(tmp_path / "faithful", typed, faithful)
    assert accepted and len(bodies) == 1 and faithful in bodies[0], bodies
    flipped = f"When email alerts in staging are disabled, {NEG}."
    _accepted, bodies = _deliver(tmp_path / "flipped", typed, flipped)
    assert not bodies, bodies


def test_the_cli_refuses_a_dropped_condition(tmp_path):
    typed = f"When tracing is disabled and mirroring is enabled, {ACT}."
    accepted, bodies = _deliver(tmp_path / "exact", typed, typed)
    assert accepted and len(bodies) == 1 and typed in bodies[0], bodies
    dropped = f"When mirroring is enabled, {ACT}."
    _accepted, bodies = _deliver(tmp_path / "dropped", typed, dropped)
    assert not bodies, bodies
