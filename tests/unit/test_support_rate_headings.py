"""A heading clipped from a ``per`` phrase needs local support for attribution."""

import pytest

from aitopsy.policy.support import Evidence, check_support


def _evidence(lead, part):
    return Evidence(part, context=lead + part, offset=len(lead))


@pytest.mark.parametrize("lead", [
    "Track requests per ", "Requests per ", "Bytes per ", "Widgets per ",
    "Gadgets shipped per ", "Width per ", "Latency ratio per ", "Gigabytes per ",
    "Per the guidance, widgets per ", "Guidance: lookups per ",
    "Notes on throughput per ", "In src/auth.py, sprockets per ",
    "On 2026-03-01, pings per ", "Rule 2 retries per ", "Allow 20 calls per ",
    "Guidance 20 per ", "The guidance limits retries per ",
])
@pytest.mark.parametrize("text", [
    "API — check the logs in src/gate.py on each attempt.",
    "IP — drop bursts immediately in src/gate.py on the edge gateway.",
    "KB - check alignment in src/gate.py before writing.",
])
def test_a_measured_numerator_is_never_a_heading(lead, text):
    span = _evidence(lead, text)
    assert not check_support(text, [span])
    assert check_support(lead + text, [lead + text])  # the whole quote still stands


@pytest.mark.parametrize("lead", [
    "In src/auth.py, guidance per ", "On 2026-03-01, guidance per ",
    "Rule 2 guidance per ", "See /var/log/app.log; advice per ",
    "Per Alice Smith, notes per ", "Step 3: per ", "Per ", "As per ",
    "Per the 20 requests logged, instructions per ",
])
@pytest.mark.parametrize("name", ["QA", "HR"])
def test_an_attributed_heading_survives_unrelated_leading_text(lead, name):
    text = f"{name} — check the records in src/gate.py before deployment."
    span = _evidence(lead, text)
    assert check_support(text, [span])
    assert check_support(lead + text, [lead + text])
    other = "CFO" if name != "CFO" else "DBA"
    assert not check_support(text.replace(name, other), [span])
    assert not check_support(text.replace("before", "after"), [span])
    assert not check_support(text.replace("src/gate.py", "src/auth.py"), [span])


@pytest.mark.parametrize("lead", [
    "On Friday, guidance per ", "Every Friday, guidance per ",
    "Until 2026-03-01, guidance per ", "On 2026-03-01, run the checks: ",
    "On 2026-03-01, requests per ",
])
def test_a_time_that_binds_the_action_is_still_kept(lead):
    text = "QA — check the records in src/gate.py before deployment."
    assert not check_support(text, [_evidence(lead, text)])
