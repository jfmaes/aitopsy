"""An extracted heading can begin inside a literal in the surrounding sentence."""

import pytest

from aitopsy.policy.support import Evidence, check_support, verbatim_assertion


def _evidence(lead, part):
    return Evidence(part, context=lead + part, offset=len(lead))


@pytest.mark.parametrize("lead", [
    "Published instructions per ", "- Findings: **review** per ",
    "* See the guidance per ", "Service notes per ",
    "In the draft room, **instructions** per ", "Per the report, **advice** per ",
])
@pytest.mark.parametrize("mark", [" - ", " — ", " \u2013 "])
@pytest.mark.parametrize("name", ["QA", "HR", "DBA"])
def test_name_at_the_exact_start_of_an_excerpt(lead, mark, name):
    text = f"{name}{mark}the exporter processes the logs in src/jobs.py after 12 minutes."
    span = _evidence(lead, text)
    assert check_support(text, [span])
    assert check_support(text, [span], summary=True)
    assert not verbatim_assertion(text, [span])  # exact excerpt, incomplete sentence
    assert not check_support(text.replace(name, "GPU"), [span])
    assert not check_support(text.replace("processes", "deletes"), [span])
    assert not check_support(text.replace("12", "30"), [span])
    assert not check_support(text.replace("after", "before"), [span])
    assert not check_support(text.replace("the exporter", "the auditor"), [span])


@pytest.mark.parametrize(("lead", "text"), [
    ("Ten workers per ", "CPU - process the data in src/queue.py as it arrives."),
    ("20 requests per ", "API — the workers check the script in src/jobs.py."),
    ("The price per ", "CPU is 10 dollars in src/cost.py."),
    ("Total **cost** per ", "VM — the provider charges 40 dollars in src/cost.py."),
    ("Fee per ", "GPU — the broker charges 7 dollars per minute in src/db.py."),
    ("Output per ", "GPU — 20 files in src/jobs.py per batch."),
    ("Total per ", "CPU — $30 in src/report.py after discounts."),
    ("Budget per ", "GPU — the buyer pays 10 dollars in src/db.py."),
    ("Cost per ", "CPU - the tracker in src/cost.py records the charges."),
    ("Payment per ", "GPU — ten tokens in src/config.py for the user."),
    ("Allowance per ", "VM — one worker in src/jobs.py per account."),
    ("Bandwidth per ", "GPU — seven megabytes in src/log.py per second."),
    ("Items per ", "API — four documents in src/jobs.py per batch."),
    ("Records per ", "DBA — at most eight requests in src/db.py after the upgrade."),
    ("Requests per ", "API — more than ten messages in src/users.py per batch."),
    ("Requests per ", "API — over ten messages sent by the host in src/users.py."),
    ("Reports per ", "CEO — the daily allowance in src/ledger.py."),
    ("Tasks per ", "VM — twelve active connections that src/log.py processes."),
    ("The throughput per ", "CPU stays constant in src/queue.py."),
    ("Review per ", "QA confirmed the launch in src/log.py."),
    ("Review per ", "QA-TEST — approve the change in src/qa.py."),
    ("Review per ", "QA-v2 — enable the change in src/qa.py."),
])
def test_reporting_the_denominator_alone_is_not_a_label(lead, text):
    assert not check_support(text, [_evidence(lead, text)])


def test_the_named_heading_must_be_the_whole_cited_excerpt():
    start = "Implementation notes per "
    text = "QA — the verifier reads the results from src/log.py."
    assert not check_support(text, [start + text])
    assert not check_support(text, [_evidence(start + "QA — ", text.split("— ")[1])])
    assert not check_support(text, [_evidence(start, text.replace("QA", "IT"))])
    assert not check_support(text, [_evidence(start, text + " That was incorrect.")])
    assert not check_support(text, [_evidence(start, text.replace("reads", "does not read"))])


@pytest.mark.parametrize("lead", ["Notes per ", "Per the report, **advice** per "])
@pytest.mark.parametrize("body", [
    "src/export.py checks the records after 20 seconds.",
    "src/records.py archives the batch after 30 seconds.",
    "src/accounts.py keeps backups for 12 weeks.",
    "src/pay.py sends the audit report to the clerk.",
])
def test_a_path_is_a_possible_subject_after_a_heading(lead, body):
    text = "QA — " + body
    evidence = _evidence(lead, text)
    assert check_support(text, [evidence])
    assert not verbatim_assertion(text, [evidence])
    assert not check_support(text.replace("QA", "HR"), [evidence])
    assert not check_support(text.replace("src/", "tests/"), [evidence])
    assert not check_support(text, [_evidence("40 modules per ", text)])
    assert not check_support(text, [_evidence("Total cost per ", text)])
