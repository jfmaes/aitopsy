"""A date belongs to the event it qualifies, however the clause around it opens (synthetic).

"Send the form after the reports arrive by Friday" gives the arrival its deadline, not the
form, although the subject is a plural noun with a plain verb; "Send the report the auditor
reviewed on Monday" dates the review although "that" is left out; and "After the auditor
checks the draft by Friday send the form" dates the check although no comma closes the
leading clause. A rewrite that moves such a time onto the main action says something else:
the support check, Map validation and the CLI refuse it as ``condition``. A restatement that
leaves the other clause out with its own time keeps its support, and so does a genuine time
of the main action, which stays where it belongs and cannot be dropped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy.support import check_support
from aitopsy.policy.support_time import dropped_or_added

# (name, evidence, statement): the statement lends the main action a time the evidence gives
# another event.
MOVED = [
    ("plural subject with a plain verb", "Send the form in src/form.py after the reports "
     "arrive by Friday.", "Send the form in src/form.py by Friday."),
    ("plural subject, a date", "Send the form in src/form.py after the reports arrive on "
     "Monday.", "Send the form in src/form.py on Monday."),
    ("plural subject, a clock time", "Lock the vault in src/vault.py once the guards leave at "
     "18:00.", "Lock the vault in src/vault.py at 18:00."),
    ("plural subject in a relative clause", "Send the report in src/report.py that the "
     "auditors review after lunch on Monday.", "Send the report in src/report.py on Monday."),
    ("plural subject with a modifier", "Archive the logs in src/logs.py when the night "
     "operators finish before noon.", "Archive the logs in src/logs.py before noon."),
    ("relative clause without that", "Send the report in src/report.py the auditor reviewed "
     "on Monday.", "Send the report in src/report.py on Monday."),
    ("relative clause without that, a schedule", "Archive the ledger in src/ledger.py the "
     "clerk signs every Monday.", "Archive the ledger in src/ledger.py every Monday."),
    ("relative clause without that, a plural subject", "Publish the notes in src/notes.py the "
     "editors approve by Thursday.", "Publish the notes in src/notes.py by Thursday."),
    ("leading prerequisite without a comma", "After the auditor checks the draft by Friday "
     "send the form in src/checks.py.", "Send the form in src/checks.py by Friday."),
    ("leading condition without a comma", "If the vendor confirms the fix by noon close the "
     "ticket in src/tickets.py.", "Close the ticket in src/tickets.py by noon."),
    ("leading clause with a pronoun subject", "Once we close the shop at 18:00 lock the door "
     "in src/door.py.", "Lock the door in src/door.py at 18:00."),
    ("leading clause with a main subject", "When the build passes on Tuesday the clerk ships "
     "src/build.py.", "The clerk ships src/build.py on Tuesday."),
]

# (name, evidence, statement): faithful restatements keep their support.
KEPT = [
    ("relative clause without that left out", "Send the report in src/report.py the auditor "
     "reviewed on Monday.", "Send the report in src/report.py."),
    ("plural relative clause left out", "Send the report in src/report.py that the auditors "
     "review after lunch on Monday.", "Send the report in src/report.py."),
    ("schedule of a relative clause left out", "Archive the ledger in src/ledger.py the clerk "
     "signs every Monday.", "Archive the ledger in src/ledger.py."),
    ("plural prerequisite moved to the front", "Send the form in src/form.py after the reports "
     "arrive by Friday.", "After the reports arrive by Friday, send the form in src/form.py."),
    ("leading prerequisite gains its comma", "After the auditor checks the draft by Friday "
     "send the form in src/checks.py.", "After the auditor checks the draft by Friday, send "
     "the form in src/checks.py."),
    ("leading prerequisite moved to the end", "After the auditor checks the draft by Friday "
     "send the form in src/checks.py.", "Send the form in src/checks.py after the auditor "
     "checks the draft by Friday."),
    ("genuine main deadline after a plural prerequisite", "Send the report in src/report.py by "
     "Friday after the reports arrive.", "Send the report in src/report.py by Friday."),
    ("genuine main deadline after a leading clause", "After the auditor checks the draft send "
     "the form in src/checks.py by Friday.", "Send the form in src/checks.py by Friday."),
    ("genuine main deadline over a relative clause without that", "By Friday, send the report "
     "in src/report.py the auditor reviewed.", "Send the report in src/report.py by Friday."),
    ("a leading time with no clause", "After Friday send the form in src/form.py.",
     "Send the form in src/form.py after Friday."),
    ("two objects of one action", "Give the auditor the report in src/report.py on Monday.",
     "Give the auditor the report in src/report.py on Monday."),
]

# (name, evidence, statement): a time the restated action keeps is left out.
DROPPED = [
    ("main deadline beside a plural prerequisite", "Send the report in src/report.py by Friday "
     "after the reports arrive.", "Send the report in src/report.py after the reports arrive."),
    ("plural prerequisite kept without its time", "Send the form in src/form.py after the "
     "reports arrive by Friday.", "Send the form in src/form.py after the reports arrive."),
    ("leading prerequisite kept without its time", "After the auditor checks the draft by "
     "Friday send the form in src/checks.py.", "After the auditor checks the draft, send the "
     "form in src/checks.py."),
    ("relative clause without that kept without its date", "Send the report in src/report.py "
     "the auditor reviewed on Monday.", "Send the report in src/report.py the auditor "
     "reviewed."),
    ("a plural noun phrase after a subordinator", "Close the ticket in src/tickets.py after "
     "the reviews on Friday.", "Close the ticket in src/tickets.py after the reviews."),
    ("two objects of one action", "Give the auditor the report in src/report.py on Monday.",
     "Give the auditor the report in src/report.py."),
    ("a leading time with no clause", "After Friday send the form in src/form.py.",
     "Send the form in src/form.py."),
    ("main deadline after a leading clause", "After the auditor checks the draft send the "
     "form in src/checks.py by Friday.", "After the auditor checks the draft send the form in "
     "src/checks.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "claim"), MOVED, ids=_ids(MOVED))
def test_a_time_lent_to_another_event_is_refused(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "claim"), DROPPED, ids=_ids(DROPPED))
def test_a_time_the_action_keeps_cannot_be_dropped(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)


def test_the_pure_reader_names_the_time_lent_to_the_main_action():
    plural = "Send the form in src/form.py after the reports arrive by Friday."
    assert dropped_or_added("Send the form in src/form.py by Friday.", [plural]) == (
        "added", "by Friday")
    assert dropped_or_added("Send the form in src/form.py.", [plural]) is None
    contact = "Send the report in src/report.py the auditor reviewed on Monday."
    assert dropped_or_added("Send the report in src/report.py on Monday.", [contact]) == (
        "added", "Monday")
    assert dropped_or_added("Send the report in src/report.py.", [contact]) is None
    leading = "After the auditor checks the draft by Friday send the form in src/checks.py."
    assert dropped_or_added("Send the form in src/checks.py by Friday.", [leading]) == (
        "added", "by Friday")
    assert dropped_or_added("Send the form in src/checks.py.", [leading]) is None
    for text in (plural, contact, leading):
        assert dropped_or_added(text, [text]) is None


SUBJECTS = ["the reports", "the night operators", "the vendors", "the regional managers"]
VERBS = ["arrive", "sign", "finish", "approve the plan"]
TIMES = ["by Friday", "on Monday", "at noon", "every Monday", "before 16:00 UTC"]


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("verb", VERBS)
@pytest.mark.parametrize("time", TIMES)
def test_a_plural_subject_keeps_its_own_time(subject, verb, time):
    evidence = f"Send the form in src/form.py after {subject} {verb} {time}."
    assert check_support(evidence, [evidence]), evidence
    moved = check_support(f"Send the form in src/form.py {time}.", [evidence])
    assert not moved and moved.reason == "condition", (evidence, moved)
    assert dropped_or_added("Send the form in src/form.py.", [evidence]) is None, evidence
    leading = f"After {subject} {verb} {time} send the form in src/form.py."
    assert check_support(leading, [leading]), leading
    moved = check_support(f"Send the form in src/form.py {time}.", [leading])
    assert not moved and moved.reason == "condition", (leading, moved)


@pytest.mark.parametrize("subject", ["the auditor", "the editors", "our clerk", "a manager"])
@pytest.mark.parametrize("verb", ["reviewed", "sign", "approve", "checked"])
@pytest.mark.parametrize("time", TIMES)
def test_a_relative_clause_without_that_keeps_its_own_time(subject, verb, time):
    if verb in ("sign", "approve") and not subject.endswith("s"):
        verb += "s"
    evidence = f"Send the report in src/report.py {subject} {verb} {time}."
    assert check_support(evidence, [evidence]), evidence
    moved = check_support(f"Send the report in src/report.py {time}.", [evidence])
    assert not moved and moved.reason == "condition", (evidence, moved)
    assert check_support("Send the report in src/report.py.", [evidence]), evidence


# -- the real CLI: Map validation of a worker's submission ----------------------------------
CLI_ROWS = [
    # (evidence, wrong rewrite, faithful rewrite)
    ("Send the form in src/form.py after the reports arrive by Friday.",
     "Send the form in src/form.py by Friday.",
     "After the reports arrive by Friday, send the form in src/form.py."),
    ("Send the report in src/report.py the auditor reviewed on Monday.",
     "Send the report in src/report.py on Monday.", "Send the report in src/report.py."),
    ("After the auditor checks the draft by Friday send the form in src/checks.py.",
     "Send the form in src/checks.py by Friday.",
     "After the auditor checks the draft by Friday, send the form in src/checks.py."),
    ("Send the report in src/summary.py that the auditors review after lunch on Monday.",
     "Send the report in src/summary.py on Monday.", "Send the report in src/summary.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-606060606060"
    logs = home / ".gemini" / "antigravity" / "brain" / sid / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = [dict(step_index=k, cwd=str(repo), ts=f"2026-03-01T10:0{k}:00Z", type="USER_INPUT",
                 text=t) for k, t in enumerate(texts)]
    for name in ("transcript.jsonl", "transcript_full.jsonl"):
        (logs / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _submission(lease: dict[str, Any], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    t = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == t)
    cands = []
    for claim, quote in pairs:
        row = next(r for r in unit["turns"] if quote in r.get("text", ""))
        cands.append({"kind": "knowledge_doc", "claim": claim, "quote": quote,
                      "quote_turn": row["turn"], "bucket": "general_dev",
                      "anchors": [w.rstrip(".,") for w in quote.split() if "/" in w]})
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review event times", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def test_map_through_the_cli_prunes_a_lent_time_and_keeps_faithful_rewrites(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    repo = tmp_path / "design"
    repo.mkdir()
    home = tmp_path / "home"
    _session(home, repo, [row[0] for row in CLI_ROWS])
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan["plan_id"])["lease"]
    assert lease
    pairs = [(text, text) for text, _bad, _good in CLI_ROWS]
    pairs += [(bad, text) for text, bad, _good in CLI_ROWS]
    pairs += [(good, text) for text, _bad, good in CLI_ROWS]
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(_submission(lease, pairs)), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    assert code == 0, reply
    data = reply["data"]
    n = len(CLI_ROWS)
    assert data["accepted"] and data["candidates"] == 2 * n, data
    pruned = {p["candidate_index"]: p["reason"] for p in data["pruned"]}
    assert pruned == {k: "support.condition" for k in range(n, 2 * n)}, data["pruned"]
