"""A date, a deadline or a schedule stays with the action it qualifies (synthetic).

"Send the report that the auditor reviewed by Friday" dates the review, not the sending,
even without a comma before the relative clause, and "Send the form after the auditor
checks the draft by Friday" gives the check its deadline, not the form. A rewrite that moves
such a time onto the main action, or that keeps the prerequisite's time but drops the
prerequisite, says something else: the support check, Map validation and the CLI refuse it
as ``condition``. A restatement that leaves the subordinate clause out with its own time, or
keeps it with its time, keeps its support, and so does a genuine deadline of the main clause,
a date opening the sentence, a demonstrative "that" and a time phrase with no clause in it
("after 5 days").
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

# (name, evidence, statement): the statement gives the main action a time that the evidence
# gives an action in a relative or subordinate clause.
MOVED = [
    ("relative deadline", "Send the report in src/report.py that the auditor reviewed by "
     "Friday.", "Send the report in src/report.py by Friday."),
    ("relative schedule", "Send the report in src/report.py that the auditor updates weekly.",
     "Send the report in src/report.py weekly."),
    ("deadline of a prerequisite", "Send the form in src/form.py after the auditor checks the "
     "draft by Friday.", "Send the form in src/form.py by Friday."),
    ("past relative date under a leading date", "On Tuesday, the clerk archived src/audit.py "
     "that the auditor approved on Monday.", "The clerk archived src/audit.py on Monday."),
    ("past relative date", "The clerk archived src/audit.py that the auditor approved on "
     "Monday.", "The clerk archived src/audit.py on Monday."),
    ("which without a comma", "Archive the ledger in src/ledger.py which the clerk signs on "
     "Monday.", "Archive the ledger in src/ledger.py on Monday."),
    ("relative verb first", "Rotate the keys in src/keys.py that expire at midnight.",
     "Rotate the keys in src/keys.py at midnight."),
    ("passive relative", "Publish the notes in src/notes.py that were approved by the board by "
     "Friday.", "Publish the notes in src/notes.py by Friday."),
    ("when", "Close the ticket in src/tickets.py when the vendor confirms the fix by noon.",
     "Close the ticket in src/tickets.py by noon."),
    ("until", "Hold the release in src/release.py until the auditor signs the waiver on "
     "Thursday.", "Hold the release in src/release.py on Thursday."),
    ("before with a schedule", "Restart the cache in src/cache.py before the team deploys "
     "every Monday.", "Restart the cache in src/cache.py every Monday."),
    ("once", "Email the file in src/mail.py once the manager approves it by Wednesday.",
     "Email the file in src/mail.py by Wednesday."),
    ("because", "Pause the import in src/import.py because the vendor migrates the database on "
     "Sunday.", "Pause the import in src/import.py on Sunday."),
    ("pronoun subject", "Lock the door in src/door.py after we close the shop at 18:00.",
     "Lock the door in src/door.py at 18:00."),
    ("passive prerequisite", "Ship the build in src/build.py after the draft is approved by "
     "Friday.", "Ship the build in src/build.py by Friday."),
    ("main deadline moved into the prerequisite", "Send the report in src/report.py by Friday "
     "after the auditor checks the draft.", "After the auditor checks the draft by Friday, "
     "send the report in src/report.py."),
]

# (name, evidence, statement): faithful restatements keep their support.
KEPT = [
    ("relative clause left out with its deadline", "Send the report in src/report.py that the "
     "auditor reviewed by Friday.", "Send the report in src/report.py."),
    ("relative clause left out with its schedule", "Send the report in src/report.py that the "
     "auditor updates weekly.", "Send the report in src/report.py."),
    ("prerequisite moved to the front with its deadline", "Send the form in src/form.py after "
     "the auditor checks the draft by Friday.", "After the auditor checks the draft by Friday, "
     "send the form in src/form.py."),
    ("leading date kept", "On Tuesday, the clerk archived src/audit.py that the auditor "
     "approved on Monday.", "The clerk archived src/audit.py on Tuesday."),
    ("relative verb first left out", "Rotate the keys in src/keys.py that expire at midnight.",
     "Rotate the keys in src/keys.py."),
    ("when moved to the front", "Close the ticket in src/tickets.py when the vendor confirms "
     "the fix by noon.", "When the vendor confirms the fix by noon, close the ticket in "
     "src/tickets.py."),
    ("genuine main deadline", "Send the report in src/report.py by Friday after the auditor "
     "checks the draft.", "Send the report in src/report.py by Friday."),
    ("leading deadline over a relative clause", "By Friday, send the report in src/report.py "
     "that the auditor reviewed.", "Send the report in src/report.py by Friday."),
    ("demonstrative that", "Send that report in src/report.py by Friday.",
     "By Friday, send that report in src/report.py."),
    ("a time phrase with no clause", "Close the ticket in src/tickets.py after 5 days.",
     "After 5 days, close the ticket in src/tickets.py."),
    ("shared deadline of coordinated objects", "Send the report and the invoice in "
     "src/billing.py by Friday.", "Send the report in src/billing.py by Friday."),
]

# (name, evidence, statement): a time the statement's action keeps is left out.
DROPPED = [
    ("main deadline beside a prerequisite", "Send the report in src/report.py by Friday after "
     "the auditor checks the draft.", "Send the report in src/report.py after the auditor "
     "checks the draft."),
    ("prerequisite kept without its time", "Close the ticket in src/tickets.py when the vendor "
     "confirms the fix by noon.", "When the vendor confirms the fix, close the ticket in "
     "src/tickets.py."),
    ("demonstrative that", "Send that report in src/report.py by Friday.",
     "Send that report in src/report.py."),
    ("a time phrase with no clause", "Close the ticket in src/tickets.py after 5 days.",
     "Close the ticket in src/tickets.py."),
    ("a noun phrase after a subordinator", "Close the ticket in src/tickets.py after the review "
     "on Friday.", "Close the ticket in src/tickets.py after the review."),
    ("shared deadline of coordinated objects", "Send the report and the invoice in "
     "src/billing.py by Friday.", "Send the invoice in src/billing.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "claim"), MOVED, ids=_ids(MOVED))
def test_a_time_moved_onto_another_action_is_refused(name, evidence, claim):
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
    evidence = "Send the report in src/report.py that the auditor reviewed by Friday."
    assert dropped_or_added("Send the report in src/report.py by Friday.", [evidence]) == (
        "added", "by Friday")
    assert dropped_or_added("Send the report in src/report.py.", [evidence]) is None
    assert dropped_or_added(evidence, [evidence]) is None
    prerequisite = "Send the form in src/form.py after the auditor checks the draft by Friday."
    assert dropped_or_added("Send the form in src/form.py by Friday.", [prerequisite]) == (
        "added", "by Friday")


SUBORDINATORS = ["after", "before", "when", "once", "until", "because", "if", "unless",
                 "whenever", "since", "while"]
TIMES = ["by Friday", "on Monday", "at noon", "every Monday", "weekly", "before 16:00 UTC"]


@pytest.mark.parametrize("word", SUBORDINATORS)
@pytest.mark.parametrize("time", TIMES)
def test_every_subordinator_keeps_its_own_time(word, time):
    evidence = f"Send the form in src/form.py {word} the auditor checks the draft {time}."
    assert check_support(evidence, [evidence]), evidence
    moved = check_support(f"Send the form in src/form.py {time}.", [evidence])
    assert not moved and moved.reason == "condition", (evidence, moved)
    # Leaving the clause out with its time drops no time of the main action (whether a
    # condition such as "if" or "when" may be left out is the condition checks' call).
    assert dropped_or_added("Send the form in src/form.py.", [evidence]) is None, evidence
    front = f"{word.capitalize()} the auditor checks the draft {time}, send the form in " \
            "src/form.py."
    assert check_support(front, [evidence]), (evidence, front)


@pytest.mark.parametrize("relative", ["that", "which", "who"])
@pytest.mark.parametrize("time", TIMES)
def test_every_relative_clause_keeps_its_own_time(relative, time):
    noun = "auditor" if relative == "who" else "report"
    evidence = (f"Notify the {noun} in src/notes.py {relative} the board reviews {time}."
                if relative != "who" else
                f"Notify the {noun} in src/notes.py {relative} reviews the board {time}.")
    assert check_support(evidence, [evidence]), evidence
    moved = check_support(f"Notify the {noun} in src/notes.py {time}.", [evidence])
    assert not moved and moved.reason == "condition", (evidence, moved)
    assert dropped_or_added(f"Notify the {noun} in src/notes.py.", [evidence]) is None, evidence


# -- the real CLI: Map validation of a worker's submission ----------------------------------
CLI_ROWS = [
    # (evidence, wrong rewrite, faithful rewrite)
    ("Send the report in src/report.py that the auditor reviewed by Friday.",
     "Send the report in src/report.py by Friday.", "Send the report in src/report.py."),
    ("Send the form in src/form.py after the auditor checks the draft by Friday.",
     "Send the form in src/form.py by Friday.",
     "After the auditor checks the draft by Friday, send the form in src/form.py."),
    ("Close the ticket in src/tickets.py when the vendor confirms the fix by noon.",
     "Close the ticket in src/tickets.py by noon.",
     "When the vendor confirms the fix by noon, close the ticket in src/tickets.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-505050505050"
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
                          "intent": "Review times", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def test_map_through_the_cli_prunes_a_moved_time_and_keeps_faithful_rewrites(tmp_path):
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
