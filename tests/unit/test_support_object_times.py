"""Objects of one shared verb keep their own times (synthetic).

"The clerk moved the inspection to Tuesday and the review to Friday in src/tasks.py" dates
two objects of one action: the second conjunct ("and the review to Friday") repeats no
subject and no verb, it shares those of the clause before. Neither the shared subject nor
the shared verb tells one object's time from the other's, so "The clerk moved the review to
Friday" faithfully restates the second object alone, and "The clerk moved the review to
Tuesday" lends it the time of the other one. The same holds in either order, for counts,
plural and passive forms, a schedule and a destination. A genuine shared deadline of the
whole list, every time of one action, a separately timed second verb and a past report
that selects one fact keep their reading.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support
from aitopsy.policy.support_time import dropped_or_added, timed_object_joins

CALENDAR = "The clerk moved the inspection to Tuesday and the review to Friday in src/tasks.py."
SEND = "Send the notes on Monday and the letter on Wednesday in src/office.py."
WEEK = "Check the ledger every Tuesday and the accounts every Thursday in src/audit.py."
DEADLINE = "Deliver the boxes before Tuesday and the bags before Wednesday in src/pick.py."

# (name, evidence, wrong rewrite, faithful rewrite): the wrong one lends one object the time
# the evidence gives the other.
SWAPPED = [
    ("second object, moved", CALENDAR, "The clerk moved the review to Tuesday in src/tasks.py.",
     "The clerk moved the review to Friday in src/tasks.py."),
    ("first object, moved", CALENDAR, "The clerk moved the inspection to Friday in "
     "src/tasks.py.", "The clerk moved the inspection to Tuesday in src/tasks.py."),
    ("second object, command", SEND, "Send the letter on Monday in src/office.py.",
     "Send the letter on Wednesday in src/office.py."),
    ("first object, command", SEND, "Send the notes on Wednesday in src/office.py.",
     "Send the notes on Monday in src/office.py."),
    ("second object, schedule", WEEK, "Check the accounts every Tuesday in src/audit.py.",
     "Check the accounts every Thursday in src/audit.py."),
    ("first object, schedule", WEEK, "Check the ledger every Thursday in src/audit.py.",
     "Check the ledger every Tuesday in src/audit.py."),
    ("second object, planned", "The coordinator scheduled the tour for Tuesday and the "
     "meeting for Friday in src/calendar.py.", "The coordinator scheduled the meeting for "
     "Tuesday in src/calendar.py.", "The coordinator scheduled the meeting for Friday in "
     "src/calendar.py."),
    ("second object, deadline", "Submit the forms by Wednesday and the budget by Friday in "
     "src/work.py.", "Submit the budget by Wednesday in src/work.py.",
     "Submit the budget by Friday in src/work.py."),
    ("second destination", "The pilot flew to Paris on Monday and to Rome on Friday in "
     "src/air.py.", "The pilot flew to Rome on Monday in src/air.py.",
     "The pilot flew to Rome on Friday in src/air.py."),
    ("second object, clock", "Start the export at 08:15 and the import at 10:30 in "
     "src/run.py.", "Start the import at 08:15 in src/run.py.",
     "Start the import at 10:30 in src/run.py."),
    ("similar objects, second", "Send the draft report on Monday and the final report on "
     "Wednesday in src/send.py.", "Send the final report on Monday in src/send.py.",
     "Send the final report on Wednesday in src/send.py."),
    ("similar objects, first", "Send the draft report on Monday and the final report on "
     "Wednesday in src/send.py.", "Send the draft report on Wednesday in src/send.py.",
     "Send the draft report on Monday in src/send.py."),
    ("plural objects", "The clerks moved the audits to Tuesday and the reviews to Friday in "
     "src/tasks.py.", "The clerks moved the reviews to Tuesday in src/tasks.py.",
     "The clerks moved the reviews to Friday in src/tasks.py."),
    ("passive subjects", "The forms were filed on Monday and the invoices on Friday in "
     "src/pay.py.", "The invoices were filed on Monday in src/pay.py.",
     "The invoices were filed on Friday in src/pay.py."),
    ("a shared detail after the object", "Send the notes to the auditor on Monday and the "
     "letter on Wednesday in src/office.py.", "Send the letter on Monday in src/office.py.",
     "Send the letter on Wednesday in src/office.py."),
    ("past, second object", "The manager approved the budget on Thursday and the contract "
     "on Monday in src/office.py.", "The manager approved the contract on Thursday in "
     "src/office.py.", "The manager approved the contract on Monday in src/office.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"), SWAPPED, ids=_ids(SWAPPED))
def test_each_object_of_a_shared_verb_keeps_its_own_time(name, evidence, wrong, good):
    assert check_support(evidence, [evidence]), name
    assert dropped_or_added(evidence, [evidence]) is None, name
    assert dropped_or_added(wrong, [evidence]) is not None, name
    assert not check_support(wrong, [evidence]), name
    assert dropped_or_added(good, [evidence]) is None, name
    verdict = check_support(good, [evidence])
    assert verdict, (name, verdict)


def test_the_pure_reader_names_the_time_of_the_restated_object():
    # The restated object keeps its own time; a swap leaves that time out.
    assert dropped_or_added("The clerk moved the review to Tuesday in src/tasks.py.",
                            [CALENDAR]) == ("dropped", "Friday")
    assert dropped_or_added("The clerk moved the inspection to Friday in src/tasks.py.",
                            [CALENDAR]) == ("dropped", "Tuesday")
    assert dropped_or_added("The clerk moved the review to Friday in src/tasks.py.",
                            [CALENDAR]) is None
    assert dropped_or_added("Send the letter in src/office.py.", [SEND]) == (
        "dropped", "Wednesday")


def test_a_deadline_per_object_is_read_per_object():
    # The time reader keeps each faithful object and refuses a swapped deadline; the
    # force check (support_force, not this reader) decides the whole verdict.
    assert dropped_or_added("Deliver the bags before Wednesday in src/pick.py.",
                            [DEADLINE]) is None
    assert dropped_or_added("Deliver the boxes before Tuesday in src/pick.py.",
                            [DEADLINE]) is None
    assert dropped_or_added("Deliver the bags before Tuesday in src/pick.py.",
                            [DEADLINE]) is not None
    assert not check_support("Deliver the bags before Tuesday in src/pick.py.", [DEADLINE])


JOINED = [
    CALENDAR, SEND, WEEK, DEADLINE,
    "The pilot flew to Paris on Monday and to Rome on Friday in src/air.py.",
    "The forms were filed on Monday and the invoices on Friday in src/pay.py.",
    "Send the notes to the auditor on Monday and the letter on Wednesday in src/office.py.",
]
NOT_JOINED = [
    "Send the notes on Monday or the letter on Wednesday in src/office.py.",
    "Send the notes on Monday and file the letter on Wednesday in src/office.py.",
    "Send the report and the invoice by Friday in src/send.py.",
    "Check the ledger every Tuesday and every Thursday in src/audit.py.",
    "The clerk moved the inspection to Tuesday and the auditor moved the review to Friday "
    "in src/tasks.py.",
    "The flight departed on Monday and arrived on Tuesday in src/travel.py.",
    "Send the notes and the letter in src/office.py.",
]


@pytest.mark.parametrize("text", JOINED)
def test_the_join_of_a_separately_timed_object_is_found(text):
    sent = lex.analyse(text, evidence=True)
    assert timed_object_joins(sent) == frozenset({sent.text.index(" and ") + 1}), text
    assert sent.text[sorted(timed_object_joins(sent))[0]:].startswith("and ")
    assert timed_object_joins(sent) is timed_object_joins(sent)  # read once per sentence


@pytest.mark.parametrize("text", NOT_JOINED)
def test_no_join_without_a_separately_timed_object(text):
    assert timed_object_joins(lex.analyse(text, evidence=True)) == frozenset(), text


def test_joins_of_a_longer_list_and_a_later_sentence_part():
    text = ("Send the notes on Monday and the letter on Wednesday in src/office.py; archive "
            "the ledger by Friday.")
    sent = lex.analyse(text, evidence=True)
    assert timed_object_joins(sent) == frozenset({text.index(" and ") + 1})


# (name, evidence, statement): a limit the statement must keep is still kept.
REFUSED = [
    ("the action date of the object", SEND, "Send the letter in src/office.py."),
    ("the schedule of the object", WEEK, "Check the accounts in src/audit.py."),
    ("the shared verb alone", SEND, "Send them in src/office.py."),
    ("the shared verb, both objects", SEND, "Send the notes and the letter in "
     "src/office.py."),
    ("the shared verb and subject alone", CALENDAR, "The clerk moved them in src/tasks.py."),
    ("a deadline of the whole list", "Send the report and the invoice by Friday in "
     "src/send.py.", "Send the invoice in src/send.py."),
    ("every time of one action", "Check the ledger every Tuesday and every Thursday in "
     "src/audit.py.", "Check the ledger every Tuesday in src/audit.py."),
    ("a second verb of its own", "Send the notes on Monday and file the letter on Wednesday "
     "in src/office.py.", "File the letter on Monday in src/office.py."),
    ("a second subject and verb", "The clerk moved the inspection to Tuesday and the "
     "auditor moved the review to Friday in src/tasks.py.",
     "The auditor moved the review to Tuesday in src/tasks.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), REFUSED, ids=_ids(REFUSED))
def test_a_bound_time_is_never_waived(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    assert dropped_or_added(claim, [evidence]) is not None, name
    assert not check_support(claim, [evidence]), name


# (name, evidence, statement): faithful restatements keep their support.
KEPT = [
    ("a deadline of the whole list", "Send the report and the invoice by Friday in "
     "src/send.py.", "Send the invoice by Friday in src/send.py."),
    ("a past fact selected", "We sent the report on Tuesday and the invoice on Wednesday in "
     "src/send.py.", "We sent the invoice in src/send.py."),
    ("the past second object", "We sent the report on Tuesday and the invoice on Wednesday "
     "in src/send.py.", "We sent the invoice on Wednesday in src/send.py."),
    ("the whole account", CALENDAR, CALENDAR),
    ("a separate verb keeps its time", "Send the notes on Monday and file the letter on "
     "Wednesday in src/office.py.", "File the letter on Wednesday in src/office.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


# -- the real CLI: plan-run, work claim and work submit of a worker's Map -------------------
CLI_ROWS = [
    # (evidence, wrong rewrite, faithful rewrite)
    (CALENDAR, "The clerk moved the review to Tuesday in src/tasks.py.",
     "The clerk moved the review to Friday in src/tasks.py."),
    (SEND, "Send the letter on Monday in src/office.py.",
     "Send the letter on Wednesday in src/office.py."),
    (WEEK, "Check the accounts every Tuesday in src/audit.py.",
     "Check the accounts every Thursday in src/audit.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-717171717171"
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
                          "intent": "Review object times", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def test_map_through_the_cli_prunes_a_lent_time_and_keeps_each_object(tmp_path):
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
    # every faithful rewrite is kept; every swapped one is pruned (an earlier check may
    # name the swapped send day as ``subject`` before the time check names it)
    assert set(pruned) == set(range(n, 2 * n)), data["pruned"]
    assert pruned[n] == pruned[n + 2] == "support.condition", data["pruned"]
    assert pruned[n + 1] in {"support.condition", "support.subject"}, data["pruned"]
