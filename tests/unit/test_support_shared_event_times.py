"""Two events of one subject keep their own times (synthetic).

"The flight departed on Monday and arrived on Tuesday in src/travel.py" dates two actions
of one flight. The subject, a place or an object both clauses share does not let the day of
one action date the other: "The flight arrived on Monday" and "The flight departed on
Tuesday" say something else, and the support check, Map validation and the CLI refuse them
as ``condition``. A faithful restatement of either event alone, a genuine shared deadline,
a list of objects, a same-day pair of actions, a schedule and a plain past report keep their
support.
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

# (name, evidence, wrong rewrite, faithful rewrite): the wrong one dates one action with
# the time the evidence gives the other.
SWAPPED = [
    ("later action, earlier day", "The flight departed on Monday and arrived on Tuesday in "
     "src/travel.py.", "The flight arrived on Monday in src/travel.py.",
     "The flight arrived on Tuesday in src/travel.py."),
    ("earlier action, later day", "The flight departed on Monday and arrived on Tuesday in "
     "src/travel.py.", "The flight departed on Tuesday in src/travel.py.",
     "The flight departed on Monday in src/travel.py."),
    ("function verb and its adverb", "The service restarted on Monday and went offline on "
     "Tuesday in src/jobs.py.", "The service went offline on Monday in src/jobs.py.",
     "The service went offline on Tuesday in src/jobs.py."),
    ("adjective after a copula", "The server started on Tuesday and was online on Wednesday "
     "in src/service.py.", "The server was online on Tuesday in src/service.py.",
     "The server was online on Wednesday in src/service.py."),
    ("two function verbs", "The server went offline on Monday and came back on Wednesday in "
     "src/status.py.", "The server came back on Monday in src/status.py.",
     "The server came back on Wednesday in src/status.py."),
    ("two passives", "The invoice was filed on Monday and paid on Friday in src/pay.py.",
     "The invoice was paid on Monday in src/pay.py.",
     "The invoice was paid on Friday in src/pay.py."),
    ("clock times", "The event started at 09:00 and ended at 11:00 in src/schedule.py.",
     "The event ended at 09:00 in src/schedule.py.",
     "The event ended at 11:00 in src/schedule.py."),
    ("ISO dates", "The store opened on 2026-03-01 and closed on 2026-03-15 in src/sales.py.",
     "The store closed on 2026-03-01 in src/sales.py.",
     "The store closed on 2026-03-15 in src/sales.py."),
    ("a shared object and a leading place", "In src/board.py, the editor drafted the "
     "announcement on Thursday and released it on Saturday.",
     "In src/board.py, the editor released the announcement on Thursday.",
     "In src/board.py, the editor released the announcement on Saturday."),
    ("comma and then", "The batch was queued on Tuesday, then ran on Wednesday in "
     "src/jobs.py.", "The batch ran on Tuesday in src/jobs.py.",
     "The batch ran on Wednesday in src/jobs.py."),
    ("went missing", "The report appeared on Monday and went missing on Wednesday in "
     "src/news.py.", "The report went missing on Monday in src/news.py.",
     "The report went missing on Wednesday in src/news.py."),
    ("first action, second day", "The worker ran on Tuesday and paused on Thursday in "
     "src/tasks.py.", "The worker ran on Thursday in src/tasks.py.",
     "The worker ran on Tuesday in src/tasks.py."),
    # new decoys: other words, other days, a shared project noun
    ("shared project noun", "The ledger project shipped on Monday and stalled on Friday in "
     "src/ledger.py.", "The ledger project stalled on Monday in src/ledger.py.",
     "The ledger project stalled on Friday in src/ledger.py."),
    ("shared object noun, explicit subject", "The clerk printed the invoice on Wednesday and "
     "mailed it on Saturday in src/mail.py.", "The clerk mailed the invoice on Wednesday in "
     "src/mail.py.", "The clerk mailed the invoice on Saturday in src/mail.py."),
    ("relative days", "The cache warmed up yesterday and expired today in src/cache.py.",
     "The cache expired yesterday in src/cache.py.",
     "The cache expired today in src/cache.py."),
    ("description of the subject", "The copy I made on Friday expired on Monday in "
     "src/news.py.", "The copy expired on Friday in src/news.py.",
     "The copy expired on Monday in src/news.py."),
]

# (name, evidence, statement): faithful restatements keep their support.
KEPT = [
    ("a genuine shared deadline", "Review the draft and sign the forms in src/forms.py by "
     "Friday.", "Sign the forms in src/forms.py by Friday."),
    ("a list of objects", "Send the report and the invoice in src/send.py by Friday.",
     "Send the invoice in src/send.py by Friday."),
    ("a same-day pair of actions", "The service restarted and went offline on Monday in "
     "src/jobs.py.", "The service went offline on Monday in src/jobs.py."),
    ("a schedule of the first action", "The job runs every Monday and reports on Friday in "
     "src/job.py.", "The job runs every Monday in src/job.py."),
    ("a plain past report", "We merged the fix on Friday in src/fix.py.",
     "We merged the fix in src/fix.py."),
    ("the whole account", "The flight departed on Monday and arrived on Tuesday in "
     "src/travel.py.", "The flight departed on Monday and arrived on Tuesday in "
     "src/travel.py."),
    ("a description left out", "The copy I made on Friday expired on Monday in src/news.py.",
     "The copy expired on Monday in src/news.py."),
    ("two objects, two days", "Send the report today and the invoice tomorrow in src/send.py.",
     "Send the report today and the invoice tomorrow in src/send.py."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"), SWAPPED, ids=_ids(SWAPPED))
def test_the_day_of_one_action_does_not_date_the_other(name, evidence, wrong, good):
    assert check_support(evidence, [evidence]), name
    # The time reader refuses the swap (the lent day added or the own day dropped); an
    # earlier check may refuse the rewrite first.
    assert dropped_or_added(wrong, [evidence]) is not None, name
    assert not check_support(wrong, [evidence]), name
    assert dropped_or_added(good, [evidence]) is None, name
    assert check_support(good, [evidence]), name


@pytest.mark.parametrize(("name", "evidence", "claim"), KEPT, ids=_ids(KEPT))
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


def test_the_pure_reader_names_the_lent_time():
    flight = "The flight departed on Monday and arrived on Tuesday in src/travel.py."
    assert dropped_or_added("The flight arrived on Monday in src/travel.py.", [flight]) == (
        "added", "Monday")
    assert dropped_or_added("The flight departed on Tuesday in src/travel.py.", [flight]) == (
        "added", "Tuesday")
    assert dropped_or_added("The flight arrived on Tuesday in src/travel.py.", [flight]) is None
    assert dropped_or_added("The flight departed on Monday in src/travel.py.", [flight]) is None
    assert dropped_or_added(flight, [flight]) is None


FIRST = ["opened", "was drafted", "started"]
SECOND = ["closed", "was archived", "went offline"]
DAYS = [("Monday", "Thursday"), ("2026-04-02", "2026-04-09"), ("08:00", "17:30")]


@pytest.mark.parametrize("first", FIRST)
@pytest.mark.parametrize("second", SECOND)
@pytest.mark.parametrize(("one", "two"), DAYS)
def test_each_action_keeps_its_own_time(first, second, one, two):
    at = "at" if ":" in one else "on"
    evidence = (f"The portal {first} {at} {one} and {second} {at} {two} in src/portal.py.")
    assert check_support(evidence, [evidence]), evidence
    for claim in (f"The portal {second} {at} {one} in src/portal.py.",
                  f"The portal {first} {at} {two} in src/portal.py."):
        assert dropped_or_added(claim, [evidence]) is not None, (evidence, claim)
        assert not check_support(claim, [evidence]), (evidence, claim)
    # The time reader keeps each faithful event; other checks judge its place and voice.
    for claim in (f"The portal {first} {at} {one} in src/portal.py.",
                  f"The portal {second} {at} {two} in src/portal.py."):
        assert dropped_or_added(claim, [evidence]) is None, (evidence, claim)


# -- the real CLI: Map validation of a worker's submission ----------------------------------
CLI_ROWS = [
    # (evidence, wrong rewrite, faithful rewrite)
    ("The flight departed on Monday and arrived on Tuesday in src/travel.py.",
     "The flight arrived on Monday in src/travel.py.",
     "The flight arrived on Tuesday in src/travel.py."),
    ("The server started on Tuesday and was online on Wednesday in src/service.py.",
     "The server was online on Tuesday in src/service.py.",
     "The server was online on Wednesday in src/service.py."),
    ("The ledger project shipped on Monday and stalled on Friday in src/ledger.py.",
     "The ledger project shipped on Friday in src/ledger.py.",
     "The ledger project shipped on Monday in src/ledger.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-707070707070"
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


def test_map_through_the_cli_prunes_a_swapped_day_and_keeps_faithful_rewrites(tmp_path):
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
