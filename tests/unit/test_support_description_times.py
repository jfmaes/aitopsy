"""A time inside a subject's description dates that description, not the main verb (synthetic).

"The clerk who reviewed the draft by Monday sends the report" gives the review its deadline:
the clerk sends the report with no deadline at all. The description may stand between
commas, brackets or dashes, or follow its noun with no punctuation, and a later clause may
carry a plural subject with a bare object ("after the auditors review data by Friday"). A
rewrite that lends such a time to the main action says something else and is refused as
``condition``; one that leaves the description out with its time keeps its support, and a
genuine time of the main action is still kept and cannot be dropped.

:func:`aitopsy.policy.support_time.contact_starts` names where a subject opens a relative
clause without "that" after a noun of the object ("the report the auditor approved"), the
boundary the actor reader shares with the time reader.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_main_clause, support_predicates
from aitopsy.policy import support_time as timing
from aitopsy.policy.support import check_support
from aitopsy.policy.support_time import contact_starts, dropped_or_added

NOTIFY = "sends the report in src/notify.py"

# (name, evidence, wrong rewrite, faithful rewrite)
DESCRIBED = [
    ("relative, no commas, a deadline", f"The clerk who reviewed the draft by Monday {NOTIFY}.",
     f"The clerk {NOTIFY} by Monday.", f"The clerk {NOTIFY}."),
    ("relative between commas, a schedule", f"The clerk, who checks the queue every hour, "
     f"{NOTIFY}.", f"The clerk {NOTIFY} every hour.", f"The clerk {NOTIFY}."),
    ("relative in brackets, a deadline", f"The clerk (who checked the draft by Friday) "
     f"{NOTIFY}.", f"The clerk {NOTIFY} by Friday.", f"The clerk {NOTIFY}."),
    ("relative between dashes, a date", f"The clerk - who reviews the forms on Monday - "
     f"{NOTIFY}.", f"The clerk {NOTIFY} on Monday.", f"The clerk {NOTIFY}."),
    ("relative, no commas, a count per week", f"The clerk who signs the invoices twice a week "
     f"{NOTIFY}.", f"The clerk {NOTIFY} twice a week.", f"The clerk {NOTIFY}."),
    ("plural subject, no commas", "The clerks who review the forms by Friday send the report "
     "in src/notify.py.", "The clerks send the report in src/notify.py by Friday.",
     "The clerks send the report in src/notify.py."),
    ("plural subject between commas, a clock time", "The operators, who rotate the keys at "
     "18:00, archive the logs in src/logs.py.", "The operators archive the logs in "
     "src/logs.py at 18:00.", "The operators archive the logs in src/logs.py."),
    ("past participle description in brackets", "The auditor (who approved the plan before "
     "noon) closes the ticket in src/tickets.py.", "The auditor closes the ticket in "
     "src/tickets.py before noon.", "The auditor closes the ticket in src/tickets.py."),
    ("plural subject, bare object, a deadline", "Send the form in src/form.py after the "
     "auditors review data by Friday.", "Send the form in src/form.py by Friday.",
     "Send the form in src/form.py."),
    ("plural subject, bare object, a clock", "Send the form in src/form.py after the engineers "
     "verify access by noon.", "Send the form in src/form.py by noon.",
     "Send the form in src/form.py."),
    ("plural subject, bare object, a date", "Send the form in src/form.py after the analysts "
     "review traffic on Monday.", "Send the form in src/form.py on Monday.",
     "Send the form in src/form.py."),
    ("plural subject, bare object, a relative", "Archive the ledger in src/ledger.py that the "
     "clerks sign data on Mondays.", "Archive the ledger in src/ledger.py on Mondays.",
     "Archive the ledger in src/ledger.py."),
]

# (name, evidence, faithful rewrite, rewrite that drops the main time): the main action keeps
# its own time beside a description.
MAIN_TIMES = [
    ("main deadline after a description", f"The clerk who reviewed the draft {NOTIFY} by "
     "Monday.", f"The clerk {NOTIFY} by Monday.", f"The clerk {NOTIFY}."),
    ("main schedule after a bracketed description", f"The clerk (who checks the queue) "
     f"{NOTIFY} every hour.", f"The clerk {NOTIFY} every hour.", f"The clerk {NOTIFY}."),
    ("leading time over a described subject", f"By Friday, the clerk who reviewed the draft "
     f"{NOTIFY}.", f"The clerk {NOTIFY} by Friday.", f"The clerk {NOTIFY}."),
    ("main time beside a timed description", f"The clerk, who checks the queue every hour, "
     f"{NOTIFY} on Monday.", f"The clerk {NOTIFY} on Monday.", f"The clerk {NOTIFY}."),
    ("plural main deadline after a bare-object clause", "Send the form in src/form.py by noon "
     "after the auditors review data.", "Send the form in src/form.py by noon.",
     "Send the form in src/form.py."),
]

# (name, evidence, rewrite without the time): a noun phrase after a subordinator opens no
# clause, so its time stays on the main action and cannot be dropped.
NOMINAL = [
    ("a plural noun phrase", "Close the ticket in src/tickets.py after the reviews on Friday.",
     "Close the ticket in src/tickets.py after the reviews."),
    ("a gerund compound", "Send the form in src/form.py after the managers meeting on Friday.",
     "Send the form in src/form.py after the managers meeting."),
    ("a possessive noun phrase", "Send the form in src/form.py after the auditors' review on "
     "Friday.", "Send the form in src/form.py after the auditors' review."),
    ("a plural compound", "Send the form in src/form.py after the sales reports on Monday.",
     "Send the form in src/form.py after the sales reports."),
]


def _ids(rows: list[tuple]) -> list[str]:
    return [row[0] for row in rows]


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"), DESCRIBED, ids=_ids(DESCRIBED))
def test_a_description_time_is_not_lent_to_the_main_verb(name, evidence, wrong, good):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(wrong, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    assert (dropped_or_added(wrong, [evidence]) or ("",))[0] == "added", name


@pytest.mark.parametrize(("name", "evidence", "wrong", "good"), DESCRIBED, ids=_ids(DESCRIBED))
def test_leaving_the_description_out_with_its_time_keeps_support(name, evidence, wrong, good):
    assert dropped_or_added(good, [evidence]) is None, name
    verdict = check_support(good, [evidence])
    assert verdict, (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "good", "dropped"), MAIN_TIMES,
                         ids=_ids(MAIN_TIMES))
def test_a_main_time_stays_on_the_main_verb(name, evidence, good, dropped):
    assert check_support(evidence, [evidence]), name
    assert check_support(good, [evidence]), name
    verdict = check_support(dropped, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)


@pytest.mark.parametrize(("name", "evidence", "dropped"), NOMINAL, ids=_ids(NOMINAL))
def test_a_nominal_phrase_opens_no_clause(name, evidence, dropped):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(dropped, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)


@pytest.mark.parametrize("subject", ["the auditors", "the engineers", "the night operators",
                                     "our analysts"])
@pytest.mark.parametrize("verb", ["review", "verify", "export", "approve"])
@pytest.mark.parametrize("obj", ["data", "access", "traffic", "payroll"])
@pytest.mark.parametrize("when", ["by Friday", "on Monday", "before 16:00 UTC", "every Monday"])
def test_a_plural_subject_with_a_bare_object_keeps_its_time(subject, verb, obj, when):
    evidence = f"Send the form in src/form.py after {subject} {verb} {obj} {when}."
    lent = dropped_or_added(f"Send the form in src/form.py {when}.", [evidence])
    assert (lent or ("",))[0] == "added", evidence
    assert dropped_or_added("Send the form in src/form.py.", [evidence]) is None, evidence


@pytest.mark.parametrize("subject", ["The clerk", "The clerks", "Our auditor", "The managers"])
@pytest.mark.parametrize("frame", ["{s} who {v} the draft {t} {m}",
                                   "{s}, who {v} the draft {t}, {m}",
                                   "{s} (who {v} the draft {t}) {m}",
                                   "{s} - who {v} the draft {t} - {m}"])
@pytest.mark.parametrize("when", ["by Monday", "on Friday", "every hour", "twice a week"])
def test_every_description_form_keeps_its_time(subject, frame, when):
    plural = subject.endswith("s")
    verb, main = ("review", "send") if plural else ("reviews", "sends")
    text = frame.format(s=subject, v=verb, t=when, m=f"{main} the report in src/notify.py")
    evidence = text[0].upper() + text[1:] + "."
    bare = f"{subject} {main} the report in src/notify.py"
    assert (dropped_or_added(f"{bare} {when}.", [evidence]) or ("",))[0] == "added", evidence
    assert dropped_or_added(f"{bare}.", [evidence]) is None, evidence


# -- the shared boundary: a subject that opens a relative clause without "that" --------------
def _at(text: str, *words: str) -> frozenset[int]:
    norm = lex.analyse(text).text
    return frozenset(norm.index(word) for word in words)


CONTACTS = [
    "The clerk archived the report the auditor approved in src/jobs.py.",
    "Send the report in src/report.py the auditor reviewed on Monday.",
    "Publish the notes in src/notes.py the editors approve by Thursday.",
    "Archive the ledger in src/ledger.py the clerk signs every Monday.",
    "We keep the forms our managers signed in src/forms.py.",
    "Send the file to the vendor the auditors hired last year.",
]
CONTACT_AT = ["the auditor approved", "the auditor reviewed", "the editors approve",
              "the clerk signs", "our managers", "the auditors hired"]

NO_CONTACT = [
    "Give the auditor the report on Monday.",
    "Send the clerk the forms in src/forms.py by Friday.",
    "The clerk the auditor hired sends the report in src/notify.py.",
    "The managers the board appointed archive the logs.",
    "Send the report to the auditor on Monday.",
    "Move the forms into the archive by Friday.",
    "Send the report this Friday.",
    "Archive the logs the next Monday.",
    "Send the report the Friday after the audit.",
    "Archive the logs this week.",
    "The clerk who reviewed the draft by Monday sends the report.",
    "Send the report that the auditor reviewed.",
]


@pytest.mark.parametrize(("text", "at"), list(zip(CONTACTS, CONTACT_AT, strict=True)))
def test_contact_starts_names_a_subject_after_an_object_noun(text, at):
    sent = lex.analyse(text, evidence=True)
    assert contact_starts(sent) == _at(text, at), text


@pytest.mark.parametrize("text", NO_CONTACT)
def test_contact_starts_ignores_objects_subjects_prepositions_and_calendars(text):
    assert contact_starts(lex.analyse(text, evidence=True)) == frozenset(), text


def test_contact_starts_is_pure_cached_and_reads_no_clauses(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("contact_starts read a clause, role or aside")

    for name in ("_clause_edges", "_opened_clauses", "_leading_clause", "_bounds"):
        monkeypatch.setattr(timing, name, refuse)
    monkeypatch.setattr(support_main_clause, "reading", refuse)
    monkeypatch.setattr(support_main_clause, "changed", refuse)
    monkeypatch.setattr(support_main_clause, "subject_span", refuse, raising=False)
    monkeypatch.setattr(support_predicates, "changed", refuse, raising=False)
    timing.contact_starts.cache_clear()
    text = "The clerk archived the invoice the vendor approved in src/billing.py."
    sent = lex.analyse(text, evidence=True)
    first = contact_starts(sent)
    assert isinstance(first, frozenset) and first == _at(text, "the vendor approved")
    assert contact_starts(sent) is first
    assert timing.contact_starts.cache_info().hits >= 1


def test_the_time_reader_uses_the_contact_boundary():
    evidence = "The clerk archived the report in src/jobs.py the auditor approved by Friday."
    assert dropped_or_added("The clerk archived the report in src/jobs.py.", [evidence]) is None
    lent = dropped_or_added("The clerk archived the report in src/jobs.py by Friday.", [evidence])
    assert (lent or ("",))[0] == "added"


def test_a_long_sentence_reads_each_description_once(monkeypatch):
    calls: list[str] = []
    real = getattr(support_main_clause, "subject_span", None)
    assert real is not None, "support_main_clause.subject_span has not appeared yet"

    def counted(sent):
        calls.append(sent.text)
        return real(sent)

    monkeypatch.setattr(support_main_clause, "subject_span", counted)
    tail = " and ".join(f"archive the ledger in src/l{k}.py on Monday" for k in range(60))
    evidence = f"The clerk who reviewed the draft by Friday sends the report, then {tail}."
    began = time.perf_counter()
    for _ in range(3):
        dropped_or_added(f"The clerk sends the report, then {tail}.", [evidence])
    assert time.perf_counter() - began < 10
    assert len(calls) == len(set(calls)), "subject_span was asked twice for one sentence"


# -- the real CLI: Map validation of a worker's submission ----------------------------------
CLI_ROWS = [
    (f"The clerk who reviewed the draft by Monday {NOTIFY}.", f"The clerk {NOTIFY} by Monday.",
     f"The clerk {NOTIFY}."),
    ("The operators (who rotate the keys every hour) archive the logs in src/logs.py.",
     "The operators archive the logs in src/logs.py every hour.",
     "The operators archive the logs in src/logs.py."),
    ("Send the form in src/form.py after the auditors review data by Friday.",
     "Send the form in src/form.py by Friday.", "Send the form in src/form.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-616161616161"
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
                          "intent": "Review description times", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def test_map_through_the_cli_prunes_a_lent_description_time(tmp_path):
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
