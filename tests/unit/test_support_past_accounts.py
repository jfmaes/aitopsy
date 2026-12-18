"""A past event's date versus a binding time, and participles in present rules (synthetic).

"The clerk sends signed timesheets ... by Friday" is a present rule: "signed" names a kind of
timesheet, as do "the newly signed report", "to registered managers", "for closed accounts",
"the approved and signed report", "sends verified requests", "3 signed forms" and "keeps it
signed". Leaving the deadline, the start, the window, the schedule or the day out of such a
rule is refused as ``condition`` by the shared support check, Map validation, a proposed
Fold text and the real CLI journey, while the exact restatement keeps its support.

A genuine past account may still leave out the plain date of the event its clause reports
("We merged the parser fix on Friday" -> "We merged the parser fix"), never a deadline, a
start, a hold, a range, a window or a recurrence, a time ahead of the report, the target of
a change or the day of a planned action ("We decided to deploy on Friday"), nor a time under
a negation or a limiting qualifier. A past clause beside a present one lends that one no
exemption ("After we merged the cache, the clerk sends the report on Friday", "The job runs
on Monday because we moved the cron").
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest
from pull_session_fixtures import Cli, answer_pack, write_session
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support, fold_text_support
from aitopsy.policy.support_time import dropped_or_added

# A present rule with a past participle in a different place each time.
RULES = {
    "bare plural after the verb":
        "The clerk sends signed timesheets from src/sales.py to regional managers",
    "adverb after a determiner":
        "The clerk sends the newly signed report from src/sales.py to regional managers",
    "after a preposition":
        "The clerk sends reports from src/sales.py to registered managers",
    "joined adjectives":
        "The clerk sends the approved and signed report from src/sales.py to regional managers",
    "adjectives joined by a comma":
        "The clerk sends the reviewed, signed report from src/sales.py to regional managers",
    "verified requests":
        "The archive sends verified requests from src/sales.py to regional managers",
    "closed accounts":
        "The accounts team archives notices for closed accounts in src/sales.py",
    "after a number":
        "The clerk sends 3 signed forms from src/sales.py to regional managers",
    "after a possessive":
        "The clerk files the managers' signed forms from src/sales.py",
    "opening the sentence":
        "Signed timesheets from src/sales.py go to registered managers",
    "a phrase of the subject":
        "The forms signed by the clerk in src/sales.py are sent to regional managers",
    "an object complement":
        "The clerk keeps it signed in src/sales.py",
    "a plural subject":
        "The clerks send signed timesheets from src/sales.py to regional managers",
    "a pronoun subject":
        "We send signed timesheets from src/sales.py to registered managers",
    "registered after the verb":
        "The desk mails registered letters from src/mail.py to the branch office",
    "a modifier of a value":
        "The cron deletes expired src/cache.py entries for the branch office",
}
LIMITS = {
    "deadline": " by Friday",
    "start": " after Friday",
    "window": " within 10 business days",
    "schedule": " every month",
    "day": " on Friday",
}
CASES = [(f"{name}, {kind}", rule, limit)
         for name, rule in RULES.items() for kind, limit in LIMITS.items()]


@pytest.mark.parametrize(("name", "rule", "limit"), CASES, ids=[c[0] for c in CASES])
def test_a_present_rule_keeps_its_time_whatever_its_participles(name, rule, limit):
    evidence, claim = f"{rule}{limit}.", f"{rule}."
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name
    found = dropped_or_added(claim, [evidence])
    assert found is not None and found[0] == "dropped", (name, found)


# (name, evidence, statement): a past account leaves out the plain date of its event.
NARRATIVE = [
    ("a pronoun subject", "We merged the parser fix in src/parse.py on Friday.",
     "We merged the parser fix in src/parse.py."),
    ("a noun subject", "The importer in src/import.py dropped 40 rows on Monday.",
     "The importer in src/import.py dropped 40 rows."),
    ("a past auxiliary", "The scanner in src/scan.py was repaired on Monday.",
     "The scanner in src/scan.py was repaired."),
    ("a period opening the sentence", "Last month we moved the cache to src/cache.py.",
     "We moved the cache to src/cache.py."),
    ("a day opening the sentence", "On Monday, the importer in src/import.py dropped 40 rows.",
     "The importer in src/import.py dropped 40 rows."),
    ("a modified subject and an object", "The regional managers signed the forms in "
     "src/forms.py on Monday.", "The regional managers signed the forms in src/forms.py."),
    ("a modified subject alone", "The staging migration in src/migrate.py finished on Monday.",
     "The staging migration in src/migrate.py finished."),
    ("a failure", "The nightly export in src/export.py failed on Monday.",
     "The nightly export in src/export.py failed."),
    ("an irregular past", "The build in src/build.py broke on Monday.",
     "The build in src/build.py broke."),
    ("a joined predicate", "We reviewed and approved the forms in src/forms.py on Monday.",
     "We reviewed and approved the forms in src/forms.py."),
    ("a leading clause of its own", "When the import in src/import.py failed on Monday, we "
     "restarted it.", "When the import in src/import.py failed, we restarted it."),
    ("a trailing clause of its own", "We restarted the cache because the import in "
     "src/import.py failed on Monday.", "We restarted the cache because the import in "
     "src/import.py failed."),
    ("a relative clause of its own", "We hired the clerk for src/desk.py, who registered the "
     "users on Friday.", "We hired the clerk for src/desk.py, who registered the users."),
    ("a period after the event", "We fixed the parser in src/parse.py the following week.",
     "We fixed the parser in src/parse.py."),
    ("a time of day", "The deploy of src/app.py finished at noon.",
     "The deploy of src/app.py finished."),
    ("a relative day", "We merged the parser fix in src/parse.py yesterday.",
     "We merged the parser fix in src/parse.py."),
    ("the day of an agreement", "We agreed to the plan for src/app.py on Friday.",
     "We agreed to the plan for src/app.py."),
    ("the day of a decision opening the sentence", "On Friday we decided to deploy src/app.py.",
     "We decided to deploy src/app.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), NARRATIVE, ids=[c[0] for c in NARRATIVE])
def test_a_past_account_may_leave_out_the_plain_date_of_its_event(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])
    assert dropped_or_added(claim, [evidence]) is None, name


# (name, evidence, statement): a past account that drops a time binding what it reports.
BINDING = [
    ("a deadline", "We submitted the reports from src/sales.py to regional managers by Friday.",
     "We submitted the reports from src/sales.py to regional managers."),
    ("a start", "We archived the receipts in src/box.py after Friday.",
     "We archived the receipts in src/box.py."),
    ("a hold", "We kept the cache in src/cache.py until Friday.",
     "We kept the cache in src/cache.py."),
    ("a range", "We ran the import in src/import.py Monday to Friday.",
     "We ran the import in src/import.py."),
    ("a window", "We answered the tickets in src/desk.py within 10 business days.",
     "We answered the tickets in src/desk.py."),
    ("a window after an event", "The request in src/sales.py failed after 30 seconds.",
     "The request in src/sales.py failed."),
    ("a schedule", "We collected the payment records in src/sales.py every Monday.",
     "We collected the payment records in src/sales.py."),
    ("a recurring day", "We collected the payment records in src/sales.py on Mondays.",
     "We collected the payment records in src/sales.py."),
    ("the target of a change", "We moved the release of src/app.py to Friday.",
     "We moved the release of src/app.py."),
    ("a target behind a determiner", "We moved the release of src/app.py to this Friday.",
     "We moved the release of src/app.py."),
    ("a day ahead", "We agreed to ship src/app.py tomorrow.", "We agreed to ship src/app.py."),
    ("the day of a planned action", "We decided to deploy src/app.py on Friday.",
     "We decided to deploy src/app.py."),
    ("the day of a requested action", "We told the clerk to send the report from src/sales.py "
     "on Friday.", "We told the clerk to send the report from src/sales.py."),
    ("a period ahead", "We moved the cache in src/cache.py next week.",
     "We moved the cache in src/cache.py."),
    ("a negation", "We never deployed src/app.py on Friday.", "We never deployed src/app.py."),
    ("an exclusive qualifier", "We only deployed src/app.py on Friday.",
     "We only deployed src/app.py."),
    ("a frequency qualifier", "We usually deployed src/app.py on Friday.",
     "We usually deployed src/app.py."),
]

# (name, evidence, statement): a past clause lends a present one no exemption.
MIXED = [
    ("a leading past clause", "After we merged the cache in src/cache.py, the clerk sends the "
     "signed timesheets on Friday.", "After we merged the cache in src/cache.py, the clerk "
     "sends the signed timesheets."),
    ("a leading past clause without a comma", "After we merged the cache the clerk sends the "
     "report from src/sales.py on Friday.", "After we merged the cache the clerk sends the "
     "report from src/sales.py."),
    ("a trailing past clause", "The job in src/cron.py runs on Monday because we moved the "
     "cron.", "The job in src/cron.py runs because we moved the cron."),
    ("a past relative clause", "The clerk who we hired sends the report from src/sales.py on "
     "Friday.", "The clerk who we hired sends the report from src/sales.py."),
    ("a reported rule", "We agreed that the clerk sends the report from src/sales.py on "
     "Friday.", "We agreed that the clerk sends the report from src/sales.py."),
    ("a present relative clause", "We hired the clerk who sends the report from src/sales.py "
     "on Friday.", "We hired the clerk who sends the report from src/sales.py."),
    ("a past sibling clause", "We merged the fix in src/fix.py and the clerk sends the report "
     "on Friday.", "We merged the fix in src/fix.py and the clerk sends the report."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), BINDING + MIXED,
                         ids=[c[0] for c in BINDING + MIXED])
def test_a_binding_time_is_never_waived_as_a_narrative_date(name, evidence, claim):
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, verdict)
    rows = [{"claim": evidence, "quote": evidence}]
    assert fold_text_support("ADD_DECISION", evidence, rows)
    assert not fold_text_support("ADD_DECISION", claim, rows), name


def test_the_pure_reader_names_the_binding_time_a_past_account_drops():
    past = "We submitted the reports from src/sales.py to regional managers"
    assert dropped_or_added(f"{past}.", [f"{past} by Friday."]) == ("dropped", "by Friday")
    assert dropped_or_added(f"{past}.", [f"{past} every month."]) == ("dropped", "every month")
    assert dropped_or_added(f"{past}.", [f"{past} within 10 business days."]) == (
        "dropped", "within 10 business days")
    assert dropped_or_added(f"{past}.", [f"{past} on Friday."]) is None
    # an invented time is refused whatever the tense
    assert dropped_or_added(f"{past} on Friday.", [f"{past}."]) == ("added", "Friday")
    rule = RULES["bare plural after the verb"]
    assert dropped_or_added(f"{rule}.", [f"{rule} on Friday."]) == ("dropped", "Friday")


# -- Map validation and a proposed Fold text ---------------------------------------------
def _map(text: str, claim: str, anchor: str) -> tuple[object, set[str]]:
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [anchor])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, claim: str, quote: str, anchor: str) -> bool:
    """A proposed Fold ``text`` for one candidate whose Map-kept ``claim`` cites ``quote``."""
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=claim, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([anchor]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


PAST_BINDING = {name: (evidence, claim) for name, evidence, claim in BINDING}
MAP_REFUSED = [
    ("signed timesheets by Friday", f"{RULES['bare plural after the verb']} by Friday.",
     f"{RULES['bare plural after the verb']}."),
    ("registered managers on Friday", f"{RULES['after a preposition']} on Friday.",
     f"{RULES['after a preposition']}."),
    ("the approved and signed report on Friday", f"{RULES['joined adjectives']} on Friday.",
     f"{RULES['joined adjectives']}."),
    ("verified requests after Friday", f"{RULES['verified requests']} after Friday.",
     f"{RULES['verified requests']}."),
    ("a past deadline", *PAST_BINDING["a deadline"]),
    ("a past schedule", *PAST_BINDING["a schedule"]),
]


@pytest.mark.parametrize(("name", "text", "claim"), MAP_REFUSED,
                         ids=[c[0] for c in MAP_REFUSED])
def test_map_and_fold_refuse_the_dropped_time_and_keep_the_exact_control(name, text, claim):
    anchor = next(w.strip(".,") for w in text.split() if w.startswith("src/"))
    exact, _ = _map(text, text, anchor)
    assert exact is not None and exact.claim == text, name
    changed, reasons = _map(text, claim, anchor)
    assert changed is None and "support.condition" in reasons, (name, reasons)
    assert _proposed(text, text, text, anchor)
    assert not _proposed(claim, text, text, anchor), name


def test_map_and_fold_keep_a_past_account_without_its_date():
    text, claim = NARRATIVE[0][1], NARRATIVE[0][2]
    kept, reasons = _map(text, claim, "src/parse.py")
    assert kept is not None and kept.claim == claim, reasons
    assert _proposed(claim, claim, text, "src/parse.py")


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed sentence -> the worker's rewrite without its time
    "The payroll clerk sends signed timesheets from src/payroll.py to registered managers by "
    "Friday.": "The payroll clerk sends signed timesheets from src/payroll.py to registered "
               "managers.",
    "The archive sends the newly verified requests from src/archive.py on Friday.":
        "The archive sends the newly verified requests from src/archive.py.",
    "The accounts team archives notices for closed accounts in src/accounts.py every month.":
        "The accounts team archives notices for closed accounts in src/accounts.py.",
    "We submitted the signed reports from src/sales.py to the regional managers by Friday.":
        "We submitted the signed reports from src/sales.py to the regional managers.",
}
PAST = "We merged the parser fix in src/parse.py on Friday."
PAST_CLAIM = "We merged the parser fix in src/parse.py."


def test_the_cli_journey_prunes_each_dropped_time_and_delivers_the_controls(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([*JOURNEY, PAST], start=1):
        write_session(home, n, workspace, typed, f"Noted the office rule {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    # Each rule comes with the worker's rewrite first and the exact sentence as its control;
    # the past account comes without its date alone.
    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "past-accounts")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact]
            else:
                assert exact["quote"] == PAST
                exact["claim"] = PAST_CLAIM
        reply.write_text(json.dumps(answer), encoding="utf-8")
        submitted = cli("work", "submit", lease["lease_id"], str(reply))
        pruned += submitted.get("pruned", [])
    assert sorted((p["candidate_index"], p["reason"]) for p in pruned) == [
        (0, "support.condition")] * len(JOURNEY), pruned

    result = cli("run", "--plan", run)
    assert result["status"] == "COMPLETED", result
    report = cli("verify", "--run", run, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    assert cli("replay", "--verify")["ok"]

    with contextlib.closing(sqlite3.connect(kb.as_uri() + "?mode=ro", uri=True)) as sink:
        bodies = "\n".join(body for (body,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'"))
    for typed, rewrite in JOURNEY.items():
        assert typed in bodies and rewrite not in bodies, typed
    assert PAST_CLAIM in bodies

    # Every delivered note reopens the exact typed sentence it cites, in its own project.
    key = project_key_for_path(str(workspace))
    for query, typed in (("payroll clerk timesheets", next(iter(JOURNEY))),
                         ("parser fix merged", PAST)):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)


def test_sentence_lookup_does_not_rehash_every_token(monkeypatch):
    sentence = lex.analyse("The job retained 12 files in src/archive.py last week.")
    assert sentence.tokens and sentence.literals

    def unexpected_walk(_item):
        raise AssertionError("a lookup must not traverse the parsed sentence")

    monkeypatch.setattr(lex.Token, "__hash__", unexpected_walk)
    monkeypatch.setattr(lex.Literal, "__hash__", unexpected_walk)
    saved = {sentence: "first"}
    assert saved[replace(sentence)] == "first"


def test_cache_key_still_compares_every_part_of_the_reading():
    sentence = lex.analyse("The job retained 12 files in src/archive.py last week.")
    alternatives = (
        replace(sentence, negated=tuple(not flag for flag in sentence.negated)),
        replace(sentence, directive=not sentence.directive),
        replace(sentence, question=not sentence.question),
        replace(sentence, literals=sentence.literals[::-1]),
    )
    readings = (sentence, *alternatives)
    saved = {s: i for i, s in enumerate(readings)}
    assert len(saved) == len(readings)
    assert [saved[replace(s)] for s in readings] == list(range(len(readings)))


def test_reading_past_accounts_stays_bounded():
    items = ", ".join(f"the newly signed form{i} for registered user{i} in src/f{i}.py"
                      for i in range(150))
    rule = f"The clerk sends {items} on Friday."
    past = f"We merged {items} on Friday."
    start = time.perf_counter()
    for _ in range(3):
        assert not check_support(rule.replace(" on Friday", ""), [rule])
        assert check_support(past.replace(" on Friday", ""), [past])
        assert not check_support(past.replace(" on Friday", ""), [past.replace(
            " on Friday", " by Friday")])
    assert time.perf_counter() - start < 5.0
