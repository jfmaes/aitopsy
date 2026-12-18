"""An instruction's occurrence count after its object keeps its support (synthetic).

"Retry the upload twice" was shortened to "Retry the upload" and still passed: the count
was bound to the nearest word before it ("upload"), not to the instruction's action, so
the comparison read it as a report's secondary count. The force comparison now traces the
action that opens the count's clause across an object, its modifiers or an adverb, also
after a coordinator and in a question, and binds the count to it. A count bound to a
different object's action is not borrowed either. Faithful controls keep their support:
the exact sentence, digits for words, a past report that drops its count, a conjunction
"once", a rate and a separate clause left out. The real CLI journey refuses each rewrite
and delivers the controls. Synthetic data only; nothing reads a real home or service.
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

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.policy import support
from aitopsy.policy import support_force as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import Evidence, check_support


def _whole(text: str) -> Evidence:
    return Evidence(text, context=text, offset=0, author="human_typed")


# (name, evidence, restatement that drops the instruction's count)
DROPPED = [
    ("object then twice", "Resend the invoice twice in src/bill.py before closing the day.",
     "Resend the invoice in src/bill.py before closing the day."),
    ("modified object then thrice", "Stamp the signed delivery note thrice in src/post.py.",
     "Stamp the signed delivery note in src/post.py."),
    ("digits and times", "Probe the primary replica link 5 times in src/db.py before "
     "promotion.", "Probe the primary replica link in src/db.py before promotion."),
    ("words and times", "Rinse the sample tube three times in src/lab.py before use.",
     "Rinse the sample tube in src/lab.py before use."),
    ("once after an object", "Rebuild the search index once in src/idx.py before "
     "shutdown.", "Rebuild the search index in src/idx.py before shutdown."),
    ("adverb between", "Knock the vault door firmly twice in src/vault.py.",
     "Knock the vault door firmly in src/vault.py."),
    ("coordinated command", "Open the ledger in src/book.py and stamp the summary twice.",
     "Open the ledger in src/book.py and stamp the summary."),
    ("after a leading comma", "Before failover, probe the standby node twice in src/ha.py.",
     "Before failover, probe the standby node in src/ha.py."),
    ("question", "Could you rinse the sample tube twice in src/lab.py?",
     "Could you rinse the sample tube in src/lab.py?"),
    ("coordinated question", "Could you open the ledger and stamp the summary twice in "
     "src/book.py?", "Could you open the ledger and stamp the summary in src/book.py?"),
]

# (name, evidence, restatement that gives one object's count to another action)
MISATTRIBUTED = [
    ("other action's count", "Stamp the release manifest twice and file the release "
     "manifest once in src/rel.py.", "File the release manifest twice in src/rel.py."),
]

# (name, evidence, faithful restatement)
FAITHFUL = [
    ("exact", "Resend the invoice twice in src/bill.py before closing the day.",
     "Resend the invoice twice in src/bill.py before closing the day."),
    ("digits for words", "Rinse the sample tube three times in src/lab.py before use.",
     "Rinse the sample tube 3 times in src/lab.py before use."),
    ("words for digits", "Probe the primary replica link 5 times in src/db.py before "
     "promotion.", "Probe the primary replica link five times in src/db.py before "
     "promotion."),
    ("twice as two times", "Stamp the signed delivery note twice in src/post.py.",
     "Stamp the signed delivery note two times in src/post.py."),
    ("past report without subject", "Sent the invoice twice in src/bill.py before "
     "closing.", "Sent the invoice in src/bill.py before closing."),
    ("regular past report", "Probed the replica link 5 times in src/db.py.",
     "Probed the replica link in src/db.py."),
    ("past report with subject", "The clerk stamped the delivery note twice in "
     "src/post.py.", "The clerk stamped the delivery note in src/post.py."),
    ("pronoun past report", "We rinsed the sample tube three times in src/lab.py.",
     "We rinsed the sample tube in src/lab.py."),
    ("conjunction once", "Rebuild the search index in src/idx.py once the import ends.",
     "Once the import ends, rebuild the search index in src/idx.py."),
    ("rate kept", "Rotate the signing keys in src/keys.py twice a year.",
     "Rotate the signing keys in src/keys.py twice a year."),
    ("present report with a pronoun", "We probe the replica link twice in src/db.py.",
     "We probe the replica link in src/db.py."),
    ("shared subject, coordinated report", "The clerk opens the ledger and stamps the "
     "summary twice in src/book.py.", "The clerk opens the ledger and stamps the summary "
     "in src/book.py."),
    ("time after a preposition", "Lock the records room in src/rooms.py after 6 pm.",
     "Lock the records room in src/rooms.py after 6pm."),
    ("count kept, other command left out", "Open the ledger in src/book.py and stamp the "
     "summary twice.", "Stamp the summary twice in src/book.py."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), DROPPED, ids=[c[0] for c in DROPPED])
def test_a_dropped_instruction_count_is_refused(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict and verdict.reason == "condition", (name, verdict.describe())
    found = [tuple(s) for s in sf.shifts(lex.analyse(claim), lex.analyse(evidence,
                                                                          evidence=True))]
    assert any(s[:2] == ("dropped", "quantifier") for s in found), (name, found)


@pytest.mark.parametrize(("name", "evidence", "claim"), MISATTRIBUTED,
                         ids=[c[0] for c in MISATTRIBUTED])
def test_another_actions_count_is_not_borrowed(name, evidence, claim):
    verdict = check_support(claim, [_whole(evidence)])
    assert not verdict, (name, verdict.describe())
    found = [tuple(s) for s in sf.shifts(lex.analyse(claim), lex.analyse(evidence,
                                                                          evidence=True))]
    assert ("exchange", "quantifier", ("twice", "once")) in found, (name, found)


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_a_faithful_restatement_keeps_support(name, evidence, claim):
    assert check_support(evidence, [_whole(evidence)]), name
    verdict = check_support(claim, [_whole(evidence)])
    assert verdict, (name, verdict.describe())
    assert not sf.shifts(lex.analyse(claim), lex.analyse(evidence, evidence=True)), name


def test_the_count_is_bound_to_the_opening_action():
    sent = lex.analyse("Probe the primary replica link 5 times in src/db.py.", evidence=True)
    (value,) = sf._values(sent)
    assert value.verb == lex.stem("probe") and value.instructed, value
    assert lex.stem("probe") in value.anchor, value
    report = lex.analyse("The clerk stamped the note twice in src/post.py.", evidence=True)
    (value,) = sf._values(report)
    assert not value.instructed, value  # a subject opens the clause: no action is traced


def test_finding_the_subject_of_each_count_does_not_rescan_the_whole_list():
    class Counted(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    text = "; ".join(f"stamp the card{i} twice in src/cards{i}.py" for i in range(90))
    parsed = lex.analyse(text, evidence=True)
    tokens, literals = Counted(parsed.tokens), Counted(parsed.literals)
    sent = replace(parsed, tokens=tokens, literals=literals)
    for i, count in enumerate(parsed.literals[::2]):
        assert count.surface == "twice"
        assert support._subject(sent, count) == {"stamp", f"card{i}"}
        assert not support._subject(sent, parsed.literals[2 * i + 1])
    assert tokens.scans <= 2 and literals.scans <= 2


def test_tracing_the_action_stays_bounded():
    # A long object is read only within a short window, and many counted commands each
    # trace their own action.
    words = " ".join(f"part{i}" for i in range(4000))
    long = lex.analyse(f"Stamp the {words} twice in src/post.py.", evidence=True)
    steps = "; ".join(f"stamp the note{i} twice in src/p{i}.py" for i in range(300))
    many = f"Stamp the cover twice; {steps}."
    start = time.perf_counter()
    for _ in range(3):
        assert [v.verb for v in sf._values(long)] == ["part3999"]
        assert check_support(many, [_whole(many)])
        assert len(sf._values(lex.analyse(many, evidence=True))) == 301
    assert time.perf_counter() - start < 5.0


# -- the real CLI: pull worker -> map -> fold -> verify -> sync -> search -> show ----------
JOURNEY = {  # a typed instruction -> the worker's rewrite that drops its count
    "Resend the invoice twice in src/bill.py before closing the day.":
        "Resend the invoice in src/bill.py before closing the day.",
    "Probe the primary replica link 5 times in src/db.py before promotion.":
        "Probe the primary replica link in src/db.py before promotion.",
}
FAITHFUL_ALT = ("Probe the primary replica link 5 times in src/db.py before promotion.",
                "Probe the primary replica link five times in src/db.py before promotion.")
SHORTER = ("The clerk stamped the delivery note twice in src/post.py.",
           "The clerk stamped the delivery note in src/post.py.")


def test_the_cli_journey_prunes_each_dropped_count_and_delivers_the_controls(tmp_path: Path):
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    home, workspace = tmp_path / "home", tmp_path / "projects" / "office"
    for n, typed in enumerate([*JOURNEY, SHORTER[0]], start=1):
        write_session(home, n, workspace, typed, f"Noted the office step {n}.")
    run = cli("plan-run", "--root", str(home))["plan_id"]

    pruned: list[dict] = []
    reply = tmp_path / "reply.json"
    while lease := cli("work", "claim", "--run", run, "--worker", "imperative-counts")["lease"]:
        answer = answer_pack(lease)
        for unit in answer["dispositions"]:
            exact = unit["candidates"][0]
            if exact["quote"] in JOURNEY:
                extra = ([{**exact, "claim": FAITHFUL_ALT[1]}]
                         if exact["quote"] == FAITHFUL_ALT[0] else [])
                unit["candidates"] = [{**exact, "claim": JOURNEY[exact["quote"]]}, exact,
                                      *extra]
            else:
                assert exact["quote"] == SHORTER[0]
                exact["claim"] = SHORTER[1]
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
    assert SHORTER[1] in bodies

    key = project_key_for_path(str(workspace))
    for query, typed in (("resend invoice", next(iter(JOURNEY))),
                         ("clerk stamped delivery note", SHORTER[0])):
        found = cli("search", query, "--project", key)
        opened = [cli("show", r["span_ref"]) for r in found["results"]
                  if r["source"] == "kb" and r["span_ref"]]
        assert any(o["verified"] and o["text"] == typed and o["project_id"] == key
                   for o in opened), (query, found)
