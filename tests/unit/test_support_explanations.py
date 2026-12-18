"""An explanation attached to a supported statement needs its own support (plan item 151).

"Keep retries at 3 in src/retry.py." never supports the same instruction with a cause,
a purpose, a biography of a person or a second fact attached ("because Kenji, a former
pilot, prefers it", "to comply with the contract", "Mira, a former auditor, reviews",
"and hired a pilot"). The words of the explanation are checked apart from the main
clause against the genuine quotes only, so an earlier generated claim never supplies a
reason. Shortened, reordered and separately quoted reasons, a reason the cited text
states in another form, time information, command options and ordinary destinations
keep their support. Every session, state directory, config and sink is synthetic and
under ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_explanations as explanations
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support, fold_text_support

RETRY = "Keep retries at 3 in src/retry.py."
AUDIT = "Enable audit logging in src/audit.py."
ARCHIVE = "Keep the office archive in src/archive.py because the auditors require weekly reports."
LEDGER = "Mira reviews requested changes in src/ledger.py."
TEAM = "The team chose a weekly meeting in src/team.py."

ALTERED = [
    # an invented cause, after or before the instruction, with every marker
    (RETRY, "Keep retries at 3 in src/retry.py because Kenji, a former pilot, prefers it."),
    (RETRY, "Keep retries at 3 in src/retry.py because the vendor contract requires it."),
    (AUDIT, "Enable audit logging in src/audit.py because the board requires it."),
    (AUDIT, "Because the courier asked, enable audit logging in src/audit.py."),
    (AUDIT, "Enable audit logging in src/audit.py due to a request from the chair."),
    (AUDIT, "Enable audit logging in src/audit.py because Sofia is a retired lawyer."),
    ("The team closed the office in src/dispatch.py.",
     "The team closed the office in src/dispatch.py because a pipe burst."),
    ("Keep the archive in src/dispatch.py.",
     "Keep the archive in src/dispatch.py since the owners asked for a copy."),
    (TEAM, "The team chose a weekly meeting in src/team.py due to a vacancy."),
    # an invented purpose
    (AUDIT, "Enable audit logging in src/audit.py to comply with the contract."),
    (AUDIT, "Enable audit logging in src/audit.py to avoid a lost receipt."),
    (AUDIT, "Enable audit logging in src/audit.py so that payroll can inspect the records."),
    (AUDIT, "Enable audit logging in src/audit.py in order to satisfy the insurer."),
    ("The team added notes to src/x.py.",
     "The team added notes to src/x.py for compliance reasons."),
    # a supported reason with more added to it
    (ARCHIVE, "Keep the office archive in src/archive.py because the auditors require "
              "weekly reports and the buyer insisted."),
    # a biography or a second fact attached to a supported statement
    (LEDGER, "Mira, a former auditor, reviews requested changes in src/ledger.py."),
    (LEDGER, "Mira, who once ran a bakery, reviews requested changes in src/ledger.py."),
    (TEAM, "The team chose a weekly meeting in src/team.py and hired a pilot."),
    # many words of the explanation repeat the instruction; the new one is unsupported
    ("Keep the file in src/dispatch.py because the printer needs it.",
     "Keep the file in src/dispatch.py because the printer will recycle the file."),
]

KEPT = [
    # the instruction alone, exact or with its reason dropped
    (ARCHIVE, "Keep the office archive in src/archive.py."),
    (ARCHIVE, ARCHIVE),
    # a shortened or reordered genuine reason
    (ARCHIVE, "Keep the office archive in src/archive.py because the auditors require reports."),
    (ARCHIVE, "Because the auditors require weekly reports, keep the office archive in "
              "src/archive.py."),
    # the cited text gives the reason in another form or in a separate sentence
    ("The auditors require weekly reports, so keep the office archive in src/archive.py.",
     ARCHIVE),
    ("Keep the office archive in src/archive.py. The auditors require weekly reports.",
     ARCHIVE),
    ("Keep retries at 3 in src/retry.py, as the vendor contract requires.",
     "Keep retries at 3 in src/retry.py because the vendor contract requires it."),
    ("Enable audit logging in src/audit.py so that payroll can inspect the records.",
     "Enable audit logging in src/audit.py so payroll can inspect records."),
    # a shortened biography already present in the source
    ("Mira, a former auditor at the harbour office, reviews requested changes in "
     "src/ledger.py.",
     "Mira, a former auditor, reviews requested changes in src/ledger.py."),
    ("The manager, a former teacher, requested a review in src/dispatch.py.",
     "The manager requested a review in src/dispatch.py."),
    # a genuinely supported joined claim
    ("The team chose a weekly meeting in src/team.py and hired a pilot.",
     "The team chose a weekly meeting in src/team.py and hired a pilot."),
    # time information, command options and destinations are no explanation
    ("Since 2024-03-01 keep retries at 3 in src/retry.py.",
     "Keep retries at 3 in src/retry.py since 2024-03-01."),
    ("Run pytest with --maxfail=2 to stop early in src/ci.py.",
     "Run pytest with --maxfail=2 in src/ci.py to stop early."),
    ("Move the logs to the archive in src/x.py.", "Move the logs to the archive in src/x.py."),
]


@pytest.mark.parametrize(("quote", "claim"), ALTERED)
def test_an_unsupported_explanation_is_refused(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert not verdict, claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_supported_explanation_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())


@pytest.mark.parametrize("quote", sorted({q for q, _ in ALTERED + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_the_hook_names_the_marker_and_the_unsupported_word() -> None:
    cited = [lex.analyse(RETRY, evidence=True)]
    claim = lex.analyse("Keep retries at 3 in src/retry.py because the vendor contract "
                        "requires it.")
    assert explanations.unsupported(claim, cited) == ("because", "vendor")
    assert explanations.unsupported(lex.analyse(RETRY), cited) is None
    assert explanations.unsupported(claim, []) is None
    bio = lex.analyse("Mira, a former auditor, reviews requested changes in src/ledger.py.")
    assert explanations.unsupported(bio, [lex.analyse(LEDGER, evidence=True)]) == (
        ",", "former")


def test_earlier_generated_wording_never_supplies_a_reason() -> None:
    reasoned = "Keep retries at 3 in src/retry.py because the vendor contract requires it."
    # A Fold claim (a paraphrase) carrying a reason its own quote does not state.
    assert not fold_text_support("ADD_DECISION", reasoned, [{"claim": reasoned, "quote": RETRY}])
    assert fold_text_support("ADD_DECISION", RETRY, [{"claim": reasoned, "quote": RETRY}])
    # A genuine quote with the reason still supports a Fold paraphrase of it.
    quoted = "Keep retries at 3 in src/retry.py because the vendor contract requires it."
    assert fold_text_support("ADD_DECISION", "Keep retries at 3 in src/retry.py because "
                             "the contract requires it.",
                             [{"claim": "Keep retries at 3 in src/retry.py.", "quote": quoted}])


def test_evidence_from_several_sentences_is_read_together() -> None:
    quotes = ["Keep retries at 3 in src/retry.py.", "The vendor contract requires it."]
    claim = "Keep retries at 3 in src/retry.py because the vendor contract requires it."
    assert check_support(claim, quotes)
    assert not check_support(claim.replace("vendor", "landlord"), quotes)


FURTHER_ALTERED = [
    # a purpose whose verb takes a bare noun, after or before the fact
    ("We track inventory in src/stock.py for every store.",
     "We track inventory in src/stock.py to prevent fraud."),
    ("We kept the same storage engine in src/cache.py.",
     "We kept the same storage engine in src/cache.py to reduce costs."),
    ("We kept the same storage engine in src/cache.py.",
     "To reduce costs, we kept the same storage engine in src/cache.py."),
    # an attribution to a person the cited text never names
    ("The team set the interval to five minutes in src/jobs.py.",
     "The team set the interval to five minutes in src/jobs.py on behalf of Alex."),
    ("The team set the interval to five minutes in src/jobs.py.",
     "The team set the interval to five minutes in src/jobs.py at the request of Alex."),
    # an appended command with a verb the predicate reader does not know
    ("Use three copies for all reports in src/doc.py.",
     "Use three copies for all reports in src/doc.py and rotate the keys."),
    # a role claim between commas opened by a possessive
    ("Tara presented the charts in src/finance.md on Tuesday.",
     "Tara, our chief accountant, presented the charts in src/finance.md on Tuesday."),
]

FURTHER_KEPT = [
    ("We track inventory in src/stock.py for every store.",
     "We track inventory in src/stock.py for every store."),
    ("We track inventory in src/stock.py to prevent fraud.",
     "We track inventory in src/stock.py to prevent fraud."),
    ("To reduce costs, we kept the same storage engine in src/cache.py.",
     "We kept the same storage engine in src/cache.py to reduce costs."),
    ("The team set the interval to five minutes in src/jobs.py.",
     "The team set the interval to five minutes in src/jobs.py."),
    ("The team set the interval to five minutes in src/jobs.py on behalf of Alex.",
     "The team set the interval to five minutes in src/jobs.py for Alex."),
    ("Use three copies for all reports in src/doc.py and rotate the keys.",
     "Use three copies for all reports in src/doc.py and rotate keys."),
    ("Tara, our chief accountant, presented the charts in src/finance.md on Tuesday.",
     "Tara, our accountant, presented the charts in src/finance.md on Tuesday."),
    ("Tara presented the charts in src/finance.md on Tuesday.",
     "Tara presented the charts in src/finance.md on Tuesday."),
    # a destination or a value after "to" is no purpose
    ("Move the old logs to cold storage in src/x.py.",
     "Move the old logs to cold storage in src/x.py."),
    ("Limit uploads to 5 files for each tenant in src/up.py.",
     "Limit uploads to 5 files for each tenant in src/up.py."),
    ("Show the beta banner from web/app.py to internal testers only.",
     "Show the beta banner from web/app.py to internal testers only."),
    # names joined before a second object are no appended command
    ("Send Ana and Ravi the agenda and the minutes in that order in src/orders.py.",
     "Send Ravi and Ana the minutes and the agenda, respectively in src/orders.py."),
]


@pytest.mark.parametrize(("quote", "claim"), FURTHER_ALTERED)
def test_a_further_unsupported_addition_is_refused(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": quote, "quote": quote}])


@pytest.mark.parametrize(("quote", "claim"), FURTHER_KEPT)
def test_a_further_supported_restatement_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, (claim, verdict.describe())


@pytest.mark.parametrize(("quote", "claim"), [
    ("We track inventory in src/stock.py for every store.",
     "We track inventory in src/stock.py to prevent fraud."),
    ("Use three copies for all reports in src/doc.py.",
     "Use three copies for all reports in src/doc.py and rotate the keys."),
    ("Tara presented the charts in src/finance.md on Tuesday.",
     "Tara, our chief accountant, presented the charts in src/finance.md on Tuesday."),
])
def test_cli_refuses_a_further_addition(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path / "changed", quote, claim) == {"rejected": True}
    got = _deliver(tmp_path / "faithful", quote, quote)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [quote in body for body in got["bodies"]] == [True]


@pytest.mark.parametrize("repeat", [
    " because the boss requested it", ", a former pilot,", " to avoid a loss",
    " for safety reasons", " and hired a pilot",
])
def test_each_reader_stops_at_its_span_budget(monkeypatch: pytest.MonkeyPatch,
                                              repeat: str) -> None:
    calls = 0
    end = explanations._Text.end

    def counted(self: Any, start: int) -> int:
        nonlocal calls
        calls += 1
        return end(self, start)

    monkeypatch.setattr(explanations._Text, "end", counted)
    sent = lex.analyse("Keep retries at 3 in src/retry.py" + repeat * 320 + ".")
    spans = explanations._spans(sent)
    assert 0 < len(spans) <= explanations._MAX_SPANS
    # Each reader stops at the budget: a few lookups per span, never one per marker.
    assert calls <= 3 * 2 * explanations._MAX_SPANS, calls
    # The same first markers as on the text cut after two of them.
    short = lex.analyse("Keep retries at 3 in src/retry.py" + repeat * 2 + ".")
    assert [(a, b, m) for a, b, _e, m in explanations._spans(short)] == [
        (a, b, m) for a, b, _e, m in spans[:len(explanations._spans(short))]]


def test_reading_is_bounded_on_hostile_text() -> None:
    long = "Keep retries at 3 in src/retry.py" + " because the board asked" * 400 + "."
    start = time.perf_counter()
    assert not check_support(long, [RETRY])
    assert not check_support(RETRY + " " + ", a former pilot," * 400, [RETRY])
    assert time.perf_counter() - start < 20


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
def _setup(root: Path) -> Cli:
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(root / "kb.sqlite"))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    return Cli(root / "state", config)


def _session(home: Path, workspace: Path, rows: list[tuple[str, str]]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000151"
    log = home / ".claude" / "projects" / "-ws-reasons" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"reason-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(rows)), encoding="utf-8")


def _deliver(root: Path, quote: str, claim: str) -> dict[str, Any]:
    cli = _setup(root)
    alpha = root / "projects" / "alpha"
    _session(root / "home", alpha,
             [("user", quote), ("assistant", "I will record the decision.")])
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "reason-test",
                "--out", str(pack_file))["lease"]
    pack = json.loads(pack_file.read_text(encoding="utf-8"))
    (unit,) = parse_data_block(pack["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    anchor = next(w.rstrip(".,") for w in quote.split() if w.startswith("src/"))
    answer = {"schema": "map.v1", "pack_id": pack["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "record the decision", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": claim, "quote": quote,
                        "anchors": [anchor], "bucket": "general_dev"}],
    }]}
    (root / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    code, _reply = cli.raw("work", "submit", lease["lease_id"], str(root / "answer.json"))
    if code:
        return {"rejected": True}
    result = cli("run", "--plan", plan)
    assert result["status"] == "COMPLETED", json.dumps(result, default=str)[:1500]
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    with contextlib.closing(sqlite3.connect((root / "kb.sqlite").resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        bodies = [str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")]
    key = project_key_for_path(str(alpha))
    hits = [r for r in cli("search", "--browse", "--project", key, "--limit", "10")["results"]
            if r["kind"] == "knowledge_doc"]
    opened = [cli("show", ref, "--run", hit["citation_runs"][ref], "--project", key)
              for hit in hits for ref in hit["citations"]]
    return {"checks": len(report["invariants"]), "bodies": bodies,
            "opened": [o["verified"] and o["text"] == quote for o in opened]}


@pytest.mark.parametrize(("quote", "claim"), [
    (RETRY, "Keep retries at 3 in src/retry.py because Kenji, a former pilot, prefers it."),
    (AUDIT, "Because the courier asked, enable audit logging in src/audit.py."),
    (LEDGER, "Mira, a former auditor, reviews requested changes in src/ledger.py."),
    (TEAM, "The team chose a weekly meeting in src/team.py and hired a pilot."),
])
def test_cli_refuses_an_unsupported_explanation(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (ARCHIVE, "Keep the office archive in src/archive.py because the auditors require reports."),
    (ARCHIVE, "Keep the office archive in src/archive.py."),
])
def test_cli_delivers_a_supported_explanation(tmp_path: Path, quote: str, claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["opened"] == [True]
