"""Directed choices and coordinated actors keep their direction (plan item 149).

"We chose SQLite over Postgres" never supports "We chose Postgres over SQLite" or "We
chose Postgres", and "Lena approves and Omar merges changes" never supports "Omar
approves changes": a statement keeps the selected and the rejected alternative of a
choice ("A over B", "prefer A to B", "A instead of B", "A rather than B") in their own
direction, and each coordinated actor keeps its own verb when only the last clause
states the shared object. A destination or a reported comparison is no preference.
Exact and faithful restatements, partial quotations of the chosen side, shared subject
and object lists and setting names are kept. Every session, state directory, config and
sink is synthetic and under ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_assignments as assignments
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import check_support

OVER = "We chose SQLite over Postgres for src/store.py."
TO = "Prefer Rust to Go for src/agent."
GARDEN = "We prefer the garden to the terrace in src/dispatch.py."
INSTEAD = "Choose the primary instead of the backup in src/dispatch.py."
RATHER = "Use the library rather than the plugin in src/dispatch.py."
ROUTE = "We chose the north route over the south route in src/dispatch.py."
VAN = "They selected the van over the train in src/dispatch.py."
UNKNOWN = "We picked Zorblat over Quixa in src/x.py."
QUEUE = "Use the managed queue rather than the local cron job in src/jobs.py."
SETTING = "Prefer PAPER_TYPE to LAYOUT_MODE in src/print.py."
SHARED = "Lena approves and Omar merges changes to src/core.py."
REPORTS = "Eva writes and Hugo edits reports in src/dispatch.py."
CARDS = "Tara designs and Mike prints cards in src/dispatch.py."
PORTRAITS = "Jana sketches and Niko paints portraits in src/dispatch.py."
FORMS = "Ana drafts, Bo reviews and Cy publishes forms in src/forms.py."

ALTERED = [
    # a reversed choice, with every marker, unknown words and multiword alternatives
    (OVER, "We chose Postgres over SQLite for src/store.py."),
    (TO, "Prefer Go to Rust for src/agent."),
    (GARDEN, "We prefer the terrace to the garden in src/dispatch.py."),
    (INSTEAD, "Choose the backup instead of the primary in src/dispatch.py."),
    (RATHER, "Use the plugin rather than the library in src/dispatch.py."),
    (ROUTE, "We chose the south route over the north route in src/dispatch.py."),
    (VAN, "They selected the train over the van in src/dispatch.py."),
    (UNKNOWN, "We picked Quixa over Zorblat in src/x.py."),
    (QUEUE, "Use the local cron job rather than the managed queue in src/jobs.py."),
    (SETTING, "Prefer LAYOUT_MODE to PAPER_TYPE in src/print.py."),
    # a reversal stated with another marker
    (OVER, "Prefer Postgres to SQLite for src/store.py."),
    (TO, "Prefer Go over Rust for src/agent."),
    # a partial quotation that keeps only the rejected alternative
    (OVER, "We chose Postgres for src/store.py."),
    (TO, "Prefer Go for src/agent."),
    # a destination or a reported comparison is no preference
    ("Move the job from Go to Rust in src/agent.", "Prefer Rust to Go in src/agent."),
    ("Rust compiles faster than Go in src/agent.", "Prefer Rust to Go in src/agent."),
    ("Ana told Bo the van beats the train in src/dispatch.py.", VAN),
    # coordinated actors with their own verbs and one shared object
    (SHARED, "Omar approves changes to src/core.py."),
    (SHARED, "Lena merges changes to src/core.py."),
    ("Lena approves and Omar merges changes in src/dispatch.py.",
     "Lena merges changes in src/dispatch.py."),
    (REPORTS, "Hugo writes reports in src/dispatch.py."),
    (REPORTS, "Eva edits reports in src/dispatch.py."),
    (CARDS, "Tara prints cards in src/dispatch.py."),
    (PORTRAITS, "Niko sketches portraits in src/dispatch.py."),
    (FORMS, "Cy reviews forms in src/forms.py."),
    (FORMS, "Ana publishes forms in src/forms.py."),
]

KEPT = [
    (OVER, "We chose SQLite for src/store.py."),
    (TO, "Prefer Rust over Go for src/agent."),
    (TO, "Prefer Rust for src/agent."),
    (QUEUE, "Use the managed queue in src/jobs.py."),
    # an "over" that is no choice
    ("We moved the files over the weekend in src/ops.py.", "We moved the files in src/ops.py."),
    # each coordinated actor with its own verb, the shared object read for both
    (SHARED, "Omar merges changes to src/core.py."),
    ("Lena approves and Omar merges changes in src/dispatch.py.",
     "Omar merges changes in src/dispatch.py."),
    (REPORTS, "Hugo edits reports in src/dispatch.py."),
    (REPORTS, "Eva writes reports in src/dispatch.py."),
    (CARDS, "Mike prints cards in src/dispatch.py."),
    (PORTRAITS, "Niko paints portraits in src/dispatch.py."),
    (FORMS, "Bo reviews forms in src/forms.py."),
    (FORMS, "Ana drafts forms in src/forms.py."),
    ("Ana writes and Bo edits forms in src/forms.py.", "Bo edits forms in src/forms.py."),
    # shared subject and object lists
    ("Lena and Omar approve changes in src/core.py.", "Omar approves changes in src/core.py."),
    ("Ana reviews code and docs in src/core.py.", "Ana reviews docs in src/core.py."),
    # parallel members with their own objects stay as before
    ("Ana owns billing and Ravi owns search in src/ops.py.", "Ravi owns search in src/ops.py."),
]


@pytest.mark.parametrize(("quote", "claim"), ALTERED)
def test_a_choice_or_a_coordinated_actor_keeps_its_direction(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_a_faithful_restatement_is_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in ALTERED + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


@pytest.mark.parametrize("opening", [
    "The authors chose", "The operations team picked", "Rita chose", "We chose",
    "My colleague selected", "Please choose",
])
def test_shortened_choice_keeps_the_selected_option(opening: str) -> None:
    quote = f"{opening} silver over copper in src/materials.py."
    assert check_support(f"{opening} silver in src/materials.py.", [quote])
    assert not check_support(f"{opening} copper in src/materials.py.", [quote])


@pytest.mark.parametrize("opening", ["The editors prefer", "Nadia prefers", "My team prefers"])
def test_a_named_preference_is_not_a_destination(opening: str) -> None:
    quote = f"{opening} Pyro to Jade in src/tools.py."
    assert check_support(f"{opening} Pyro in src/tools.py.", [quote])
    assert not check_support(f"{opening} Jade in src/tools.py.", [quote])
    assert not check_support(f"{opening} Jade to Pyro in src/tools.py.", [quote])


@pytest.mark.parametrize("marker", ["rather than", "instead of"])
def test_a_choice_can_keep_a_shared_file_when_it_drops_the_other_option(marker: str) -> None:
    quote = f"The editors selected Indigo {marker} Umber in src/theme.py."
    assert check_support("The editors selected Indigo in src/theme.py.", [quote])
    assert not check_support("The editors selected Umber in src/theme.py.", [quote])
    # A negation of the action or a different location still matters.
    assert not check_support("The editors selected Indigo in src/other.py.", [quote])
    assert not check_support("The editors selected Indigo in src/theme.py.", [
        "The editors did not select Indigo in src/theme.py."
    ])


def test_the_moved_hook_names_both_alternatives() -> None:
    source = lex.analyse(OVER, evidence=True)
    assert assignments.moved(lex.analyse("We chose Postgres over SQLite for src/store.py."),
                             [source]) == ("Postgres", "SQLite")
    assert assignments.moved(lex.analyse(OVER), [source]) is None
    shared = lex.analyse(SHARED, evidence=True)
    assert assignments.moved(lex.analyse("Omar approves changes to src/core.py."),
                             [shared]) == ("Omar", "Lena")
    assert assignments.moved(lex.analyse("Omar merges changes to src/core.py."),
                             [shared]) is None
    # offsets of the original sentences are untouched
    assert source.text == OVER and shared.text == SHARED


@pytest.mark.parametrize("key", ["PAPER_TYPE", "paper_type", "paperType", "layout2d"])
def test_a_setting_name_is_still_no_verb(key: str) -> None:
    quote = f"Export {key}=color:booklet before the final binding in src/print.py."
    claim = f"Export {key} before binding in src/print.py."
    assert assignments.moved(lex.analyse(claim), [lex.analyse(quote, evidence=True)]) is None
    assert check_support(claim, [quote])
    assert check_support(quote, [quote])


def test_reading_is_bounded_on_hostile_text() -> None:
    choices = " and ".join(f"c{i} over d{i}" for i in range(400)) + " in src/ops.py."
    actors = " and ".join(f"N{i} edits" for i in range(400)) + " forms in src/ops.py."
    assert check_support("Prefer d3 over c3 in src/ops.py.", [choices]) is not None
    assert check_support("N3 writes forms in src/ops.py.", [actors]) is not None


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
    sid = "00000000-0000-4000-8000-000000000149"
    log = home / ".claude" / "projects" / "-ws-choices" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"choice-{i}", "sessionId": sid, "cwd": str(workspace),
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
    lease = cli("work", "claim", "--run", plan, "--worker", "choice-test",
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
            "authority": [h["authority"] for h in hits],
            "opened": [o["verified"] and o["text"] == quote for o in opened]}


@pytest.mark.parametrize(("quote", "claim"), [
    (OVER, "We chose Postgres over SQLite for src/store.py."),
    (TO, "Prefer Go to Rust for src/agent."),
    (OVER, "We chose Postgres for src/store.py."),
    (SHARED, "Omar approves changes to src/core.py."),
    (REPORTS, "Hugo writes reports in src/dispatch.py."),
])
def test_cli_refuses_a_reversed_choice_or_a_moved_actor(tmp_path: Path, quote: str,
                                                        claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


def test_the_reader_never_presents_the_rejected_option_as_a_teams_choice(tmp_path: Path) -> None:
    quote = "The authors chose Quartz over Slate in src/catalog.py."
    wrong = "The authors chose Slate in src/catalog.py."
    kept = "The authors chose Quartz in src/catalog.py."
    assert _deliver(tmp_path / "crossed", quote, wrong) == {"rejected": True}
    result = _deliver(tmp_path / "kept", quote, kept)
    assert result["opened"] == [True] and result["checks"] == 18
    assert [kept in body for body in result["bodies"]] == [True]


@pytest.mark.parametrize(("quote", "claim", "authority"), [
    (OVER, OVER, "human_verified"),
    (SHARED, SHARED, "human_verified"),
    (OVER, "We chose SQLite for src/store.py.", "chat_extract"),
    (REPORTS, "Hugo edits reports in src/dispatch.py.", "chat_extract"),
])
def test_cli_delivers_exact_and_faithful_statements(tmp_path: Path, quote: str, claim: str,
                                                     authority: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18
    assert [claim in body for body in got["bodies"]] == [True]
    assert got["authority"] == [authority]
    assert got["opened"] == [True]


@pytest.mark.parametrize(("verb", "keep", "leave"), [
    ("We chose", "daily", "weekly"), ("We selected", "weekly", "monthly"),
    ("They picked", "monthly", "quarterly"), ("Prefer", "daily", "monthly"),
])
def test_a_schedule_chosen_over_another_keeps_only_the_selected_frequency(
        verb: str, keep: str, leave: str) -> None:
    quote = f"{verb} {keep} over {leave} for audits in src/office.py."
    assert check_support(quote, [quote])
    assert not check_support(f"{verb} {leave} for audits in src/office.py.", [quote])
    assert not check_support(f"{verb} audits in src/office.py.", [quote])
    assert check_support(f"{verb} {keep} for audits in src/office.py.", [quote])


def test_a_second_schedule_is_still_required_without_a_choice() -> None:
    short = "Run daily for audits in src/office.py."
    for pair in ("daily and weekly", "daily or weekly", "daily before weekly"):
        assert not check_support(short, [short.replace("daily", pair)])
    cited = "We chose daily over weekly for audits in src/office.py until Friday."
    assert not check_support("We chose daily for audits in src/office.py.", [cited])


def test_the_cli_keeps_a_selected_frequency(tmp_path: Path) -> None:
    cited = "The reviewers chose monthly over weekly for audits in src/office.py."
    claim = "The reviewers chose monthly for audits in src/office.py."
    got = _deliver(tmp_path, cited, claim)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [claim in body for body in got["bodies"]] == [True]
