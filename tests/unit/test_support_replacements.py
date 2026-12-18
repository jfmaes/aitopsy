"""A replacement is a directed change from an earlier choice to its successor (plan item 157).

"We replaced Redis with RabbitMQ" never supports "Use Redis" or "Replace RabbitMQ with
Redis": a statement that tells someone to use the superseded option, or that turns the
change around, is refused, whatever marks the change ("replace A with B", "B replaced
A", "A was replaced by B", "swap A for B", "switch from A to B", "drop A in favour of
B", "picked A, then switched to B") and whether the subject is stated or implied. The
rejected alternative of a choice ("chose A over B") is no option to use either. A report
of the earlier choice stays citable as history ("Initially we picked Redis"), and so do
a negated command, a removal and the successor. Every session, state directory, config
and sink is synthetic and under ``tmp_path``.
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

REPLACE = "We replaced Redis with RabbitMQ in src/queue.py."
SWITCH = "We switched src/queue.py from Redis to RabbitMQ for the jobs."
DROPPED = "Redis was dropped in favour of RabbitMQ in src/queue.py."
EARLIER = "Initially we picked Redis in src/queue.py, but then we switched to RabbitMQ."
CHANGE = "We changed from bronze to silver in src/palette.py."
MOVE = "We moved from nightly backups to weekly backups in src/jobs.py."
PRIOR = "RabbitMQ replaced Redis for job storage in src/jobs.py."
AMERICAN = "The team dropped SQLite in favor of Postgres for src/store.py."
NAMED = "We switched from the legacy adapter to the streaming adapter in src/http.py."
SWAPPED = "The local queue was swapped for the external queue in src/jobs.py."
MIGRATED = "We migrated the ledger from Quixa to Zorblat in src/ledger.py."
RETIRED = "The old dashboard was retired in favour of the new console in src/ui.py."
BY = "Replace the cron timer by the event hook in src/sched.py."
OVER = "We chose SQLite over Postgres for src/store.py."
ITEMS = ("We switched the queue from Redis to RabbitMQ and the cache from Memcached "
         "to Redis in src/ops.py.")

ALTERED = [
    # the superseded option given as the one to use, with an implied subject
    (REPLACE, "Use Redis in src/queue.py."),
    (SWITCH, "Use Redis in src/queue.py."),
    (DROPPED, "Use Redis in src/queue.py."),
    (EARLIER, "Use Redis in src/queue.py."),
    (CHANGE, "Use bronze in src/palette.py."),
    (MOVE, "Use nightly backups in src/jobs.py."),
    (PRIOR, "Use Redis in src/jobs.py."),
    (AMERICAN, "Use SQLite for src/store.py."),
    (NAMED, "Use the legacy adapter in src/http.py."),
    (SWAPPED, "Use the local queue in src/jobs.py."),
    (MIGRATED, "Keep Quixa for the ledger in src/ledger.py."),
    (RETIRED, "Open the old dashboard in src/ui.py."),
    (BY, "Use the cron timer in src/sched.py."),
    # with a stated subject, in the present, active or passive
    (REPLACE, "The team uses Redis in src/queue.py."),
    (PRIOR, "We now use Redis for job storage in src/jobs.py."),
    (AMERICAN, "The team uses SQLite for src/store.py."),
    (CHANGE, "Bronze is used in src/palette.py."),
    # both options repeated, in the wrong order or as a pair still in use
    (REPLACE, "Replace RabbitMQ with Redis in src/queue.py."),
    (REPLACE, "We replaced RabbitMQ with Redis in src/queue.py."),
    (REPLACE, "Use Redis and RabbitMQ in src/queue.py."),
    (PRIOR, "Redis replaced RabbitMQ for job storage in src/jobs.py."),
    (SWITCH, "We switched src/queue.py from RabbitMQ to Redis for the jobs."),
    (DROPPED, "RabbitMQ was dropped in favour of Redis in src/queue.py."),
    (CHANGE, "We changed from silver to bronze in src/palette.py."),
    # the rejected alternative of a choice is no option to use
    (OVER, "Use Postgres for src/store.py."),
    # a second item switched in the same quote keeps its own predecessor
    (ITEMS, "Use Memcached for the cache in src/ops.py."),
]

KEPT = [
    # the successor, with an implied or a stated subject
    (SWITCH, "Use RabbitMQ in src/queue.py."),
    (DROPPED, "Use RabbitMQ in src/queue.py."),
    (EARLIER, "Use RabbitMQ in src/queue.py."),
    (CHANGE, "Use silver in src/palette.py."),
    (MOVE, "Use weekly backups in src/jobs.py."),
    (PRIOR, "Use RabbitMQ in src/jobs.py."),
    (AMERICAN, "Use Postgres for src/store.py."),
    (NAMED, "Use the streaming adapter in src/http.py."),
    (OVER, "Use SQLite for src/store.py."),
    # reports of the earlier choice stay citable as history
    (EARLIER, "Initially we picked Redis in src/queue.py."),
    (EARLIER, "We picked Redis in src/queue.py."),
    (REPLACE, "We replaced Redis in src/queue.py."),
    # a second item switched to the same option in the same quote
    (ITEMS, "Use Redis for the cache in src/ops.py."),
    (ITEMS, "Use RabbitMQ for the queue in src/ops.py."),
    # ordinary unrelated clauses: destinations, changes without a predecessor
    ("Send the report from Ana to Bo in src/x.py.", "Send the report to Bo in src/x.py."),
    ("We changed the label to blue in src/x.py.", "Use the blue label in src/x.py."),
    ("We replaced the battery in src/x.py.", "We replaced the battery in src/x.py."),
    ("We use Redis in src/queue.py.", "Use Redis in src/queue.py."),
    ("We use Redis for caching and moved to RabbitMQ for jobs in src/ops.py.",
     "Use Redis for caching in src/ops.py."),
    ("We moved the files over the weekend in src/ops.py.", "We moved the files in src/ops.py."),
]


@pytest.mark.parametrize(("quote", "claim"), ALTERED)
def test_a_superseded_option_is_never_the_one_to_use(quote: str, claim: str) -> None:
    assert not check_support(claim, [quote]), claim
    assert not check_support(claim, [quote], summary=True), claim


@pytest.mark.parametrize(("quote", "claim"), KEPT)
def test_the_successor_and_the_history_are_kept(quote: str, claim: str) -> None:
    verdict = check_support(claim, [quote])
    assert verdict.supported, verdict.describe()


@pytest.mark.parametrize("quote", sorted({q for q, _ in ALTERED + KEPT}))
def test_the_exact_quote_is_kept(quote: str) -> None:
    assert check_support(quote, [quote]).supported, quote


def test_another_sentence_can_still_support_the_earlier_option() -> None:
    quote = f"{REPLACE} Keep Redis for caching in src/cache.py."
    assert check_support("Keep Redis for caching in src/cache.py.", [quote])
    assert not check_support("Keep Redis in src/queue.py.", [REPLACE])


def test_the_moved_hook_names_the_superseded_and_the_new_option() -> None:
    source = lex.analyse(REPLACE, evidence=True)
    assert assignments.moved(lex.analyse("Use Redis in src/queue.py."),
                             [source]) == ("Redis", "RabbitMQ")
    assert assignments.moved(lex.analyse("Use RabbitMQ in src/queue.py."), [source]) is None
    assert assignments.moved(lex.analyse("Replace RabbitMQ with Redis in src/queue.py."),
                             [source]) == ("Redis", "RabbitMQ")
    assert assignments.moved(lex.analyse("Do not use Redis in src/queue.py."), [source]) is None
    assert assignments.moved(lex.analyse("Stop using Redis in src/queue.py."), [source]) is None
    assert assignments.moved(lex.analyse("We used Redis in src/queue.py."), [source]) is None
    assert assignments.moved(lex.analyse(REPLACE), [source]) is None
    assert source.text == REPLACE
    # a passive replacement reads the successor after "by" or "for" (the voice change
    # itself is compared elsewhere)
    for quote, new, old in [(SWAPPED, "the external queue", "the local queue"),
                            ("The legacy client was replaced by the batch client in "
                             "src/client.py.", "the batch client", "the legacy client")]:
        cited = lex.analyse(quote, evidence=True)
        assert assignments.moved(lex.analyse(f"Use {new} in src/x.py."), [cited]) is None
        assert assignments.moved(lex.analyse(f"Use {old} in src/x.py."), [cited]) is not None


@pytest.mark.parametrize("quote", [REPLACE, SWITCH, DROPPED, EARLIER, PRIOR])
def test_every_marker_reads_the_same_direction(quote: str) -> None:
    source = lex.analyse(quote, evidence=True)
    (change,) = assignments._replacements(source)
    assert change.chosen_text == "RabbitMQ" and change.rejected_text == "Redis"


@pytest.mark.parametrize("opening", [
    "We tried to replace", "We did not replace", "We would replace", "We considered replacing",
    "The lead declined to switch from", "We are switching from",
])
def test_an_unsettled_change_supersedes_nothing(opening: str) -> None:
    marker = "to" if opening.endswith("from") else "with"
    quote = f"{opening} copper {marker} silver in src/palette.py."
    source = lex.analyse(quote, evidence=True)
    assert assignments._replacements(source) == ()
    assert assignments.moved(lex.analyse("Use copper in src/palette.py."), [source]) is None


def test_reading_is_bounded_on_hostile_text() -> None:
    swaps = " and ".join(f"replaced c{i} with d{i}" for i in range(400)) + " in src/ops.py."
    froms = " ".join(f"switched from e{i} to f{i}," for i in range(400)) + " in src/ops.py."
    assert len(assignments._replacements(lex.analyse(swaps, evidence=True))) <= 24
    assert len(assignments._replacements(lex.analyse(froms, evidence=True))) <= 24
    assert check_support("Use c3 in src/ops.py.", [swaps]) is not None


# -- the real CLI: worker pack -> map -> fold -> compile -> verify -> sync -> search --------
def _deliver(root: Path, quote: str, claim: str) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(root / "kb.sqlite"))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    cli = Cli(root / "state", config)
    alpha = root / "projects" / "alpha"
    alpha.mkdir(parents=True, exist_ok=True)
    sid = "00000000-0000-4000-8000-000000000157"
    log = root / "home" / ".claude" / "projects" / "-ws-replaced" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"replaced-{i}", "sessionId": sid, "cwd": str(alpha),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-05-03T09:0{i}:00Z",
    }) + "\n" for i, (role, text) in enumerate(
        [("user", quote), ("assistant", "I will record the change.")])), encoding="utf-8")
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    pack_file = root / "pack.json"
    lease = cli("work", "claim", "--run", plan, "--worker", "replaced-test",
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
                      "intent": "record the change", "outcome": "resolved"}],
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
    (SWITCH, "Use Redis in src/queue.py."),
    (AMERICAN, "Use SQLite for src/store.py."),
    (REPLACE, "Replace RabbitMQ with Redis in src/queue.py."),
    (EARLIER, "Use Redis in src/queue.py."),
])
def test_cli_refuses_the_superseded_option(tmp_path: Path, quote: str, claim: str) -> None:
    assert _deliver(tmp_path, quote, claim) == {"rejected": True}


@pytest.mark.parametrize(("quote", "claim"), [
    (SWITCH, "Use RabbitMQ in src/queue.py."),
    (EARLIER, "Initially we picked Redis in src/queue.py."),
    (DROPPED, DROPPED),
])
def test_cli_delivers_the_successor_and_the_history(tmp_path: Path, quote: str,
                                                    claim: str) -> None:
    got = _deliver(tmp_path, quote, claim)
    assert got["checks"] == 18 and got["opened"] == [True]
    assert [claim in body for body in got["bodies"]] == [True]
