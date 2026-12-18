"""Two lists linked by "respectively" pair their members in order.

"Send Ana and Ravi the agenda and the minutes, respectively in src/orders.py." says Ana
gets the agenda and Ravi the minutes: it never supports "Send Ana the minutes", while
"Send Ana the agenda" stays a faithful shortening, like the whole sentence itself. The
pair is read structurally and then compared by the ordinary checks; nothing here
admits a statement on its own. Synthetic text only.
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

from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.policy import support_respectively as respectively
from aitopsy.policy.support import Evidence, check_support

LETTERS = "Send Ana and Ravi the agenda and the minutes, respectively in src/orders.py."
MOVE = "Move the logs and the images to /srv/a and /srv/b, respectively in src/orders.py."
OWNERS = "Lena and Omar signed the lease and the invoice, respectively in src/orders.py."
PAY = "Pay Nora and Paul 20 and 30 euros respectively in src/orders.py."
SHELVES = "Put the maps and the photos on the desk and the shelf respectively in src/orders.py."
DATED = "Ship the books and the lamps on Monday and Friday respectively in src/orders.py."
VERBS = "Mira and Tomas wrote and reviewed the plan, respectively in src/orders.py."
THIRD = "Give Ana, Ravi and Cy the map, the key and the book, respectively in src/orders.py."
ITEMS = "Close items 3 and 4 on 2026-03-02 and 2026-03-09, respectively in src/board.py."
OXFORD = "Give Ana, Ravi, and Cy the map, the key, and the book, respectively, in src/x.py."
THEY = "They paid Nora and Paul 20 and 30 euros respectively in src/orders.py."
PLAIN = "Send Ana and Ravi the agenda and the minutes, respectively."
PLEASE = "Please send Ana and Ravi the agenda and the minutes, respectively in src/orders.py."
SIZES = "The web server and database receive 3 GB and 9 GB, respectively."

# (evidence, cross-paired claim): each takes a member of one list and the wrong partner
WRONG = [
    ([LETTERS], "Send Ana the minutes in src/orders.py."),
    ([LETTERS], "Send Ravi the agenda in src/orders.py."),
    ([MOVE], "Move the logs to /srv/b in src/orders.py."),
    ([MOVE], "Move the images to /srv/a in src/orders.py."),
    ([OWNERS], "Lena signed the invoice in src/orders.py."),
    ([OWNERS], "Omar signed the lease in src/orders.py."),
    ([PAY], "Pay Nora 30 euros in src/orders.py."),
    ([PAY], "Pay Paul 20 euros in src/orders.py."),
    ([SHELVES], "Put the maps on the shelf in src/orders.py."),
    ([SHELVES], "Put the photos on the desk in src/orders.py."),
    ([DATED], "Ship the books on Friday in src/orders.py."),
    ([DATED], "Ship the lamps on Monday in src/orders.py."),
    ([VERBS], "Mira reviewed the plan in src/orders.py."),
    ([VERBS], "Tomas wrote the plan in src/orders.py."),
    ([THIRD], "Give Cy the map in src/orders.py."),
    ([THIRD], "Give Ravi the book in src/orders.py."),
    ([THIRD], "Give Ana the key in src/orders.py."),
    # numbered items with dates, an Oxford comma, a pronoun actor, a dropped place
    ([ITEMS], "Close items 3 on 2026-03-09 in src/board.py."),
    ([ITEMS], "Close items 4 on 2026-03-02 in src/board.py."),
    ([OXFORD], "Give Cy the key in src/x.py."),
    ([THEY], "They paid Nora 30 euros in src/orders.py."),
    ([LETTERS], "Send Ana the minutes."),
    # both lists repeated, one of them reordered or altered
    ([PLAIN], "Send Ana and Ravi the minutes and the agenda, respectively."),
    ([PLAIN], "Send Ravi and Ana the agenda and the minutes, respectively."),
    ([LETTERS], "Send Ana and Ravi the minutes and the agenda, respectively in src/orders.py."),
    ([THIRD], "Give Ana, Ravi and Cy the key, the map and the book, respectively in "
              "src/orders.py."),
    ([PLAIN], "Send Ana and Ravi the agenda and the agenda, respectively."),
    # a polite opening, an article and a verb form the statement does not repeat
    ([PLEASE], "Send Ana the minutes."),
    ([PLEASE], "Please send Ravi the agenda in src/orders.py."),
    ([SIZES], "The database receives 3 GB."),
    ([SIZES], "The web server receives 9 GB."),
    # mixed evidence: an unrelated quote or the faithful partner lends nothing
    ([LETTERS, "Archive the minutes in src/archive.py."], "Send Ana the minutes in src/orders.py."),
    ([PAY, "Pay Nora 20 euros in src/orders.py."], "Pay Nora 30 euros in src/orders.py."),
    ([DATED, "Ship the books on Monday in src/orders.py."], "Ship the books on Friday."),
]

# (evidence, faithful claim)
FAITHFUL = [
    ([LETTERS], LETTERS),
    ([LETTERS], "Send Ana the agenda in src/orders.py."),
    ([LETTERS], "Send Ravi the minutes in src/orders.py."),
    ([MOVE], "Move the logs to /srv/a in src/orders.py."),
    ([MOVE], "Move the images to /srv/b in src/orders.py."),
    ([OWNERS], "Lena signed the lease in src/orders.py."),
    ([OWNERS], "Omar signed the invoice in src/orders.py."),
    ([PAY], PAY),
    ([PAY], "Pay Nora 20 euros in src/orders.py."),
    ([PAY], "Pay Paul 30 euros in src/orders.py."),
    ([SHELVES], "Put the maps on the desk in src/orders.py."),
    ([SHELVES], "Put the photos on the shelf in src/orders.py."),
    ([DATED], DATED),
    ([DATED], "Ship the books on Monday in src/orders.py."),
    ([DATED], "Ship the lamps on Friday in src/orders.py."),
    ([VERBS], "Mira wrote the plan in src/orders.py."),
    ([VERBS], "Tomas reviewed the plan in src/orders.py."),
    ([THIRD], THIRD),
    ([THIRD], "Give Cy the book in src/orders.py."),
    ([THIRD], "Give Ravi the key in src/orders.py."),
    ([ITEMS], "Close items 3 on 2026-03-02 in src/board.py."),
    ([OXFORD], "Give Ravi the key in src/x.py."),
    ([THEY], "They paid Paul 30 euros in src/orders.py."),
    ([LETTERS], "Send Ana the agenda."),
    # exact records and both lists reordered together
    ([PLAIN], PLAIN),
    ([PLEASE], PLEASE),
    ([SIZES], SIZES),
    ([PLAIN], "Send Ravi and Ana the minutes and the agenda, respectively."),
    # a polite opening, an article and a verb form the statement does not repeat
    ([PLEASE], "Send Ana the agenda."),
    ([PLEASE], "Please send Ravi the minutes in src/orders.py."),
    ([SIZES], "The database receives 9 GB."),
    ([SIZES], "The web server receives 3 GB."),
    # mixed evidence: another quote states the other pairing itself
    ([LETTERS, "Send Ana the minutes in src/orders.py."], "Send Ana the minutes in src/orders.py."),
    ([PAY, "Archive the receipts in src/archive.py."], "Pay Paul 30 euros in src/orders.py."),
    # an ordinary coordinated sentence without "respectively" is not paired
    (["Send Ana and Ravi the agenda and the minutes in src/orders.py."],
     "Send Ana the minutes in src/orders.py."),
]


def _id(row: tuple[list[str], str]) -> str:
    return row[1][:60]


@pytest.mark.parametrize("evidence,claim", WRONG, ids=[_id(r) for r in WRONG])
def test_a_shortened_statement_never_trades_partners(evidence: list[str], claim: str) -> None:
    assert not check_support(claim, evidence)
    assert not check_support(claim, evidence, summary=True)


@pytest.mark.parametrize("evidence,claim", FAITHFUL, ids=[_id(r) for r in FAITHFUL])
def test_the_original_and_its_own_pairs_stay_supported(evidence: list[str], claim: str) -> None:
    result = check_support(claim, evidence)
    assert result, result.describe()


def test_a_traded_pair_borrows_nothing_from_its_source() -> None:
    """The source is set aside: the claim fails as if it cited nothing of it."""
    verdict = check_support("Pay Nora 30 euros in src/orders.py.", [PAY])
    assert verdict.reason == "literal"
    other = "Send Ravi the minutes in src/orders.py."
    assert not check_support("Send Ana the minutes in src/orders.py.", [LETTERS, other])
    assert check_support(other, [LETTERS, other])


def test_a_partial_quote_is_never_widened() -> None:
    """A clipped quote holding both lists still pairs them; nothing outside it is lent."""
    cut = "Send Ana and Ravi the agenda and the minutes, respectively"
    item = Evidence(cut, context=LETTERS, offset=0)
    assert not check_support("Send Ana the minutes in src/orders.py.", [item])
    assert not check_support("Send Ana the minutes.", [item])
    # the place after the clipped quote is still not cited
    assert not check_support("Send Ana the agenda in src/orders.py.", [item])
    # a quote that leaves out the second list pairs nothing
    head = Evidence("Send Ana and Ravi the agenda", context=LETTERS, offset=0)
    assert not check_support("Send Ana the minutes in src/orders.py.", [head])


def test_a_prior_validated_claim_pairs_the_same_way() -> None:
    """A Fold paraphrase in "respectively" form pairs its members like a quote."""
    items = [Evidence(LETTERS), Evidence(LETTERS, paraphrase=True)]
    assert not check_support("Send Ana the minutes in src/orders.py.", items)
    assert check_support("Send Ana the agenda in src/orders.py.", items)


@pytest.mark.parametrize("claim", [
    "The minutes go to Ana in src/orders.py.",
    "Ana gets the minutes in src/orders.py.",
    "Send Ana and Ravi the minutes and the agenda in src/orders.py.",
    "Send Ana and Ravi the agenda and the minutes in src/orders.py.",
])
def test_an_unaligned_statement_must_have_independent_support(claim: str) -> None:
    assert not check_support(claim, [LETTERS])
    assert not check_support(claim, [LETTERS], summary=True)
    assert check_support(claim, [LETTERS, claim])
    assert check_support(LETTERS, [LETTERS])


def test_an_extra_conjunction_never_turns_a_list_into_unpaired_evidence() -> None:
    source = "Give Fran and Franck the lamp and the book, respectively, and close the door."
    assert not check_support("Give Fran the book.", [source])
    assert check_support(source, [source])
    ordinary = "Write the report and the summary in src/respectively.py."
    assert check_support("Write the report in src/respectively.py.", [ordinary])


@pytest.mark.parametrize("bullet", ["- ", "* ", "\u2022 ", "3) "])
@pytest.mark.parametrize("item", [
    "The ports accept 3 and 7 jobs, respectively, in src/config.py.",
    "Assign Lou and Joe the hall and the desk, respectively, and log it in src/jobs.py.",
])
def test_an_exact_list_item_survives_the_renderer(bullet: str, item: str) -> None:
    source = bullet + item
    for summary in (False, True):
        assert check_support(source, [source], summary=summary)
        assert check_support(item, [source], summary=summary)
        changed = item.replace("3 and 7", "7 and 3").replace("Lou and Joe", "Joe and Lou")
        assert not check_support(bullet + changed, [source], summary=summary)
        assert not check_support(item.replace(", respectively", ""), [source], summary=summary)


def test_a_bullet_does_not_change_pairing_or_widen_a_quote() -> None:
    source = "- " + LETTERS
    assert check_support("Send Ravi the minutes in src/orders.py.", [source])
    assert not check_support("Send Ravi the agenda in src/orders.py.", [source])
    clip = Evidence("the agenda and the minutes", context=source)
    assert not check_support("Send Ravi the minutes in src/orders.py.", [clip])
    assert not check_support("Send Ana the agenda in src/orders.py.", ["- Do not " + LETTERS])


def test_the_reader_names_the_source_pair() -> None:
    assert respectively.pair("Send Ana the minutes in src/orders.py", LETTERS) == (
        "Send Ana the agenda in src/orders.py.")
    assert respectively.pair("Pay Paul 30 euros", PAY) == "Pay Paul 30 euros in src/orders.py."
    assert respectively.pair("Give Cy the map in src/orders.py", THIRD) == (
        "Give Cy the book in src/orders.py.")
    # no reading: the whole sentence, other wording, no "respectively", a third "and"
    assert respectively.pair(LETTERS, LETTERS) is None
    assert respectively.pair("The minutes go to Ana", LETTERS) is None
    assert respectively.pair("Send Ana the minutes", LETTERS.replace(", respectively", "")) is None
    assert respectively.pair("Send Ana the agenda",
                             "Send Ana and Ravi the agenda and the minutes, respectively, "
                             "and archive the rest.") is None
    # unequal lists are no "respectively" structure
    assert respectively.pair("Send Ana the agenda",
                             "Send Ana and Ravi the agenda, the notes and the minutes, "
                             "respectively.") is None


def test_reading_long_sentences_stays_bounded() -> None:
    names = ", ".join(f"member{k}" for k in range(30))
    things = ", ".join(f"the item{k}" for k in range(30))
    long = f"Give {names} and Zed {things} and the last, respectively in src/x.py."
    started = time.perf_counter()
    for k in range(20):
        check_support(f"Give member{k} the item{k + 1} in src/x.py.", [long])
        respectively.pair(f"Give member{k} the item{k} in src/x.py", long)
    assert time.perf_counter() - started < 5.0


# -- a real local CLI journey: map, run, verify, sync, search -----------------------------
CLI_ROWS = [  # (quote, cross-paired claim, faithful claim)
    ("- Mail Sol and May the menu and the bill, respectively in src/mail.py.",
     "Mail Sol the bill in src/mail.py.", "Mail Sol the menu in src/mail.py."),
    (LETTERS, "Send Ana the minutes in src/orders.py.", "Send Ana the agenda in src/orders.py."),
    (PAY, "Pay Paul 20 euros in src/orders.py.", "Pay Paul 30 euros in src/orders.py."),
    (DATED, "Ship the books on Friday in src/orders.py.",
     "Ship the books on Monday in src/orders.py."),
]


def _session(home: Path, repo: Path, texts: list[str]) -> None:
    sid = "30101010-7777-4888-8456-707070707134"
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
                      "anchors": [next(w.rstrip(".,") for w in quote.split() if "/" in w)]})
    disp = {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": t, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review paired lists", "outcome": "unknown"}],
            "candidates": cands}
    return {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [disp]}


def _bodies(path: Path) -> str:
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro",
                                            uri=True)) as sink:
        return "\n".join(str(b) for (b,) in sink.execute(
            "SELECT body FROM documents WHERE kind != 'memory_map'"))


def test_the_cli_prunes_a_traded_partner_and_delivers_the_pairs(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    kb = tmp_path / "kb.sqlite"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(kb))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    repo = tmp_path / "orders"
    repo.mkdir()
    home = tmp_path / "home"
    quotes = [row[0] for row in CLI_ROWS]
    _session(home, repo, quotes)
    cli = Cli(tmp_path / "state", config)
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    lease = cli("work", "claim", "--worker", "fixture", "--run", plan)["lease"]
    assert lease
    pairs = [(quote, quote) for quote in quotes]
    pairs += [(bad, quote) for quote, bad, _good in CLI_ROWS]
    pairs += [(good, quote) for quote, _bad, good in CLI_ROWS]
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(_submission(lease, pairs)), encoding="utf-8")
    code, reply = cli.raw("work", "submit", lease["lease_id"], str(path))
    assert code == 0, reply
    data = reply["data"]
    assert data["accepted"], data
    pruned = {p["candidate_index"]: p["reason"] for p in data["pruned"]}
    n = len(CLI_ROWS)
    assert set(pruned) == set(range(n, 2 * n)), data["pruned"]
    assert all(reason.startswith("support.") for reason in pruned.values()), pruned

    assert cli("run", "--plan", plan)["status"] == "COMPLETED"
    report = cli("verify", "--run", plan, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0, report
    assert cli("sync")["ok"]
    bodies = _bodies(kb)
    for quote, bad, good in CLI_ROWS:
        assert quote in bodies and good in bodies, good
        assert bad not in bodies, bad
