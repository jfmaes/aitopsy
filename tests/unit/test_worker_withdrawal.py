"""Withdrawn evidence stays out of every later Map, audit and commit (planned or leased).

Synthetic sessions only. A withdrawn turn, a turn cited by a suppressed decision, and a
verbatim echo of withdrawn words never reach a worker prompt, a tail challenge, a gist
hint, an audit or a commit; neighbouring turns and other units stay useful; withdrawals
never cost attempts. Both the real CLI and the in-process direct runner are exercised.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import jobs
from aitopsy.board.connection import immediate
from aitopsy.board.ledger import create_run, freeze_run, transition_segment
from aitopsy.board.migrate import open_board
from aitopsy.cli import run as cli_run
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.coverage import LedgerState
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import VerificationError
from aitopsy.evidence import open_projection
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    parse_data_block,
    plan_run,
    release_work,
    run_false_negative_audit,
    submit_work,
    verify_state,
    withdrawal,
)
from aitopsy.pipeline import parallel_map as pm
from aitopsy.pipeline.audit import backend_judge, sample_precision
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.prompts import _cache_file
from aitopsy.pipeline.suppress import SuppressRequest, suppress

SUN = "Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
FACTS = {"sunflower": SUN, "nutshell": NUT, "mariner": MAR}
ECHO = f"Noted, you asked me to {SUN[0].lower()}{SUN[1:]} I will do that."
PARAPHRASE = "Understood, the weekly shop export stays a plain text file from now on."
PULL = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}
SUN_GRAM = " ".join(SUN.split()[2:10]).lower()  # any 8 consecutive withdrawn words


def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-withdrawal-{name}"))


def _session(home: Path, name: str, cwd: Path, turns: list[tuple[str, str]],
             minute: int = 3) -> Path:
    cwd.mkdir(parents=True, exist_ok=True)
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    sid = _sid(name)
    rows = [{"uuid": f"{name}-{i}", "sessionId": sid, "cwd": str(cwd), "type": role,
             "timestamp": f"2026-03-19T13:{minute:02d}:{i:02d}Z",
             "message": {"role": role, "content": text}} for i, (role, text) in enumerate(turns)]
    path = folder / f"{sid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _plant(root: Path, *, echo: bool = False) -> Path:
    home, work = root / "home", root / "fixture-repo"
    turns = [("user", SUN), ("user", NUT)]
    if echo:
        turns = [("user", SUN), ("assistant", ECHO), ("user", NUT), ("assistant", PARAPHRASE)]
    _session(home, "alpha", work, turns)
    _session(home, "beta", work, [("user", MAR)], minute=4)
    return home


@pytest.fixture()
def env(tmp_path: Path) -> Any:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, tmp_path
    conn.close()


def _conv(conn: sqlite3.Connection, name: str) -> str:
    return str(conn.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                            (_sid(name),)).fetchone()[0])


def _segment(conn: sqlite3.Connection, run_id: str, conv: str) -> sqlite3.Row:
    return conn.execute("SELECT * FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
                        "AND segment_idx = 0", (run_id, conv)).fetchone()


def _withdraw(conn: sqlite3.Connection, *, convs: tuple[str, ...] = (),
              ranges: tuple[str, ...] = (), ids: tuple[str, ...] = (),
              reason: str = "TIER0_COMPLIANCE") -> dict[str, Any]:
    return suppress(conn, SuppressRequest(ids=list(ids), conv_ids=list(convs),
                                          ranges=list(ranges), reason=reason))


def _data(lease: dict[str, Any]) -> dict[str, Any]:
    return parse_data_block(lease["messages"][-1]["content"])


def _submission(data: dict[str, Any], *, intent: str = "Review the reports",
                extra: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """An honest worker: one grounded candidate per planted fact it was shown."""
    out = []
    for unit in data["units"]:
        tail = unit["tail_challenge"]["turn"]
        first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
        cands = [{"quote_turn": r["turn"], "quote": fact, "claim": fact, "anchors": [name],
                  "kind": "knowledge_doc"}
                 for r in unit["turns"] if r.get("quotable")
                 for name, fact in FACTS.items() if fact in r["text"]]
        cands += (extra or {}).get(unit["unit"], [])
        disp: dict[str, Any] = {
            "unit": unit["unit"],
            "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": intent, "outcome": "unknown"}],
        }
        if cands:
            disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
        else:
            disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                        gist_terms=unit["tail_challenge"]["gist_hints"][:3])
        out.append(disp)
    return {"schema": "map.v1", "dispositions": out}


def _drain(conn: sqlite3.Connection, paths: AppPaths, cfg: AitopsyConfig, run_id: str,
           seen: list[str] | None = None) -> int:
    for done in range(20):
        lease = claim_work(conn, paths, cfg, worker_id="w", run_id=run_id)
        if lease is None:
            return done
        if seen is not None:
            seen.append(json.dumps(lease))
        assert submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                           submission=_submission(_data(lease)))["accepted"]
    raise AssertionError("queue never drained")


def _claims(conn: sqlite3.Connection) -> list[str]:
    return [str(r[0]) for r in conn.execute("SELECT claim FROM candidates ORDER BY claim")]


# -- pull worker: planned before the withdrawal, claimed after --------------------------
def test_claim_after_partial_withdrawal_keeps_true_indexes_and_neighbours(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha = _conv(conn, "alpha")
    _withdraw(conn, ranges=(f"{alpha}:0-0",))
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    text = json.dumps(lease).lower()
    assert "sunflower" not in text and "nutshell" in text and "mariner" in text
    unit = next(u for u in _data(lease)["units"] if u["conv_id"] == alpha)
    assert [r["turn"] for r in unit["turns"]] == [1] and unit["turn_start"] == 0
    assert unit["tail_challenge"]["turn"] == 1
    done = submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                       submission=_submission(_data(lease)))
    assert done["accepted"] and done["candidates"] == 2
    assert not any("sunflower" in c for c in _claims(conn))
    # Receipts and annotations carry no pointer at the withheld turn.
    assert conn.execute("SELECT COUNT(*) FROM map_turn_omissions WHERE conv_id = ? "
                        "AND turn_index = 0", (alpha,)).fetchone()[0] == 0
    span = conn.execute("SELECT turn_start, turn_end FROM episode_annotations WHERE conv_id = ?",
                        (alpha,)).fetchone()
    assert tuple(span) == (1, 1)


def test_whole_withdrawal_after_planning_excludes_unit_and_keeps_sibling(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _withdraw(conn, convs=(alpha,))
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    text = json.dumps(lease)
    assert alpha not in text and "sunflower" not in text.lower() and "nutshell" not in text
    assert [u["conv_id"] for u in _data(lease)["units"]] == [beta]
    seg = _segment(conn, plan["run_id"], alpha)
    assert seg["state"] == "EXCLUDED_USER" and seg["reason"] == "withdrawn:TIER0_COMPLIANCE"
    held = conn.execute("SELECT attempts FROM work_packs WHERE pack_id = ?",
                        (lease["pack_id"],)).fetchone()[0]
    assert held == 1  # this claim only: the claim the withdrawal interrupted was refunded
    assert submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                       submission=_submission(_data(lease)))["accepted"]
    out = execute_run(conn, paths, cfg, plan_id=plan["run_id"])
    assert out["status"] == "COMPLETED", out
    assert out["verify"]["accounting"]["UNACCOUNTED"] == 0


def test_new_plan_withdraws_before_admission(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    home = _plant(root)
    plan_run(conn, paths, cfg, roots=[home])
    alpha = _conv(conn, "alpha")
    _withdraw(conn, convs=(alpha,))
    again = plan_run(conn, paths, cfg, roots=[home])
    assert again["withdrawn"] == {"withdrawn_units": 1}
    seg = _segment(conn, again["run_id"], alpha)
    assert seg["state"] == "EXCLUDED_USER" and seg["pack_id"] is None
    body = json.loads(conn.execute("SELECT plan_json FROM runs WHERE run_id = ?",
                                   (again["run_id"],)).fetchone()[0])
    assert body["withdrawn"] == {"withdrawn_units": 1} and body["restricted_policy"]
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=again["run_id"])
    assert "sunflower" not in json.dumps(lease).lower()


def test_verbatim_echo_is_withheld_but_paraphrase_is_a_documented_limit(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root, echo=True)])
    alpha = _conv(conn, "alpha")
    _withdraw(conn, ranges=(f"{alpha}:0-0",))
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    unit = next(u for u in _data(lease)["units"] if u["conv_id"] == alpha)
    # The adjacent reply copies the withdrawn words: it is withheld with them.
    assert sorted({r["turn"] for r in unit["turns"]}) == [2, 3]
    assert SUN_GRAM not in json.dumps(lease).lower()
    # Limit: a paraphrase shares no 8-word run with the withdrawn turn and stays visible.
    assert any(PARAPHRASE in r["text"] for r in unit["turns"])


def test_withheld_turns_helper_matches_copies_anywhere_in_the_conversation(env: Any) -> None:
    conn, paths, root = env
    plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root, echo=True)])
    alpha = _conv(conn, "alpha")
    proj = open_run_projection(paths)
    try:
        rows = withdrawal.projection_rows(proj, alpha, 0, 3)
        assert withdrawal.withheld_turns(conn, proj, alpha, rows) == withdrawal.NOTHING
        _withdraw(conn, ranges=(f"{alpha}:2-2",))  # withdraw NUT only: no copy elsewhere
        held = withdrawal.withheld_turns(conn, proj, alpha, rows)
        assert held.turns == frozenset({2}) and not held.whole
        _withdraw(conn, ranges=(f"{alpha}:1-1",))  # the echo: its copy at turn 0 goes too
        held = withdrawal.withheld_turns(conn, proj, alpha, rows)
        assert held.turns == frozenset({0, 1, 2}) and not held.whole
        assert withdrawal.refs_withheld(conn, proj, [f"{alpha}:0-0#0-10@00000000"])
        assert not withdrawal.refs_withheld(conn, proj, [f"{alpha}:3-3#0-10@00000000"])
    finally:
        proj.close()


# -- leased before the withdrawal: nothing from that answer is kept --------------------
def _cli(root: Path, *args: str, ok: bool = True) -> dict[str, Any]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        code = cli_run(argv, out=out)
    reply = json.loads(out.getvalue())
    if ok:
        assert code == 0, reply
        return reply["data"]
    return {"code": code, **reply}


def test_cli_withdrawal_during_lease_reissues_and_saves_nothing(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n', encoding="utf-8")
    home = _plant(tmp_path)
    run_id = _cli(tmp_path, "plan-run", "--root", str(home))["plan_id"]
    lease = _cli(tmp_path, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
    assert "sunflower" in json.dumps(lease).lower()  # rendered before the withdrawal
    board = tmp_path / "state" / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(board)) as db:
        alpha = str(db.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                               (_sid("alpha"),)).fetchone()[0])
    _cli(tmp_path, "suppress", "--evidence", f"{alpha}:0-0", "--reason", "TIER0_COMPLIANCE")
    answer = tmp_path / "answer.json"
    answer.write_text(json.dumps(_submission(_data(lease), intent="Keep the sunflower export")),
                      encoding="utf-8")
    ack = _cli(tmp_path, "work", "submit", lease["lease_id"], str(answer))
    assert ack["accepted"] is False and ack["candidates"] == 0
    assert ack["withdrawn"] == {"excluded_units": 0, "reissued_units": 2}
    assert set(ack["states"].values()) == {"PENDING"}
    with contextlib.closing(sqlite3.connect(board)) as db:
        assert db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM episode_annotations").fetchone()[0] == 0
        attempts = db.execute("SELECT attempts FROM work_packs WHERE state = 'PENDING'"
                              ).fetchall()
    assert [r[0] for r in attempts] == [0]  # reissued without spending an attempt
    again = _cli(tmp_path, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
    assert "sunflower" not in json.dumps(again).lower()
    answer.write_text(json.dumps(_submission(_data(again))), encoding="utf-8")
    assert _cli(tmp_path, "work", "submit", again["lease_id"], str(answer))["accepted"]
    result = _cli(tmp_path, "run", "--plan", run_id)
    assert result["status"] == "COMPLETED", result
    with contextlib.closing(sqlite3.connect(board)) as db:
        claims = [r[0] for r in db.execute("SELECT claim FROM candidates")]
        intents = [r[0] for r in db.execute("SELECT intent FROM episode_annotations")]
    assert sorted(claims) == sorted([MAR, NUT])
    assert not any("sunflower" in i.lower() for i in intents)
    report = _cli(tmp_path, "verify", "--run", run_id, "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0
    assert _cli(tmp_path, "replay", "--verify")["ok"]


def test_cli_incremental_delta_never_offers_withdrawn_turns(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n', encoding="utf-8")
    home = _plant(tmp_path)
    run_id = _cli(tmp_path, "plan-run", "--root", str(home))["plan_id"]
    answer = tmp_path / "answer.json"

    def drain(seen: list[str]) -> None:
        for _ in range(10):
            lease = _cli(tmp_path, "work", "claim", "--worker", "w")["lease"]
            if not lease:
                return
            seen.append(json.dumps(lease))
            answer.write_text(json.dumps(_submission(_data(lease))), encoding="utf-8")
            assert _cli(tmp_path, "work", "submit", lease["lease_id"], str(answer))["accepted"]
        raise AssertionError("queue never drained")

    drain([])
    assert _cli(tmp_path, "run", "--plan", run_id)["status"] == "COMPLETED"
    path = next((home / ".claude" / "projects" / "demo").glob(f"{_sid('alpha')}.jsonl"))
    later = {"uuid": "alpha-9", "sessionId": _sid("alpha"), "cwd": str(tmp_path / "fixture-repo"),
             "type": "user", "timestamp": "2026-03-19T14:00:00Z",
             "message": {"role": "user", "content": "Also archive src/nutshell.py output "
                                                    "monthly under the reports folder please."}}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(later) + "\n")
    board = tmp_path / "state" / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(board)) as db:
        alpha = str(db.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                               (_sid("alpha"),)).fetchone()[0])
    _cli(tmp_path, "suppress", "--evidence", f"{alpha}:0-0", "--reason", "TIER0_COMPLIANCE")
    seen: list[str] = []
    for _ in range(4):
        out = _cli(tmp_path, "run", "--incremental")
        if out["status"] != "AWAITING_WORKERS":
            break
        drain(seen)
    assert out["status"] in ("COMPLETED", "NO_CHANGES"), out
    assert seen and "sunflower" not in "".join(seen).lower()
    # The delta re-mapped the changed unit from turn 0 on: its neighbour and the new turn.
    assert NUT in "".join(seen) and "archive src/nutshell.py" in "".join(seen)


def test_rejections_and_receipts_never_echo_withheld_words(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha = _conv(conn, "alpha")
    _withdraw(conn, ranges=(f"{alpha}:0-0",))
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    unit = next(u["unit"] for u in _data(lease)["units"] if u["conv_id"] == alpha)
    sun = {"quote_turn": 0, "quote": SUN, "claim": SUN, "anchors": ["sunflower"],
           "kind": "knowledge_doc"}
    bad = _submission(_data(lease))
    for disp in bad["dispositions"]:
        if disp["unit"] == unit:
            disp["candidates"] = [sun]
    with pytest.raises(VerificationError) as err:
        submit_work(conn, paths, cfg, lease_id=lease["lease_id"], submission=bad)
    shown = json.dumps(err.value.to_dict()).lower()
    assert "sunflower" not in shown and "retain" not in shown
    assert {v["check"] for v in err.value.details["violations"]} >= {"C3_quote"}
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    done = submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                       submission=_submission(_data(lease), extra={unit: [sun]}))
    assert done["accepted"] and done["pruned_count"] == 1
    row = conn.execute("SELECT quote_turn, evidence_ref FROM map_candidate_omissions "
                       "WHERE conv_id = ?", (alpha,)).fetchone()
    assert tuple(row) == (None, None)
    assert not any("sunflower" in c for c in _claims(conn))


def test_withdrawal_between_validation_and_commit_restarts_the_submit(
    env: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha = _conv(conn, "alpha")
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    real = pm.validate_submission
    fired: list[int] = []

    def racing(*args: Any, **kwargs: Any) -> Any:
        if not fired:  # another process withdraws while this submission is validated
            fired.append(1)
            other = open_board(paths.board_path)
            try:
                _withdraw(other, ranges=(f"{alpha}:0-0",))
            finally:
                other.close()
        return real(*args, **kwargs)

    monkeypatch.setattr(pm, "validate_submission", racing)
    ack = submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                      submission=_submission(_data(lease)))
    assert fired and ack["accepted"] is False and ack["withdrawn"]["reissued_units"] == 2
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


def test_withdrawal_never_turns_retries_into_quarantine(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    for _ in range(2):  # two abandoned attempts (counted, as before)
        lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
        release_work(conn, lease_id=lease["lease_id"], reason="worker gave up")
    _withdraw(conn, convs=(alpha,))
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    assert [u["conv_id"] for u in _data(lease)["units"]] == [beta]
    assert conn.execute("SELECT attempts FROM work_packs WHERE pack_id = ?",
                        (lease["pack_id"],)).fetchone()[0] == jobs.DEFAULT_MAX_ATTEMPTS
    assert submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                       submission=_submission(_data(lease)))["accepted"]
    states = Counter(r[0] for r in conn.execute(
        "SELECT state FROM segment_ledger WHERE run_id = ?", (plan["run_id"],)))
    assert "QUARANTINED" not in states and states["EXCLUDED_USER"] == 1


def test_tightened_restricted_policy_settles_claim_without_prompt(env: Any) -> None:
    conn, paths, root = env
    home = root / "home"
    _session(home, "alpha", root / "orchard-ws", [("user", SUN), ("user", NUT)])
    _session(home, "beta", root / "harbor-ws", [("user", MAR)], minute=4)
    plan = plan_run(conn, paths, config_from_mapping(PULL), roots=[home])
    tightened = config_from_mapping({**PULL, "privacy": {"restricted_terms": ["orchard-ws"]}})
    seen: list[str] = []
    assert _drain(conn, paths, tightened, plan["run_id"], seen) == 1
    assert "sunflower" not in "".join(seen).lower() and "mariner" in "".join(seen)
    seg = _segment(conn, plan["run_id"], _conv(conn, "alpha"))
    assert seg["state"] == "EXCLUDED_USER" and seg["reason"].startswith("T0e:restricted_")


def test_pilot_settles_withdrawn_units_as_user_exclusions(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    alpha = _conv(conn, "alpha")
    _withdraw(conn, convs=(alpha,))
    out = execute_run(conn, paths, cfg, plan_id=plan["run_id"], pilot=True)
    assert out["status"] == "AWAITING_WORKERS"
    seg = _segment(conn, plan["run_id"], alpha)
    assert seg["state"] == "EXCLUDED_USER" and seg["reason"].startswith("withdrawn:")


# -- direct backend: a suppression recorded by another process mid-run ------------------
class _WithdrawingBackend:
    backend_id = "direct-stub"
    lane = PrivacyLane.LOCAL_ONLY
    context_window = 200_000

    def __init__(self, paths: AppPaths, conv: str) -> None:
        self.paths, self.conv = paths, conv
        self.prompts: list[str] = []
        self.requests: list[InferenceRequest] = []

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "audit.v1":
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"})
        if request.response_schema != "map.v1":  # bogus fold -> deterministic fallback
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": "bogus"})
        self.prompts.append(request.messages[1]["content"])
        self.requests.append(request)
        if len(self.prompts) == 1:  # the operator withdraws while the model is answering
            other = open_board(self.paths.board_path)
            try:
                _withdraw(other, ranges=(f"{self.conv}:0-0",))
            finally:
                other.close()
        return InferenceResponse(request.cache_key,
                                 _submission(parse_data_block(request.messages[1]["content"])))


def test_direct_run_reissues_a_pack_withdrawn_mid_flight(env: Any) -> None:
    conn, paths, root = env
    cfg = AitopsyConfig()
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    backend = _WithdrawingBackend(paths, _conv(conn, "alpha"))
    out = execute_run(conn, paths, cfg, plan_id=plan["run_id"], backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert out["map"]["reissued_units"] == 2 and out["map"]["withdrawn_packs"] == 1
    assert "sunflower" in backend.prompts[0].lower()  # an already viewed prompt
    assert all("sunflower" not in p.lower() for p in backend.prompts[1:])
    assert len(backend.prompts) == 2
    assert not _cache_file(paths.cache_dir, backend.requests[0]).exists()
    assert sorted(_claims(conn)) == sorted([MAR, NUT])
    full = verify_state(conn, paths, cfg, run_id=plan["run_id"], level="all")
    assert full["ok"] and full["accounting"]["UNACCOUNTED"] == 0


# -- decisions, audits and precision samples --------------------------------------------
def _completed(conn: sqlite3.Connection, paths: AppPaths, root: Path) -> tuple[str, Path]:
    cfg = config_from_mapping(PULL)
    home = _plant(root)
    plan = plan_run(conn, paths, cfg, roots=[home])
    _drain(conn, paths, cfg, plan["run_id"])
    assert execute_run(conn, paths, cfg, plan_id=plan["run_id"])["status"] == "COMPLETED"
    return plan["run_id"], home


def test_suppressed_decision_withholds_its_cited_turn_from_later_plans(env: Any) -> None:
    conn, paths, root = env
    run_id, home = _completed(conn, paths, root)
    alpha = _conv(conn, "alpha")
    decision = next(str(r[0]) for r in conn.execute(
        "SELECT decision_id, span_refs_json FROM decision_records")
        if f'"{alpha}:0-0#' in str(r[1]))
    _withdraw(conn, ids=(decision,), reason="BIO_CORRECTION")
    cfg = config_from_mapping(PULL)
    again = plan_run(conn, paths, cfg, roots=[home])
    seen: list[str] = []
    _drain(conn, paths, cfg, again["run_id"], seen)
    assert seen and "sunflower" not in "".join(seen).lower()
    assert "nutshell" in "".join(seen) and "mariner" in "".join(seen)
    assert run_id != again["run_id"]


def test_precision_sample_skips_withdrawn_candidates(env: Any) -> None:
    conn, paths, root = env
    run_id, _home = _completed(conn, paths, root)
    alpha = _conv(conn, "alpha")
    _withdraw(conn, ranges=(f"{alpha}:0-0",))
    skipped: list[str] = []
    proj = open_run_projection(paths)
    try:
        picked = sample_precision(conn, run_id, rate=1.0, proj=proj, withdrawn=skipped)
    finally:
        proj.close()
    assert len(skipped) == 1 and all("sunflower" not in c["claim"] for _s, c in picked)
    assert {c["claim"] for _s, c in picked} == {NUT, MAR}


def _audit_board(tmp_path: Path, n: int = 6) -> tuple[sqlite3.Connection, str]:
    conn = open_board(tmp_path / "audit" / "blackboard.sqlite")
    with immediate(conn):
        conn.execute(
            "INSERT INTO source_stores (store_id, adapter_id, root_path, kind, status, "
            "discovered_at) VALUES ('st1', 'synthetic', 'fixture', 'jsonl', 'READY', 'now')")
        conn.executemany(
            "INSERT INTO conversations (conv_id, store_id, native_id, turn_count) "
            "VALUES (?, 'st1', ?, 10)", [(f"n{i:02d}", f"n{i:02d}") for i in range(n)])
    create_run(conn, "ra")
    freeze_run(conn, "ra", [(f"n{i:02d}", 10) for i in range(n)])
    for i in range(n):
        transition_segment(conn, "ra", f"n{i:02d}", 0, LedgerState.MAPPED_NO_SIGNAL)
    return conn, "ra"


@pytest.mark.parametrize("workers", [1, 2])
def test_false_negative_audit_never_sends_a_withdrawn_unit(tmp_path: Path, workers: int) -> None:
    conn, run_id = _audit_board(tmp_path)
    _withdraw(conn, convs=("n00", "n01", "n02"))
    asked: list[str] = []

    class Auditor:
        backend_id = "audit-stub"
        lane = PrivacyLane.PRIVATE  # may read every synthetic unit: only withdrawal stops it
        context_window = 8_000

        def complete(self, request: InferenceRequest) -> InferenceResponse:
            asked.append(parse_data_block(request.messages[1]["content"])["unit"])
            return InferenceResponse(request.cache_key, {"missed": True, "reason": "look"})

    judge = backend_judge(AitopsyConfig(), Auditor(), None)
    try:
        out = run_false_negative_audit(conn, open_projection(None), run_id, rate=1.0, seed="s",
                                       judge=judge, workers=workers)
        rows = {str(r[0]): json.loads(r[1]) for r in conn.execute(
            "SELECT conv_id, result_json FROM false_neg_audit WHERE run_id = ?", (run_id,))}
    finally:
        conn.close()
    assert sorted(asked) == ["n03/0", "n04/0", "n05/0"]
    assert sorted(out["requeued"]) == ["n03/0", "n04/0", "n05/0"]
    assert all(rows[c]["reason"] == "withdrawn" for c in ("n00", "n01", "n02"))


def test_lazy_tail_withdrawn_keeps_the_head_mapping(env: Any) -> None:
    conn, paths, root = env
    long_dialog = [
        ("user", "The test suite fails on import, please fix the loader in src/demo/config.py"),
        ("assistant", "I will run uv run pytest -q to reproduce the failure first."),
        ("user", "ImportError: cannot import name load_config from demo.settings"),
        ("assistant", "The function load_config moved; I updated the import in "
                      "src/demo/config.py accordingly."),
        ("user", "ok, also keep the retries setting in pyproject.toml unchanged please"),
        ("assistant", "Understood, retries stays at three in pyproject.toml."),
        ("user", "collected 12 items, 12 passed in 0.4s"),
        ("assistant", "All tests pass now with uv run pytest -q."),
        ("user", "no, that is wrong, the ImportError still fails when I run uv run pytest -q "
                 "--maxfail=1"),
        ("assistant", "You are right, the cache module also imports load_config from "
                      "demo.settings."),
        ("user", "ImportError: cannot import name load_config from demo.settings"),
        ("user", "Always run uv run pytest -q --maxfail=1 before saying the loader is fixed."),
    ]
    _session(root / "home", "gamma", root / "fixture-repo", long_dialog)
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[root / "home"])
    gamma = _conv(conn, "gamma")
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"])
    head = ("The function load_config moved; I updated the import in src/demo/config.py")
    lazy = _submission(_data(lease), extra={f"{gamma}/0": [{
        "quote_turn": 3, "quote": head, "kind": "knowledge_doc", "anchors": ["load_config"],
        "claim": "`load_config` moved out of demo.settings; fix imports in src/demo/config.py",
    }]})
    done = submit_work(conn, paths, cfg, lease_id=lease["lease_id"], submission=lazy)
    assert done["resliced"] == [f"{gamma}/0"], done
    _withdraw(conn, ranges=(f"{gamma}:8-11",))
    assert claim_work(conn, paths, cfg, worker_id="w", run_id=plan["run_id"]) is None
    seg = _segment(conn, plan["run_id"], gamma)
    assert seg["state"] == "MAPPED_SIGNAL"
    assert conn.execute("SELECT state FROM work_packs WHERE pack_id = ?",
                        (seg["pack_id"],)).fetchone()[0] == "DONE"
    out = execute_run(conn, paths, cfg, plan_id=plan["run_id"])
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
