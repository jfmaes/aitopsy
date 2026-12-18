"""Evidence withdrawn after its Map commit never reaches the Fold or replaces healthy knowledge.

Synthetic sessions only. A candidate committed before its evidence was withdrawn (a turn
range, a whole conversation, a suppressed decision's citation, a verbatim echo, or a
workspace restricted since planning) is folded as history only: a targetless ``NOOP`` with
``reason = withdrawn_before_fold`` and its id. It is never sent to a proposer (single,
parallel, accelerated prefix, custom or backend), never supersedes, merges into, opens or
resolves anything, and is never compiled. Neither a request's context nor a cached answer
keeps withdrawn words. An older answer survives a withdrawn correction on both the
deterministic and the proposal path, while unrelated candidates still compile.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.migrate import open_board
from aitopsy.board.outbox import decision_artifact_id
from aitopsy.cli import run as cli_run
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    parse_data_block,
    plan_run,
    submit_work,
    verify_state,
)
from aitopsy.pipeline.fold import backend_proposer, fold_project, fold_run
from aitopsy.pipeline.fold_withheld import WITHDRAWN_REASON, FoldGate, held_op, recorded_held
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.pipeline.prompts import _cache_file
from aitopsy.pipeline.replay import verify_replay
from aitopsy.pipeline.replay_fold import refold_run
from aitopsy.pipeline.suppress import SuppressRequest, suppress

SUN = "Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
OLD = ("Set database connection pool timeout inside src/cache.py to 30 seconds before retrying "
       "failed requests during automated staging deployments under load.")
NEW = OLD.replace("30", "60")
JOURNAL = "Rotate event journals in src/buffer.py after every successful nightly export run."
ECHO = f"Noted, I will {SUN[0].lower()}{SUN[1:]}"  # copies the withdrawn request verbatim
PARAPHRASE = "Understood, the weekly shop export stays a plain text file from now on."
MYSTERY = "Why does the nightly rebuild in src/ledger.py fail intermittently on Mondays?"
FIX = "The nightly rebuild in src/ledger.py was fixed by pinning the Monday cron timezone."
FIX2 = "The nightly rebuild in src/ledger.py was fixed by moving the Monday cron job to UTC."
OPENER = "Can you look at the deploy notes in src/deploy.py before we start today?"
FACTS = (SUN, NUT, MAR, OLD, NEW, JOURNAL, ECHO, MYSTERY)
PULL = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}
WORDS = ("amber", "birch", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo",
         "juniper", "kestrel", "lagoon", "meadow", "nectar", "onyx", "pepper", "quartz",
         "raven", "saffron", "tundra")
NOTES = tuple(f"Route the {w} uploads through src/{w}.py before the weekly {w} digest is "
              f"published." for w in WORDS)


def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-fold-withdrawal-{name}"))


def _session(home: Path, name: str, cwd: Path, turns: list[tuple[str, str]],
             minute: int = 3, day: int = 19) -> None:
    cwd.mkdir(parents=True, exist_ok=True)
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    sid = _sid(name)
    rows = [{"uuid": f"{name}-{i}", "sessionId": sid, "cwd": str(cwd), "type": role,
             "timestamp": f"2026-03-{day:02d}T13:{minute:02d}:{i:02d}Z",
             "message": {"role": role, "content": text}} for i, (role, text) in enumerate(turns)]
    (folder / f"{sid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                         encoding="utf-8")


@pytest.fixture()
def env(tmp_path: Path) -> Any:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, tmp_path
    conn.close()


def _conv(conn: sqlite3.Connection, name: str) -> str:
    return str(conn.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                            (_sid(name),)).fetchone()[0])


def _cand(conn: sqlite3.Connection, claim: str) -> sqlite3.Row:
    return conn.execute("SELECT * FROM candidates WHERE claim = ?", (claim,)).fetchone()


def _withdraw(conn: sqlite3.Connection, *, convs: tuple[str, ...] = (),
              ranges: tuple[str, ...] = (), ids: tuple[str, ...] = ()) -> None:
    suppress(conn, SuppressRequest(ids=list(ids), conv_ids=list(convs), ranges=list(ranges),
                                   reason="TIER0_COMPLIANCE"))


def _submission(data: dict[str, Any], facts: tuple[str, ...] = FACTS) -> dict[str, Any]:
    """An honest worker: one grounded candidate per planted fact it was shown."""
    out = []
    for unit in data["units"]:
        tail = unit["tail_challenge"]["turn"]
        first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
        cands = [{"quote_turn": r["turn"], "quote": fact, "claim": fact, "kind": "knowledge_doc",
                  "anchors": [fact.split("src/")[1].split(".py")[0]],
                  # its own compartment, so the echo stays a decision of its own
                  "bucket": "infra_ops" if fact == ECHO else "general_dev"}
                 for r in unit["turns"] if r.get("quotable")
                 for fact in facts if fact in r["text"]]
        disp: dict[str, Any] = {
            "unit": unit["unit"],
            "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review the reports", "outcome": "unknown"}],
        }
        if cands:
            disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
        else:
            disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                        gist_terms=unit["tail_challenge"]["gist_hints"][:3])
        out.append(disp)
    return {"schema": "map.v1", "dispositions": out}


def _mapped(conn: sqlite3.Connection, paths: AppPaths, home: Path,
            cfg: AitopsyConfig | None = None, facts: tuple[str, ...] = FACTS) -> str:
    """Plan ``home`` and commit every unit through an honest pull worker."""
    cfg = cfg or config_from_mapping(PULL)
    run_id = str(plan_run(conn, paths, cfg, roots=[home])["run_id"])
    for _ in range(40):
        lease = claim_work(conn, paths, cfg, worker_id="w", run_id=run_id)
        if lease is None:
            return run_id
        data = parse_data_block(lease["messages"][-1]["content"])
        assert submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                           submission=_submission(data, facts))["accepted"]
    raise AssertionError("queue never drained")


class _Recorder:
    """In-process backend: records every Fold request and proposes one ADD per candidate."""

    backend_id = "fold-recorder"
    lane = PrivacyLane.LOCAL_ONLY
    context_window = 200_000

    def __init__(self, on_fold: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.on_fold = on_fold
        self.folds: list[dict[str, Any]] = []
        self.wire: list[str] = []
        self.requests: list[InferenceRequest] = []

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        schema = request.response_schema
        if schema == "audit.v1":
            return InferenceResponse(request.cache_key,
                                     {"missed": False, "reason": "clean", "anchors": []})
        if schema == "precision.v1":
            return InferenceResponse(request.cache_key,
                                     {"false_positive": False, "reason": "checked"})
        assert schema == "fold.v1", schema
        data = parse_data_block(request.messages[-1]["content"])
        self.folds.append(data)
        self.wire.append(json.dumps(request.messages))
        self.requests.append(request)
        if self.on_fold is not None:
            self.on_fold(data)
        ops = [{"kind": "ADD_DECISION", "candidate_ids": [c["candidate_id"]], "text": c["claim"],
                "target_id": None} for c in data["candidates"]]
        return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": ops})

    def sent(self) -> str:
        return "\n".join(self.wire).lower()


def _active(conn: sqlite3.Connection) -> list[str]:
    return sorted(str(r[0]) for r in conn.execute(
        "SELECT statement FROM active_decisions WHERE status = 'ACTIVE'"))


def _ops_of(conn: sqlite3.Connection, cid: str) -> list[tuple[str, Any, Any, dict[str, Any]]]:
    out = []
    for kind, target, new, raw in conn.execute(
            "SELECT op_kind, target_id, new_id, payload_json FROM project_folds ORDER BY seq"):
        payload = json.loads(raw)
        if cid in (payload.get("candidate_ids") or ()):
            out.append((str(kind), target, new, payload))
    return out


def _assert_history_only(conn: sqlite3.Connection, cid: str) -> None:
    """``cid`` was folded once, as a targetless NOOP carrying only its id and the reason."""
    assert _ops_of(conn, cid) == [("NOOP", None, None, {"candidate_ids": [cid],
                                                        "reason": WITHDRAWN_REASON})]


def _proof(conn: sqlite3.Connection, paths: AppPaths, cfg: AitopsyConfig, run_id: str) -> None:
    report = verify_state(conn, paths, cfg, run_id=run_id, level="all")
    assert report["ok"], report.get("violations")
    assert report["accounting"]["UNACCOUNTED"] == 0
    proj = open_run_projection(paths)
    try:
        replay = verify_replay(conn, proj, paths, run_id=run_id)
    finally:
        proj.close()
    assert replay["ok"], replay["failures"]
    refold = refold_run(conn, run_id=run_id)
    assert refold["decisions"]["delta"] == 0, refold
    assert refold["supersede_edges"]["added"] == refold["supersede_edges"]["removed"] == []


def _plant_pair(root: Path, *, echo: bool = False) -> Path:
    home, work = root / "home", root / "fixture-repo"
    turns = [("user", SUN), ("user", NUT)]
    if echo:
        turns = [("user", SUN), ("assistant", ECHO), ("user", NUT), ("assistant", PARAPHRASE)]
    _session(home, "alpha", work, turns)
    _session(home, "beta", work, [("user", MAR)], minute=4)
    return home


# -- withdrawn after Map commit: the proposal path ----------------------------------------
@pytest.mark.parametrize("whole", [False, True])
def test_withdrawn_candidate_never_reaches_the_fold_proposer(env: Any, whole: bool) -> None:
    conn, paths, root = env
    run_id = _mapped(conn, paths, _plant_pair(root))
    alpha = _conv(conn, "alpha")
    sun, nut = _cand(conn, SUN), _cand(conn, NUT)
    _withdraw(conn, **({"convs": (alpha,)} if whole else {"ranges": (f"{alpha}:0-0",)}))
    backend = _Recorder()
    cfg = AitopsyConfig()
    out = execute_run(conn, paths, cfg, plan_id=run_id, backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    sent = backend.sent()
    assert backend.folds and "sunflower" not in sent
    assert sun["candidate_id"] not in sent and str(sun["span_ref"]).lower() not in sent
    assert "mariner" in sent and ("nutshell" in sent) is not whole  # neighbours stay useful
    _assert_history_only(conn, sun["candidate_id"])
    withheld = [SUN, NUT] if whole else [SUN]
    assert out["fold"][WITHDRAWN_REASON] == len(withheld)
    assert _active(conn) == sorted({SUN, NUT, MAR} - set(withheld))
    if whole:
        _assert_history_only(conn, nut["candidate_id"])
    _proof(conn, paths, cfg, run_id)


def test_withdrawn_candidate_never_merges_into_healthy_knowledge(env: Any) -> None:
    """A withheld restatement of a healthy decision must not join (and so hide) it."""
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    _session(home, "first", work, [("user", MAR)])
    _session(home, "again", work, [("user", OPENER), ("assistant", "I read src/deploy.py."),
                                   ("user", MAR)], minute=5)
    cfg = config_from_mapping(PULL)
    run_id = _mapped(conn, paths, home, cfg)
    _withdraw(conn, convs=(_conv(conn, "again"),))
    out = execute_run(conn, paths, cfg, plan_id=run_id)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert _active(conn) == [MAR]  # the healthy copy is still the active answer
    (refs,) = conn.execute("SELECT span_refs_json FROM decision_records").fetchone()
    assert _conv(conn, "again") not in refs
    again = conn.execute("SELECT candidate_id FROM candidates WHERE conv_id = ?",
                         (_conv(conn, "again"),)).fetchone()[0]
    _assert_history_only(conn, again)
    _proof(conn, paths, cfg, run_id)


# -- an older answer survives a withdrawn correction ---------------------------------------
def _correction_board(conn: sqlite3.Connection, paths: AppPaths, root: Path) -> str:
    """Run 1 answers 30 s; run 2 maps a 60 s correction and an unrelated note."""
    work = root / "alpha"
    _session(root / "one", "one", work, [("user", OLD)], day=1)
    cfg = config_from_mapping(PULL)
    first = _mapped(conn, paths, root / "one", cfg)
    assert execute_run(conn, paths, cfg, plan_id=first)["status"] == "COMPLETED"
    assert _active(conn) == [OLD]
    _session(root / "two", "two", work, [("user", NEW)], day=2)
    _session(root / "two", "three", work, [("user", JOURNAL)], minute=5, day=2)
    return _mapped(conn, paths, root / "two", cfg)


@pytest.mark.parametrize("path", ["deterministic", "proposal"])
def test_older_answer_survives_a_correction_withdrawn_before_its_fold(
        env: Any, path: str) -> None:
    conn, paths, root = env
    run_id = _correction_board(conn, paths, root)
    _withdraw(conn, convs=(_conv(conn, "two"),))
    backend = _Recorder() if path == "proposal" else None
    cfg = AitopsyConfig() if backend is not None else config_from_mapping(PULL)
    out = execute_run(conn, paths, cfg, plan_id=run_id, backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert _active(conn) == sorted([OLD, JOURNAL])  # 30 s kept, the unrelated note compiled
    assert out["fold"]["ops"].get("SUPERSEDE", 0) == 0
    _assert_history_only(conn, _cand(conn, NEW)["candidate_id"])
    for statement in (OLD, JOURNAL):  # both documents are live
        did, project = conn.execute("SELECT decision_id, project_key FROM decision_records "
                                    "WHERE statement = ?", (statement,)).fetchone()
        status = conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                              (decision_artifact_id(project, did),)).fetchone()
        assert status is not None and status[0] in ("VERIFIED", "PUBLISHED"), statement
    assert conn.execute("SELECT COUNT(*) FROM decision_records WHERE statement = ?",
                        (NEW,)).fetchone()[0] == 0
    if backend is not None:
        assert "60 seconds" not in backend.sent() and "journals" in backend.sent()
    _proof(conn, paths, cfg, run_id)


def _cli(root: Path, *args: str) -> dict[str, Any]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        code = cli_run(argv, out=out)
    reply = json.loads(out.getvalue())
    assert code == 0, reply
    return reply["data"]


def _cli_feed(root: Path, n: int, message: str) -> tuple[str, str]:
    """Plan and submit one synthetic session through the real CLI; returns (run, conv)."""
    _session(root / f"feed{n}", f"feed{n}", root / "alpha", [("user", message)], day=n)
    run_id = _cli(root, "plan-run", "--root", str(root / f"feed{n}"))["plan_id"]
    lease = _cli(root, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
    data = parse_data_block(lease["messages"][-1]["content"])
    answer = root / "answer.json"
    answer.write_text(json.dumps(_submission(data)), encoding="utf-8")
    assert _cli(root, "work", "submit", lease["lease_id"], str(answer))["accepted"]
    return run_id, data["units"][0]["conv_id"]


def test_cli_supersession_withdrawn_before_finalize_keeps_the_answer(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
        f'[sink]\nkind = "sqlite"\ndestination = {json.dumps(str(tmp_path / "kb.sqlite"))}\n'
        "[sink.options]\naccept_private = true\n", encoding="utf-8")
    first, _conv1 = _cli_feed(tmp_path, 1, OLD)
    assert _cli(tmp_path, "run", "--plan", first)["status"] == "COMPLETED"
    assert _cli(tmp_path, "sync", "--run", first)["ok"]
    second, conv2 = _cli_feed(tmp_path, 2, NEW)
    _cli(tmp_path, "suppress", "--conv-ids", conv2, "--reason", "TIER0_COMPLIANCE")
    done = _cli(tmp_path, "run", "--plan", second)
    assert done["status"] == "COMPLETED" and done["fold"][WITHDRAWN_REASON] == 1
    assert _cli(tmp_path, "verify", "--run", second, "--level", "all")["ok"]
    assert _cli(tmp_path, "replay", "--run", second, "--verify")["ok"]
    assert _cli(tmp_path, "sync", "--run", second)["ok"]
    hits = _cli(tmp_path, "search", "pool timeout", "--project",
                project_key_for_path(str(tmp_path / "alpha")))["results"]
    assert any(OLD in r["snippet"] for r in hits if r["source"] == "kb")
    assert not any("60 seconds" in r["snippet"] for r in hits)
    with contextlib.closing(sqlite3.connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        active = [r[0] for r in db.execute(
            "SELECT statement FROM decision_records WHERE status = 'ACTIVE'")]
    assert active == [OLD]


# -- context, echoes, restrictions -----------------------------------------------------------
def test_context_never_shows_a_withdrawn_mystery_or_echoed_decision(env: Any) -> None:
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    _session(home, "puzzle", work, [("user", MYSTERY)], day=1)
    _session(home, "echoed", work, [("user", SUN), ("assistant", ECHO)], minute=4, day=1)
    cfg = config_from_mapping(PULL)
    first = _mapped(conn, paths, home, cfg)
    assert execute_run(conn, paths, cfg, plan_id=first)["status"] == "COMPLETED"
    assert conn.execute("SELECT COUNT(*) FROM open_mysteries WHERE status = 'OPEN'"
                        ).fetchone()[0] == 1
    echoed = _conv(conn, "echoed")
    # Withdraw the request only: the echo stays active on the board (no overlap) but its
    # words are the withdrawn ones; the open question's conversation goes entirely.
    _withdraw(conn, convs=(_conv(conn, "puzzle"),), ranges=(f"{echoed}:0-0",))
    assert ECHO in _active(conn)
    later = root / "later"
    _session(later, "later", work, [("user", MAR)], day=2)
    second = _mapped(conn, paths, later, cfg)
    backend = _Recorder()
    out = execute_run(conn, paths, AitopsyConfig(), plan_id=second, backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    (data,) = backend.folds
    assert [c["claim"] for c in data["candidates"]] == [MAR]
    assert data["decisions"] == [] and data["mysteries"] == []
    assert "sunflower" not in backend.sent() and "ledger" not in backend.sent()
    # Nothing was erased or reopened: both records stay as they were.
    assert ECHO in _active(conn)
    assert conn.execute("SELECT status FROM open_mysteries").fetchone()[0] == "OPEN"


def test_withheld_fix_never_resolves_and_a_withdrawn_resolution_stays_history(
        env: Any) -> None:
    conn, paths, root = env
    work, cfg, facts = root / "fixture-repo", config_from_mapping(PULL), (*FACTS, FIX, FIX2)

    def run(name: str, turns: list[tuple[str, str]], day: int, *, withdraw: bool = False,
            backend: _Recorder | None = None) -> str:
        _session(root / name, name, work, turns, day=day)
        run_id = _mapped(conn, paths, root / name, cfg, facts)
        if withdraw:
            _withdraw(conn, convs=(_conv(conn, name),))
        out = execute_run(conn, paths, AitopsyConfig() if backend else cfg, plan_id=run_id,
                          backend=backend)
        assert out["status"] == "COMPLETED", out["verify"]["violations"]
        return run_id

    def mystery() -> str:
        return str(conn.execute("SELECT status FROM open_mysteries").fetchone()[0])

    run("puzzle", [("user", MYSTERY)], 1)
    assert mystery() == "OPEN"
    held = run("fix", [("user", FIX)], 2, withdraw=True)  # withdrawn before its Fold
    assert mystery() == "OPEN" and FIX not in _active(conn)
    _assert_history_only(conn, _cand(conn, FIX)["candidate_id"])
    _proof(conn, paths, cfg, held)
    run("fix2", [("user", FIX2)], 3)  # a healthy fix resolves the problem
    assert mystery() == "RESOLVED" and FIX2 in _active(conn)
    _withdraw(conn, convs=(_conv(conn, "fix2"),))  # the resolution is withdrawn later
    backend = _Recorder()
    run("later", [("user", MAR)], 4, backend=backend)
    (data,) = backend.folds
    assert data["decisions"] == [] and data["mysteries"] == []
    assert "ledger" not in backend.sent() and "cron" not in backend.sent()
    assert mystery() == "RESOLVED"  # older history is neither reopened nor rewritten
    assert _active(conn) == [MAR]


def test_echoed_turn_is_withheld_and_paraphrase_is_a_documented_limit(env: Any) -> None:
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    _session(home, "alpha", work, [("user", SUN), ("assistant", ECHO), ("user", NUT),
                                   ("assistant", PARAPHRASE)])
    cfg = config_from_mapping(PULL)
    run_id = _mapped(conn, paths, home, cfg)
    alpha = _conv(conn, "alpha")
    _withdraw(conn, ranges=(f"{alpha}:0-0",))
    seen: list[dict[str, Any]] = []

    def propose(request: dict[str, Any]) -> None:
        seen.append(request)

    proj = open_run_projection(paths)
    try:
        project = str(_cand(conn, NUT)["project_key"])
        fold_project(conn, run_id, project, propose=propose, proj=proj)
        gate = FoldGate(conn, proj)
        quoted = dict(_cand(conn, NUT))
        # A healthy citation whose own words copy the withdrawn request is withheld too.
        copied = {**quoted, "candidate_id": "k-copy", "rationale": SUN}
        paraphrased = {**quoted, "candidate_id": "k-para", "rationale": PARAPHRASE}
        assert gate.candidate(copied) and not gate.candidate(paraphrased)
    finally:
        proj.close()
    claims = [c["claim"] for r in seen for c in r["candidates"]]
    assert claims == [NUT]
    _assert_history_only(conn, _cand(conn, SUN)["candidate_id"])
    _assert_history_only(conn, _cand(conn, ECHO)["candidate_id"])


def test_suppressed_decision_withholds_candidates_citing_its_turns(env: Any) -> None:
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    _session(home, "alpha", work, [("user", SUN), ("user", NUT)], day=1)
    cfg = config_from_mapping(PULL)
    first = _mapped(conn, paths, home, cfg)
    assert execute_run(conn, paths, cfg, plan_id=first)["status"] == "COMPLETED"
    (decision,) = [r[0] for r in conn.execute(
        "SELECT decision_id FROM decision_records WHERE statement = ?", (SUN,))]
    second = _mapped(conn, paths, home, cfg)  # the same session, mapped again
    _withdraw(conn, ids=(str(decision),))
    out = execute_run(conn, paths, cfg, plan_id=second)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    again = conn.execute("SELECT candidate_id FROM candidates WHERE run_id = ? AND claim = ?",
                         (second, SUN)).fetchone()[0]
    _assert_history_only(conn, again)
    assert _active(conn) == [NUT]
    _proof(conn, paths, cfg, second)


def test_restriction_tightened_after_map_withholds_the_workspace(env: Any) -> None:
    conn, paths, root = env
    home = root / "home"
    _session(home, "guarded", root / "mallowquest-repo", [("user", SUN)])
    _session(home, "open", root / "fixture-repo", [("user", MAR)], minute=4)
    run_id = _mapped(conn, paths, home)
    tightened = config_from_mapping({"privacy": {"restricted_terms": ["mallowquest"]}})
    backend = _Recorder()
    out = execute_run(conn, paths, tightened, plan_id=run_id, backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    assert "sunflower" not in backend.sent() and "mallowquest" not in backend.sent()
    assert "mariner" in backend.sent()
    _assert_history_only(conn, _cand(conn, SUN)["candidate_id"])
    assert _active(conn) == [MAR]


# -- the batched and parallel paths ----------------------------------------------------------
def test_parallel_projects_send_neither_withheld_candidates_nor_context(env: Any) -> None:
    conn, paths, root = env
    home = root / "home"
    _session(home, "alpha", root / "first-repo", [("user", SUN), ("user", NUT)])
    _session(home, "beta", root / "second-repo", [("user", MAR)], minute=4)
    _session(home, "gamma", root / "second-repo", [("user", JOURNAL)], minute=5)
    run_id = _mapped(conn, paths, home)
    _withdraw(conn, ranges=(f"{_conv(conn, 'alpha')}:0-0",))
    backend, cfg = _Recorder(), AitopsyConfig()
    proj = open_run_projection(paths)
    try:
        out = fold_run(conn, run_id, propose=backend_proposer(conn, paths, cfg, backend),
                       workers=2, proj=proj, config=cfg)
    finally:
        proj.close()
    assert "sunflower" not in backend.sent() and len(backend.folds) == 2
    proposed = sorted(c["claim"] for f in backend.folds for c in f["candidates"])
    assert proposed == sorted([NUT, MAR, JOURNAL])
    assert out["projects"] == 2 and out[WITHDRAWN_REASON] == 1
    _assert_history_only(conn, _cand(conn, SUN)["candidate_id"])
    assert _active(conn) == sorted([NUT, MAR, JOURNAL])


def test_withdrawal_between_batches_is_rechecked_before_each_call(env: Any) -> None:
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    _session(home, "alpha", work, [("user", MAR)], minute=1)
    _session(home, "beta", work, [("user", SUN)], minute=2)
    _session(home, "gamma", work, [("user", NUT)], minute=3)
    run_id = _mapped(conn, paths, home)
    beta = _conv(conn, "beta")
    seen: list[str] = []

    def propose(request: dict[str, Any]) -> None:
        seen.extend(c["claim"] for c in request["candidates"])
        if len(seen) == 1:  # another process withdraws the next batch meanwhile
            other = open_board(paths.board_path)
            try:
                _withdraw(other, convs=(beta,))
            finally:
                other.close()

    project = str(_cand(conn, MAR)["project_key"])
    proj = open_run_projection(paths)
    try:
        fold_project(conn, run_id, project, propose=propose, batch_size=1, proj=proj)
    finally:
        proj.close()
    assert seen == [MAR, NUT]
    _assert_history_only(conn, _cand(conn, SUN)["candidate_id"])
    assert _active(conn) == sorted([MAR, NUT])


def test_withdrawal_while_the_model_works_discards_its_answer_and_cache(env: Any) -> None:
    conn, paths, root = env
    run_id = _mapped(conn, paths, _plant_pair(root))
    alpha = _conv(conn, "alpha")

    def withdraw(_data: dict[str, Any]) -> None:
        other = open_board(paths.board_path)
        try:
            _withdraw(other, ranges=(f"{alpha}:0-0",))
        finally:
            other.close()

    backend, cfg = _Recorder(on_fold=withdraw), AitopsyConfig()
    out = execute_run(conn, paths, cfg, plan_id=run_id, backend=backend)
    assert out["status"] == "COMPLETED", out["verify"]["violations"]
    (request,) = backend.requests  # already sent: it cannot be recalled
    assert "sunflower" in backend.sent()
    assert not _cache_file(paths.cache_dir, request).exists()
    _assert_history_only(conn, _cand(conn, SUN)["candidate_id"])
    assert _active(conn) == sorted([NUT, MAR])
    _proof(conn, paths, cfg, run_id)


def test_long_project_prefix_folds_withheld_candidates_as_history(env: Any) -> None:
    """More than one batch with a proposer: the accelerated prefix path."""
    conn, paths, root = env
    home, work = root / "home", root / "fixture-repo"
    for i, note in enumerate(NOTES):
        _session(home, f"note{i}", work, [("user", note)], minute=i)
    run_id = _mapped(conn, paths, home, facts=NOTES)
    gone = (2, 7, 15)
    _withdraw(conn, convs=tuple(_conv(conn, f"note{i}") for i in gone))
    seen: list[str] = []

    def propose(request: dict[str, Any]) -> None:
        seen.extend(c["claim"] for c in request["candidates"])

    proj = open_run_projection(paths)
    try:
        project = str(_cand(conn, NOTES[0])["project_key"])
        ops = fold_project(conn, run_id, project, propose=propose, proj=proj)
    finally:
        proj.close()
    withheld = {NOTES[i] for i in gone}
    assert not withheld & set(seen)
    assert sum(op.get("reason") == WITHDRAWN_REASON for op in ops) == len(gone)
    assert sum(op["kind"] == "ADD_DECISION" for op in ops) == len(NOTES) - len(gone)
    assert _active(conn) == sorted(set(NOTES) - withheld)
    for i in gone:
        _assert_history_only(conn, _cand(conn, NOTES[i])["candidate_id"])


# -- the gate ------------------------------------------------------------------------------
def test_held_op_records_nothing_but_the_id_and_reason() -> None:
    op = held_op("k1")
    assert op == {"kind": "NOOP", "candidate_ids": ["k1"], "span_refs": [], "text": None,
                  "target_id": None, "new_id": None, "reason": WITHDRAWN_REASON}


def test_fold_reads_branch_proof_once_per_batch_in_a_write_transaction(
    env: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.board import withdrawal_copies
    from aitopsy.board.connection import immediate
    from aitopsy.board.suppressions import record_evidence

    conn, paths, root = env
    _mapped(conn, paths, _plant_pair(root))
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    calls = 0
    original = withdrawal_copies.board_withdrawals

    def counted(db: sqlite3.Connection) -> Any:
        nonlocal calls
        calls += 1
        return original(db)

    monkeypatch.setattr(withdrawal_copies, "board_withdrawals", counted)
    with immediate(conn):
        for cid in (alpha, beta):
            record_evidence(conn, cid, 0, 0, reason="PROJECT_STOPPED")
        gate = FoldGate(conn)
        gate.prime([alpha, beta])
        assert calls == 1
        assert gate._blocked[alpha].covers(0) and gate._blocked[beta].covers(0)
        assert not gate._blocked[alpha].covers(1)
        record_evidence(conn, alpha, 1, 1, reason="BIO_CORRECTION")
        gate.reset()
        gate.prime([alpha, beta])
        assert calls == 2 and gate._blocked[alpha].covers(1)


def test_gate_fails_closed_without_projection_or_readable_refs(env: Any) -> None:
    conn, paths, root = env
    run_id = _mapped(conn, paths, _plant_pair(root))
    nut = dict(_cand(conn, NUT))
    assert FoldGate(conn).idle and not FoldGate(conn).candidate(nut)
    _withdraw(conn, ranges=(f"{_conv(conn, 'alpha')}:0-0",))
    proj = open_run_projection(paths)
    try:
        assert not FoldGate(conn, proj).candidate(nut)  # a healthy neighbour
    finally:
        proj.close()
    assert FoldGate(conn).candidate(nut)  # no text to rule out an echo: withheld
    gate = FoldGate(conn, None)
    assert gate.record("decision", "d1", "not json", "x")
    assert not FoldGate(conn, held=["k9"]).idle
    assert recorded_held(conn, run_id) == set()
