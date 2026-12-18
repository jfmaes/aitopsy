"""A memory map keeps independent activity and leaves out a key decision it cannot carry.

Two accurate statements concern different tests of one project: a key decision says all
export tests passed and an episode reports a failed restore test. Each is supported alone,
but the combined outcome check that delivery and I18 apply to the stored map
(``body_support``) rejects the decision. The compiler checks the rendered map before
writing it: the optional decision and its otherwise unused evidence are left out, every
supported episode and the unrelated decision stay, and the decision keeps its own cited
note. Synthetic boards and isolated real-CLI runs only; "before" simulates the compiler
that wrote the map unchecked.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli
from test_support_pipeline import (
    PROJECT,
    _cfg,
    _episode,
    _rollup,
    _seed,
    env,  # noqa: F401
)

from aitopsy.board.migrate import open_board
from aitopsy.board.objects import ObjectStore
from aitopsy.evidence.projection import open_projection
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import gist_rollup
from aitopsy.pipeline.prompts import parse_data_block
from aitopsy.pipeline.provenance import body_sections, split_body
from aitopsy.pipeline.verify_quality import CLAIM_SUPPORT_POLICY, check_claim_support, check_i16
from aitopsy.policy.support import SUPPORTED

ALL_PASSED = "All database export tests in src/cache.py passed in the staging deployment."
RESTORE_FAILED = "The nightly restore test in src/cache.py failed in the staging deployment."
ROUTINE = "Save the order reports in src/cache.py for the quarterly audit."
PLAIN = "The shipping manifest in src/cache.py keeps the original dispatch number."
# Controls and variants: another subject without "all", the same test reversed, and a
# statement that only loses its support once its key is parameterized for the lane.
EXPORT_PASSED = "The database export tests in src/cache.py passed in the staging deployment."
RESTORE_PASSED = "The nightly restore test in src/cache.py passed in the staging deployment."
KEYED = "Store the key " + "AKIA" + "Q" * 16 + " for the src/cache.py uploader in the vault."


# -- synthetic boards --------------------------------------------------------------------
@contextmanager
def _board(path: Path) -> Iterator[SimpleNamespace]:
    paths = resolve_paths(state_dir=path)
    conn = open_board(paths.board_path)
    proj = open_projection(path / "projection.sqlite")
    try:
        yield SimpleNamespace(conn=conn, proj=proj, paths=paths,
                              store=ObjectStore(conn, paths.objects_dir))
    finally:
        proj.close()
        conn.close()


def _decide(board: SimpleNamespace, did: str, statement: str, ref: str, created: str,
            seq: int) -> None:
    board.conn.execute(
        "INSERT INTO decision_records (decision_id, project_key, statement, span_refs_json, "
        "created_at) VALUES (?, ?, ?, ?, ?)", (did, PROJECT, statement, json.dumps([ref]), created))
    board.conn.execute(
        "INSERT INTO project_folds VALUES (?, ?, 'r1', 'ADD_DECISION', NULL, ?, ?, 'n')",
        (PROJECT, seq, did, json.dumps({"floor_lane": "local_only", "buckets": ["engineering"]})))
    board.conn.commit()


def _project(board: SimpleNamespace, decision: str, episode: str, *, newer: bool = False,
             author: str = "human_typed") -> dict[tuple[str, int], str]:
    """A key decision beside routine work, and an unrelated decision beside ``episode``."""
    refs = _seed(board, {
        "c-a": [(author, decision), ("assistant", "I will look into item 0."),
                ("human_typed", ROUTINE)],
        "c-b": [("human_typed", PLAIN), ("assistant", "I will look into item 1."),
                ("human_typed", episode)],
    }, policy=CLAIM_SUPPORT_POLICY)
    _episode(board, "c-a", ROUTINE, end=2, outcome="unknown")
    _episode(board, "c-b", episode, end=2, outcome="unknown")
    first, second = ("2026-03-02", "2026-03-01") if newer else ("2026-03-01", "2026-03-02")
    _decide(board, "d-claim", decision, refs["c-a", 0], first, 0)
    _decide(board, "d-plain", PLAIN, refs["c-b", 0], second, 1)
    return refs


def _map(board: SimpleNamespace) -> SimpleNamespace:
    row = board.conn.execute("SELECT artifact_id, title, body_hash, version FROM artifacts "
                             "WHERE kind = 'memory_map'").fetchone()
    refs = {str(r[0]) for r in board.conn.execute(
        "SELECT span_ref FROM artifact_evidence WHERE artifact_id = ? AND verified = 1",
        (row["artifact_id"],))}
    return SimpleNamespace(aid=row["artifact_id"], title=row["title"], version=row["version"],
                           body=board.store.get_text(row["body_hash"]), refs=refs)


def _verify(board: SimpleNamespace) -> list[str]:
    """I18 (claim support) and I16 (required maps) as ``verify --level all`` runs them."""
    ctx = SimpleNamespace(conn=board.conn, proj=board.proj, config=_cfg(), run_id="r1",
                          objects=board.store, private_backend=True)
    return check_claim_support(ctx) + check_i16(ctx)


def _before(patch: pytest.MonkeyPatch) -> None:
    """The compiler before this change wrote the rendered map without checking it."""
    patch.setattr(gist_rollup, "body_support", lambda *_args, **_kw: SUPPORTED)


def _lines(body: str, section: str) -> list[str]:
    return [ln for ln in body_sections(body).get(section, []) if ln.startswith("- ")]


# -- the compiled map ---------------------------------------------------------------------
@pytest.mark.parametrize("newer", [False, True], ids=["claim-older", "claim-newer"])
@pytest.mark.parametrize("decision,episode,withheld", [
    (ALL_PASSED, RESTORE_FAILED, True),     # different tests: "all ... passed" cannot stand
    (RESTORE_PASSED, RESTORE_FAILED, True),  # the same test reported both ways
    (KEYED, ROUTINE, True),                  # unsupported only as rendered (parameterized)
    (ALL_PASSED, ROUTINE, False),            # control: nothing to conflict with
    (EXPORT_PASSED, RESTORE_FAILED, False),  # divergent outcomes that do not contradict
], ids=["all-passed", "same-test", "sanitized", "control", "divergent"])
def test_map_keeps_episodes_and_leaves_out_only_the_decision_it_cannot_carry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str, episode: str,
    withheld: bool, newer: bool,
) -> None:
    with _board(tmp_path / "after") as board:
        refs = _project(board, decision, episode, newer=newer)
        stats = _rollup(board)
        after = _map(board)
        assert _verify(board) == []
    with _board(tmp_path / "before") as old, monkeypatch.context() as patch:
        _project(old, decision, episode, newer=newer)
        _before(patch)
        _rollup(old)
        before = _map(old)
        old_problems = _verify(old)
    assert stats["memory_maps_compiled"] == 1
    assert stats.get("map_decisions_withheld", 0) == int(withheld)
    assert not stats.get("map_episodes_withheld")
    episodes, decisions = _lines(after.body, ""), _lines(after.body, "key decisions")
    assert len(episodes) == 2 and ROUTINE in episodes[0] and episode in episodes[1]
    assert any(PLAIN in ln for ln in decisions)
    if not withheld:
        # A clean map is exactly what the compiler wrote before.
        assert (after.title, after.body, after.refs) == (before.title, before.body, before.refs)
        assert old_problems == [] and any(decision in ln for ln in decisions)
        return
    assert any("states an unsupported claim" in p for p in old_problems), old_problems
    assert len(decisions) == 1 and "${API_KEY}" not in after.body
    assert decision not in after.body  # no bullet and no pulled-back evidence
    assert after.refs == {refs["c-a", 2], refs["c-b", 2], refs["c-b", 0]}
    assert before.refs == after.refs | {refs["c-a", 0]}
    for word in ("withheld", "conflict", "omitted", "left out"):
        assert word not in after.title.lower() and word not in after.body.lower()


@pytest.mark.parametrize("attempted", [False, True], ids=["never-sent", "send-attempted"])
@pytest.mark.parametrize("author", ["human_typed", "assistant"])
def test_failed_map_recompiles_like_a_new_one_without_new_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, author: str, attempted: bool,
) -> None:
    with _board(tmp_path / "new") as new:
        refs = _project(new, ALL_PASSED, RESTORE_FAILED, author=author)
        _rollup(new)
        fresh = _map(new)
        assert _verify(new) == []
    with _board(tmp_path / "rerun") as board:
        _project(board, ALL_PASSED, RESTORE_FAILED, author=author)
        with monkeypatch.context() as patch:
            _before(patch)
            _rollup(board)
        failed = _map(board)
        assert ALL_PASSED in failed.body and failed.refs == fresh.refs | {refs["c-a", 0]}
        assert any("unsupported claim (outcome_conflict)" in p for p in _verify(board))
        if attempted:  # a transport attempt: that version may have reached a destination
            board.conn.execute("UPDATE sink_outbox SET attempts = 1, state = 'FAILED_RETRYABLE' "
                               "WHERE artifact_id = ?", (failed.aid,))
            board.conn.commit()
        stats = _rollup(board)  # the same run again: nothing is mapped or folded anew
        again = _map(board)
        assert stats["memory_maps_compiled"] == 1 and stats["map_decisions_withheld"] == 1
        assert (again.aid, again.version) == (failed.aid, failed.version + 1)
        assert _verify(board) == []
        assert _rollup(board)["unchanged"] == 1  # stable on a further rerun
        assert _verify(board) == []
    assert ALL_PASSED not in again.body
    assert gist_rollup.summary_lines(again.body) == gist_rollup.summary_lines(fresh.body)
    assert split_body(again.body)[1] == split_body(fresh.body)[1]  # same exact pullbacks
    if not attempted:
        # Nothing left the board, so the retry stores exactly what a new run stores.
        assert (again.title, again.body, again.refs) == (fresh.title, fresh.body, fresh.refs)
        return
    # A version that may have been delivered keeps its citation, so a withdrawal still
    # reaches it, and the stored map is stamped and checked on it as I18 judges it.
    assert again.refs == failed.refs
    if author == "human_typed":
        assert (again.title, again.body) == (fresh.title, fresh.body)
    else:
        assert fresh.title.startswith("[chat_extract ")
        assert again.title.startswith("[assistant_uncorroborated ")


@pytest.mark.parametrize("others", [2, 1])
def test_an_unprovable_episode_line_is_left_out_not_the_whole_map(
    env: SimpleNamespace, others: int,  # noqa: F811
) -> None:
    texts = {"c-a": ROUTINE, "c-b": RESTORE_FAILED, "c-c": EXPORT_PASSED}
    if others == 1:
        del texts["c-c"]
    refs = _seed(env, {conv: [("human_typed", text)] for conv, text in texts.items()},
                 policy=CLAIM_SUPPORT_POLICY)
    for conv, text in texts.items():
        # A worker-supplied task label the map never prints: it renders as the generic
        # class and the supported episode stays. A rendered line that is genuinely
        # unprovable is left out: see test_support_brackets.py
        # (test_a_rendered_episode_line_that_is_unprovable_is_left_out).
        task = "c++" if conv == "c-b" else "ops"
        env.conn.execute("INSERT INTO episode_annotations VALUES ('r1', ?, 0, 0, 0, 'work', "
                         "'unknown', ?, '[]', ?, 'engineering')", (conv, task, text))
    env.conn.commit()
    stats = _rollup(env)
    assert stats["memory_maps_compiled"] == 1 and not stats["map_episodes_withheld"]
    assert not stats["held_grounding"]
    kept = _map(env)
    assert f"- [unknown/work] {RESTORE_FAILED}" in kept.body and "c++" not in kept.body
    assert f"Episodes distilled: {len(texts)} (" in kept.body
    assert kept.refs == {refs[conv, 0] for conv in texts}
    assert _verify(env) == []


def test_choosing_key_decisions_stays_bounded(env: SimpleNamespace,  # noqa: F811
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    names = ("billing", "mailer", "archive", "invoice", "printer", "scanner", "tracker")
    extra = [f"The {name} module in src/cache.py stores its settings in a separate table."
             for name in names]
    refs = _seed(env, {
        "c-a": [("human_typed", ALL_PASSED), ("assistant", "I will look into item 0."),
                ("human_typed", ROUTINE)],
        "c-b": [("human_typed", PLAIN), ("assistant", "I will look into item 1."),
                ("human_typed", RESTORE_FAILED)],
        "c-c": [("human_typed", text) for text in extra],
    }, policy=CLAIM_SUPPORT_POLICY)
    _episode(env, "c-a", ROUTINE, end=2, outcome="unknown")
    _episode(env, "c-b", RESTORE_FAILED, end=2, outcome="unknown")
    _decide(env, "d-claim", ALL_PASSED, refs["c-a", 0], "2026-03-30", 0)
    for idx, text in enumerate(extra):
        _decide(env, f"d-{idx}", text, refs["c-c", idx], f"2026-03-{20 - idx:02d}", idx + 1)
    _decide(env, "d-plain", PLAIN, refs["c-b", 0], "2026-03-01", len(extra) + 1)
    calls: Counter[str] = Counter()
    real = gist_rollup.body_support

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls["body_support"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(gist_rollup, "body_support", counted)
    stats = _rollup(env)
    kept = _lines(_map(env).body, "key decisions")
    # Only the six newest provable decisions are ever considered (no backfill), and each
    # costs at most one more check of the rendered map.
    assert stats["map_decisions_withheld"] == 1 and len(kept) == 5
    assert [any(text in ln for ln in kept) for text in extra] == [True] * 5 + [False] * 2
    assert calls["body_support"] <= 2 + 6
    assert _verify(env) == []


# -- the real CLI -------------------------------------------------------------------------
def _cli(tmp: Path) -> Cli:
    config = tmp / "config.toml"
    tmp.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
        '[sink]\nkind = "sqlite"\ndestination = ' + json.dumps(str(tmp / "knowledge.sqlite"))
        + '\n[sink.options]\naccept_private = true\n', encoding="utf-8")
    return Cli(tmp / "state", config)


def _planned(cli: Cli, tmp: Path, pairs: list[tuple[str, str]]) -> str:
    """Two typed sessions, mapped by a deterministic pull worker (fact + episode gist)."""
    workspace = tmp / "alpha"
    workspace.mkdir()
    folder = tmp / "home" / ".claude" / "projects" / "-repo"
    folder.mkdir(parents=True)
    for i, (fact, gist) in enumerate(pairs):
        sid = f"75000000-1000-4000-8000-{i + 1:012d}"
        turns = [("user", fact), ("assistant", f"I will look into item {i}."), ("user", gist)]
        (folder / f"{sid}.jsonl").write_text("".join(json.dumps({
            "type": role, "sessionId": sid, "cwd": str(workspace), "uuid": f"s{i}u{j}",
            "timestamp": f"2026-03-0{i + 1}T11:0{j}:00Z",
            "message": {"role": role, "content": text}}) + "\n"
            for j, (role, text) in enumerate(turns)), encoding="utf-8")
    run_id = cli("plan-run", "--root", str(tmp / "home"))["plan_id"]
    while lease := cli("work", "claim", "--worker", "map-test", "--run", run_id)["lease"]:
        answers = []
        for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
            rows = {t["turn"]: t["text"] for t in unit["turns"]}
            tail = unit["tail_challenge"]["turn"]
            answers.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": tail, "first_words": " ".join(rows[tail].split()[:8])},
                "candidates": [{"kind": "knowledge_doc", "quote": rows[0], "claim": rows[0],
                                "anchors": ["src/cache.py"], "bucket": "general_dev"}],
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "Review reports", "gist": rows[2],
                              "outcome": "unknown"}]})
        answer = tmp / "answer.json"
        answer.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                      "dispositions": answers}), encoding="utf-8")
        assert cli("work", "submit", lease["lease_id"], str(answer))["accepted"]
    return run_id


def _delivered(cli: Cli, tmp: Path, run_id: str) -> dict[str, list[dict[str, str]]]:
    """Verify, sync twice, replay; then the documents in the local destination."""
    proof = cli("verify", "--run", run_id, "--level", "all")
    assert proof["ok"] and len(proof["invariants"]) >= 18, proof["violations"]
    assert cli("sync", "--run", run_id)["ok"] and cli("sync", "--run", run_id)["ok"]
    replay = cli("replay", "--verify", "--run", run_id)
    assert replay["ok"] and not replay["llm_calls"]
    with closing(sqlite3.connect((tmp / "knowledge.sqlite").as_uri() + "?mode=ro",
                                 uri=True)) as sink:
        sink.row_factory = sqlite3.Row
        docs: dict[str, list[dict[str, str]]] = {}
        for row in sink.execute("SELECT kind, title, body, document_json FROM documents"):
            docs.setdefault(str(row["kind"]), []).append(dict(row))
    return docs


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
@pytest.mark.parametrize("episode", [RESTORE_FAILED, ROUTINE], ids=["conflict", "control"])
def test_real_cli_map_verifies_syncs_and_replays(tmp_path: Path, episode: str,
                                                 reverse: bool) -> None:
    pairs = [(ALL_PASSED, ROUTINE), (PLAIN, episode)]
    cli = _cli(tmp_path)
    run_id = _planned(cli, tmp_path, pairs[::-1] if reverse else pairs)
    assert cli("run", "--plan", run_id)["status"] == "COMPLETED"
    docs = _delivered(cli, tmp_path, run_id)
    notes = [doc["body"] for doc in docs["knowledge_doc"]]
    assert all(any(fact in body for body in notes) for fact in (ALL_PASSED, PLAIN))
    (overview,) = docs["memory_map"]
    episodes = _lines(overview["body"], "")
    decisions = _lines(overview["body"], "key decisions")
    assert all(any(text in ln for ln in episodes) for text in (ROUTINE, episode))
    assert any(PLAIN in ln for ln in decisions)
    assert any(ALL_PASSED in ln for ln in decisions) is (episode == ROUTINE)
    if episode != ROUTINE:
        assert all(ALL_PASSED not in str(value) for value in overview.values())


def test_failed_cli_run_recovers_to_the_new_map_without_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs = [(ALL_PASSED, ROUTINE), (PLAIN, RESTORE_FAILED)]
    fresh_cli = _cli(tmp_path / "fresh")
    fresh_run = _planned(fresh_cli, tmp_path / "fresh", pairs)
    assert fresh_cli("run", "--plan", fresh_run)["status"] == "COMPLETED"
    (fresh,) = _delivered(fresh_cli, tmp_path / "fresh", fresh_run)["memory_map"]

    cli = _cli(tmp_path / "failed")
    run_id = _planned(cli, tmp_path / "failed", pairs)
    with monkeypatch.context() as patch:
        _before(patch)
        code, failed = cli.raw("run", "--plan", run_id)
    assert code == 0 and failed["data"]["status"] == "FAILED"
    assert [k for k, v in failed["data"]["verify"]["invariants"].items() if not v["ok"]] == [
        "I18"]
    recovered = cli("run", "--plan", run_id)  # the stored submissions only: no new mapping
    assert recovered["status"] == "COMPLETED" and recovered["map"] == {}
    assert recovered["usage"] == failed["data"]["usage"]  # nothing metered since
    assert recovered["compile"]["artifacts"]["map_decisions_withheld"] == 1
    (overview,) = _delivered(cli, tmp_path / "failed", run_id)["memory_map"]
    assert gist_rollup.summary_lines(overview["body"]) == gist_rollup.summary_lines(
        fresh["body"])
    assert split_body(overview["body"])[1] == split_body(fresh["body"])[1]
    assert ALL_PASSED not in overview["body"]
