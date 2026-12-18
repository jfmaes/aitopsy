"""Genuine ZIP / session ingestion through the real CLI: lineage, reuse and re-planning.

Every export, session, config and state directory is synthetic and lives under the
test's temporary directory. Covers proof-only duplicate exclusion on imported ChatGPT
archives (forks, interior edits, roles, case, identical copies), unknown-provenance
isolation, repeated and incremental runs (reuse, normalizer upgrade, legacy lossy
exclusions), status flips with byte-identical text, and re-planning previously deferred
private chats once an explicitly private worker is configured.
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest
from pull_session_fixtures import Cli, drain, finish, write_session

from aitopsy.pipeline import delta_sources
from aitopsy.pipeline import incremental as inc
from aitopsy.pipeline.prompts import parse_data_block

OLD = ("Set database connection pool timeout inside src/cache.py to 30 seconds before "
       "retrying failed requests during automated staging deployments under load.")
NEW = OLD.replace("30", "60")


def _node(k: str, parent: str | None, children: list[str], body: str, role: str) -> dict:
    return {"id": k, "parent": parent, "children": children,
            "message": {"author": {"role": role}, "create_time": float(len(k) + 10),
                        "content": {"content_type": "text", "parts": [body]}}}


def _chat(cid: str, final: str, *, role: str = "assistant", interior: str | None = None,
          fork: str | None = None, n: int = 14) -> dict[str, Any]:
    rows = {f"p{j}": _node(f"p{j}", f"p{j - 1}" if j else None,
                           [f"p{j + 1}"] if j < n - 1 else ["a"],
                           f"Plan discussion step {j}: inspect the upstream import of "
                           f"record {j}.", ("user", "assistant")[j % 2]) for j in range(n)}
    if interior is not None:
        rows["p5"]["message"]["content"]["parts"] = [interior]
    rows["a"] = _node("a", f"p{n - 1}", [], final, role)
    current = "a"
    if fork is not None:
        rows[f"p{n - 1}"]["children"] = ["a", "b"]
        rows["b"] = _node("b", f"p{n - 1}", [], fork, "assistant")
        current = "b"
    return {"id": cid, "title": cid, "mapping": rows, "current_node": current,
            "create_time": 12.0}


def _zip(path: Path, convs: list[dict[str, Any]]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("conversations.json", json.dumps(convs))
    return path


def _cli(tmp_path: Path, lane: str = "private", extra: str = "") -> Cli:
    config = tmp_path / "config.toml"
    config.write_text(f'[inference]\nmode = "work_pull"\nworker_lane = "{lane}"\n' + extra,
                      encoding="utf-8")
    return Cli(tmp_path / "state", config)


@contextmanager
def _board(cli: Cli) -> Iterator[sqlite3.Connection]:
    path = cli.state_dir / "blackboard.sqlite"
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def _quotable(cli: Cli, run_id: str) -> list[str]:
    texts: list[str] = []
    while True:
        lease = cli("work", "claim", "--worker", "lineage-check", "--run", run_id)["lease"]
        if not lease:
            return texts
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            texts.extend(t["text"] for t in unit["turns"] if t.get("quotable", True))


def _plan_archive(tmp_path: Path, convs: list[dict[str, Any]]) -> tuple[Cli, dict[str, Any]]:
    cli = _cli(tmp_path)
    cli("import-export", str(_zip(tmp_path / "logs.zip", convs)))
    (tmp_path / "empty").mkdir()
    return cli, cli("plan-run", "--root", str(tmp_path / "empty"))


def test_zip_keeps_every_distinct_history_and_excludes_only_proven_copies(
    tmp_path: Path,
) -> None:
    variants = {
        "gpt-fork": _chat("gpt-fork", OLD, fork=NEW),
        "gpt-two": _chat("gpt-two", OLD.replace("30", "45")),
        "gpt-interior": _chat("gpt-interior", "All planned changes are ready for review.",
                              interior=OLD.replace("30", "75")),
        "gpt-role": _chat("gpt-role", OLD.replace("30", "90"), role="user"),
        "gpt-case": _chat("gpt-case", OLD.replace("cache.py", "Cache.py")),
        "gpt-same": _chat("gpt-same", OLD),
    }
    cli, plan = _plan_archive(tmp_path, list(variants.values()))
    states = plan["accounting"]["segment_states"]
    assert states == {"EXCLUDED_DUPLICATE_LINEAGE": 1, "PENDING": 6}, states  # 7 branches
    texts = _quotable(cli, plan["plan_id"])
    for needle in (OLD, NEW, OLD.replace("30", "45"), OLD.replace("30", "75"),
                   OLD.replace("30", "90"), OLD.replace("cache.py", "Cache.py")):
        assert any(needle in t for t in texts), needle
    with _board(cli) as conn:
        excluded = conn.execute(
            "SELECT conv_id, lineage_of FROM chat_ledger WHERE run_id = ? "
            "AND state = 'EXCLUDED_DUPLICATE_LINEAGE'", (plan["plan_id"],)).fetchall()
        forks = conn.execute("SELECT COUNT(*) FROM edges WHERE kind = 'fork'").fetchone()[0]
        lineage = [json.loads(m).get("lineage") for (m,) in conn.execute(
            "SELECT metadata_json FROM conversations")]
        projects = {r[0] for r in conn.execute("SELECT DISTINCT project_key FROM conversations")}
    assert len(excluded) == 1 and excluded[0][1] is not None
    assert forks == sum(1 for x in lineage if x) >= 5  # copied prefixes are recorded
    assert all(x["shared_turns"] < 15 for x in lineage if x)
    assert len(projects) == 1 and next(iter(projects)).startswith("__unknown__:")


def test_repeated_plan_runs_reuse_dispositions_and_lineage(tmp_path: Path) -> None:
    convs = [_chat("gpt-a", OLD), _chat("gpt-b", NEW), _chat("gpt-c", OLD)]
    cli, first = _plan_archive(tmp_path, convs)
    with _board(cli) as conn:
        before = dict(conn.execute("SELECT conv_id, metadata_json FROM conversations"))
    second = cli("plan-run", "--root", str(tmp_path / "empty"))
    assert second["accounting"]["segment_states"] == first["accounting"]["segment_states"]
    with _board(cli) as conn:
        after = dict(conn.execute("SELECT conv_id, metadata_json FROM conversations"))
        dups = conn.execute("SELECT conv_id, lineage_of FROM chat_ledger WHERE run_id = ? "
                            "AND state = 'EXCLUDED_DUPLICATE_LINEAGE'",
                            (second["plan_id"],)).fetchall()
    assert after == before  # reused, not re-normalized: identical digests and lineage
    assert len(dups) == 1 and dups[0][1] in after
    assert sum(1 for m in after.values() if json.loads(m).get("lineage")) == 1


def test_unrelated_unknown_chats_keep_separate_facts_and_stay_unbound(tmp_path: Path) -> None:
    def chat(num: int, title: str, fact: str) -> dict[str, Any]:
        return {"id": f"example-{num}", "title": title, "current_node": "p2",
                "create_time": float(num * 10), "mapping": {
                    "p0": {"id": "p0", "parent": None, "children": ["p1"], "message": None},
                    "p1": _node("p1", "p0", ["p2"],
                                f"How should the {title} cache handle retries?", "user"),
                    "p2": _node("p2", "p1", [], fact, "assistant")}}

    cli, plan = _plan_archive(tmp_path, [chat(1, "Orders", OLD), chat(2, "Artists", NEW)])
    assert plan["accounting"]["segment_states"] == {"PENDING": 2}
    while lease := cli("work", "claim", "--worker", "eval", "--run", plan["plan_id"])["lease"]:
        result = tmp_path / f"{lease['lease_id']}.json"
        result.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                      "dispositions": [_fact_disposition(u) for u in
                                                       parse_data_block(
                                                           lease["messages"][1]["content"]
                                                       )["units"]]}), encoding="utf-8")
        cli("work", "submit", lease["lease_id"], str(result))
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED"
    with _board(cli) as conn:
        convs = conn.execute("SELECT conv_id, project_key FROM conversations").fetchall()
        edges = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        facts = {r[0] for r in conn.execute(
            "SELECT statement FROM decision_records WHERE status = 'ACTIVE'")}
    assert facts == {OLD, NEW}  # cross-conversation conflict: both stay active facts
    keys = {k for _c, k in convs}
    assert len(convs) == 2 and edges == 0  # one store compartment, no lineage between them
    (key,) = keys
    assert key.startswith("__unknown__:chatgpt_export:")  # per-store key scheme unchanged
    code, reply = cli.raw("search", "cache", "--project", key)
    assert code == 2 and reply["error"]["code"] == "usage_error"  # never exposed by scope


def _fact_disposition(unit: dict[str, Any]) -> dict[str, Any]:
    """Quote the unit's ``src/cache.py`` fact verbatim (as the independent check does)."""
    turn = unit["tail_challenge"]["turn"]
    tail = next(t["text"] for t in unit["turns"] if t["turn"] == turn)
    quote = next(t["text"] for t in unit["turns"] if "src/cache.py" in t["text"])
    return {"unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Configure cache timeouts", "outcome": "unknown"}],
            "candidates": [{"kind": "knowledge_doc", "claim": quote, "quote": quote,
                            "anchors": ["src/cache.py"], "bucket": "general_dev"}]}


def _with_version(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.setattr(inc, "NORMALIZE_VERSION", version)
    monkeypatch.setattr(delta_sources, "NORMALIZE_VERSION", version)


def _sessions(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    write_session(home, 1, tmp_path / "ws" / "alpha",
                  "Keep the retry budget in src/fetch_job.py at 5 attempts per hour.",
                  "I will keep src/fetch_job.py at 5 attempts.")
    write_session(home, 2, tmp_path / "ws" / "beta",
                  "Store the export cache in src/export_cache.py for 12 hours.",
                  "I will set src/export_cache.py to 12 hours.")
    return home


def _incremental(cli: Cli, work: Path) -> dict[str, Any]:
    """``run --incremental``, draining pull work and resuming until it completes."""
    first = out = cli("run", "--incremental")
    for _ in range(5):
        if out["status"] != "AWAITING_WORKERS":
            keep = ("bootstrap", "frozen_chats", "proven_unchanged")
            return {**out, **{k: first[k] for k in keep if k in first}}
        drain(cli, out["run_id"], work)
        out = cli("run", "--incremental")
    raise AssertionError("incremental run never completed")


def test_normalizer_upgrade_reuses_unchanged_evidence_but_replans_lossy_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _sessions(tmp_path)
    cli = _cli(tmp_path, "local_only")
    plan = cli("plan-run", "--root", str(home))
    assert finish(cli, plan["plan_id"], tmp_path / "w1")["status"] == "COMPLETED"
    boot = _incremental(cli, tmp_path / "w2")
    assert boot["bootstrap"] is True and boot["proven_unchanged"] == 2
    _with_version(monkeypatch, "norm.test-upgrade")  # every raw digest and scope changes
    upgraded = _incremental(cli, tmp_path / "w3")
    assert upgraded["bootstrap"] is True and upgraded["proven_unchanged"] == 2
    assert upgraded["frozen_chats"] == 0  # same evidence: nothing is re-mapped
    # A legacy board whose old normalizer excluded a chat by similarity alone.
    board = cli.state_dir / "blackboard.sqlite"
    with closing(sqlite3.connect(board)) as conn, conn:
        cid, meta = conn.execute(
            "SELECT conv_id, metadata_json FROM conversations ORDER BY conv_id").fetchone()
        other = conn.execute("SELECT conv_id FROM conversations WHERE conv_id <> ?",
                             (cid,)).fetchone()[0]
        body = json.loads(meta)
        body["duplicate"] = {"state": "EXCLUDED_DUPLICATE_LINEAGE", "of": other,
                             "reason": "shingle lineage"}
        conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = ?",
                     (json.dumps(body, sort_keys=True), cid))
    _with_version(monkeypatch, "norm.test-upgrade-2")
    replanned = _incremental(cli, tmp_path / "w4")
    assert replanned["proven_unchanged"] == 1 and replanned["frozen_chats"] == 1
    assert replanned["accounting"]["chat_states"] == {"MAPPED_SIGNAL": 1}


def test_switching_to_a_private_worker_revisits_deferred_chats(tmp_path: Path) -> None:
    home = _sessions(tmp_path)
    cli = _cli(tmp_path, "local_only", '[privacy]\ndefault_lane = "private"\n')
    plan = cli("plan-run", "--root", str(home))
    assert plan["seeded"].get("EXCLUDED_PRIVATE_DEFERRED") == 2
    assert finish(cli, plan["plan_id"], tmp_path / "w1")["status"] == "COMPLETED"
    again = _incremental(cli, tmp_path / "w2")  # same policy: still deferred, nothing mapped
    assert again["proven_unchanged"] == 0
    assert again["accounting"]["chat_states"] == {"EXCLUDED_PRIVATE_DEFERRED": 2}
    cli.config.write_text(cli.config.read_text(encoding="utf-8").replace(
        'worker_lane = "local_only"', 'worker_lane = "private"'), encoding="utf-8")
    revisit = _incremental(cli, tmp_path / "w3")
    assert revisit["bootstrap"] is True and revisit["frozen_chats"] == 2
    assert revisit["accounting"]["chat_states"] == {"MAPPED_SIGNAL": 2}
    assert revisit["status"] == "COMPLETED"
    assert cli("sync")["committed"] == 0  # extraction permission never grants delivery
    vault = cli.state_dir / "vault"
    assert not vault.exists() or not any(vault.rglob("*.md"))


def test_status_flip_with_identical_text_is_never_reused_stale(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws" / "receipts"
    ws.mkdir(parents=True)
    sid = "91000100-2222-4551-8101-121212121211"
    log = home / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)

    def write(is_error: bool) -> None:
        turns = [
            ("user", "Run pytest tests/test_receipt.py after adjusting the rounding policy."),
            ("assistant", [{"type": "tool_use", "id": "unit", "name": "Bash",
                            "input": {"command": "pytest tests/test_receipt.py"}}]),
            ("user", [{"type": "tool_result", "tool_use_id": "unit",
                       "content": "Tests were launched in the receipt module.",
                       "is_error": is_error}]),
            ("assistant", "I will inspect the invoice parser in src/receipt.py."),
        ]
        log.write_text("".join(json.dumps({
            "type": role, "sessionId": sid, "uuid": f"{sid}-{i}", "cwd": str(ws),
            "timestamp": f"2026-03-01T10:{i:02d}:00Z",
            "message": {"role": role, "content": content}}) + "\n"
            for i, (role, content) in enumerate(turns)), encoding="utf-8")

    def kinds(cli: Cli) -> list[tuple[str, str]]:
        with _board(cli) as conn:
            return conn.execute("SELECT message_kind, meta_json FROM events WHERE "
                                "author_kind = 'tool_result'").fetchall()

    write(False)
    cli = _cli(tmp_path, "local_only")
    cli("plan-run", "--root", str(home))
    ((kind, meta),) = kinds(cli)
    assert kind == "tool_io" and json.loads(meta).get("is_error") is False
    write(True)  # byte-identical text, flipped status
    cli("plan-run", "--root", str(home))
    ((kind, meta),) = kinds(cli)
    assert kind == "error" and json.loads(meta)["is_error"] is True
    assert json.loads(meta)["tool_use_id"] == "unit"


def test_newly_restricted_workspace_is_replanned_instead_of_proven(tmp_path: Path) -> None:
    home = tmp_path / "home"
    write_session(home, 1, tmp_path / "ws" / "alpha",
                  "Keep the retry budget in src/fetch_job.py at 5 attempts per hour.",
                  "I will keep src/fetch_job.py at 5 attempts.")
    write_session(home, 2, tmp_path / "ws" / "zephyrclient",
                  "Store the export cache in src/export_cache.py for 12 hours.",
                  "I will set src/export_cache.py to 12 hours.")
    cli = _cli(tmp_path, "local_only")
    plan = cli("plan-run", "--root", str(home))
    assert finish(cli, plan["plan_id"], tmp_path / "w1")["status"] == "COMPLETED"
    assert _incremental(cli, tmp_path / "w2")["proven_unchanged"] == 2
    cli.config.write_text(cli.config.read_text(encoding="utf-8")
                          + '[privacy]\nrestricted_terms = ["zephyrclient"]\n', encoding="utf-8")
    out = _incremental(cli, tmp_path / "w3")
    assert out["bootstrap"] is True and out["proven_unchanged"] == 1
    with _board(cli) as conn:
        rows = conn.execute("SELECT state, reason FROM chat_ledger WHERE run_id = ?",
                            (out["run_id"],)).fetchall()
    assert rows == [("EXCLUDED_USER", "T0e:restricted_project_key")], rows


def test_unresolved_truncated_prose_is_never_a_quotable_turn(tmp_path: Path) -> None:
    sid = "12121212-1111-4444-8111-333333333333"
    repo = tmp_path / "catalog"
    repo.mkdir()
    logs = (tmp_path / "home" / ".gemini" / "antigravity" / "brain" / sid
            / ".system_generated" / "logs")
    logs.mkdir(parents=True)
    rows = [
        {"type": "USER_INPUT",
         "text": "Fix the import failure in src/catalog.py for rows with missing titles."},
        {"type": "PLANNER_RESPONSE", "content": "The import is validated by DEFAULT_GUESS.",
         "truncated_fields": ["content"]},
        {"type": "PLANNER_RESPONSE",
         "content": "Normalize the product title in src/catalog.py before the empty check."},
    ]
    (logs / "transcript.jsonl").write_text("".join(
        json.dumps({"step_index": k, "cwd": str(repo), "ts": f"2026-03-01T10:0{k}:00Z", **r})
        + "\n" for k, r in enumerate(rows)), encoding="utf-8")
    cli = _cli(tmp_path, "local_only")
    plan = cli("plan-run", "--root", str(tmp_path / "home"))
    texts = _quotable(cli, plan["plan_id"])
    assert any("Normalize the product title" in t for t in texts)
    assert not any("DEFAULT_GUESS" in t for t in texts)
    with _board(cli) as conn:
        kinds = dict(conn.execute("SELECT message_kind, meta_json FROM events "
                                  "WHERE author_kind = 'assistant' ORDER BY turn_index"))
    assert "meta" in kinds and json.loads(kinds["meta"]).get("truncated") is True


def test_zip_lineage_survives_incremental_rebaseline_and_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli, plan = _plan_archive(tmp_path, [_chat("gpt-a", OLD, fork=NEW), _chat("gpt-b", NEW)])
    assert plan["accounting"]["segment_states"] == {
        "EXCLUDED_DUPLICATE_LINEAGE": 1, "PENDING": 2}
    while lease := cli("work", "claim", "--worker", "eval", "--run", plan["plan_id"])["lease"]:
        result = tmp_path / f"{lease['lease_id']}.json"
        result.write_text(json.dumps({"schema": "map.v1", "pack_id": lease["pack_id"],
                                      "dispositions": [_fact_disposition(u) for u in
                                                       parse_data_block(
                                                           lease["messages"][1]["content"]
                                                       )["units"]]}), encoding="utf-8")
        cli("work", "submit", lease["lease_id"], str(result))
    assert cli("run", "--plan", plan["plan_id"])["status"] == "COMPLETED"
    boot = _incremental(cli, tmp_path / "w1")
    assert boot["bootstrap"] is True and boot["proven_unchanged"] == 3
    _with_version(monkeypatch, "norm.test-upgrade")
    upgraded = _incremental(cli, tmp_path / "w2")
    assert upgraded["proven_unchanged"] == 3 and upgraded["frozen_chats"] == 0
    with _board(cli) as conn:
        lineage = [json.loads(m).get("lineage") for (m,) in conn.execute(
            "SELECT metadata_json FROM conversations")]
    assert [x["shared_turns"] for x in lineage if x] == [14]
