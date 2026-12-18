"""``aitopsy report`` shows only eligible, current and unrestricted content.

Real CLI on generated transcripts (the :mod:`proposal_fixtures` driver): an isolated home,
profile and working directory, an explicit ``--state-dir``/``--config`` and a synthetic
``plan-run --root``. Rows an earlier release could leave behind -- an invented value accepted
with a real citation, a row without any proof, a statement edited after its fold, evidence
whose pin was lost and whose live text changed -- are simulated by rewriting the synthetic
board the way such a build left it. Every report is checked as the files an operator shares
(the JSON document and the HTML page) plus the command's own JSON output. Positive controls
keep ordinary supported decisions, paraphrases with honest labels, unsuppressed questions and
unrestricted projects readable.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from proposal_fixtures import Cli, full_run, isolate, make_cli, tool_round, write_claude

from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.config import AitopsyConfig, PrivacyConfig
from aitopsy.policy.restricted import RestrictedMatcher
from aitopsy.utilization.board_sessions import workspace_dirs

VERBATIM = "Set the pool timeout in src/cache.py to 30 seconds before retrying failed requests."
INVENTED = VERBATIM.replace("30", "60")
PARA_QUOTE = "Keep the retry budget in src/retry.py at 5 attempts for staging deployments."
PARAPHRASE = "The retry budget in src/retry.py stays at 5 attempts for staging deployments."
EDITED = PARAPHRASE.replace("5 attempts", "9 attempts")
LEGACY = "Pin the connection pool size in src/cache.py to 12 connections for staging."
QUESTION = "The cache rebuild in src/cache.py is flaky during concurrent database initialization."
OTHER_QUESTION = ("The upload worker in src/upload.py keeps timing out intermittently during "
                  "nightly syncs.")
PERSONAL = "I founded Acme Robotics in 2019 and I run its website acme-robotics.example."
SECRET_NOTE = "Route invoice exports in src/ledger.py through the nightly batch queue only."
SECRET_PUSH = "Publish the ledger branch in src/ledger.py to the shared remote after the batch run."
TERM = "betainvoices"

_NOTES = {  # typed request -> (claim the worker submits, anchor, bucket)
    VERBATIM: (VERBATIM, "src/cache.py", "general_dev"),
    PARA_QUOTE: (PARAPHRASE, "src/retry.py", "general_dev"),
    QUESTION: (QUESTION, "src/cache.py", "general_dev"),
    OTHER_QUESTION: (OTHER_QUESTION, "src/upload.py", "general_dev"),
    PERSONAL: (PERSONAL, "acme-robotics.example", "personal"),
    SECRET_NOTE: (SECRET_NOTE, "src/ledger.py", "general_dev"),
    SECRET_PUSH: (SECRET_PUSH, "src/ledger.py", "general_dev"),
}


def _mapper(unit: dict[str, Any]) -> list[dict[str, Any]]:
    """Quote each known typed request; the claim is the verbatim text or its paraphrase."""
    found = []
    for row in unit["turns"]:
        hit = _NOTES.get(str(row["text"]))
        if hit is not None:
            claim, anchor, bucket = hit
            found.append({"kind": "knowledge_doc", "claim": claim, "quote": str(row["text"]),
                          "bucket": bucket, "anchors": [anchor]})
    return found


def _sid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """Decisions in ``alpha``, two open questions in ``gamma``, a founding claim in ``delta``."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, worker_lane="private")
    for n, workspace, text in ((1, "alpha", VERBATIM), (2, "alpha", PARA_QUOTE),
                               (3, "gamma", QUESTION), (4, "gamma", OTHER_QUESTION),
                               (5, "delta", PERSONAL)):
        write_claude(root / "logs", _sid(n), root / workspace,
                     [("user", text), ("assistant", f"Noted for component {n}.")], day=n)
    full_run(cli, root / "logs", _mapper)
    return cli


def _report(cli: Cli, tier: str = "--full") -> tuple[dict[str, Any], str]:
    """The report plus everything an operator could share from it (output, JSON, HTML)."""
    data = cli("report", tier)
    files = data["files"]
    shared = (json.dumps(data) + Path(files["json"]).read_text(encoding="utf-8")
              + Path(files["html"]).read_text(encoding="utf-8"))
    return data, shared


def _project(data: dict[str, Any], name: str) -> dict[str, Any]:
    (key,) = [k for k in data["projects"] if k.startswith(f"{name}-")]
    return data["projects"][key]


def _write(path: Path, sql: str, params: tuple[Any, ...] = ()) -> None:
    with closing(sqlite3.connect(path)) as db, immediate(db):
        db.execute(sql, params)


def _decision(cli: Cli, statement: str) -> tuple[str, str]:
    (row,) = cli.query("SELECT decision_id, span_refs_json FROM decision_records "
                       "WHERE statement = ?", (statement,))
    return str(row[0]), json.loads(row[1])[0]


def _conv_of(cli: Cli, question: str) -> str:
    (row,) = cli.query("SELECT span_refs_json FROM open_mysteries WHERE question = ?",
                       (question,))
    return str(json.loads(row[0])[0]).split(":", 1)[0]


def _as_an_older_release_stored_it(cli: Cli, decision_id: str, statement: str) -> None:
    """A build whose support check missed a changed value: fold op and row agree on it."""
    _write(cli.board, "UPDATE decision_records SET statement = ? WHERE decision_id = ?",
           (statement, decision_id))
    _write(cli.board, "UPDATE project_folds SET payload_json = json_set(payload_json, '$.text', "
           "?) WHERE new_id = ? AND op_kind IN ('ADD_DECISION', 'SUPERSEDE')",
           (statement, decision_id))


# -- 1. knowledge shown as current fact ---------------------------------------------------
def test_supported_decisions_and_questions_stay_readable_with_honest_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    data, _shared = _report(cli)
    alpha, gamma = _project(data, "alpha"), _project(data, "gamma")
    tiers = {d["statement"]: d["tier"] for d in alpha["active_decisions"]}
    assert tiers == {VERBATIM: "human_verified", PARAPHRASE: "chat_extract"}
    assert {m["question"] for m in gamma["open_mysteries"]} == {QUESTION, OTHER_QUESTION}
    assert alpha["withheld"] == {} and gamma["withheld"] == {}
    html = Path(data["files"]["html"]).read_text(encoding="utf-8")
    assert f"[human_verified] {VERBATIM}" in html and f"[chat_extract] {PARAPHRASE}" in html
    assert QUESTION in html and OTHER_QUESTION in html


def test_an_invented_value_an_older_release_accepted_is_withheld_not_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    did, _ref = _decision(cli, VERBATIM)
    _as_an_older_release_stored_it(cli, did, INVENTED)
    for tier in ("--tier0", "--full"):
        data, shared = _report(cli, tier)
        assert INVENTED not in shared and "60 seconds" not in shared
    alpha = _project(data, "alpha")
    assert [d["statement"] for d in alpha["active_decisions"]] == [PARAPHRASE]
    assert alpha["withheld"] == {"active_decisions": {"unsupported": 1}}
    # Withheld from the report, never deleted or re-labelled on the board.
    assert [tuple(r) for r in cli.query(
        "SELECT status, statement FROM decision_records WHERE decision_id = ?", (did,)
    )] == [("ACTIVE", INVENTED)]


def test_a_personal_founding_role_or_website_never_returns_through_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    assert cli.query("SELECT 1 FROM decision_records WHERE statement = ? AND status = 'ACTIVE'",
                     (PERSONAL,))  # the typed self-report is held on the board, privately
    for tier in ("--tier0", "--full"):
        data, shared = _report(cli, tier)
        assert "Acme Robotics" not in shared and "acme-robotics" not in shared
    delta = _project(data, "delta")
    assert delta["active_decisions"] == []
    assert delta["withheld"] == {"active_decisions": {"personal": 1}}


def test_rows_without_proof_or_edited_after_their_fold_are_not_presented_as_knowledge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    (key,) = [r[0] for r in cli.query(
        "SELECT DISTINCT project_key FROM decision_records WHERE statement = ?", (VERBATIM,))]
    _write(cli.board, "INSERT INTO decision_records (decision_id, project_key, statement, "
           "created_at) VALUES ('dr_legacy_row', ?, ?, '2026-01-01T00:00:00Z')", (key, LEGACY))
    _write(cli.board, "UPDATE decision_records SET statement = ? WHERE statement = ?",
           (EDITED, PARAPHRASE))
    data, shared = _report(cli)
    alpha = _project(data, "alpha")
    assert [d["statement"] for d in alpha["active_decisions"]] == [VERBATIM]
    assert alpha["withheld"] == {"active_decisions": {"unproven": 1, "mismatched": 1}}
    assert LEGACY not in shared and EDITED not in shared


def test_no_live_fallback_to_edited_evidence_after_the_pin_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    did, ref = _decision(cli, VERBATIM)
    conv = ref.split(":", 1)[0]
    _as_an_older_release_stored_it(cli, did, INVENTED)
    _write(cli.board, "DELETE FROM run_evidence_pins WHERE conv_id = ?", (conv,))
    _write(cli.state / "projection.sqlite", "UPDATE projection_turns SET text = ? "
           "WHERE conv_id = ? AND turn_index = 0", (INVENTED, conv))
    data, shared = _report(cli)
    assert INVENTED not in shared
    assert _project(data, "alpha")["withheld"] == {"active_decisions": {"mismatched": 1}}


# -- 2. restrictions changed after the first run ------------------------------------------
def _restricted_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Cli, Path]:
    """``alpha`` plus a workspace with its own rule, MCP server, skill and rule violations."""
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    ws = root / TERM
    (ws / ".claude" / "skills" / "invoice-helper").mkdir(parents=True)
    (ws / "AGENTS.md").write_text(
        "# Rules\n\n- Never run `git push --force` on the ledger branch.\n", encoding="utf-8")
    (ws / ".mcp.json").write_text('{"mcpServers": {"ledger-bridge": {"command": "srv"}}}\n',
                                  encoding="utf-8")
    (ws / ".claude" / "skills" / "invoice-helper" / "SKILL.md").write_text(
        "---\nname: invoice-helper\ndescription: Reconcile invoice batches.\n---\n\n"
        "## Procedure\n1. Reconcile.\n", encoding="utf-8")
    write_claude(root / "logs", _sid(1), root / "alpha",
                 [("user", VERBATIM), ("assistant", "I will update the cache settings now.")],
                 day=1)
    for n, text in ((2, SECRET_NOTE), (3, SECRET_PUSH)):
        write_claude(root / "logs", _sid(n), ws, [
            ("user", text),
            *tool_round(f"push-{n}a", "git push --force origin ledger", "pushed", error=False),
            *tool_round(f"push-{n}b", "git push --force origin ledger-2", "pushed", error=False),
            ("assistant", "Pushed the ledger branches."),
        ], day=n)
    full_run(cli, root / "logs", _mapper)
    return cli, ws


def _restrict(cli: Cli, *terms: str) -> None:
    config = cli.root / "config.toml"
    base = config.read_text(encoding="utf-8").split("\n[privacy]")[0]
    extra = f"\n[privacy]\nrestricted_terms={json.dumps(list(terms))}\n" if terms else "\n"
    config.write_text(base.rstrip("\n") + "\n" + extra, encoding="utf-8")


def _spy_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every instruction/customization file and scan root the utilization readers open."""
    from aitopsy.utilization import customization_audit, rule_sources

    seen: list[str] = []

    def spy(module: Any, name: str) -> None:
        original = getattr(module, name)

        def wrapper(path: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(path, *args, **kwargs)
            items = result if name == "_expanded_roots" else [path]
            seen.extend(str(p) for p in items)
            return result

        monkeypatch.setattr(module, name, wrapper)

    spy(customization_audit, "_read_text")
    spy(customization_audit, "_expanded_roots")
    spy(rule_sources, "_read_text")
    return seen


def test_a_restriction_added_after_the_run_hides_every_branch_of_both_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli, ws = _restricted_world(tmp_path, monkeypatch)
    (key,) = [r[0] for r in cli.query(
        "SELECT DISTINCT project_key FROM conversations WHERE project_key LIKE ?", (f"{TERM}-%",))]
    tier0, before_tier0 = _report(cli, "--tier0")
    full, before = _report(cli, "--full")
    # Positive control: unrestricted, the workspace shows up in every branch.
    assert tier0["sweep"]["sessions"] == 3
    proposals = {p["proposal_id"] for p in tier0["proposals"]}
    assert any(TERM in p["title"] for p in tier0["proposals"])  # its rule violations
    assert any("ledger-bridge" in p["title"] for p in tier0["proposals"])  # its MCP server
    skills = full["customization_hygiene"]["skills"]
    assert any(Path(s["path"]).is_relative_to(ws) and s["name"] == "invoice-helper"
               for s in skills)
    for shown in (key, SECRET_NOTE, "ledger-bridge", "invoice-helper"):
        assert shown in before
    assert TERM in before_tier0

    _restrict(cli, TERM)
    reads = _spy_reads(monkeypatch)
    tier0, after_tier0 = _report(cli, "--tier0")
    full, after = _report(cli, "--full")
    for shared in (after_tier0, after):
        assert TERM not in shared.lower()
        assert json.dumps(str(ws))[1:-1].casefold() not in shared.casefold()
        for leaked in (key, SECRET_NOTE, SECRET_PUSH, "ledger-bridge", "invoice-helper", str(ws),
                       *proposals):
            assert leaked not in shared
    assert tier0["sweep"]["sessions"] == 1  # Tier-0 observes the exclusion as well
    assert [k.split("-")[0] for k in full["projects"]] == ["alpha"]
    assert [d["statement"] for d in _project(full, "alpha")["active_decisions"]] == [VERBATIM]
    assert not [p for p in reads if Path(p).is_relative_to(ws)]  # never even scanned
    # Withheld, not deleted: the board still holds them and lifting the restriction shows them.
    assert cli.query("SELECT 1 FROM utilization_proposals WHERE project_key = ?", (key,))
    _restrict(cli)
    _full, restored = _report(cli, "--full")
    assert key in restored and SECRET_NOTE in restored


# -- 3. withdrawn, concealed and foreign evidence behind open questions -------------------
def test_withdrawn_worker_summary_cannot_keep_a_replaced_fact_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    old = "The invoice cache in src/cache.py expires after 30 seconds."
    summary = ("For regional settlement reports the invoice cache expiration "
               "in src/cache.py is 30 seconds.")
    retained = "In src/tax.py the detailed monthly invoice rows use the original currency."
    update = old.replace("30", "60")

    def candidate(text: str, kind: str = "knowledge_doc") -> dict[str, Any]:
        path = "src/tax.py" if text == retained else "src/cache.py"
        return {"kind": kind, "claim": text, "quote": text, "anchors": [path],
                "bucket": "general_dev"}

    write_claude(root / "initial", _sid(30), root / "alpha",
                 [("user", f"{old} {summary}"), ("assistant", "Understood."),
                  ("user", retained)], day=1)
    full_run(cli, root / "initial", lambda _: [
        candidate(old), candidate(summary, "memory_map"), candidate(retained, "memory_map")])
    before = _project(_report(cli)[0], "alpha")
    assert {r["statement"] for r in before["active_decisions"]} == {summary, old, retained}
    project = cli.query("SELECT DISTINCT project_key FROM conversations")[0][0]
    original = _decision(cli, old)[1].split(":", 1)[0]

    write_claude(root / "new", _sid(31), root / "alpha",
                 [("user", update), ("assistant", "Thanks for the correction.")], day=2)
    full_run(cli, root / "new", lambda _: [candidate(update)])
    assert cli("verify", "--level", "all")["ok"]
    assert cli("replay", "--verify")["ok"]
    after = _project(_report(cli)[0], "alpha")
    assert {r["statement"] for r in after["active_decisions"]} == {update, retained}
    assert after["withheld"]["active_decisions"]["withdrawn"] == 1
    hits = cli("search", "invoice", "--project", project, "--limit", "25")["results"]
    assert any("60 seconds" in r["snippet"] for r in hits if r["source"] == "kb")
    assert not any("30 seconds" in r["snippet"] for r in hits if r["source"] == "kb")
    assert {r["status"] for r in hits if r["source"] == "projection"
            and r["span_ref"].startswith(f"{original}:0-")} == {"historical"}


def test_a_suppressed_range_hides_its_question_and_the_unsuppressed_one_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    cli("suppress", "--evidence", f"{_conv_of(cli, QUESTION)}:0-1",  # reaches past its turn
        "--reason", "TIER0_COMPLIANCE")
    data, shared = _report(cli)
    gamma = _project(data, "gamma")
    assert QUESTION not in shared and "cache rebuild" not in shared
    assert [m["question"] for m in gamma["open_mysteries"]] == [OTHER_QUESTION]
    assert gamma["withheld"] == {"open_mysteries": {"withdrawn": 1}}
    # Read-only: the question keeps its source and status on the board.
    assert [tuple(r) for r in cli.query(
        "SELECT status FROM open_mysteries WHERE question = ?", (QUESTION,))] == [("OPEN",)]
    cli("suppress", "--conv-ids", _conv_of(cli, OTHER_QUESTION), "--reason", "OPERATOR_RETRACT")
    data, shared = _report(cli)
    assert OTHER_QUESTION not in shared and _project(data, "gamma")["open_mysteries"] == []


def test_a_question_citing_concealed_or_another_projects_evidence_is_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _world(tmp_path, monkeypatch)
    _write(cli.board, "UPDATE events SET meta_json = ? WHERE conv_id = ? AND turn_index = 0",
           (json.dumps({"hidden": True}), _conv_of(cli, QUESTION)))
    _did, foreign = _decision(cli, VERBATIM)  # a turn of the alpha workspace
    _write(cli.board, "UPDATE open_mysteries SET span_refs_json = ? WHERE question = ?",
           (json.dumps([foreign]), OTHER_QUESTION))
    data, shared = _report(cli)
    gamma = _project(data, "gamma")
    assert gamma["open_mysteries"] == []
    assert gamma["withheld"] == {"open_mysteries": {"hidden": 1, "out_of_scope": 1}}
    assert QUESTION not in shared and OTHER_QUESTION not in shared
    # An effective restriction on the cited workspace withdraws the question as well.
    _restrict(cli, "alpha")
    data, shared = _report(cli)
    assert not [k for k in data["projects"] if k.startswith("alpha-")]
    assert _project(data, "gamma")["withheld"] == {
        "open_mysteries": {"hidden": 1, "withdrawn": 1}}


def test_a_decision_its_cited_turn_was_disputed_by_the_user_is_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root)
    claim = "The pool timeout in src/cache.py is set to 45 seconds for staging deployments."
    correction = "No, that is wrong, the pool timeout in src/cache.py is 30 seconds."

    def mapper(unit: dict[str, Any]) -> list[dict[str, Any]]:
        typed = [str(r["text"]) for r in unit["turns"] if str(r["text"]) == correction]
        return [{"kind": "knowledge_doc", "claim": text, "quote": text, "bucket": "general_dev",
                 "anchors": ["src/cache.py"]} for text in typed]

    write_claude(root / "logs", _sid(1), root / "epsilon", [
        ("user", "Check the pool timeout in src/cache.py before the staging deploy today."),
        ("assistant", claim), ("user", correction)], day=1)
    full_run(cli, root / "logs", mapper)
    (conv, project, run, seq) = next(tuple(r) for r in cli.query(
        "SELECT c.conv_id, c.project_key, f.run_id, (SELECT MAX(seq) + 1 FROM project_folds "
        "WHERE project_key = c.project_key) FROM conversations c JOIN project_folds f "
        "ON f.project_key = c.project_key"))
    with closing(sqlite3.connect(cli.state / "projection.sqlite")) as proj:
        (ref,) = proj.execute("SELECT span_ref FROM projection_turns WHERE conv_id = ? "
                              "AND turn_index = 1", (conv,)).fetchone()
    # How an earlier build could store it: the assistant's claim folded as a decision.
    _write(cli.board, "INSERT INTO decision_records (decision_id, project_key, statement, "
           "span_refs_json, created_at) VALUES ('dr_disputed_row', ?, ?, ?, "
           "'2026-03-01T13:00:00Z')", (project, claim, json.dumps([ref])))
    _write(cli.board, "INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
           "payload_json, created_at) VALUES (?, ?, ?, 'ADD_DECISION', 'dr_disputed_row', ?, "
           "'2026-03-01T13:00:00Z')",
           (project, seq, run, json.dumps({"text": claim, "span_refs": [ref]})))
    data, shared = _report(cli)
    epsilon = _project(data, "epsilon")
    assert claim not in shared and "45 seconds" not in shared
    assert epsilon["withheld"] == {"active_decisions": {"disputed": 1}}
    assert [d["statement"] for d in epsilon["active_decisions"]] == [correction]


# -- efficiency ----------------------------------------------------------------------------
def test_restrictions_are_judged_once_per_workspace_on_large_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.commands.report_scope import ReportView

    root = isolate(monkeypatch, tmp_path)
    spaces = [root / name for name in ("alpha", "beta", f"{TERM}-app", "gamma")]
    for space in spaces:
        space.mkdir()
    conn = open_board(root / "state" / "blackboard.sqlite")
    try:
        with immediate(conn):
            conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                         "status, discovered_at) VALUES ('st', 'claude_code', ?, 'jsonl_dir', "
                         "'READY', 'now')", (str(root / "logs"),))
            conn.executemany(
                "INSERT INTO conversations (conv_id, store_id, native_id, project_key, turn_count, "
                "metadata_json) VALUES (?, 'st', ?, ?, 2, ?)",
                [(f"cv{i}", f"cv{i}", f"{spaces[i % 4].name}-{i % 4:08x}",
                  json.dumps({"workspace_dir": str(spaces[i % 4]), "cwd": str(spaces[i % 4])}))
                 for i in range(400)])
        calls: list[str] = []
        judge = RestrictedMatcher.workspace_reason

        def counted(self: RestrictedMatcher, path: Any, **kwargs: Any) -> str | None:
            calls.append(str(path))
            return judge(self, path, **kwargs)

        monkeypatch.setattr(RestrictedMatcher, "workspace_reason", counted)
        config = AitopsyConfig(privacy=PrivacyConfig(restricted_terms=[TERM]))
        view = ReportView.load(conn, config)
        hidden = [f"cv{i}" for i in range(400) if view.conversation_hidden(f"cv{i}")]
        assert len(hidden) == 100 and all(int(c[2:]) % 4 == 2 for c in hidden)
        assert len(calls) <= len(spaces)  # once per distinct workspace, not per conversation
        calls.clear()
        dirs = workspace_dirs(conn, matcher=view.matcher)
        assert sorted(d.name for d in dirs) == ["alpha", "beta", "gamma"]
        assert len(calls) <= len(spaces)
    finally:
        conn.close()
