"""The thread-history store and its admission (contract E2, conditions 14 to 22).

Synthetic stores only (:mod:`codex_thread_fixtures`).
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from codex_thread_fixtures import (
    ANSWER,
    ANSWER_U,
    ASK,
    ASK_U,
    HISTORY_DB,
    INDEX_DB,
    LATER,
    Env,
    T,
    U,
    V,
    add_items,
    agent,
    config,
    conversation,
    history_db,
    prompt_log,
    rollout,
    talk,
    texts,
    user,
    withheld,
)

from aitopsy import cli
from aitopsy.discovery import scan
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.source import DiscoveryRoots, StoreStatus
from aitopsy.evidence import projection
from aitopsy.evidence.provenance import normalize_workspace_path, project_key_for_path
from aitopsy.pipeline.codex_binding import (
    COMPETING,
    CONFLICTING,
    HISTORY,
    INCOMPLETE,
    INTERACTIVE,
    MISSING,
    MOVED,
    OTHER,
    RESTRICTED,
    CodexWorkspaceBinder,
    is_history_ref,
)
from aitopsy.pipeline.ingest import open_run_projection
from aitopsy.policy import restricted as rs
from aitopsy.sources import codex_history
from aitopsy.sources.codex import CodexAdapter
from aitopsy.sources.codex_history import PENDING_ORIGIN, SCHEMA, STORE_FLAG, locator_for
from aitopsy.sources.codex_state import origin_of
from aitopsy.sources.t3_code import T3CodeAdapter

ingest_module = importlib.import_module("aitopsy.pipeline.ingest")
SUB ='{"subagent": {"thread_spawn": {"depth": 1}}}'


@pytest.fixture()
def env(tmp_path: Path):
    made = Env(tmp_path)
    yield made
    made.close()


def _hist(env: Env, thread: str = T, name: str = HISTORY_DB) -> str:
    return env.chat(thread, name, locator_for(thread))


def _snapshots(adapter: CodexAdapter, home: Path, snaps: Path) -> dict[str, Any]:
    report = scan(DiscoveryRoots(home=str(home)), [adapter])
    out = {}
    for cand in report.candidates:
        assert cand.status is StoreStatus.READY, (cand.path, cand.match)
        out[Path(cand.path).name] = adapter.take_snapshot(adapter.snapshot_spec(cand, str(snaps)))
    return out


# -- 14: discovery, schema and dispatch -----------------------------------------------------------
def test_each_codex_store_is_found_and_read_by_its_own_reader(env: Env, tmp_path: Path) -> None:
    odd = ("thread:odd", "history:odd")  # ids shaped like another store's
    env.history({T: talk(ASK, ANSWER), **{n: talk(ASK_U, ANSWER_U) for n in odd}})
    env.indexed(T, title="Key rotation")
    rollout(env.home, U, env.repo, ASK_U, ANSWER_U)
    prompt_log(env.home, [(V, "A prompt in the log.")])
    out = io.StringIO()
    code = cli.run(["probe", "--root", str(env.home), "--offline", "--json", "--state-dir",
                    str(tmp_path / "probe-state")], out=out, err=io.StringIO())
    found = {Path(c["path"]).name: c for c in json.loads(out.getvalue())["data"]["stores"]
             ["candidates"]}
    assert code == 0 and found[HISTORY_DB]["status"] == "READY"
    assert found[HISTORY_DB]["schema_version"] == SCHEMA == "thread-history-v1"

    adapter = CodexAdapter()
    snaps = _snapshots(adapter, env.home, tmp_path / "snaps")
    listed = {name: [(r.native_id, r.locator) for r in adapter.manifest(snap).chats]
              for name, snap in snaps.items()}
    assert listed[HISTORY_DB] == [(n, locator_for(n)) for n in sorted([T, *odd])]
    assert all(is_history_ref(loc) for _n, loc in listed[HISTORY_DB])
    assert listed[INDEX_DB] == [(f"thread:{T}", f"threads/id={T}")]
    assert listed["history.jsonl"] == [(f"history:{V}", "history.jsonl")]
    assert [n for n, _loc in listed["sessions"]] == [U]
    assert adapter.links(snaps[HISTORY_DB]) == [] and adapter.thread_facts(snaps[HISTORY_DB]) == []
    assert adapter.thread_facts(snaps[INDEX_DB]) == [(T, str(env.repo), "cli")]
    for name, snap in snaps.items():  # every store reads its own records
        for ref in adapter.manifest(snap).chats:
            records = list(adapter.read_chat(snap, ref))
            assert all(bool(r["meta"].get(STORE_FLAG)) == (name == HISTORY_DB) for r in records)

    binder = CodexWorkspaceBinder(env.conn, rs.default_matcher())
    binder.settle()
    for native in odd:  # told by the store and the locator, never by the shape of the id
        assert binder.verdict("codex", "c0", native, locator_for(native)).withhold == MISSING
    assert binder.verdict("codex", "c1", f"thread:{T}", f"threads/id={T}") is None
    assert binder.verdict("codex", "c2", f"history:{T}", "history.jsonl") is None
    assert binder.verdict("codex", "c3", T, "2026/rollout-x.jsonl") is None
    assert binder.verdict("claude_code", "c4", T, locator_for(T)) is None  # another harness


# -- 15: unsupported layouts, complete enumeration ------------------------------------------------
@pytest.mark.parametrize("gone", [
    {"drop_column": c} for c in sorted(codex_history.ITEM_COLUMNS)
] + [{"drop_table": "thread_turns"}, {"drop_table": "thread_items"}])
def test_a_layout_without_something_the_reader_queries_is_unsupported(tmp_path: Path, gone
                                                                     ) -> None:
    home = tmp_path / "home"
    history_db(home / ".codex" / "thread_history_2.sqlite", {T: talk(ASK, ANSWER)}, **gone)
    (cand,) = scan(DiscoveryRoots(home=str(home)), [CodexAdapter()]).candidates
    assert cand.status is StoreStatus.DETECTED_UNSUPPORTED
    assert cand.match is not None and cand.match.supported is False


def test_every_thread_is_listed_once_whichever_table_knows_it(tmp_path: Path) -> None:
    home = tmp_path / "home"
    history_db(home / ".codex" / HISTORY_DB, {T: talk(ASK, ANSWER), U: talk(ASK_U)},
               turn_only=(V,), item_only=(U,))
    adapter = CodexAdapter()
    snap = _snapshots(adapter, home, tmp_path / "snaps")[HISTORY_DB]
    manifest = adapter.manifest(snap)
    assert [c.native_id for c in manifest.chats] == sorted([T, U, V])  # V holds no item
    assert list(adapter.read_chat(snap, manifest.chats[2])) == []


# -- 16: record order, online backup --------------------------------------------------------------
def test_records_are_ordered_by_ordinal_then_item_id_with_stable_locators(tmp_path: Path) -> None:
    home = tmp_path / "home"
    history_db(home / ".codex" / HISTORY_DB, {T: [
        (2, agent("i-b", "Second, by id.")), (1, user("i-1", ASK)), (2, agent("i-a", ANSWER)),
        (4, {"type": "commandExecution", "id": "i-4", "command": "pytest -q",
             "cwd": "/work/alpha/packages/api", "status": "completed", "exitCode": 0,
             "aggregatedOutput": "2 passed"}), (3, "{not json")]})
    adapter = CodexAdapter()
    snap = _snapshots(adapter, home, tmp_path / "snaps")[HISTORY_DB]
    ref = adapter.manifest(snap).chats[0]
    records = list(adapter.read_chat(snap, ref))
    assert [r["text"] for r in records[:3]] == [ASK, ANSWER, "Second, by id."]
    assert [r["author"] for r in records] == [
        "human_pasted", "assistant", "assistant", "system", "tool_call", "tool_result"]
    assert [r["seq"] for r in records] == list(range(6))
    locators = [r["locator"] for r in records]
    assert len(set(locators)) == 6 and locators[0] == f"thread_items/thread_id={T}/item_id=i-1"
    assert locators[4] != locators[5]  # a call and its output
    assert records[0]["ts"].startswith("2026-01-02T") and records[0]["meta"][PENDING_ORIGIN]
    assert records[3]["meta"]["unparseable"] is True and records[3]["text"] == ""
    assert all(r["meta"][STORE_FLAG] is True for r in records)
    assert all("cwd" not in r["meta"] for r in records)  # the reader asserts no workspace
    assert records[4]["meta"]["command_cwd"] == "/work/alpha/packages/api"
    assert list(adapter.read_chat(snap, ref)) == records
    assert adapter.chat_digest(snap, ref) == adapter.chat_digest(snap, ref)


def test_a_snapshot_under_an_open_writer_holds_committed_rows_only(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = home / ".codex" / HISTORY_DB
    history_db(path, {T: talk(ASK, ANSWER)})
    adapter = CodexAdapter()
    writer = sqlite3.connect(path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO thread_turns VALUES (?, 'turn-1', 0, 'inProgress')", (U,))
        writer.execute("INSERT INTO thread_items VALUES (?, 'turn-1', 'i-9', 1, 1, ?, "
                       "'userMessage')", (U, json.dumps(user("i-9", ASK_U))))
        first = _snapshots(adapter, home, tmp_path / "s1")[HISTORY_DB]
        writer.commit()
    finally:
        writer.close()
    manifest = adapter.manifest(first)
    assert [c.native_id for c in manifest.chats] == [T]  # committed only, all of it
    assert [r["text"] for r in adapter.read_chat(first, manifest.chats[0])] == [ASK, ANSWER]
    second = _snapshots(adapter, home, tmp_path / "s2")[HISTORY_DB]
    assert [c.native_id for c in adapter.manifest(second).chats] == sorted([T, U])
    again = _snapshots(adapter, home, tmp_path / "s3")[HISTORY_DB]
    assert again.snapshot_id == second.snapshot_id  # identical bytes: the same closed snapshot
    baseline = adapter.changes(second, None)
    unchanged = adapter.changes(again, baseline.next_cursor)
    assert (unchanged.added, unchanged.changed, unchanged.removed) == ((), (), ())


# -- 17: the indexed workspace, whatever the title ------------------------------------------------
@pytest.mark.parametrize("lane", ["local_only", "cloud"])
def test_the_index_names_the_workspace_whatever_the_title(tmp_path: Path, lane: str) -> None:
    env = Env(tmp_path, config(lane))
    try:
        env.index([(T, "", str(env.repo), '"cli"'), (U, None, str(env.repo), '"cli"'),
                   (V, "Key rotation", str(env.repo), '"cli"')])
        env.history({T: talk(ASK, ANSWER), U: talk(ASK_U, ANSWER_U), V: talk(LATER, "Done.")})
        one = env.ingest()
        two = env.ingest()
        for result in (one, two):
            for thread, ask in ((T, ASK), (U, ASK_U), (V, LATER)):
                conv = conversation(result, ask)
                assert conv.conv_id == _hist(env, thread)  # its own stable identity
                assert conv.label.project_id == project_key_for_path(str(env.repo))
                assert conv.label.lane is PrivacyLane(lane)
                assert conv.source_conv_ids == (conv.conv_id,)
        recorded = env.conn.execute(
            "SELECT json_extract(metadata_json, '$.workspace_dir') FROM conversations WHERE "
            "conv_id = ?", (_hist(env),)).fetchone()[0]
        assert recorded == normalize_workspace_path(str(env.repo))
    finally:
        env.close()


def test_two_spellings_of_one_workspace_are_one_workspace(env: Env) -> None:
    env.index([(T, "", "C:\\Work\\Repo-A", '"cli"')])
    env.index([(T, "", "/mnt/c/work/repo-a", '"cli"')], "state_4.sqlite")
    env.history({T: talk(ASK, ANSWER)})
    conv = conversation(env.ingest(), ASK)
    assert conv.label.project_id == project_key_for_path("/mnt/c/work/repo-a")


# -- 18: no single unrestricted workspace: nothing is read ----------------------------------------
def _refusals(env: Env) -> dict[str, str]:
    """One index layout per way a workspace can be missing, mixed or restricted."""
    repo, other, client = str(env.repo), str(env.other), str(env.client)
    threads = {name: f"dddddddd-0000-4000-8000-{n:012d}" for n, name in enumerate(
        ("absent", "blank", "twice", "split", "client", "mixed"), start=1)}
    env.index([(V, "", repo, '"cli"'),  # a row, but for another thread
               (threads["blank"], "", "  ", '"cli"'),
               (threads["twice"], "", repo, '"cli"'), (threads["twice"], "", other, '"cli"'),
               (threads["split"], "", repo, '"cli"'),
               (threads["client"], "", client, '"cli"'),
               (threads["mixed"], "", repo, '"cli"')])
    env.index([(threads["split"], "", other, '"cli"'), (threads["mixed"], "", client, '"cli"')],
              "state_4.sqlite")
    env.history({t: [(1, user("i-1", f"Prompt of {name}.")), (2, agent("i-2", f"Answer {name}."))]
                 for name, t in threads.items()})
    return threads


@pytest.mark.parametrize("lane", ["local_only", "cloud"])
def test_without_one_unrestricted_workspace_nothing_is_read(tmp_path: Path, lane: str) -> None:
    env = Env(tmp_path, config(lane))
    try:
        threads = _refusals(env)
        one = env.ingest()
        got = {name: withheld(one)[_hist(env, t)] for name, t in threads.items()}
        assert got == {"absent": MISSING, "blank": MISSING, "twice": CONFLICTING,
                       "split": CONFLICTING, "client": RESTRICTED, "mixed": RESTRICTED}
        assert not one.conversations and env.claims() == {}
        assert not [c for c, _t in env.projected() if c in withheld(one)]
        words = [f"{kind} {name}." for name in threads for kind in ("Prompt of", "Answer")]
        assert env.unread(*words)  # no unknown-project or sealed fallback, cloud lane or not
        proj = open_run_projection(env.paths)
        try:
            assert not projection.search(proj, "Prompt", project_id=None, lane=PrivacyLane(lane))
        finally:
            proj.close()
    finally:
        env.close()


def test_with_no_index_at_all_nothing_is_read(env: Env) -> None:
    env.history({T: talk(ASK, ANSWER)})
    one = env.ingest()
    assert withheld(one) == {_hist(env): MISSING} and env.unread(ASK)


# -- 19: only the index names the workspace -------------------------------------------------------
def test_tool_paths_and_other_stores_never_name_the_workspace(env: Env) -> None:
    def shell(n: int, cwd: Path) -> tuple[int, dict[str, Any]]:
        return (n, {"type": "commandExecution", "id": f"i-{n}", "command": "pytest -q",
                    "cwd": str(cwd), "status": "completed", "exitCode": 0,
                    "aggregatedOutput": "2 passed"})

    env.indexed(T)
    env.history({
        T: [(1, user("i-1", f"Compare this with {env.other} and the portal.")),
            shell(2, env.repo / "packages" / "api"), shell(3, env.other),
            (4, agent("i-4", ANSWER))],
        U: talk(ASK_U, ANSWER_U)})  # no index row: nothing else may place it
    rollout(env.home, U.replace("b", "e"), env.repo, "Another session here.", "Yes.")
    env.t3("t3-thread", [], [("user", "A T3 thread in this workspace."), ("assistant", "Yes.")])
    one = env.ingest()
    conv = conversation(one, ANSWER)
    assert conv.label.project_id == project_key_for_path(str(env.repo))
    assert withheld(one) == {_hist(env, U): MISSING}
    binder = CodexWorkspaceBinder(env.conn, rs.default_matcher())
    binder.observe("codex", U, str(env.repo))  # a rollout's own workspace is no index fact
    binder.learn("claude_code", type("X", (), {"thread_facts": lambda s, snap: [
        (U, str(env.repo), "cli")]})(), None)  # nor is another harness's
    for (store,) in env.conn.execute("SELECT store_id FROM source_stores").fetchall():
        binder.stage(str(store))
    binder.settle()
    assert binder.verdict("codex", "c0", U, locator_for(U)).withhold == MISSING


def test_the_restricted_tool_path_gate_still_applies_to_an_admitted_chat(env: Env) -> None:
    changes = [(n, {"type": "fileChange", "id": f"i-{n}", "status": "completed", "changes": [
        {"path": str(env.client / "src" / f"banner{n}.py"), "kind": {"type": "update"},
         "diff": "+banner = True"}]}) for n in range(2, 7)]
    env.indexed(T)
    env.history({T: [(1, user("i-1", ASK)), *changes, (7, agent("i-7", ANSWER))]})
    one = env.ingest()
    assert conversation(one, ASK).conv_id == _hist(env)  # admitted: its workspace is fine
    state, _lineage, reason = env.states()[_hist(env)]
    assert state == "EXCLUDED_USER" and "tool_paths" in reason  # T0e, as for any chat


# -- 20: origin -----------------------------------------------------------------------------------
def test_an_origin_object_must_name_exactly_one_origin() -> None:
    assert origin_of('"cli"') == "cli" and origin_of("exec") == "exec"
    assert origin_of('{"subagent": {"depth": 1}}') == "subagent"
    assert origin_of('{"cli": {}, "exec": {}}') is None and origin_of("{}") is None
    assert origin_of("") is None and origin_of(None) is None and origin_of("7") is None


def test_several_index_rows_resolve_to_the_most_restrictive_origin(env: Env) -> None:
    class Index:
        def __init__(self, rows: list[tuple[str, str | None, str | None]]) -> None:
            self.rows = rows

        def thread_facts(self, snapshot: Any) -> list[tuple[str, str | None, str | None]]:
            return self.rows

    binder = CodexWorkspaceBinder(env.conn, rs.default_matcher())
    binder.learn("codex", Index([("s1", None, "cli"), ("s2", None, "exec"), ("s3", None, "cli"),
                                 ("s4", None, "subagent"), ("s5", None, "mystery"),
                                 ("S7", None, "cli"), ("s7", None, None)]), None)
    binder.learn("codex", Index([("s1", None, "vscode"), ("s3", None, "exec"),
                                 ("s4", None, "cli")]), None)
    assert [binder.origin(s) for s in ("s1", "s2", "s3", "s4", "s5", "s6", "s7")] == [
        INTERACTIVE, "exec", "exec", "subagent", None, None, None]
    for rows in ([("s8", None, "exec"), ("s8", None, "subagent")],
                 [("s8", None, "subagent"), ("s8", None, "exec"), ("s8", None, "cli")]):
        both = CodexWorkspaceBinder(env.conn, rs.default_matcher())
        both.learn("codex", Index(rows), None)
        assert both.origin("s8") == "exec"  # a script outranks an agent, in either order


@pytest.mark.parametrize("order", [("exec", "subagent"), ("subagent", "exec")])
def test_a_thread_both_a_script_and_an_agent_started_is_a_script_thread(env: Env, order) -> None:
    sources = {"exec": '"exec"', "subagent": SUB}
    env.index([(T, "", str(env.repo), sources[order[0]])])
    env.index([(T, "", str(env.repo), sources[order[1]])], "state_4.sqlite")
    env.history({T: talk(ASK, ANSWER)})
    conv = conversation(env.ingest(), ASK)
    assert next(e for e in conv.events if e.text == ASK).author is AuthorKind.HARNESS_INJECTED


ORIGINS = {
    "cli": ('"cli"', "human_typed"), "app": ('"vscode"', "human_typed"),
    "plain": ("cli", "human_typed"), "exec": ('"exec"', "harness_injected"),
    "sub": (SUB, "peer_agent"), "none": (None, "human_pasted"),
    "unknown": ('"mystery"', "human_pasted"), "broken": ("{not json", "human_pasted"),
    "two": ('{"cli": {}, "exec": {}}', "human_pasted"),
}


def test_a_prompt_gets_its_author_from_the_origin_of_its_thread(env: Env) -> None:
    threads = {name: f"eeeeeeee-0000-4000-8000-{n:012d}" for n, name in enumerate(ORIGINS, 1)}
    asks = {name: f"Please check the {name} build today." for name in ORIGINS}
    env.index([(threads[n], "", str(env.repo), source) for n, (source, _a) in ORIGINS.items()])
    long_paste = "\n".join(f"line {n}: the same pasted log record again" for n in range(400))
    env.history({
        **{threads[n]: [(1, user("i-1", asks[n])), (2, agent("i-2", "Checked."))]
           for n in ORIGINS},
        T: [(1, user("i-1", long_paste)), (2, agent("i-2", ANSWER))]})
    env.index([(threads[n], "", str(env.repo), source) for n, (source, _a) in ORIGINS.items()]
              + [(T, "", str(env.repo), '"cli"')])
    one = env.ingest()
    project = project_key_for_path(str(env.repo))
    for name, (_source, author) in ORIGINS.items():
        conv = conversation(one, asks[name])
        event = next(e for e in conv.events if e.text == asks[name])
        assert event.author.value == author, name
        assert env.authors(asks[name]) == [(conv.conv_id, author)], name  # projected alike
    pasted = next(e for c in one.conversations if c.conv_id == _hist(env) for e in c.events
                  if e.author.is_human)
    assert pasted.author is AuthorKind.HUMAN_PASTED  # a long paste is still a paste
    proj = open_run_projection(env.paths)
    try:
        hits = {h.text: h for h in projection.search(
            proj, "build today", project_id=project, lane=PrivacyLane.LOCAL_ONLY, limit=50)}
    finally:
        proj.close()
    assert hits[asks["cli"]].author_kind is AuthorKind.HUMAN_TYPED  # found as typed, in P
    assert hits[asks["cli"]].project_id == project
    assert hits[asks["exec"]].author_kind is AuthorKind.HARNESS_INJECTED  # never as typed


def test_explicit_injected_and_peer_prompts_are_never_lifted_to_typed(env: Env) -> None:
    injected = "<environment_context>\n  <cwd>/work/alpha</cwd>\n</environment_context>"
    env.indexed(T)
    env.history({T: [(1, user("i-1", injected)), (2, user("i-2", ASK)),
                     (3, agent("i-3", ANSWER))]})
    one = env.ingest()
    authors = [e.author for e in conversation(one, ASK).events]
    assert authors[0] is AuthorKind.HARNESS_INJECTED and authors[1] is AuthorKind.HUMAN_TYPED


# -- 21: the index changes or goes missing under an admitted chat ---------------------------------
def _disturb(env: Env, how: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    index = env.codex / INDEX_DB
    if how == "removed":
        index.unlink()
    elif how == "excluded":
        return {"exclusions": [str(index)]}
    elif how == "history_only":
        return {"adapters": {"codex": _only(env, HISTORY_DB)}}
    elif how == "unreadable":
        real = CodexAdapter.thread_facts

        def broken(self: CodexAdapter, snapshot: Any) -> Any:
            raise sqlite3.DatabaseError("synthetic: the index cannot be read")

        monkeypatch.setattr(CodexAdapter, "thread_facts", broken)
        return {"restore": lambda: monkeypatch.setattr(CodexAdapter, "thread_facts", real)}
    elif how == "conflicting":
        env.index([(T, "", str(env.other), '"cli"')], "state_4.sqlite")
    elif how == "restricted":
        env.config.privacy.restricted_terms = ["repo-a"]
    elif how == "moved":
        env.index([(T, "", str(env.other), '"cli"')])
    return {}


def _only(env: Env, *names: str) -> CodexAdapter:
    adapter, base = CodexAdapter(), env.codex
    adapter.candidate_paths = lambda roots: [base / n for n in names if (base / n).exists()]
    return adapter


EXPECTED = {"removed": MISSING, "excluded": INCOMPLETE, "history_only": INCOMPLETE,
            "unreadable": INCOMPLETE, "conflicting": CONFLICTING, "restricted": RESTRICTED,
            "moved": MOVED}


@pytest.mark.parametrize("how", sorted(EXPECTED))
def test_a_changed_or_incomplete_index_admits_nothing_and_moves_nothing(
        env: Env, how: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env.indexed(T)
    env.history({T: talk(ASK, ANSWER)})
    hist = conversation(env.ingest(), ASK).conv_id
    env.withdraw(ANSWER)
    first_run = env.run_id
    recorded, shown = env.evidence(hist), [row for row in env.projected() if row[0] == hist]
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    extra = _disturb(env, how, monkeypatch)
    restore = extra.pop("restore", None)
    two = env.ingest(**extra)
    assert withheld(two) == {hist: EXPECTED[how]} and LATER not in texts(two)
    assert env.evidence(hist) == recorded  # project, lane, events, withdrawal and pins
    assert [row for row in env.projected() if row[0] == hist] == shown
    assert all("~" not in str(r[0]) for r in env.conn.execute("SELECT conv_id FROM conversations"))
    assert env.unread(LATER, ANSWER)
    assert env.worker_texts() == []  # the placeholder is no view of the recorded rows
    assert ASK in env.worker_texts(first_run)  # the earlier frozen run keeps its own
    assert env.claims() == {T: (HISTORY, hist)}

    if restore is not None:
        restore()
    env.config.privacy.restricted_terms = ["clientco"]
    (env.codex / "state_4.sqlite").unlink(missing_ok=True)
    env.indexed(T)
    three = env.ingest()  # complete and eligible again: the same identity resumes
    assert conversation(three, LATER).conv_id == hist and not withheld(three)
    assert env.unread(ANSWER) and env.readable(LATER) == [hist]


# -- 22: partial staging, failed discovery --------------------------------------------------------
def _four_stores(env: Env) -> None:
    """A board that knows a rollout store, an index, a T3 store and (not yet read) history."""
    env.indexed(T, U)
    rollout(env.home, V, env.repo, "An unrelated session.", "Yes.")
    env.t3("t3-thread", [], [("user", "An unrelated T3 thread."), ("assistant", "Yes.")])
    env.ingest()
    env.history({T: talk(ASK, ANSWER)})


def test_all_known_stores_staged_admits_the_thread(env: Env) -> None:
    _four_stores(env)
    one = env.ingest()
    assert env.claims()[T] == (HISTORY, _hist(env)) and ASK in texts(one)


@pytest.mark.parametrize("fault", ["no_t3", "no_rollouts", "harness", "snapshot", "links",
                                   "truncated"])
def test_no_first_admission_on_an_incomplete_picture(env: Env, fault: str,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    _four_stores(env)
    kw: dict[str, Any] = {}
    if fault == "no_t3":
        kw["adapters"] = {"codex": CodexAdapter()}
    elif fault == "no_rollouts":
        kw["adapters"] = {"codex": _only(env, HISTORY_DB, INDEX_DB), "t3_code": T3CodeAdapter()}
    elif fault == "snapshot":
        def failing(self: T3CodeAdapter, spec: Any) -> Any:
            raise OSError("synthetic: the store cannot be copied")

        monkeypatch.setattr(T3CodeAdapter, "take_snapshot", failing, raising=False)
    elif fault == "links":
        def no_links(self: T3CodeAdapter, snapshot: Any) -> Any:
            raise sqlite3.DatabaseError("synthetic: bindings cannot be read")

        monkeypatch.setattr(T3CodeAdapter, "links", no_links)
    elif fault == "truncated":
        real = ingest_module.scan

        def short(*args: Any, **kwargs: Any) -> Any:
            return dataclasses.replace(real(*args, **kwargs), truncated=True)

        monkeypatch.setattr(ingest_module, "scan", short)
    if fault == "harness":
        out = env.delta(harness="codex")  # a selector that leaves the T3 store out
        assert out["status"] != "NO_CHANGES"
        held = {str(r[0]) for r in env.conn.execute(
            "SELECT conv_id FROM chat_ledger WHERE run_id = ? AND reason = ?",
            (out["run_id"], f"withheld:{INCOMPLETE}"))}
        assert held == {_hist(env)}
    else:
        one = env.ingest(**kw)
        assert withheld(one) == {_hist(env): INCOMPLETE}
    assert T not in env.claims() and env.unread(ASK)  # no ownership on a partial proof
    monkeypatch.undo()
    two = env.ingest()  # the whole picture: admitted
    assert env.claims()[T] == (HISTORY, _hist(env)) and ASK in texts(two)


def test_an_owner_continues_without_an_unrelated_store_but_not_without_its_index(env: Env
                                                                                 ) -> None:
    _four_stores(env)
    env.ingest()
    hist = _hist(env)
    add_items(env.codex / HISTORY_DB, T, [(3, user("i-3", LATER))])
    one = env.ingest(adapters={"codex": CodexAdapter()})  # the T3 store is left out
    assert conversation(one, LATER).conv_id == hist and not withheld(one)
    add_items(env.codex / HISTORY_DB, T, [(4, agent("i-4", "Never read without the index."))])
    two = env.ingest(adapters={"codex": _only(env, HISTORY_DB, "sessions")})
    assert withheld(two) == {hist: INCOMPLETE} and env.unread("Never read without the index.")
    # another thread is not admitted for the first time while the T3 store is left out
    add_items(env.codex / HISTORY_DB, U, talk(ASK_U, ANSWER_U))
    three = env.ingest(adapters={"codex": CodexAdapter()})
    assert withheld(three) == {_hist(env, U): INCOMPLETE} and U not in env.claims()
    assert env.claims()[T] == (HISTORY, hist) and OTHER not in {c[0] for c in env.claims().values()
                                                               if c[1] == hist}
    assert COMPETING not in withheld(three).values()
