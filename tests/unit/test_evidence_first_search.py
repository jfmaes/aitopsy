"""Evidence first: search and browse show the original excerpt before any generated aid.

The user's choice: "Show original excerpts first. Keep summaries and categories available
as clearly marked review aids." Synthetic sessions only, through the real CLI and the MCP
server: a current note, a superseded (historical) one, a withdrawn one, and the explicit
"open citation" fallback when no safe excerpt can be shown. Legacy fields (``title``,
``snippet``, ``authority``, ``kind``, ``bucket``, ``citations``) keep their exact values.
"""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy.commands.mcp_cmd import serve_stdio
from aitopsy.config import load_config
from aitopsy.domain.policy import PrivacyLane
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths

OLD = "Set the database pool timeout in src/cache.py to 30 seconds for staging deployments."
NEW = OLD.replace("30 seconds", "60 seconds")
AID = "[review aid: generated summary, not the original words] "


def _setup(tmp_path: Path) -> tuple[Cli, Path]:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      '[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(tmp_path / "kb.sqlite"))}\n'
                      '[sink.options]\naccept_private = true\n', encoding="utf-8")
    return Cli(tmp_path / "state", config), tmp_path / "projects" / "alpha"


def _ingest(cli: Cli, tmp_path: Path, n: int, workspace: Path, text: str) -> str:
    home = tmp_path / f"home{n}"
    write_session(home, n, workspace, text, "I will apply that setting.")
    plan = cli("plan-run", "--root", str(home))["plan_id"]
    assert finish(cli, plan, tmp_path / f"work{n}")["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync")["ok"]
    return plan


def _mcp(cli: Cli, project: str, query: str) -> dict[str, Any]:
    frames = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "test", "version": "1"}}},
              {"jsonrpc": "2.0", "method": "notifications/initialized"},
              {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "aitopsy_search_local",
                          "arguments": {"query": query, "limit": 10}}}]
    stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
    stdout = io.BytesIO()
    assert cli.config is not None
    ctx = SimpleNamespace(paths=resolve_paths(cli.state_dir, cli.config),
                          config=load_config(cli.config), json=True)
    args = SimpleNamespace(project=project, max_lane="local_only", workspace=None)
    assert serve_stdio(args, ctx, stdin=stdin, stdout=stdout, stderr=io.StringIO()) == 0
    result = json.loads(stdout.getvalue().splitlines()[1])["result"]
    return {"structured": result["structuredContent"],
            "text": "".join(c.get("text", "") for c in result.get("content", []))}


def _kb(out: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in out["results"] if r["source"] == "kb"]


def _raw(out: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in out["results"] if r["source"] == "projection"]


def _text(cli: Cli, *argv: str) -> str:
    """The default (non ``--json``) CLI output a person reads in a terminal."""
    from contextlib import redirect_stderr

    from aitopsy.cli import run as cli_run

    out = io.StringIO()
    assert cli.config is not None
    with redirect_stderr(io.StringIO()):
        code = cli_run(["--state-dir", str(cli.state_dir), "--config", str(cli.config),
                        *argv], out=out)
    assert code == 0
    return out.getvalue()


def _assert_evidence_first(note: dict[str, Any], excerpt: str) -> None:
    original = note["original"]
    assert note["presentation"] == "evidence_first"
    assert original["text"] == excerpt and original["truncated"] is False
    assert original["span_ref"] in note["citations"]
    assert original["author_kind"] == "human_typed"
    head = f"[original excerpt {original['span_ref']}] {excerpt}"
    # the snippet keeps its exact opening tier label, then the original, then the aid
    label = f"[{note['authority']}] "
    lead, sep, generated = note["snippet"].partition("\n" + AID)
    assert sep and lead == label + head and generated
    assert note["snippet"].index(excerpt) < note["snippet"].index(AID)
    view = note["view"]
    assert view == f"{head}\n{AID}{label}{generated}"
    assert view.index(excerpt) < view.index(AID)  # the original comes before any aid
    aid = note["review_aid"]
    assert aid["generated"] is True and aid["authority"] == note["authority"]
    assert {"title", "snippet", "kind"} <= set(aid["fields"])
    assert "review aid" in aid["label"] and aid["assistant_uncorroborated"] is False


@pytest.fixture
def current(tmp_path: Path) -> tuple[Cli, Path, str]:
    cli, alpha = _setup(tmp_path)
    _ingest(cli, tmp_path, 1, alpha, OLD)
    return cli, alpha, project_key_for_path(str(alpha))


def test_current_note_shows_its_original_excerpt_first_in_cli_and_mcp(
        current: tuple[Cli, Path, str]) -> None:
    cli, _alpha, key = current
    out = cli("search", "pool timeout", "--project", key)
    (note,) = _kb(out)
    # the legacy contract is unchanged: same label, title, snippet and citations
    assert note["snippet"].startswith("[human_verified] ") and OLD in note["snippet"]
    assert note["authority"] == "human_verified" and note["status"] == "current"
    _assert_evidence_first(note, OLD)
    assert cli("show", note["original"]["span_ref"])["text"] == note["original"]["text"]
    # a raw turn is itself original evidence: never labelled as a review aid
    raw = _raw(out)
    assert raw and all(r["presentation"] == "original" and "review_aid" not in r
                       and "original" not in r and r["view"] == r["snippet"] for r in raw)
    # the MCP tool returns exactly the same structured results (one engine), and its text
    # content names the original before the generated title and summary
    via = _mcp(cli, key, "pool timeout")
    assert via["structured"]["results"] == out["results"]
    first = via["text"].index(json.dumps(OLD)[1:-1])
    assert first < via["text"].index('"review_aid"') < via["text"].index('"title"')


def test_default_cli_text_shows_the_original_before_any_generated_words(
        current: tuple[Cli, Path, str]) -> None:
    cli, _alpha, key = current
    for argv in (("search", "pool timeout", "--project", key),
                 ("search", "--browse", "--project", key)):
        out = _text(cli, *argv)
        (note,) = _kb(cli(*argv))
        line = next(x for x in out.splitlines() if x.startswith("results: "))
        start = line.index(f"[original excerpt {note['original']['span_ref']}]")
        excerpt = line.index(OLD)
        assert line.index("'view'") < start < excerpt  # the labelled original comes first
        for generated in ("'title'", "'review_aid'", AID.strip(), "'kind'"):
            assert excerpt < line.index(generated), generated


def test_browse_lists_the_excerpt_first_and_marks_kind_and_bucket_as_aids(
        current: tuple[Cli, Path, str]) -> None:
    cli, _alpha, key = current
    out = cli("search", "--browse", "--project", key)
    (note,) = out["results"]
    _assert_evidence_first(note, OLD)
    assert note["bucket"] == "general_dev" and "bucket" in note["review_aid"]["fields"]


def test_superseded_and_withdrawn_notes_never_lend_their_excerpt(
        current: tuple[Cli, Path, str], tmp_path: Path) -> None:
    cli, alpha, key = current
    _ingest(cli, tmp_path, 2, alpha, NEW)  # a later correction supersedes OLD
    out = cli("search", "pool timeout", "--project", key)
    (note,) = _kb(out)
    _assert_evidence_first(note, NEW)
    assert OLD not in json.dumps(_kb(out))  # the old words only as labelled raw history
    history = [r for r in _raw(out) if OLD in r["snippet"]]
    assert history and all(r["status"] == "historical" and r["presentation"] == "original"
                           for r in history)
    # withdraw the correction's conversation: its excerpt is shown nowhere
    with sqlite3.connect((tmp_path / "state" / "blackboard.sqlite").as_uri() + "?mode=ro",
                         uri=True) as board:
        convs = [str(r[0]) for r in board.execute(
            "SELECT DISTINCT conv_id FROM events WHERE text_hash IS NOT NULL")]
    conv = next(c for c in convs if c in note["original"]["span_ref"])
    cli("suppress", "--conv-ids", conv, "--reason", "TIER0_COMPLIANCE")
    for gone in (cli("search", "pool timeout", "--project", key),
                 cli("search", "--browse", "--project", key)):
        assert NEW not in json.dumps(gone)
        assert all(r["presentation"] == "original" for r in gone["results"])


def test_unavailable_excerpt_falls_back_to_an_explicit_open_citation(
        current: tuple[Cli, Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    from aitopsy.mcp import search

    cli, _alpha, key = current
    before = _kb(cli("search", "pool timeout", "--project", key))[0]
    monkeypatch.setattr(search, "_excerpt", lambda *_a, **_k: None)
    (note,) = _kb(cli("search", "pool timeout", "--project", key))
    ref = note["citations"][0]
    run = note["citation_runs"][ref]
    assert note["original"] == {"span_ref": ref, "text": None, "open": f"aitopsy show {ref}",
                                "open_run": f"aitopsy show {ref} --run {run} --project {key}"}
    head = f"[original not shown here: open citation] aitopsy show {ref}"
    generated = before["snippet"].partition("\n" + AID)[2]
    assert note["snippet"] == f"[human_verified] {head}\n{AID}{generated}"
    assert note["view"] == f"{head}\n{AID}[human_verified] {generated}"
    assert OLD not in note["snippet"].partition("\n")[0]
    assert {k: v for k, v in note.items() if k not in ("original", "view", "snippet")} == {
        k: v for k, v in before.items() if k not in ("original", "view", "snippet")}


def test_a_stricter_excerpt_never_widens_the_result(
        current: tuple[Cli, Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn read as personal (private) never lends its words to a local_only note."""
    from aitopsy.mcp import search

    cli, _alpha, key = current
    monkeypatch.setattr(search, "personal_turn", lambda _text: True)
    for lane in ("local_only", "private"):
        (note,) = _kb(cli("search", "pool timeout", "--project", key, "--max-lane", lane))
        assert note["privacy_lane"] == "local_only" and note["original"]["text"] is None
        head = note["view"].partition("\n")[0]
        assert OLD not in head and head.startswith(
            "[original not shown here: open citation] aitopsy show ")
        assert note["snippet"].partition("\n")[0] == f"[{note['authority']}] {head}"


def test_one_suppression_snapshot_per_search_request(
        current: tuple[Cli, Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    from aitopsy.board.suppressions import SuppressionIndex

    cli, _alpha, key = current
    loads: list[int] = []
    real = SuppressionIndex.load
    monkeypatch.setattr(SuppressionIndex, "load",
                        staticmethod(lambda conn: loads.append(1) or real(conn)))
    (note,) = _kb(cli("search", "pool timeout", "--project", key))
    assert note["original"]["text"] == OLD and loads == [1]


def test_an_edited_chat_shows_no_stale_excerpt(
        current: tuple[Cli, Path, str], tmp_path: Path) -> None:
    cli, alpha, key = current
    write_session(tmp_path / "home1", 1, alpha, OLD.replace("staging", "preview"),
                  "I will apply that setting.")
    cli("plan-run", "--root", str(tmp_path / "home1"))  # re-imports the edited chat
    out = cli("search", "pool timeout", "--project", key)
    assert _kb(out)
    for note in _kb(out):  # still served from its pinned run: never with the old words
        assert note["original"]["text"] is None and OLD not in note["view"].partition("\n")[0]
        assert OLD not in note["snippet"].partition("\n")[0]
        assert note["original"]["open_run"].endswith(f"--project {key}")


def _hit(**extra: Any) -> dict[str, Any]:
    hit = dict(source="kb", id="a", title="[assistant_uncorroborated] Cache", text="Body",
               span_ref="c:0-0#0-4@00000000", lane=PrivacyLane.LOCAL_ONLY, status="current",
               authority="assistant_uncorroborated", kind="knowledge_doc",
               citations=["c:0-0#0-4@00000000"])
    return {**hit, **extra}


def test_assistant_output_next_reply_and_clipping_stay_visible() -> None:
    from aitopsy.mcp import next_reply
    from aitopsy.mcp.search import present

    long = "word " * 200
    (item,) = present([_hit(match=next_reply.MATCH, original={
        "span_ref": "c:0-0#0-4@00000000", "text": long, "author_kind": "assistant"})], "word")
    aid = item["review_aid"]
    assert aid["assistant_uncorroborated"] is True
    assert "uncorroborated assistant output" in aid["label"]
    assert item["original"]["truncated"] is True and item["original"]["text"].endswith("…")
    assert len(item["original"]["text"]) <= 421
    head, _nl, tail = item["view"].partition("\n")
    assert head.startswith("[original excerpt c:0-0#0-4@00000000] word")
    assert next_reply.LABEL in tail and tail.startswith(AID)
    label = f"[assistant_uncorroborated] [{next_reply.LABEL}] "
    assert item["snippet"] == label + head + "\n" + AID + tail[len(AID) + len(label):]
    assert item["match"] == next_reply.MATCH  # the recorded-reply label is preserved


def test_a_hit_without_citations_keeps_its_legacy_snippet_but_is_marked_generated() -> None:
    from aitopsy.mcp.search import present

    (item,) = present([_hit(citations=[], span_ref=None)], "cache")
    assert item["snippet"] == "[assistant_uncorroborated] Body"  # nothing to show or open
    assert item["original"] == {"span_ref": None, "text": None, "open": None}
    assert item["view"].startswith("[original not shown here: no citation]\n" + AID)
    assert item["review_aid"]["assistant_uncorroborated"] is True
