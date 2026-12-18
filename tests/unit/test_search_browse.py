"""``aitopsy search --browse``: one project's current, verified notes without a query.

A real CLI run over synthetic sessions (an older and a newer run with several kinds and
buckets, one note private by its bucket floor) delivers to the SQLite knowledge base and to
the Markdown vault. Read-only cases use that environment in place; tampering cases use a
private copy and never sync it. Pages must list every current note exactly once, newest
first, with exact kinds, buckets, tiers and openable frozen citations; filters intersect;
counts name nothing; positions never reveal a note the reader may not see; withdrawals,
policy changes, edited copies, pending versions and verification budgets are honored.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from browse_fixtures import NEWER, NOTES, PRIVATE, Note, build, config_text, copy, fingerprint
from browse_fixtures import ingest as ingest_notes
from pull_session_fixtures import Cli

from aitopsy.evidence.provenance import project_key_for_path

STORES = ("sqlite", "markdown_vault")
SHOWN = ("source", "id", "title", "span_ref", "status", "authority", "kind", "citations",
         "privacy_lane", "citation_runs")


@pytest.fixture(scope="module", params=STORES)
def env(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp(f"browse-{request.param}")
    build(root, request.param)
    return root


def _meta(root: Path) -> dict[str, Any]:
    return json.loads((root / "fixture.json").read_text(encoding="utf-8"))


def _cli(root: Path) -> Cli:
    return Cli(root / "state", root / "config.toml")


def _browse(root: Path, *extra: str, lane: str = "local_only") -> dict[str, Any]:
    return _cli(root)("search", "--browse", "--project", _meta(root)["key"], "--max-lane",
                      lane, *extra)


def _walk(root: Path, *extra: str, limit: int = 3, lane: str = "local_only"
          ) -> list[dict[str, Any]]:
    """Every page from offset 0, following next_offset until it is absent."""
    pages: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _browse(root, "--limit", str(limit), "--offset", str(offset), *extra, lane=lane)
        assert len(page["results"]) <= limit and page["count"] == len(page["results"])
        assert page["offset"] == offset
        pages.append(page)
        following = page.get("next_offset")
        if following is None:
            return pages
        assert following > offset  # positions only move forward
        offset = following
        assert len(pages) < 60


def _results(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for page in pages for r in page["results"]]


def _note(result: dict[str, Any]) -> Note:
    (note,) = [n for n in NOTES if n.text in result["snippet"]]
    return note


def _slugs(results: list[dict[str, Any]]) -> list[str]:
    return [_note(r).slug for r in results]


def _visible(root: Path, lane: str = "local_only") -> set[str]:
    """The private note needs a private reader and a store that accepts private notes."""
    private_ok = lane == "private" and _meta(root)["store"] == "sqlite"
    return {n.slug for n in NOTES if n.slug not in PRIVATE or private_ok}


def _board_order(root: Path) -> list[str]:
    uri = (root / "state" / "blackboard.sqlite").resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        return [str(r[0]) for r in db.execute(
            "SELECT artifact_id FROM artifacts ORDER BY updated_at DESC, artifact_id")]


def test_pages_list_every_current_note_once_newest_first(env: Path) -> None:
    before = fingerprint(env)
    pages = _walk(env, limit=3)
    results = _results(pages)
    slugs = _slugs(results)
    assert len(slugs) == len(set(slugs)) and set(slugs) == _visible(env)
    assert len(pages) == 3 and [p.get("next_offset") for p in pages] == [3, 6, None]
    newer = {n.slug for n in NEWER}
    flags = [slug in newer for slug in slugs]
    assert flags == sorted(flags, reverse=True)  # the newer run comes first
    listed = {r["id"] for r in results}
    assert [r["id"] for r in results] == [a for a in _board_order(env) if a in listed]
    for result in results:
        note = _note(result)
        assert result["source"] == "kb" and result["status"] == "current"
        assert result["kind"] == note.compiled and result["bucket"] == note.bucket
        assert result["authority"] == "human_verified"
        assert result["snippet"].startswith("[human_verified] ")
        assert result["privacy_lane"] in ("cloud", "local_only")
        assert result["citations"] and result["span_ref"] == result["citations"][0]
    assert pages[-1]["project_key"] == _meta(env)["key"]
    assert any("--offset 3" in h for h in pages[0]["hints"])
    assert fingerprint(env) == before  # browsing writes nothing


def test_filters_intersect_and_use_the_compiled_kind(env: Path) -> None:
    def slugs(*extra: str) -> set[str]:
        out = _browse(env, "--limit", "25", *extra)
        return set(_slugs(out["results"]))

    assert slugs("--kind", "memory_map") == {"calendar", "render"}  # a preference included
    assert slugs("--bucket", "infra_ops") == {"warehouse", "journal"}
    assert slugs("--kind", "workflow", "--bucket", "infra_ops") == {"warehouse"}
    assert slugs("--kind", "knowledge_doc", "--bucket", "infra_ops") == {"journal"}
    assert slugs("--kind", "knowledge_doc") == {"importer", "journal"}
    assert slugs("--kind", "rule", "--bucket", "infra_ops") == set()
    hooks = _browse(env, "--kind", "hook")
    assert hooks["results"] == [] and "next_offset" not in hooks
    assert any("no current notes" in h for h in hooks["hints"])
    # a filtered listing paged past its front still lists each match exactly once
    results = _results(_walk(env, "--bucket", "general_dev", limit=2))
    assert sorted(_slugs(results)) == sorted(
        n.slug for n in NOTES if n.bucket == "general_dev" and n.slug in _visible(env))
    assert {r["bucket"] for r in results} == {"general_dev"}


def test_counts_match_the_pages_and_name_nothing(env: Path) -> None:
    key = _meta(env)["key"]
    for extra in ((), ("--bucket", "infra_ops"), ("--kind", "memory_map"),
                  ("--kind", "hook")):
        counts = _browse(env, "--limit", "0", *extra)
        results = _results(_walk(env, *extra, limit=4))
        assert set(counts) == {"limit", "max_lane", "total", "kinds", "buckets", "unlabeled",
                               "groups", "counted"}
        assert counts["limit"] == 0 and counts["total"] == len(results)
        assert counts["kinds"] == dict(Counter(r["kind"] for r in results))
        assert counts["buckets"] == dict(Counter(r["bucket"] for r in results))
        assert counts["unlabeled"] == 0
        assert {(g["kind"], g["bucket"]): g["count"] for g in counts["groups"]} == Counter(
            (r["kind"], r["bucket"]) for r in results)
        text = json.dumps(counts)
        assert key not in text and not any(r["id"] in text for r in results)
        assert not any(n.text[:24] in text or f"src/{n.slug}" in text for n in NOTES)
    assert _browse(env, "--limit", "0")["total"] == len(_visible(env))
    private = _browse(env, "--limit", "0", lane="private")
    assert private["total"] == len(_visible(env, "private")) and private["max_lane"] == "private"


def test_results_match_search_and_reopen_their_frozen_citations(env: Path) -> None:
    key = _meta(env)["key"]
    cli = _cli(env)
    results = _results(_walk(env, limit=25))
    assert results
    for result in results:
        note = _note(result)
        found = [h for h in cli("search", f"src/{note.slug}.py", "--project", key)["results"]
                 if h["id"] == result["id"]]
        assert len(found) == 1 and "bucket" not in found[0]  # query search is unchanged
        assert {k: found[0].get(k) for k in SHOWN} == {k: result.get(k) for k in SHOWN}
        ref = result["citations"][0]
        run = result["citation_runs"][ref]
        assert run in _meta(env)["runs"]
        opened = cli("show", ref, "--run", run, "--project", key, "--lane", "local_only")
        assert opened["verified"] and opened["text"] == note.text
    assert key in _browse(env)["open"]


def test_private_notes_need_a_private_reader_and_hold_no_lower_position(env: Path) -> None:
    pages = _walk(env, limit=1)
    results = _results(pages)
    assert [p.get("next_offset") for p in pages[:-1]] == list(range(1, len(results)))
    assert not PRIVATE & set(_slugs(results))
    private = _results(_walk(env, limit=25, lane="private"))
    assert set(_slugs(private)) == _visible(env, "private")
    lanes = {_note(r).slug: r["privacy_lane"] for r in private}
    if _meta(env)["store"] == "sqlite":
        assert lanes["payroll"] == "private"  # the vault holds a private note back entirely


def test_withdrawals_and_policy_changes_apply_to_the_next_page(env: Path,
                                                              tmp_path: Path) -> None:
    root = copy(env, tmp_path / "env")
    key = _meta(root)["key"]
    cli = _cli(root)
    everything = _results(_walk(root, limit=25))
    first = _browse(root, "--limit", "3")
    seen = [r["id"] for r in first["results"]]
    target = next(r for r in everything[4:] if r["id"] not in seen)
    cli("suppress", "--conv-ids", target["span_ref"].rsplit(":", 1)[0])  # never synced here
    rest: list[dict[str, Any]] = []
    offset = first["next_offset"]
    while offset is not None:
        page = _browse(root, "--limit", "3", "--offset", str(offset))
        rest += page["results"]
        offset = page.get("next_offset")
    later = [r["id"] for r in rest]
    assert target["id"] not in later and len(set(later)) == len(later)
    assert set(seen) | set(later) == {r["id"] for r in everything} - {target["id"]}
    assert target["id"] not in json.dumps(_walk(root, limit=25))
    # today's bucket floor raises a lane: the note leaves the lower reader's positions
    config = root / "config.toml"
    floors = ('[privacy]\nbucket_floors = { work_confidential = "private", personal = '
              '"private", offsec_tradecraft = "local_only", infra_ops = "private", '
              'general_dev = "cloud" }\n')
    config.write_text(config_text(_meta(root)["store"]) + floors, encoding="utf-8")
    pages = _walk(root, limit=1)
    results = _results(pages)
    assert not {"warehouse", "journal"} & set(_slugs(results))
    assert [p.get("next_offset") for p in pages[:-1]] == list(range(1, len(results)))
    assert _browse(root, "--bucket", "infra_ops")["results"] == []
    lifted = {_note(r).slug: r["privacy_lane"]
              for r in _results(_walk(root, limit=25, lane="private"))}
    assert lifted["warehouse"] == lifted["journal"] == "private"
    # a retired bucket can no longer be named, and its notes need a private reader
    config.write_text(config_text(_meta(root)["store"]) + '[privacy]\nbuckets = '
                      '["general_dev", "personal", "work_confidential"]\n', encoding="utf-8")
    code, payload = cli.raw("search", "--browse", "--project", key, "--bucket", "infra_ops")
    assert code == 2 and payload["error"]["details"]["buckets"] == [
        "general_dev", "personal", "work_confidential"]
    assert not {"warehouse", "journal"} & set(_slugs(_results(_walk(root, limit=25))))


def test_a_note_without_a_recorded_bucket_is_listed_but_never_guessed(
    env: Path, tmp_path: Path
) -> None:
    root = copy(env, tmp_path / "env")
    (importer,) = [r for r in _results(_walk(root, limit=25)) if _note(r).slug == "importer"]
    board = root / "state" / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(board)) as db:  # an older note: no bucket stored
        db.execute("UPDATE artifacts SET bucket = NULL WHERE artifact_id = ?", (importer["id"],))
        db.commit()
    listed = {_note(r).slug: r for r in _results(_walk(root, limit=25))}
    assert listed["importer"]["bucket"] is None and listed["importer"]["id"] == importer["id"]
    general = set(_slugs(_results(_walk(root, "--bucket", "general_dev", limit=25))))
    assert "importer" not in general and "rounding" in general
    counts = _browse(root, "--limit", "0")
    assert counts["unlabeled"] == 1 and counts["total"] == len(_visible(root))
    assert {"kind": "knowledge_doc", "bucket": None, "count": 1} in counts["groups"]
    assert sum(counts["buckets"].values()) == counts["total"] - 1


def test_a_position_past_the_end_or_a_missing_projection_explains_itself(
    env: Path, tmp_path: Path
) -> None:
    root = copy(env, tmp_path / "env")
    beyond = len(_visible(root)) + 5
    past = _browse(root, "--offset", str(beyond))
    assert past["results"] == [] and "next_offset" not in past
    assert any(f"at or after position {beyond}" in h for h in past["hints"])
    for name in ("projection.sqlite", "projection.sqlite-wal", "projection.sqlite-shm"):
        (root / "state" / name).unlink(missing_ok=True)
    gone = _browse(root, "--limit", "5")
    assert gone["results"] == [] and "next_offset" not in gone
    assert any("projection" in h for h in gone["hints"])
    assert _browse(root, "--limit", "0")["total"] == 0


def _tamper(root: Path, slug: str) -> None:
    """Alter the local copy of one note, consistently enough to pass a naive check."""
    if _meta(root)["store"] == "markdown_vault":
        index_path = root / "state" / "vault" / ".aitopsy" / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in index["entries"].values():
            note = root / "state" / "vault" / entry["path"]
            if f"src/{slug}.py" in note.read_text(encoding="utf-8"):
                note.write_text(note.read_text(encoding="utf-8").replace("src/", "lib/"),
                                encoding="utf-8")
                entry["file_hash"] = hashlib.sha256(note.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index), encoding="utf-8")
        return
    from aitopsy.sinks.registry import doc_body, document_hash

    path = root / "state" / "sinks" / "knowledge.sqlite"
    with contextlib.closing(sqlite3.connect(path)) as kb:
        for key, raw in kb.execute("SELECT delivery_key, document_json FROM documents").fetchall():
            document = json.loads(raw)
            if f"src/{slug}.py" not in doc_body(document):
                continue
            document["body"] = doc_body(document).replace("src/", "lib/")
            kb.execute("UPDATE documents SET body = ?, document_json = ?, content_hash = ? "
                       "WHERE delivery_key = ?", (document["body"], json.dumps(document),
                                                  document_hash(document), key))
        kb.commit()


def test_altered_copies_are_skipped_and_the_rest_stays_complete(env: Path,
                                                               tmp_path: Path) -> None:
    root = copy(env, tmp_path / "env")
    _tamper(root, "rounding")
    pages = _walk(root, limit=3)
    results = _results(pages)
    assert sorted(_slugs(results)) == sorted(_visible(root) - {"rounding"})
    assert "lib/rounding" not in json.dumps(pages)
    reason = "edited" if _meta(root)["store"] == "markdown_vault" else "outdated"
    assert any(f"skipped on this page: 1 {reason}" in h for p in pages for h in p["hints"])
    assert _browse(root, "--limit", "0")["total"] == len(_visible(root)) - 1


def test_a_verification_budget_stops_early_and_continues_exactly(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.mcp import knowledge

    root = copy(env, tmp_path / "env")
    for slug in ("digest", "render", "calendar"):
        _tamper(root, slug)
    monkeypatch.setattr(knowledge, "MAX_VERIFY", 0)
    pages = _walk(root, limit=2)
    results = _results(pages)
    slugs = _slugs(results)
    assert len(slugs) == len(set(slugs))
    assert set(slugs) == _visible(root) - {"digest", "render", "calendar"}
    stopped = [p for p in pages if p.get("truncated") == ["verify"]]
    assert stopped and all(len(p["results"]) < 2 and p.get("next_offset") for p in stopped)
    assert any("verification budget" in h for p in stopped for h in p["hints"])


@pytest.mark.parametrize("store", STORES)
def test_pending_versions_and_replaced_notes_wait_for_sync(tmp_path: Path, store: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text(config_text(store), encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    workspace = tmp_path / "alpha"
    old = Note("knowledge_doc", "general_dev", "importer",
               "The invoice importer in src/importer.py uses a timeout of 75 seconds.")
    new = Note("knowledge_doc", "general_dev", "importer",
               "The invoice importer in src/importer.py uses a timeout of 90 seconds.")
    other = Note("workflow", "infra_ops", "warehouse", NOTES[2].text)
    ingest_notes(cli, tmp_path, "one", (old, other), 1, workspace)
    key = project_key_for_path(str(workspace))

    def listed() -> list[str]:
        out = cli("search", "--browse", "--project", key, "--limit", "25")
        return [r["snippet"] for r in out["results"]]

    assert any("75 seconds" in s for s in listed())
    ingest_notes(cli, tmp_path, "two", (new,), 3, workspace, sync=False)
    pending = listed()
    assert not any("seconds" in s for s in pending)  # replaced, and the new one awaits sync
    assert any("src/warehouse.py" in s for s in pending)
    assert cli("search", "--browse", "--project", key, "--limit", "0")["total"] == 1
    assert cli("sync")["ok"]
    synced = listed()
    assert any("90 seconds" in s for s in synced) and not any("75 seconds" in s for s in synced)


def test_missing_empty_and_older_boards_fail_closed_read_only(tmp_path: Path) -> None:
    from aitopsy.board.connection import connect
    from aitopsy.board.migrate import load_migrations, migrate

    config = tmp_path / "config.toml"
    config.write_text(config_text("sqlite"), encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    code, payload = cli.raw("search", "--browse", "--project", "alpha-0000aaaa")
    assert code == 2 and "no evidence" in payload["error"]["message"]
    assert not (tmp_path / "state" / "blackboard.sqlite").exists()  # nothing was created
    with contextlib.closing(connect(tmp_path / "state" / "blackboard.sqlite")) as db:
        migrate(db)
    before = fingerprint(tmp_path)
    empty = cli("search", "--browse", "--project", "alpha-0000aaaa")
    assert empty["results"] == [] and "next_offset" not in empty
    assert cli("search", "--browse", "--project", "alpha-0000aaaa", "--limit", "0")["total"] == 0
    assert fingerprint(tmp_path) == before
    # a board at schema 009 with a delivered-looking note but no current receipt: nothing
    old = tmp_path / "old"
    import loss_board_fixtures as lb

    lb.seed(old, {"one": lb.Case("Keep the cache warm in src/cache.py before tests.",
                                 [("human_typed", "text",
                                   "Keep the cache warm in src/cache.py before tests."),
                                  ("assistant", "text", "Noted.")], cite=0)})
    old_cli = Cli(old / "state", config)
    before = lb.files(old)
    out = old_cli("search", "--browse", "--project", lb.PROJECT)
    assert out["results"] == []
    assert old_cli("search", "--browse", "--project", lb.PROJECT, "--limit", "0")["total"] == 0
    assert lb.files(old) == before
    with contextlib.closing(sqlite3.connect(
            (old / "state" / "blackboard.sqlite").resolve().as_uri() + "?mode=ro",
            uri=True)) as db:
        assert db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 9
    assert len(load_migrations()) > 9


def test_unauthorized_readers_and_incompatible_arguments_are_refused(env: Path,
                                                                    tmp_path: Path) -> None:
    key = _meta(env)["key"]
    cli = _cli(env)
    refused = (
        ("--browse", "--project", key, "--kind", "preference"),
        ("--browse", "--project", key, "--kind", "unknown"),
        ("--browse", "--project", key, "--bucket", "not_configured"),
        ("invoice", "--browse", "--project", key),
        ("--browse", "--list-projects"),
        ("--browse",),
        ("invoice", "--project", key, "--kind", "rule"),
        ("--list-projects", "--bucket", "infra_ops"),
        ("--with-evidence",),
        ("--list-projects", "--with-evidence", "--project", key),
        ("--list-projects", "--with-evidence", "invoice"),
        ("--browse", "--project", key, "--limit", "26"),
        ("--browse", "--project", key, "--limit", "0", "--offset", "3"),
        ("--browse", "--project", key, "--offset", "-1"),
        ("--browse", "--project", "*"),
        ("--browse", "--project", "__unknown__"),
    )
    for argv in refused:
        code, payload = cli.raw("search", *argv)
        assert code == 2 and payload["error"]["code"] == "usage_error", argv
    code, _ = cli.raw("search", "--browse", "--project", key, "--max-lane", "cloud")
    assert code == 6  # cloud output needs [privacy].allow_cloud_egress, as over MCP
    checkout = tmp_path / "beta"
    checkout.mkdir()
    subprocess.run(["git", "-C", str(checkout), "init", "-q"], check=True, capture_output=True)
    code, payload = cli.raw("search", "--browse", "--project", key, "--workspace", str(checkout))
    assert code == 2 and "does not match" in payload["error"]["message"]
    elsewhere = cli("search", "--browse", "--workspace", str(checkout))  # bound, but empty
    assert elsewhere["results"] == [] and elsewhere["project_key"] != key
    restricted = tmp_path / "restricted.toml"
    restricted.write_text((env / "config.toml").read_text(encoding="utf-8")
                          + f'[privacy]\nrestricted_terms = ["{key.split("-")[0]}"]\n',
                          encoding="utf-8")
    code, payload = Cli(env / "state", restricted).raw("search", "--browse", "--project", key)
    assert code == 2 and "restricted" in payload["error"]["message"]
    # the regular query keeps its own rules: --limit 0 there still means the default page
    plain = cli("search", "invoice importer", "--project", key, "--limit", "0")
    assert plain["results"] and "total" not in plain and "kinds" not in plain
    code, _ = cli.raw("search", "invoice", "--project", key, "--limit", "26")
    assert code == 2
