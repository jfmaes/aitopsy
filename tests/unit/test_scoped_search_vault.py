"""Board-proven Markdown search at scale: discovery, bounded verification, paging, integrity.

A real CLI run delivers a set of synthetic notes to the default Markdown vault. Tests read
it in place (read-only cases) or in a private copy (tampering cases): the last note is
as findable as the first, every match can be paged through deterministically, reported
bounds instead of silent truncation, an edited note or frontmatter never passes as
synced truth even under a rewritten index, a lost index keeps unedited notes usable, a
withdrawal hides the copy before and after sync, a lost source withholds the answer and
a query reads only the notes it verifies.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pull_session_fixtures import Cli, finish, write_session

from aitopsy.commands.mcp_cmd import serve_stdio
from aitopsy.config import load_config
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths

NAMES = ("harbor", "lantern", "meadow", "quarry", "saffron", "thicket", "upland", "vesper",
         "willow", "yarrow", "zinnia", "orchard")


def fact(name: str) -> str:
    return f"Keep the {name} lookup table in src/{name}_table.py for the nightly reports."


@pytest.fixture(scope="module")
def vault_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("vault-env")
    config = root / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    cli = Cli(root / "state", config)
    workspace = root / "alpha"
    for n, name in enumerate(NAMES, 1):
        write_session(root / "home", n, workspace, fact(name), "I will keep that table.")
    plan = cli("plan-run", "--root", str(root / "home"))["plan_id"]
    assert finish(cli, plan, root / "work")["status"] == "COMPLETED"
    assert cli("verify", "--run", plan, "--level", "all")["ok"]
    assert cli("sync")["ok"]
    (root / "project.key").write_text(project_key_for_path(str(workspace)), encoding="utf-8")
    return root


def _copy(env: Path, tmp_path: Path) -> Path:
    target = tmp_path / "env"
    shutil.copytree(env, target)
    return target


def _cli(root: Path) -> Cli:
    return Cli(root / "state", root / "config.toml")


def _key(root: Path) -> str:
    """The compartment recorded at ingest (a copied environment keeps the original key)."""
    return (root / "project.key").read_text(encoding="utf-8")


def _search(root: Path, query: str, *extra: str) -> dict[str, Any]:
    return _cli(root)("search", query, "--project", _key(root), *extra)


def _kb(out: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in out["results"] if r["source"] == "kb"]


def _mcp(root: Path, calls: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    frames = [{"jsonrpc": "2.0", "id": 0, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "test", "version": "1"}}}]
    frames += [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": name, "arguments": args}}
               for i, (name, args) in enumerate(calls, 1)]
    stdin = io.BytesIO(b"".join(json.dumps(f).encode() + b"\n" for f in frames))
    stdout = io.BytesIO()
    ctx = SimpleNamespace(paths=resolve_paths(root / "state", root / "config.toml"),
                          config=load_config(root / "config.toml"), json=True)
    args = SimpleNamespace(project=_key(root), max_lane="local_only", workspace=None)
    assert serve_stdio(args, ctx, stdin=stdin, stdout=stdout, stderr=io.StringIO()) == 0
    return [json.loads(line)["result"]["structuredContent"]
            for line in stdout.getvalue().splitlines()[1:]]


def _page(root: Path, query: str, limit: int, offset: int) -> dict[str, Any]:
    return _search(root, query, "--limit", str(limit), "--offset", str(offset))


def _index(root: Path) -> tuple[Path, dict[str, Any]]:
    path = root / "state" / "vault" / ".aitopsy" / "index.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _note(root: Path, name: str) -> tuple[str, Path]:
    _path, index = _index(root)
    for key, entry in index["entries"].items():
        note = root / "state" / "vault" / entry["path"]
        if f"src/{name}_table.py" in note.read_text(encoding="utf-8"):
            return key, note
    raise AssertionError(name)


def _rewrite_index(root: Path, key: str, note: Path) -> None:
    """What an editor (or an index rebuild) does: the index agrees with the edited note."""
    path, index = _index(root)
    index["entries"][key]["file_hash"] = hashlib.sha256(note.read_bytes()).hexdigest()
    path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fingerprint(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in (".sqlite", ".md", ".json")
            and not p.relative_to(root).as_posix().startswith(("home", "work"))}


def test_every_note_is_searchable_and_reads_stay_bounded(
    vault_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.mcp import knowledge

    before = _fingerprint(vault_env)
    reads: list[str] = []
    real = knowledge.read_note
    monkeypatch.setattr(knowledge, "read_note",
                        lambda root, rel: reads.append(rel) or real(root, rel))
    for name in (NAMES[0], NAMES[-1]):
        reads.clear()
        out = _search(vault_env, name)
        kb = _kb(out)
        assert kb and kb[0]["kind"] == "knowledge_doc" and f"src/{name}_table.py" in \
            kb[0]["snippet"]
        assert kb[0]["authority"] == "human_verified" and kb[0]["snippet"].startswith(
            "[human_verified] ")
        assert len(reads) <= 1  # only the note being verified is opened
        via_mcp = _mcp(vault_env, [("aitopsy_search_local", {"query": name, "limit": 10})])
        assert via_mcp[0]["results"] == out["results"]
    assert "query" not in out  # a query is never echoed back
    assert _fingerprint(vault_env) == before  # queries never write


def test_paging_surfaces_every_match_once_in_both_readers(vault_env: Path) -> None:
    seen: list[str] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        page = _page(vault_env, "lookup table", 5, offset)
        via_mcp = _mcp(vault_env, [("aitopsy_search_local",
                                    {"query": "lookup table", "limit": 5, "offset": offset})])
        assert via_mcp[0]["results"] == page["results"]
        assert via_mcp[0].get("next_offset") == page.get("next_offset")
        seen += [r["id"] for r in page["results"] if r["source"] == "kb"]
        offset = page.get("next_offset")
        pages += 1
        assert pages < 20
    assert len(seen) == len(set(seen)) == len(NAMES)
    again = [r["id"] for r in _page(vault_env, "lookup table", 5, 5)["results"]]
    assert again == [r["id"] for r in _page(vault_env, "lookup table", 5, 5)["results"]]


def test_readers_accept_offsets_over_the_entire_ranked_window(vault_env: Path) -> None:
    from aitopsy.mcp.knowledge import MAX_RANKED, MAX_SCAN

    # Even a small project must accept the position returned by a deep page.
    # A query may include both ranked answers and the trailing raw matches.
    for offset in (275, MAX_RANKED + MAX_SCAN - 1):
        page = _page(vault_env, "lookup table", 25, offset)
        peer, = _mcp(vault_env, [("aitopsy_search_local",
                                 {"query": "lookup table", "limit": 25, "offset": offset})])
        assert page["results"] == peer["results"] == []
        assert page.get("next_offset") is None


def test_resource_bounds_are_reported_not_silent(
    vault_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.mcp import knowledge

    monkeypatch.setattr(knowledge, "MAX_RANKED", 3)
    ranked = _search(vault_env, "lookup")
    assert ranked["truncated"] == ["ranked"] and len(_kb(ranked)) <= 3
    assert any(h.startswith("truncated: more documents matched") for h in ranked["hints"])
    monkeypatch.setattr(knowledge, "MAX_ELIGIBLE", 2)
    examined = _search(vault_env, "lookup")
    assert "eligible" in examined["truncated"]


def test_rewritten_index_never_launders_an_edited_note(vault_env: Path, tmp_path: Path) -> None:
    root = _copy(vault_env, tmp_path)
    key, note = _note(root, "harbor")
    note.write_text(note.read_text(encoding="utf-8").replace("nightly", "weekly"),
                    encoding="utf-8")
    _rewrite_index(root, key, note)
    out = _search(root, "harbor")
    assert not _kb(out) and "weekly" not in json.dumps(out)
    assert any("edited" in h for h in out["hints"])
    via_mcp = _mcp(root, [("aitopsy_search_local", {"query": "harbor"})])[0]
    assert not [r for r in via_mcp["results"] if r["source"] == "kb"]
    # a frontmatter-only edit, also agreed by the index
    key2, note2 = _note(root, "lantern")
    text = note2.read_text(encoding="utf-8")
    note2.write_text(text.replace('kind: "knowledge_doc"', 'kind: "canonical_doc"'),
                     encoding="utf-8")
    _rewrite_index(root, key2, note2)
    assert not _kb(_search(root, "lantern"))
    # another delivered note copied into place under the index's blessing
    key3, note3 = _note(root, "meadow")
    _key4, note4 = _note(root, "quarry")
    note3.write_bytes(note4.read_bytes())
    _rewrite_index(root, key3, note3)
    assert not _kb(_search(root, "meadow"))
    assert _kb(_search(root, "quarry"))  # the genuine copy stays servable


def test_lost_index_keeps_unedited_notes_usable(vault_env: Path, tmp_path: Path) -> None:
    root = _copy(vault_env, tmp_path)
    _key, edited = _note(root, "saffron")
    path, _index_data = _index(root)
    path.unlink()
    edited.write_text(edited.read_text(encoding="utf-8").replace("nightly", "hourly"),
                      encoding="utf-8")
    kept = _search(root, "thicket")
    assert _kb(kept) and any("vault index is missing" in h for h in kept["hints"])
    assert not _kb(_search(root, "saffron"))
    _rebuild_with_unrelated_note(root)
    before = _fingerprint(root)
    assert _kb(_search(root, "thicket")) == _kb(kept)
    assert not _kb(_search(root, "saffron"))
    verified, withheld = _mcp(root, [("aitopsy_search_local", {"query": name})
                                      for name in ("thicket", "saffron")])
    assert _kb(verified) == _kb(kept)
    assert not _kb(withheld)
    assert _fingerprint(root) == before


def _rebuild_with_unrelated_note(root: Path) -> None:
    """A later write registers existing files with no original file hash."""
    from aitopsy.sinks.markdown_vault import MarkdownVaultSink

    sink = MarkdownVaultSink(root / "state" / "vault")
    sink.upsert(hashlib.sha256(b"fixture-unrelated").hexdigest(), {
        "artifact_id": "unrelated", "kind": "knowledge_doc", "title": "Another report",
        "body": "Store the preview in src/report.py.", "project_key": "reports",
        "version": 1, "lane": "local_only", "bucket": "general_dev",
    })
    _, index = _index(root)
    assert any(e.get("proof") == "observed" for e in index["entries"].values())


def test_unknown_files_and_paths_are_never_served(
    vault_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aitopsy.mcp import knowledge

    root = _copy(vault_env, tmp_path)
    key, note = _note(root, "upland")
    rogue = note.with_name("rogue.md")  # not authored by the application
    rogue.write_text(note.read_text(encoding="utf-8").replace(
        "nightly reports.", "nightly reports. Also zephyrine."), encoding="utf-8")
    outside = root / "state" / "outside.md"
    outside.write_text(note.read_text(encoding="utf-8").replace("nightly", "OUTSIDE_MARKER"),
                       encoding="utf-8")
    path, index = _index(root)
    index["entries"][key]["path"] = "../outside.md"
    path.write_text(json.dumps(index), encoding="utf-8")
    reads: list[str] = []
    real = knowledge.read_note
    monkeypatch.setattr(knowledge, "read_note",
                        lambda base, rel: reads.append(rel) or real(base, rel))
    assert _search(root, "zephyrine")["count"] == 0
    out = _search(root, "upland")
    assert "OUTSIDE_MARKER" not in json.dumps(out) and "zephyrine" not in json.dumps(out)
    assert "../outside.md" not in reads and not any("rogue" in r for r in reads)
    assert _kb(out)  # the genuine note at the board-derived path still proves the answer
    assert real(root / "state" / "vault", "../outside.md") is None


def test_withdrawal_hides_the_copy_before_and_after_sync(vault_env: Path,
                                                         tmp_path: Path) -> None:
    root = _copy(vault_env, tmp_path)
    cli = _cli(root)
    (hit,) = _kb(_search(root, "vesper"))
    cli("suppress", "--ids", hit["id"], "--reason", "OPERATOR_RETRACT")
    assert not _kb(_search(root, "vesper"))
    assert "vesper_table" not in json.dumps(_mcp(root, [("aitopsy_search_local",
                                                         {"query": "vesper"})]))
    cli("sync")
    assert not _kb(_search(root, "vesper"))
    assert _kb(_search(root, "willow"))  # unrelated knowledge stays


def test_lost_source_withholds_the_answer(vault_env: Path, tmp_path: Path) -> None:
    root = _copy(vault_env, tmp_path)
    (hit,) = _kb(_search(root, "yarrow"))
    conv = hit["span_ref"].rsplit(":", 1)[0]
    proj = sqlite3.connect(root / "state" / "projection.sqlite")
    proj.execute("DELETE FROM projection_turns WHERE conv_id = ?", (conv,))
    proj.commit()
    # the live source is gone: the run's verified frozen copy still proves the answer,
    # and the raw turn itself is no longer offered
    out = _search(root, "yarrow")
    assert _kb(out) and not [r for r in out["results"] if r["source"] == "projection"]
    proj.execute("DELETE FROM projection_evidence_turns WHERE pin_hash IN (SELECT pin_hash "
                 "FROM projection_evidence_versions WHERE conv_id = ?)", (conv,))
    proj.commit()
    proj.close()
    assert not _kb(_search(root, "yarrow"))  # no source at all: withheld
    assert _kb(_search(root, "zinnia"))


def test_sqlite_copy_must_match_the_board(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'
                      f'[sink]\nkind = "sqlite"\ndestination = '
                      f'{json.dumps(str(tmp_path / "kb.sqlite"))}\n', encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    workspace = tmp_path / "alpha"
    for n, name in enumerate(("orchard", "harbor"), 1):
        write_session(tmp_path / "home", n, workspace, fact(name), "Noted.")
    plan = cli("plan-run", "--root", str(tmp_path / "home"))["plan_id"]
    assert finish(cli, plan, tmp_path / "work")["status"] == "COMPLETED"
    assert cli("sync")["ok"]
    key = project_key_for_path(str(workspace))
    (hit,) = [r for r in cli("search", "orchard", "--project", key)["results"]
              if r["source"] == "kb"]
    assert hit["authority"] == "human_verified"
    kb = sqlite3.connect(tmp_path / "kb.sqlite")
    row = kb.execute("SELECT delivery_key, document_json FROM documents WHERE artifact_id = ?",
                     (hit["id"],)).fetchone()
    from aitopsy.sinks.registry import doc_body, document_hash

    document = json.loads(row[1])
    document["body"] = doc_body(document).replace("nightly", "weekly")
    kb.execute("UPDATE documents SET body = ?, document_json = ?, content_hash = ? "
               "WHERE delivery_key = ?", (document["body"], json.dumps(document),
                                          document_hash(document), row[0]))
    kb.commit()
    kb.close()
    out = cli("search", "orchard", "--project", key)
    assert not [r for r in out["results"] if r["source"] == "kb"]
    assert "weekly" not in json.dumps(out)
    assert [r for r in cli("search", "harbor", "--project", key)["results"]
            if r["source"] == "kb"]


GUIDE = ("# Current timeout guidance\n\nThe database pool timeout in src/cache.py is 75 seconds "
         "for staging requests.\n")
THEME = "/* Alpha theme */\n:root { --accent: #e69252; --background: #10293d; }\n"


def _git(repo: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.test", "-c", "commit.gpgSign=false", *args],
                   check=True, capture_output=True)


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_canonical_vault_copy_is_proven_against_its_committed_source(
    tmp_path: Path, line_break: str,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n',
                      encoding="utf-8")
    cli = Cli(tmp_path / "state", config)
    repo = tmp_path / "projects" / "alpha"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "GUIDE.md").write_text(GUIDE, encoding="utf-8", newline="\n")
    (repo / "theme.css").write_text(THEME, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture")
    manifest = tmp_path / "federation.toml"
    manifest.write_text(
        f"[federation]\nprojects_root = {json.dumps(str(repo.parent))}\n"
        '[[federation.sources]]\nrepo = "alpha"\npaths = ["GUIDE.md", "theme.css"]\n'
        'bucket = "general_dev"\n', encoding="utf-8")
    assert cli("federate-specs", "--manifest", str(manifest))["counts"] == {"created": 2}
    key = project_key_for_path(str(repo))

    def canonical(query: str) -> list[dict[str, Any]]:
        out = cli("search", query, "--project", key)
        return [r for r in out["results"] if r["source"] == "canonical"]

    (guide,) = canonical("pool timeout")
    assert "75 seconds" in guide["snippet"] and guide["snippet"].startswith("[canonical_doc] ")
    assert cli("show", guide["citation"]["ref"])["verified"]
    assert [r["citation"]["path"] for r in canonical("accent")] == ["theme.css"]
    # an edited canonical note, even with an index that agrees, is withheld
    _path, index = _index(tmp_path)
    for entry_key, entry in index["entries"].items():
        note = tmp_path / "state" / "vault" / entry["path"]
        if "75 seconds" in note.read_text(encoding="utf-8"):
            note.write_text(note.read_text(encoding="utf-8").replace("75 seconds", "15 seconds"),
                            encoding="utf-8", newline=line_break)
            _rewrite_index(tmp_path, entry_key, note)
    edited = cli("search", "pool timeout", "--project", key)
    assert not [r for r in edited["results"] if r["source"] == "canonical"]
    assert "15 seconds" not in json.dumps(edited)
    assert any("canonical_unverified" in h for h in edited["hints"])
    _path.unlink()
    _rebuild_with_unrelated_note(tmp_path)
    assert not canonical("pool timeout")
    assert [r["citation"]["path"] for r in canonical("accent")] == ["theme.css"]
    # without its committed source the remaining canonical copy is no longer provable
    (repo / ".git").rename(tmp_path / "offline-source")
    assert not canonical("accent")
