"""``federate-specs``: gate-before-read, committed blobs, rendering, airlock, routing, sync."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from aitopsy.errors import ConfigError
from aitopsy.federation import load_manifest
from aitopsy.federation.render import css_tokens, parse_registry, stamp_sections, svg_summary
from aitopsy.federation.sources import collect
from aitopsy.policy.restricted import RestrictedMatcher

SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" width="10" height="10">'
       '<title>Site mark</title><defs><linearGradient id="g"><stop offset="0" '
       'stop-color="#347ABC"/></linearGradient></defs>'
       '<path fill="#000" d="M 1.5 2.5 L 3.25 4.75 Z"/></svg>')
EVIL_SVG = ('<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY x "boom">]>'
            '<svg xmlns="http://www.w3.org/2000/svg">&x;</svg>')
REGISTRY = """# Project registry
<!-- maintainer notes -->
Portfolio of active work.

## (top-level)

### site — /x/site
- **PURPOSE:** public product site, checked out at /home/someuser/projects/site
- **STATUS:** active

### old-tool — /x/old-tool
- **PURPOSE:** retired helper
- **STATUS:** archived

### vault — /x/vault
- **CONFIDENTIALITY:** RESTRICTED — internal only

## ClientCo

### clientco-portal — /x/clientco-portal
- **PURPOSE:** confidential delivery

## TOOLS

### scanner — /x/scanner
- **PURPOSE:** scans repos for audits
- **CONSUMES:** findings from the ClientCo engagement
"""


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo(root: Path, name: str, files: dict[str, str]) -> Path:
    repo = root / name
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "config", "user.email", "dev@example.test")
    _git(repo, "config", "user.name", "dev")
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _manifest(path: Path, projects: Path, readme: dict[str, Any] | None = None,
              logo: bool = True) -> Path:
    readme = readme or {"bucket": "engineering"}
    lane = f'lane = "{readme["lane"]}"\n' if readme.get("lane") else ""
    logo_src = '"brand/logo.svg", ' if logo else ""
    path.write_text(f"""
[federation]
projects_root = "{projects.as_posix()}"
registry = ".registry/REGISTRY.md"
restricted_terms = ["clientco"]

[[federation.sources]]
repo = "site"
paths = ["README.md"]
bucket = "{readme["bucket"]}"
{lane}aliases = ["Site Brand Kit", "readme", "x", "clientco portal"]

[[federation.sources]]
repo = "site"
paths = ["brand/tokens.css", {logo_src}"brand/evil.svg", "docs/drafts/*.md"]
exclude = ["docs/drafts/**"]
bucket = "engineering"

[[federation.sources]]
repo = "site"
paths = ["docs/terms.md"]
bucket = "personal"
lane = "private"

[[federation.sources]]
file = ".registry/REGISTRY.md"
parser = "registry"
bucket = "engineering"
bucket_by_group = {{ "TOOLS" = "research" }}

[[federation.sources]]
discover = ["*/docs/BRIEF.md"]
""", encoding="utf-8")
    return path


def _statuses(out: dict[str, Any]) -> dict[str, str]:
    return {d["doc_key"]: d["status"] for d in out["documents"]}


def test_render_helpers_are_strict() -> None:
    with pytest.raises(ValueError):
        svg_summary(EVIL_SVG.encode())
    info = svg_summary(SVG.encode())
    assert info["viewBox"] == "0 0 10 10" and info["colors"]["#347abc"] == 1
    assert info["gradients"][0]["stops"][0]["color"] == "#347abc"
    assert "1.5" not in json.dumps(info)  # never a raw path coordinate
    rows = css_tokens(":root {\n  --red: #334455; /* x */\n}\n.dark { --ink: #111; }")
    assert rows == [(":root", "--red", "#334455"), (".dark", "--ink", "#111")]
    header = "[Provenance: source_type=canonical_doc | repo=r | path=p | commit=none | date=x]"
    out = stamp_sections("intro\n## A\ntext [Provenance: fake]\n```\n## not a heading\n```\n",
                         header, "Doc")
    assert out.count(header) == 2 and "(Provenance: fake]" in out
    reg = parse_registry(REGISTRY, RestrictedMatcher.with_terms(["clientco"]))
    assert [c.name for c in reg.cards] == ["site", "old-tool", "scanner"]  # vault RESTRICTED
    assert reg.stripped_lines == 1 and "ClientCo" not in json.dumps([c.lines for c in reg.cards])


def test_manifest_validation_is_strict(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('[federation]\n[[federation.sources]]\nrepo = "x"\npaths = ["a"]\n'
                   'bucket = "nope"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_manifest(bad, buckets=("engineering",))
    bad.write_text('[federation]\n[[federation.sources]]\nrepo = "x"\nfile = "y"\n',
                   encoding="utf-8")
    with pytest.raises(ConfigError):
        load_manifest(bad)


def test_discovery_never_enumerates_a_restricted_checkout(tmp_path: Path, monkeypatch) -> None:
    from aitopsy.federation.manifest import Manifest
    from aitopsy.federation.sources import Gate, pruned_glob

    root = tmp_path / "projects"
    for name in ("good", "clientco-portal"):
        (root / name / "docs").mkdir(parents=True)
        (root / name / "docs" / "BRIEF.md").write_text("# x\n", encoding="utf-8")
    listed: list[str] = []
    real_iterdir = Path.iterdir

    def spy(self: Path):  # type: ignore[no-untyped-def]
        listed.append(self.name)
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", spy)
    gate = Gate(Manifest(path=tmp_path / "m.toml", projects_root=root),
                RestrictedMatcher.with_terms(["clientco"]))
    skipped: list[Path] = []
    found = list(pruned_glob(root, "*/docs/BRIEF.md", gate, skipped.append))
    assert [p.parent.parent.name for p in found] == ["good"]
    assert [p.name for p in skipped] == ["clientco-portal"]
    assert "clientco-portal" not in listed  # never listed, never descended into


def _wt_manifest(path: Path, projects: Path, body: str) -> Path:
    path.write_text(f'[federation]\nprojects_root = "{projects.as_posix()}"\n'
                    f'restricted_terms = ["clientco"]\n{body}', encoding="utf-8")
    return path


@pytest.mark.parametrize("source", [
    'repo = "site"\npaths = ["docs/*.md"]',
    'repo = "site"\npaths = ["README.md", "docs/BRIEF?.md"]',
    'repo = "site"\npaths = ["docs/[ab].md"]',
    'repo = "site"\npaths = ["../outside.md"]',
    'repo = "site"\npaths = ["/etc/hosts"]',
    'file = "~/projects/*.md"',
    'discover = ["*/docs/BRIEF.md"]',
])
def test_allow_worktree_rejects_wildcards_and_escapes(tmp_path: Path, source: str) -> None:
    man = _wt_manifest(tmp_path / "m.toml", tmp_path,
                       f"[[federation.sources]]\n{source}\nallow_worktree = true\n")
    with pytest.raises(ConfigError, match="allow_worktree"):
        load_manifest(man)


def test_allow_worktree_flag_is_strict_and_opt_in(tmp_path: Path) -> None:
    man = _wt_manifest(tmp_path / "m.toml", tmp_path, '[[federation.sources]]\nrepo = "site"\n'
                       'paths = ["README.md"]\nallow_worktree = "yes"\n')
    with pytest.raises(ConfigError, match="true or false"):
        load_manifest(man)
    man = _wt_manifest(tmp_path / "m.toml", tmp_path, '[[federation.sources]]\nrepo = "site"\n'
                       'paths = ["README.md", "./docs/BRIEF.md"]\nallow_worktree = true\n'
                       '[[federation.sources]]\nrepo = "site"\npaths = ["docs/*.md"]\n')
    first, second = load_manifest(man).sources
    assert first.allow_worktree is True and second.allow_worktree is False


@pytest.mark.usefixtures("require_symlinks")
def test_allow_worktree_reads_untracked_and_modified_exact_files(tmp_path: Path,
                                                                  monkeypatch) -> None:
    projects = tmp_path / "projects"
    site = _repo(projects, "site", {"README.md": "# Site\n\nCommitted.\n",
                                    "docs/OLD.md": "# Old\n\nUnchanged.\n"})
    (site / "README.md").write_text("# Site\n\nEdited on disk.\n", encoding="utf-8", newline="\n")
    (site / "docs" / "BRIEF.md").write_text(
        "# Brief\n\nNew and untracked.\n", encoding="utf-8", newline="\n"
    )
    (site / "AGENTS.md").write_text("# Agents\n", encoding="utf-8", newline="\n")
    (site / "CLAUDE.md").symlink_to("AGENTS.md")  # an untracked symlink is refused
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# Outside the checkout\n", encoding="utf-8", newline="\n")
    (site / "docs" / "LINK.md").symlink_to(outside / "secret.md")
    (site / "ext").symlink_to(outside)  # a symlinked directory must not escape the checkout
    (site / "clientco").mkdir()
    (site / "clientco" / "notes.md").write_text("# Never read\n", encoding="utf-8", newline="\n")
    strict = _repo(projects, "strict", {"README.md": "# Strict\n\nCommitted.\n"})
    (strict / "README.md").write_text("# Strict\n\nDRAFT\n", encoding="utf-8", newline="\n")
    (strict / "docs").mkdir()
    (strict / "docs" / "BRIEF.md").write_text("# Untracked\n", encoding="utf-8", newline="\n")
    manifest = load_manifest(_wt_manifest(tmp_path / "m.toml", projects, """
[[federation.sources]]
repo = "site"
paths = ["README.md", "docs/BRIEF.md", "docs/OLD.md", "CLAUDE.md", "docs/LINK.md",
         "ext/secret.md", "docs/MISSING.md", "clientco/notes.md"]
allow_worktree = true

[[federation.sources]]
repo = "strict"
paths = ["README.md", "docs/BRIEF.md"]
"""))
    opened: list[str] = []
    real_open = os.open

    def spy(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    got = collect(manifest, RestrictedMatcher.with_terms(["clientco"]))
    docs = {d.doc_key: d for d in got.docs}
    skipped = {s["subject"]: s["reason"] for s in got.skipped}

    readme = docs["site/README.md"]  # modified on disk -> the working-tree copy
    assert readme.content == b"# Site\n\nEdited on disk.\n"
    assert readme.origin == "file" and readme.git_commit is None and readme.date
    brief = docs["site/docs/BRIEF.md"]  # untracked -> read from disk
    assert brief.origin == "file" and b"New and untracked." in brief.content
    old = docs["site/docs/OLD.md"]  # identical to HEAD -> stays the committed blob
    assert old.origin == "git" and old.git_commit
    assert skipped["site/CLAUDE.md"] == "symlink"
    assert skipped["site/docs/LINK.md"] == "symlink"
    assert skipped["site/ext/secret.md"] == "outside_checkout"
    assert skipped["site/docs/MISSING.md"] == "missing"
    assert list(skipped.values()).count("restricted_path") == 1
    assert not any("clientco" in path or "outside" in path for path in opened)
    # without allow_worktree the committed-HEAD-only contract is unchanged
    assert docs["strict/README.md"].content == b"# Strict\n\nCommitted.\n"
    assert docs["strict/README.md"].origin == "git"
    assert skipped["strict/docs/BRIEF.md"] == "missing"  # untracked: not even listed
    assert set(docs) == {"site/README.md", "site/docs/BRIEF.md", "site/docs/OLD.md",
                         "strict/README.md"}


def test_file_source_inside_a_restricted_checkout_is_never_read(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    portal = _repo(projects, "portal", {"NOTES.md": "# Notes\n"})
    _git(portal, "remote", "add", "origin", "git@git.example.test:clientco/portal.git")
    (portal / "NOTES.md").write_text("# Edited\n", encoding="utf-8")
    man = _wt_manifest(tmp_path / "m.toml", projects,
                       '[[federation.sources]]\nfile = "portal/NOTES.md"\n')
    got = collect(load_manifest(man), RestrictedMatcher.with_terms(["clientco"]))
    assert got.docs == [] and [s["reason"] for s in got.skipped] == ["restricted_remote"]


def test_inactive_projects_ignores_negated_status_phrases() -> None:
    from aitopsy.federation.manifest import SourceSpec
    from aitopsy.federation.render import Registry, RegistryCard, inactive_projects

    reg = Registry(
        intro=[],
        cards=[
            RegistryCard("active-lib", "GROUP-A", "/tmp/active-lib",
                         fields={"STATUS": "dormant - still consumed, so not archived"}),
            RegistryCard("old-app", "GROUP-A", "/tmp/old-app",
                         fields={"STATUS": "ARCHIVED 2026-07"}),
        ],
    )
    assert inactive_projects(reg, SourceSpec(0).skip_registry_status) == {"old-app"}


@pytest.mark.parametrize("kind", ["markdown_vault", "sqlite"])
def test_local_canonical_lifecycle(tmp_path: Path, kind: str) -> None:
    from aitopsy.board.migrate import open_board
    from aitopsy.config import config_from_mapping
    from aitopsy.federation import federate
    from aitopsy.paths import resolve_paths

    repo = _repo(tmp_path, "sample", {"README.md": "# Real docs\n", "old.md": "Old guide."})
    path = tmp_path / "manifest.toml"
    destination = tmp_path / ("notes" if kind == "markdown_vault" else "kb.sqlite")
    cfg = config_from_mapping({"sink": {"routes": [
        {"route_id": "notes", "kind": kind, "destination": str(destination),
         "lanes": ["local_only"], "buckets": ["general_dev"]}]}})
    paths = resolve_paths(state_dir=tmp_path / "state")
    db = open_board(paths.board_path)

    def publish(names, **kwargs):
        path.write_text(f'[federation]\nprojects_root={json.dumps(tmp_path.as_posix())}\n'
                        '[[federation.sources]]\nrepo="sample"\nbucket="general_dev"\n'
                        f'paths={json.dumps(names)}\naliases=["sample docs"]\n', encoding="utf-8")
        return federate(db, paths, cfg, load_manifest(path), **kwargs)

    try:
        docs = ["README.md", "old.md"]
        assert set(_statuses(publish(docs, dry_run=True)).values()) == {"would_upsert"}
        assert not destination.exists()
        assert set(_statuses(publish(docs)).values()) == {"created"}
        assert set(_statuses(publish(docs)).values()) == {"unchanged"}
        (repo / "README.md").write_text("# Updated docs\n", encoding="utf-8", newline="\n")
        _git(repo, "commit", "-qam", "update")
        assert _statuses(publish(docs))["sample/README.md"] == "updated"
        prune = publish(["README.md"], purge_missing=True)
        assert prune["purged"] == [
            {"doc_key": "sample/old.md", "space": "notes", "status": "purged"}
        ]
        if kind == "markdown_vault":
            doc, = destination.rglob("*.md")
            contents = doc.read_text(encoding="utf-8")
            assert 'source_type: "canonical_doc"' in contents and "Updated docs" in contents
            assert "sample docs" in contents
        else:
            from aitopsy.sinks.sqlite_kb import SqliteKbSink
            sink = SqliteKbSink(destination, readonly=True)
            try:
                assert len(sink.search("Updated")) == 1
                assert not sink.search("Old guide")
            finally:
                sink.close()
    finally:
        db.close()


@pytest.mark.usefixtures("require_symlinks")
def test_explicit_file_and_registry_use_the_same_gate(tmp_path):
    from aitopsy.federation.sources import Gate, registry_content

    top = _repo(tmp_path, "portal", {"notes.md": "committed"})
    notes = tmp_path / "notes"
    notes.mkdir()
    link = notes / "registry.md"
    link.symlink_to(top / "notes.md")
    (top / "notes.md").write_text("only on disk", encoding="utf-8")
    manifest = load_manifest(_wt_manifest(tmp_path / "m.toml", tmp_path, """
registry = "notes/registry.md"
[[federation.sources]]
file = "notes/registry.md"
"""))
    matcher = RestrictedMatcher.with_terms(["clientco"])
    got = collect(manifest, matcher)
    assert not got.docs and got.skipped[0]["reason"] == "symlink"
    with pytest.raises(ValueError):
        registry_content(manifest, Gate(manifest, matcher))
    _git(top, "remote", "add", "origin", "https://git.example.test/clientco/portal.git")
    link.unlink()
    link.parent.joinpath("alias").symlink_to(top, target_is_directory=True)
    spec = load_manifest(_wt_manifest(tmp_path / "m2.toml", tmp_path, """
[[federation.sources]]
file = "notes/alias/notes.md"
"""))
    got = collect(spec, matcher)
    assert not got.docs and got.skipped[0]["reason"].startswith("restricted")


def test_render_and_source_errors_never_purge_previous_documents(tmp_path):
    from aitopsy.board.migrate import open_board
    from aitopsy.config import config_from_mapping
    from aitopsy.federation import federate
    from aitopsy.paths import resolve_paths

    repo = _repo(tmp_path, "site", {"README.md": "# Hello", "logo.svg": SVG})
    cfg = config_from_mapping({"sink": {"routes": [{
        "route_id": "test", "kind": "markdown_vault",
        "destination": str(tmp_path / "vault"), "buckets": ["general_dev"]}]}})
    paths = resolve_paths(state_dir=tmp_path / "state")
    db = open_board(paths.board_path)
    try:
        man = load_manifest(_wt_manifest(tmp_path / "m.toml", tmp_path, """
[[federation.sources]]
repo = "site"
paths = ["README.md", "logo.svg"]
bucket = "general_dev"
"""))
        assert federate(db, paths, cfg, man)["ok"]
        (repo / "logo.svg").write_text("<svg><unclosed>", encoding="utf-8")
        _git(repo, "commit", "-qam", "broken")
        report = federate(db, paths, cfg, man, purge_missing=True)
        assert not report["ok"] and report["render_errors"] and report["purge_held"]
        assert not report["purged"]
        _git(repo, "rm", "-q", "logo.svg")
        _git(repo, "commit", "-qm", "missing")
        report = federate(db, paths, cfg, man, purge_missing=True)
        assert not report["ok"] and report["purge_held"] and not report["purged"]
        rows = db.execute("SELECT COUNT(*) FROM canonical_docs WHERE status='SYNCED'")
        assert rows.fetchone()[0] == 2
    finally:
        db.close()
