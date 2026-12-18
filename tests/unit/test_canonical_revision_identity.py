"""``federate-specs`` revision identity against a destination that replays reused keys.

Many document APIs answer a reused idempotency key from a cache without touching the
document. A writer that reuses a key for earlier content (A -> B -> A) is then handed a
superseded version. These tests use a generic in-memory destination with exactly that
behaviour (no connector, no network) and a synthetic Git repository.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.migrate import open_board
from aitopsy.config import config_from_mapping
from aitopsy.errors import SinkError
from aitopsy.federation import engine, federate, load_manifest
from aitopsy.paths import resolve_paths

SHADES = ("teal", "violet")


class ReplayingDestination:
    """Publishes one version per new key; a reused key gets its cached answer back."""

    def __init__(self) -> None:
        self.live: dict[str, tuple[str, str]] = {}  # document id -> (version, text)
        self.answers: dict[str, dict[str, Any]] = {}
        self.keys: list[str] = []
        self.published = 0
        self.lose_next = False

    def upsert_canonical(self, *, source_key: str, title: str, content_text: str,
                         metadata: dict[str, Any], idempotency_key: str,
                         version_tag: str) -> dict[str, Any]:
        self.keys.append(idempotency_key)
        if idempotency_key in self.answers:
            return dict(self.answers[idempotency_key])  # the document is not touched
        self.published += 1
        version = f"v{self.published}"
        self.live[source_key] = (version, content_text)
        self.answers[idempotency_key] = {"document_id": source_key, "version_id": version}
        if self.lose_next:
            self.lose_next = False
            raise SinkError("answer lost after the write")
        return dict(self.answers[idempotency_key])

    def purge_document(self, doc_id: str) -> bool:
        return self.live.pop(doc_id, None) is not None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.test",
         "-c", "commit.gpgSign=false", *args],
        check=True, capture_output=True, text=True).stdout.strip()


class _Catalog:
    def __init__(self, tmp_path: Path, monkeypatch: Any,
                 files: tuple[str, ...] = ("GUIDE.md",)) -> None:
        self.tmp, self.root = tmp_path, tmp_path / "projects"
        self.repo = self.root / "catalog"
        self.repo.mkdir(parents=True)
        _git(self.repo, "init", "-q")
        self.commits: dict[str, str] = {}
        for shade in SHADES:
            for rel in files:
                (self.repo / rel).write_text(
                    f"# {rel[:-3].title()}\n\nThe approved accent color is {shade}.\n",
                    encoding="utf-8")
            _git(self.repo, "add", "-A")
            _git(self.repo, "commit", "-qm", shade)
            self.commits[shade] = _git(self.repo, "rev-parse", "HEAD")
        self.paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "c.toml",
                                   env={})
        self.conn = open_board(self.paths.board_path)
        self.config = config_from_mapping({
            "privacy": {"buckets": ["engineering"]},
            "sink": {"routes": [{"route_id": "notes", "kind": "sqlite",
                                 "destination": str(tmp_path / "kb.sqlite"),
                                 "lanes": ["local_only"], "buckets": ["engineering"],
                                 "options": {"space": "engineering"}}]}})
        self.dest = ReplayingDestination()
        monkeypatch.setattr(engine, "canonical_sink", lambda _sink: self.dest)

    def run(self, shade: str, files: tuple[str, ...] = ("GUIDE.md",),
            **kwargs: Any) -> dict[str, Any]:
        _git(self.repo, "checkout", "-q", "--detach", self.commits[shade])
        manifest = self.tmp / "federation.toml"
        manifest.write_text(
            f"[federation]\nprojects_root = {json.dumps(str(self.root))}\n"
            f'[[federation.sources]]\nrepo = "catalog"\npaths = {json.dumps(list(files))}\n'
            'bucket = "engineering"\nlane = "local_only"\n', encoding="utf-8")
        return federate(self.conn, self.paths, self.config,
                        load_manifest(manifest, buckets=("engineering",)), **kwargs)

    def row(self, doc_key: str = "catalog/GUIDE.md") -> Any:
        return self.conn.execute("SELECT * FROM canonical_docs WHERE doc_key = ?",
                                 (doc_key,)).fetchone()

    def live(self, doc_key: str = "catalog/GUIDE.md") -> tuple[str, str]:
        version, text = self.dest.live[f"aitopsy/canonical/{doc_key}:g0"]
        return version, next(s for s in SHADES if s in text)


def _status(out: dict[str, Any], doc_key: str = "catalog/GUIDE.md") -> str:
    return next(d["status"] for d in out["documents"] if d["doc_key"] == doc_key)


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: Any) -> Any:
    cat = _Catalog(tmp_path, monkeypatch)
    yield cat
    cat.conn.close()


def test_returning_to_an_earlier_revision_publishes_it_again(catalog: Any) -> None:
    statuses = []
    for shade in ("teal", "violet", "teal", "violet", "teal", "teal"):
        statuses.append(_status(catalog.run(shade)))
        version, live = catalog.live()
        row = catalog.row()
        assert live == shade and row["remote_version_id"] == version
        assert row["status"] == "SYNCED" and row["git_commit"] == catalog.commits[shade]
    assert statuses == ["created", "updated", "updated", "updated", "updated", "unchanged"]
    assert len(set(catalog.dest.keys)) == len(catalog.dest.keys) == catalog.dest.published == 5


def test_first_write_and_ordinary_retry_keep_their_keys(catalog: Any) -> None:
    catalog.run("teal")
    row = catalog.row()
    legacy = hashlib.sha256(f"{row['source_key']}:{row['payload_hash']}".encode()).hexdigest()
    assert catalog.dest.keys == [legacy]
    assert engine.revision_key(row["source_key"], row["payload_hash"], None) == legacy
    assert engine.revision_key(row["source_key"], row["payload_hash"], "v1") != legacy
    assert _status(catalog.run("teal")) == "unchanged" and catalog.dest.keys == [legacy]


def test_an_interrupted_update_is_never_reported_unchanged(catalog: Any) -> None:
    catalog.run("teal")
    catalog.dest.lose_next = True  # violet is published, the answer is lost
    out = catalog.run("violet")
    assert _status(out) == "failed" and not out["ok"] and catalog.live()[1] == "violet"
    assert catalog.row()["status"] == "PENDING"
    assert _status(catalog.run("teal")) == "updated"  # recorded payload is teal, yet...
    version, live = catalog.live()
    assert live == "teal" and catalog.row()["remote_version_id"] == version


def test_retrying_an_interrupted_update_reuses_its_key(catalog: Any) -> None:
    catalog.run("teal")
    catalog.dest.lose_next = True
    assert _status(catalog.run("violet")) == "failed"
    assert _status(catalog.run("violet")) == "updated"
    assert catalog.dest.keys[-1] == catalog.dest.keys[-2] and catalog.dest.published == 2
    version, live = catalog.live()
    assert live == "violet" and catalog.row()["remote_version_id"] == version
    assert _status(catalog.run("violet")) == "unchanged"


def test_purge_missing_withdraws_an_interrupted_copy(tmp_path: Path, monkeypatch: Any) -> None:
    both = ("GUIDE.md", "NOTES.md")
    cat = _Catalog(tmp_path, monkeypatch, both)
    try:
        assert cat.run("teal", both)["ok"]
        cat.dest.lose_next = True
        cat.run("violet", ("NOTES.md",))
        assert cat.row("catalog/NOTES.md")["status"] == "PENDING"
        out = cat.run("violet", ("GUIDE.md",), purge_missing=True)
        assert out["ok"] and [p["doc_key"] for p in out["purged"]] == ["catalog/NOTES.md"]
        assert cat.row("catalog/NOTES.md")["status"] == "PURGED"
        assert set(cat.dest.live) == {"aitopsy/canonical/catalog/GUIDE.md:g0"}
    finally:
        cat.conn.close()
