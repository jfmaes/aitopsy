"""``aitopsy adapter init NAME --dir DIR``: scaffold a stdlib-only adapter package.

Creates the exclusive child ``DIR/NAME`` (refusing a pre-existing path, a symlink,
or any escape: ``NAME`` must match ``[a-z][a-z0-9_]{0,47}``) holding a working
ABI v1 source adapter + fixture-transport sink, a sample fixture, and a ``unittest``
suite. On any error every file and directory *this call* created is removed again;
nothing that existed before is touched.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from aitopsy.errors import UsageError

NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,47}")

_PYPROJECT_HEAD = '''[project]
name = "aitopsy-{name}"
version = "0.1.0"
description = "aitopsy ABI v1 adapter ({name})"
requires-python = ">=3.11"
dependencies = []

'''
_PYPROJECT_SRC = '''[project.entry-points."aitopsy.sources.v1"]
{name} = "{name}.adapter:Adapter"

'''
_PYPROJECT_SNK = '''[project.entry-points."aitopsy.sinks.v1"]
{name} = "{name}.adapter:build_sink"

'''
_PYPROJECT_TAIL = '''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
'''

_INIT = '''"""aitopsy adapter package ``{name}``."""

from {name}.adapter import Adapter, FixtureSink, build_sink

__all__ = ["Adapter", "FixtureSink", "build_sink"]
'''

_ADAPTER = '''"""ABI v1 adapter ``{name}``: JSON chat files in, an in-memory fixture sink out.

Each ``*.json`` file below a discovered root holds
``{{"id": str, "messages": [{{"role": str, "text": str, "ts": str | None}}]}}``.
The kernel snapshots the store first; this adapter only ever reads closed snapshots.
Remember: the kernel caps every record at the ``[sources.max_trust]`` tier configured
for this entry point, and ignores any trust/project/workspace/link assertions.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from aitopsy.domain.backend import (
    LookupMatch, ReceiptStatus, SinkCapabilities, SinkReceipt, VerifyResult,
)
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sinks.registry import document_hash
from aitopsy.sources._base import BaseAdapter, make_record

_ROLES = {{"user": AuthorKind.HUMAN_TYPED, "assistant": AuthorKind.ASSISTANT,
          "tool": AuthorKind.TOOL_RESULT, "system": AuthorKind.SYSTEM}}


class Adapter(BaseAdapter):
    descriptor = SourceDescriptor("{name}", "{name} (scaffold)", "cli", 1, ("*.json",))
    freeze_patterns = ("*.json",)

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterator[Path]:
        for root in roots.all_roots():
            store = Path(root) / ".{name}"
            if store.is_dir() and not store.is_symlink():
                yield store

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs, bad = [], []
        for rel, path in self.files(snapshot):
            try:
                native = str(json.loads(path.read_text(encoding="utf-8"))["id"])
            except (OSError, ValueError, KeyError, TypeError):
                bad.append(rel)
                continue
            refs.append(self.ref(snapshot, native, rel))
        return refs, bad

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        for rel, path in self.files(snapshot):
            if rel != ref.locator:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for seq, msg in enumerate(data.get("messages") or []):
                role = str(msg.get("role") or "user")
                yield make_record(
                    seq=seq, locator=f"{{rel}}#/messages/{{seq}}", role=role,
                    author=_ROLES.get(role, AuthorKind.SYSTEM), text=str(msg.get("text") or ""),
                    ts=msg.get("ts"),
                )


class FixtureSink:
    """In-memory KnowledgeSink (fixture transport: no network, no files)."""

    capabilities = SinkCapabilities(readback=True)
    requires_network = False

    def __init__(self, sink_id: str = "{name}") -> None:
        self.sink_id = sink_id
        self.docs: dict[str, dict[str, Any]] = {{}}

    def _receipt(self, key: str, status: ReceiptStatus, chash: str | None) -> SinkReceipt:
        return SinkReceipt(self.sink_id, key, status, remote_id=key[:16], content_hash=chash)

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        self.docs[delivery_key] = dict(document)
        return self._receipt(delivery_key, ReceiptStatus.COMMITTED, document_hash(document))

    def retract(self, delivery_key: str) -> SinkReceipt:
        self.docs.pop(delivery_key, None)
        return self._receipt(delivery_key, ReceiptStatus.RETRACTED, None)

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        doc = self.docs.get(delivery_key)
        if doc is None:
            return None
        return LookupMatch(delivery_key, delivery_key[:16], document_hash(doc))

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        missing = tuple(k for k in delivery_keys if k not in self.docs)
        return VerifyResult(self.sink_id, ok=not missing, checked=len(delivery_keys),
                            missing=missing)


def build_sink(sink_config: Any = None, paths: Any = None) -> FixtureSink:
    return FixtureSink()
'''

_FIXTURE = '''{{
  "id": "{name}-sample-1",
  "messages": [
    {{"role": "user", "text": "Please add a retry to the fetch helper", "ts": null}},
    {{"role": "assistant", "text": "Added a retry with three attempts", "ts": null}}
  ]
}}
'''

_TEST = '''"""Stdlib ``unittest`` suite for the ``{name}`` adapter (run: python -m unittest)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from {name}.adapter import Adapter, build_sink  # noqa: E402

from aitopsy.domain.source import DiscoveryRoots, SnapshotSpec  # noqa: E402
from aitopsy.snapshot import take_snapshot  # noqa: E402


class AdapterTest(unittest.TestCase):
    def test_reads_fixture_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "home" / ".{name}"
            store.mkdir(parents=True)
            shutil.copy(HERE / "fixtures" / "sample.json", store / "sample.json")
            adapter = Adapter()
            (cand,) = list(adapter.discover(DiscoveryRoots(home=str(Path(tmp) / "home"))))
            snap = take_snapshot(adapter.snapshot_spec(cand, str(Path(tmp) / "snaps")),
                                 patterns=adapter.freeze_patterns)
            (ref,) = adapter.manifest(snap).chats
            records = list(adapter.read_chat(snap, ref))
            self.assertEqual([r["seq"] for r in records], [0, 1])
            self.assertEqual(records[0]["author"], "human_typed")
            self.assertIsInstance(SnapshotSpec, type)

    def test_sink_round_trip(self) -> None:
        sink = build_sink()
        key = "a" * 64
        doc = {{"title": "t", "body": json.dumps({{"x": 1}})}}
        sink.upsert(key, doc)
        self.assertIsNotNone(sink.lookup(key))
        self.assertTrue(sink.verify([key]).ok)
        sink.retract(key)
        self.assertIsNone(sink.lookup(key))


if __name__ == "__main__":
    unittest.main()
'''


def _files(name: str, *, kind: str | None = None) -> list[tuple[str, str]]:
    eps = ""
    if kind in (None, "source"):
        eps += _PYPROJECT_SRC.format(name=name)
    if kind in (None, "sink"):
        eps += _PYPROJECT_SNK.format(name=name)
    pyproject = _PYPROJECT_HEAD.format(name=name) + eps + _PYPROJECT_TAIL
    return [
        ("pyproject.toml", pyproject),
        (f"src/{name}/__init__.py", _INIT.format(name=name)),
        (f"src/{name}/adapter.py", _ADAPTER.format(name=name)),
        ("tests/fixtures/sample.json", _FIXTURE.format(name=name)),
        ("tests/test_adapter.py", _TEST.format(name=name)),
    ]


def init_adapter(
    name: str, directory: str | Path, *, kind: str | None = None
) -> dict[str, Any]:
    """Scaffold ``directory/name``; rolls back only what this call created on error."""
    if kind is not None and kind not in ("source", "sink"):
        raise UsageError("--kind must be 'source' or 'sink'")
    if not isinstance(name, str) or NAME_RE.fullmatch(name) is None:
        raise UsageError("adapter name must match [a-z][a-z0-9_]{0,47}")
    parent = Path(directory).expanduser()
    if not parent.is_dir() or parent.is_symlink():
        raise UsageError("--dir must be an existing, non-symlink directory")
    parent = parent.resolve()
    root = parent / name
    if root.resolve().parent != parent:
        raise UsageError("adapter path escapes --dir")
    try:
        os.mkdir(root, 0o755)  # exclusive: fails on any existing file, dir, or symlink
    except FileExistsError as exc:
        raise UsageError("target already exists; choose another name or --dir") from exc
    files = _files(name, kind=kind)
    created: list[Path] = [root]
    try:
        for rel, text in files:
            path = root / rel
            for part in reversed(path.relative_to(root).parents[:-1]):
                folder = root / part
                if not folder.exists():
                    os.mkdir(folder, 0o755)
                    created.append(folder)
            with open(path, "x", encoding="utf-8", newline="\n") as handle:
                created.append(path)
                handle.write(text)
    except BaseException:
        for path in reversed(created):
            if path.is_dir() and not path.is_symlink():
                path.rmdir()
            else:
                path.unlink(missing_ok=True)
        raise
    return {
        "id": name, "name": name, "directory": root.name, "path": str(root),
        **({"kind": kind} if kind else {}),
        "files": sorted(rel for rel, _ in files),
    }


__all__ = ["NAME_RE", "init_adapter"]
