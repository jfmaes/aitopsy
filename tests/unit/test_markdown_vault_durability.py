"""Markdown vault writes that never lose a user's note or an acknowledged delivery.

Synthetic vaults only. Each scenario checks the user's bytes first, then the receipt:

* ownership is positive or nothing: an edited note, an edited ``*.incoming.md`` sidecar,
  foreign content at a regenerated filename, links and paths that would leave the vault
  are never overwritten or deleted;
* a lost index re-registers the notes as unproven: they are adopted only when
  byte-identical, and a withdrawal never confirms absence while one is live;
* an IO failure while writing the replacement, removing the previous note or folding the
  index keeps the unedited original, and a restart recovers every journaled change;
* abrupt exits (real ``os._exit`` in a child process) inside a batch or between the
  journal and the note lose no acknowledgment;
* six concurrent clients lose no committed receipt; reads never create files or wait;
* ``batch_save()`` folds the index once per sync and a failed fold reaches the caller.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import aitopsy.sinks.markdown_vault as vault_module
from aitopsy.board import outbox
from aitopsy.board.objects import ObjectStore
from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import ReceiptStatus
from aitopsy.errors import SinkError
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import delivery
from aitopsy.sinks import vault_index
from aitopsy.sinks.markdown_vault import MarkdownVaultSink, render_markdown
from aitopsy.sinks.registry import delivery_key_for, document_hash
from aitopsy.sinks.sync_engine import sync_outbox

COMMITTED, REJECTED, RETRACTED = (ReceiptStatus.COMMITTED, ReceiptStatus.REJECTED,
                                  ReceiptStatus.RETRACTED)

HELPERS = '''
import contextlib, hashlib, json, os, sys
from aitopsy.sinks.markdown_vault import MarkdownVaultSink

def key(i):
    return hashlib.sha256(f"synthetic delivery {i}".encode()).hexdigest()

def doc(i, **change):
    return {"artifact_id": f"ar_{i}", "kind": "knowledge_doc", "title": f"Cache runbook {i}",
            "body": f"Run `make warm-{i}` in src/cache_{i}.py before deploys.",
            "project_key": "synthetic", "version": 1, "lane": "local_only",
            "bucket": "general_dev", **change}
'''


def key(i: int) -> str:  # the same synthetic keys and documents as HELPERS (child processes)
    return hashlib.sha256(f"synthetic delivery {i}".encode()).hexdigest()


def doc(i: int, **change: Any) -> dict[str, Any]:
    return {"artifact_id": f"ar_{i}", "kind": "knowledge_doc", "title": f"Cache runbook {i}",
            "body": f"Run `make warm-{i}` in src/cache_{i}.py before deploys.",
            "project_key": "synthetic", "version": 1, "lane": "local_only",
            "bucket": "general_dev", **change}


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink()}


def entries(root: Path) -> dict[str, dict[str, Any]]:
    return json.loads((root / ".aitopsy" / "index.json").read_text(encoding="utf-8"))["entries"]


def restart(root: Path) -> MarkdownVaultSink:
    """A sink as another process sees the vault (no shared in-memory snapshot)."""
    vault_index._STORES.clear()
    return MarkdownVaultSink(root)


def child(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-B", "-c", HELPERS + script, *args], cwd=cwd,
                          capture_output=True, text=True, timeout=180, check=False)


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:  # e.g. Windows without the privilege
        pytest.skip(f"symbolic links unavailable: {exc}")


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    return tmp_path / "vault"


# -- contract ----------------------------------------------------------------------------------
def test_index_contract_and_note_layout_are_unchanged(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    first = sink.upsert(key(1), doc(1))
    assert first.status is COMMITTED
    assert first.remote_id == f"knowledge-doc/cache-runbook-1-{key(1)[:10]}.md"
    note = (root / str(first.remote_id)).read_bytes()
    assert note == render_markdown(key(1), doc(1), str(first.content_hash)).encode()
    raw = (root / ".aitopsy" / "index.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert raw == json.dumps(data, indent=2, sort_keys=True) + "\n"  # same layout as before
    assert data["version"] == 1 and data["entries"][key(1)] == {
        "artifact_id": "ar_1", "content_hash": first.content_hash,
        "file_hash": hashlib.sha256(note).hexdigest(), "path": first.remote_id}
    assert sorted(files(root)) == [".aitopsy/index.journal", ".aitopsy/index.json",
                                   ".aitopsy/index.lock", first.remote_id]
    assert (root / ".aitopsy" / "index.journal").read_bytes().count(b"\n") == 1  # folded
    again = sink.upsert(key(1), doc(1))
    assert again.status is COMMITTED and again.detail.get("unchanged") is True
    assert sink.verify([key(1)]).ok and sink.lookup(key(1)).content_hash == first.content_hash
    gone = sink.retract(key(1))
    assert gone.status is RETRACTED and not (root / str(first.remote_id)).exists()
    assert sink.verify([key(1)]).missing == (key(1),) and entries(root) == {}
    absent = sink.retract(key(80))  # unknown key, intact index: verifiably absent
    assert absent.status is RETRACTED and absent.detail["absent"] is True


def test_reads_never_create_files_or_wait_for_a_writer(root: Path) -> None:
    reader = MarkdownVaultSink(root)
    assert reader.lookup(key(1)) is None and reader.verify([key(1)]).missing == (key(1),)
    assert not root.exists()
    MarkdownVaultSink(root).upsert(key(1), doc(1))
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    lock = vault_index._FileLock(root / ".aitopsy" / "index.lock", 5.0)
    with lock:  # another client is mid-write: readers neither wait nor fail
        fresh = restart(root)
        assert fresh.lookup(key(1)) is not None and fresh.verify([key(1)]).ok
        assert fresh.hydrate_index(key(2), f"knowledge-doc/x-{key(2)[:10]}.md") is True
        assert fresh.hydrate_index(key(1), "knowledge-doc/elsewhere.md") is False
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    assert after == before


def test_a_busy_vault_reports_a_retryable_error(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    sink.upsert(key(1), doc(1))
    other = restart(root)
    other._store.lock_timeout = 0.2
    with vault_index._FileLock(root / ".aitopsy" / "index.lock", 5.0), \
            pytest.raises(SinkError, match="busy"):
        other.upsert(key(2), doc(2))
    assert other.upsert(key(2), doc(2)).status is COMMITTED


# -- ownership ---------------------------------------------------------------------------------
def test_lost_index_keeps_edits_and_adopts_only_identical_notes(root: Path,
                                                                tmp_path: Path) -> None:
    sink = MarkdownVaultSink(root)
    edited, unchanged, stale = (root / str(sink.upsert(key(i), doc(i)).remote_id)
                                for i in (1, 2, 3))
    edited.write_text(edited.read_text(encoding="utf-8") + "\nMY RUNBOOK NOTES\n",
                      encoding="utf-8")
    stale_bytes = stale.read_bytes()
    (root / ".aitopsy" / "index.json").rename(tmp_path / "aside.json")
    fresh = restart(root)
    conflict = fresh.upsert(key(1), doc(1, version=2, body="A newer answer."))
    assert conflict.status is REJECTED and conflict.detail["reason"] == "ownership_unproven"
    assert "MY RUNBOOK NOTES" in edited.read_text(encoding="utf-8")
    assert "A newer answer." in (root / conflict.detail["incoming"]).read_text(encoding="utf-8")
    found = entries(root)  # every generated note is registered again, as unproven
    assert {k: (e["proof"], e["file_hash"]) for k, e in found.items()} == {
        key(i): ("observed", None) for i in (1, 2, 3)}
    same = fresh.upsert(key(2), doc(2))  # a direct, unmodified repeat proves ownership
    assert same.status is COMMITTED and same.detail["adopted"] is True
    assert fresh.verify([key(2)]).ok and "proof" not in entries(root)[key(2)]
    assert unchanged.read_bytes() == render_markdown(key(2), doc(2),
                                                      document_hash(doc(2))).encode()
    blocked = fresh.upsert(key(3), doc(3, version=2, body="Changed."))
    assert blocked.status is REJECTED and stale.read_bytes() == stale_bytes
    assert not fresh.verify([key(3)]).ok  # unproven copies never verify as this sink's


def test_lost_index_never_confirms_a_live_note_absent(root: Path, tmp_path: Path) -> None:
    sink = MarkdownVaultSink(root)
    rel = str(sink.upsert(key(1), doc(1)).remote_id)
    (root / ".aitopsy" / "index.json").rename(tmp_path / "aside.json")
    fresh = restart(root)
    with pytest.raises(SinkError) as err:
        fresh.retract(key(1))
    assert err.value.details == {"reason": "ownership_unproven", "paths": [rel]}
    assert (root / rel).exists() and fresh.verify([key(1)]).mismatched == (key(1),)
    assert restart(root).verify([key(1)]).mismatched == (key(1),)  # persisted, not rescanned
    assert fresh.retract(key(9)).detail["absent"] is True  # never delivered: absent
    (root / rel).unlink()  # the operator resolves it by hand
    assert fresh.retract(key(1)).status is RETRACTED
    assert fresh.verify([key(1)]).missing == (key(1),)


def test_lost_index_recovery_scan_is_bounded(root: Path, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    sink = MarkdownVaultSink(root)
    for i in range(5):
        sink.upsert(key(i), doc(i))
    (root / ".aitopsy" / "index.json").rename(tmp_path / "aside.json")
    before = files(root)
    monkeypatch.setattr(vault_index, "MAX_SCAN_ENTRIES", 3)
    with pytest.raises(SinkError, match="too large"):
        restart(root).upsert(key(9), doc(9))
    assert files(root) == before


def test_regenerated_filename_never_overwrites_existing_content(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    first = sink.upsert(key(1), doc(1))
    original = root / str(first.remote_id)
    body = original.read_bytes()
    renamed = doc(1, title="Cache runbook renamed", version=2)
    target = root / "knowledge-doc" / f"cache-runbook-renamed-{key(1)[:10]}.md"
    target.write_text("MY OWN PAGE\n", encoding="utf-8")
    refused = sink.upsert(key(1), renamed)
    assert refused.status is REJECTED and refused.detail == {
        "reason": "path_conflict", "conflict": target.relative_to(root).as_posix()}
    assert target.read_text(encoding="utf-8") == "MY OWN PAGE\n"
    assert original.read_bytes() == body and sink.verify([key(1)]).ok
    target.unlink()
    moved = sink.upsert(key(1), renamed)
    assert moved.status is COMMITTED and moved.detail["replaced"] == first.remote_id
    assert not original.exists() and target.exists() and sink.verify([key(1)]).ok
    assert "orphans" not in entries(root)[key(1)]


def test_edited_sidecars_are_kept_and_resolution_is_adopted(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    note = root / str(sink.upsert(key(1), doc(1)).remote_id)
    note.write_text(note.read_text(encoding="utf-8") + "\nmine\n", encoding="utf-8")
    first = sink.upsert(key(1), doc(1, version=2, body="Second answer."))
    assert first.status is REJECTED and first.detail["reason"] == "user_edit_conflict"
    side = root / first.detail["incoming"]
    side.write_text("my merge in progress\n", encoding="utf-8")
    kept = restart(root).upsert(key(1), doc(1, version=3, body="Third answer."))
    assert kept.status is REJECTED and kept.detail["incoming_kept_user_edit"] is True
    assert side.read_text(encoding="utf-8") == "my merge in progress\n"
    assert "mine" in note.read_text(encoding="utf-8")
    side.unlink()
    assert "Third" in (root / restart(root).upsert(key(1), doc(
        1, version=3, body="Third answer.")).detail["incoming"]).read_text(encoding="utf-8")
    newest = restart(root).upsert(key(1), doc(1, version=4, body="Fourth answer."))
    assert "Fourth" in side.read_text(encoding="utf-8")  # its own unedited sidecar: refreshed
    assert "incoming_kept_user_edit" not in newest.detail
    note.write_bytes(side.read_bytes())  # the user accepts the incoming version
    done = restart(root).upsert(key(1), doc(1, version=4, body="Fourth answer."))
    assert done.status is COMMITTED and done.detail["adopted"] is True
    assert not side.exists() and restart(root).verify([key(1)]).ok


def test_edited_notes_are_kept_on_withdrawal(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    note = root / str(sink.upsert(key(1), doc(1)).remote_id)
    note.write_text("rewritten by hand\n", encoding="utf-8")
    side = root / sink.upsert(key(1), doc(1, version=2)).detail["incoming"]
    gone = sink.retract(key(1))
    assert gone.status is RETRACTED and gone.detail["kept_user_edit"] is True
    assert note.read_text(encoding="utf-8") == "rewritten by hand\n"
    assert not side.exists()  # the unedited sidecar was this sink's: withdrawn with it
    assert sink.verify([key(1)]).missing == (key(1),)


def test_links_and_paths_outside_the_vault_are_never_touched(root: Path,
                                                             tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.md").write_text("OUTSIDE\n", encoding="utf-8")
    sink = MarkdownVaultSink(root)
    sink.upsert(key(1), doc(1))
    data = json.loads((root / ".aitopsy" / "index.json").read_text(encoding="utf-8"))
    data["entries"][key(1)]["path"] = "../outside/keep.md"  # a tampered index
    (root / ".aitopsy" / "index.json").write_text(json.dumps(data), encoding="utf-8")
    fresh = restart(root)
    with pytest.raises(SinkError):
        fresh.retract(key(1))
    tampered = fresh.upsert(key(1), doc(1, version=2))
    assert tampered.status is REJECTED and tampered.detail["foreign"] is True
    assert fresh.lookup(key(1)) is None and fresh.verify([key(1)]).mismatched == (key(1),)
    symlink_or_skip(root / "skill", outside, directory=True)
    linked = fresh.upsert(key(2), doc(2, kind="skill"))
    assert linked.status is REJECTED and linked.detail["reason"] == "path_conflict"
    note = root / str(fresh.upsert(key(3), doc(3)).remote_id)
    note.unlink()
    symlink_or_skip(note, outside / "keep.md")
    assert fresh.upsert(key(3), doc(3, version=2)).status is REJECTED
    assert fresh.lookup(key(3)) is None
    gone = fresh.retract(key(3))
    assert gone.detail["kept_user_edit"] is True and note.is_symlink()
    assert sorted(os.listdir(outside)) == ["keep.md"]
    assert (outside / "keep.md").read_text(encoding="utf-8") == "OUTSIDE\n"
    elsewhere = outside / "meta"
    elsewhere.mkdir()
    (tmp_path / "linked").mkdir()
    symlink_or_skip(tmp_path / "linked" / ".aitopsy", elsewhere, directory=True)
    linked_meta = MarkdownVaultSink(tmp_path / "linked")
    for op in (lambda: linked_meta.upsert(key(4), doc(4)), lambda: linked_meta.lookup(key(4))):
        with pytest.raises(SinkError, match=r"linked \.aitopsy"):
            op()
    assert os.listdir(elsewhere) == []


def test_a_receipt_hint_blocks_a_false_absence(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    first = sink.upsert(key(1), doc(1))
    data = json.loads((root / ".aitopsy" / "index.json").read_text(encoding="utf-8"))
    del data["entries"][key(1)]  # an index that lost one entry (restored from a backup)
    (root / ".aitopsy" / "index.json").write_text(json.dumps(data), encoding="utf-8")
    fresh = restart(root)
    assert fresh.hydrate_index(key(1), first.remote_id, first.content_hash) is True
    with pytest.raises(SinkError, match="cannot be confirmed"):
        fresh.retract(key(1))
    assert (root / str(first.remote_id)).exists()
    assert fresh.hydrate_index(key(2), f"knowledge-doc/gone-{key(2)[:10]}.md") is True
    assert fresh.retract(key(2)).detail["absent"] is True  # the receipted note is gone
    assert fresh.hydrate_index(key(3), "../escape.md") is False


def test_an_older_vault_and_its_unrecorded_sidecars_are_honoured(root: Path) -> None:
    """Files exactly as the first release wrote them (no journal, no sidecar hashes)."""
    notes = {}
    for i in (1, 2):
        chash = document_hash(doc(i))
        rel = f"knowledge-doc/cache-runbook-{i}-{key(i)[:10]}.md"
        text = render_markdown(key(i), doc(i), chash)
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        # The original writer forced LF even on Windows, then hashed the file.
        (root / rel).write_bytes(text.encode("utf-8"))
        notes[key(i)] = {"path": rel, "content_hash": chash, "artifact_id": f"ar_{i}",
                         "file_hash": hashlib.sha256(text.encode()).hexdigest()}
    (root / ".aitopsy").mkdir()
    (root / ".aitopsy" / "index.json").write_text(json.dumps(
        {"version": 1, "entries": notes}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    edited = root / notes[key(1)]["path"]
    edited.write_text(edited.read_text(encoding="utf-8") + "own words\n", encoding="utf-8")
    old_side = edited.with_name(edited.stem + ".incoming.md")
    old_side.write_text("an older incoming version\n", encoding="utf-8")
    sink = MarkdownVaultSink(root)
    assert sink.verify([key(2)]).ok and sink.lookup(key(2)) is not None
    conflict = sink.upsert(key(1), doc(1, version=2))
    assert conflict.detail["incoming_kept_user_edit"] is True
    assert old_side.read_text(encoding="utf-8") == "an older incoming version\n"
    assert sink.upsert(key(2), doc(2, version=2)).status is COMMITTED
    assert sink.verify([key(2)]).ok


# -- failures and restarts ---------------------------------------------------------------------
def _failing(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    real = vault_module.atomic_write_text

    def fail(path: Path, text: str) -> None:
        if Path(path).suffix == suffix:
            raise OSError(28, "No space left on device (synthetic)")
        real(path, text)

    monkeypatch.setattr(vault_module, "atomic_write_text", fail)


@pytest.mark.parametrize("where", ["write", "replace"])
@pytest.mark.parametrize("title", [None, "Cache runbook moved"])
def test_a_failed_replacement_keeps_the_original(root: Path, monkeypatch: pytest.MonkeyPatch,
                                                 where: str, title: str | None) -> None:
    sink = MarkdownVaultSink(root)
    first = sink.upsert(key(1), doc(1))
    original = root / str(first.remote_id)
    body = original.read_bytes()
    if where == "write":
        _failing(monkeypatch, ".md")
    else:
        def refuse(src: Path, dst: Path) -> None:
            if Path(dst).suffix == ".md":
                raise PermissionError(13, "in use by another program (synthetic)")
            os.replace(src, dst)

        monkeypatch.setattr(vault_index, "_replace", refuse)
    newer = doc(1, version=2, body="Replacement.", **({"title": title} if title else {}))
    with pytest.raises(OSError):
        sink.upsert(key(1), newer)
    assert original.read_bytes() == body and sink.verify([key(1)]).ok
    assert restart(root).verify([key(1)]).ok
    assert not [p for p in root.rglob("*") if p.name.endswith(vault_index.TEMP_SUFFIX)]
    assert sorted(p.name for p in (root / "knowledge-doc").iterdir()) == [original.name]
    monkeypatch.undo()
    assert restart(root).upsert(key(1), newer).status is COMMITTED


def test_a_failed_journal_write_touches_nothing(root: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    sink = MarkdownVaultSink(root)
    first = sink.upsert(key(1), doc(1))
    real = vault_index.Txn._append

    def full(self: vault_index.Txn, record: dict[str, Any], *, sync: bool = False) -> None:
        if record["t"] == "i":
            raise OSError(28, "No space left on device (synthetic)")
        real(self, record, sync=sync)

    monkeypatch.setattr(vault_index.Txn, "_append", full)
    before = files(root)
    for op in (lambda: sink.upsert(key(1), doc(1, title="Moved", version=2)),
               lambda: sink.upsert(key(2), doc(2)), lambda: sink.retract(key(1))):
        with pytest.raises(OSError):
            op()
    after = files(root)
    assert {k: v for k, v in after.items() if not k.startswith(".aitopsy/")} == {
        k: v for k, v in before.items() if not k.startswith(".aitopsy/")}
    monkeypatch.undo()
    assert restart(root).verify([key(1)]).ok
    assert restart(root).lookup(key(1)).remote_id == first.remote_id
    assert restart(root).verify([key(2)]).missing == (key(2),)


def test_a_failed_removal_of_the_previous_note_is_registered(
        root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = MarkdownVaultSink(root)
    old = str(sink.upsert(key(1), doc(1)).remote_id)
    real = vault_index.VaultStore.remove_file

    def held(self: vault_index.VaultStore, rel: str) -> None:
        if rel == old:
            raise PermissionError(13, "held open by another program (synthetic)")
        real(self, rel)

    monkeypatch.setattr(vault_index.VaultStore, "remove_file", held)
    moved = sink.upsert(key(1), doc(1, title="Cache runbook moved", version=2))
    assert moved.status is COMMITTED and moved.detail["orphans_pending"] == [old]
    assert (root / old).exists() and sink.verify([key(1)]).ok
    assert [o["path"] for o in entries(root)[key(1)]["orphans"]] == [old]
    with pytest.raises(PermissionError):
        sink.retract(key(1))  # the stale copy is still live: never confirmed absent
    assert sink.verify([key(1)]).mismatched == (key(1),)
    monkeypatch.undo()
    assert restart(root).retract(key(1)).status is RETRACTED
    assert not (root / old).exists() and restart(root).verify([key(1)]).missing == (key(1),)


def test_a_failed_index_fold_raises_and_a_restart_recovers_it(
        root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = MarkdownVaultSink(root)
    sink.upsert(key(1), doc(1))
    _failing(monkeypatch, ".json")
    with pytest.raises(SinkError, match="journaled"):
        sink.upsert(key(2), doc(2))
    monkeypatch.undo()
    assert set(entries(root)) == {key(1)}  # the fold failed, the journal holds the write
    fresh = restart(root)
    assert fresh.verify([key(1), key(2)]).ok  # read-only replay
    assert fresh.lookup(key(2)).content_hash == document_hash(doc(2))  # reconcilable
    assert set(entries(root)) == {key(1)}  # readers never write
    assert fresh.upsert(key(2), doc(2)).detail["unchanged"] is True
    assert set(entries(root)) == {key(1), key(2)}


def test_a_corrupt_index_is_refused_and_left_as_it_is(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    sink.upsert(key(1), doc(1))
    index = root / ".aitopsy" / "index.json"
    for damage in ('{"entries": {"x": ', json.dumps({"version": 2, "entries": {}}),
                   json.dumps({"version": 1, "entries": {key(1): "note.md"}})):
        index.write_text(damage, encoding="utf-8")
        before = files(root)
        fresh = restart(root)
        ops: list[Callable[[], Any]] = [lambda f=fresh: f.upsert(key(2), doc(2)),
                                        lambda f=fresh: f.retract(key(1)),
                                        lambda f=fresh: f.lookup(key(1)),
                                        lambda f=fresh: f.verify([key(1)])]
        for op in ops:
            with pytest.raises(SinkError, match="index"):
                op()
        assert files(root) == before


def test_journal_tails_and_already_folded_journals(root: Path) -> None:
    sink = MarkdownVaultSink(root)
    with sink.batch_save():
        for i in range(3):
            sink.upsert(key(i), doc(i))
        journal = (root / ".aitopsy" / "index.journal").read_bytes()
    folded = entries(root)
    # an exit between folding the index and restarting the journal: replay changes nothing
    (root / ".aitopsy" / "index.journal").write_bytes(journal + b"0123456789abcdef {\"t\":")
    fresh = restart(root)
    assert fresh.verify([key(0), key(1), key(2)]).ok
    fresh.upsert(key(3), doc(3))  # the next writer cuts the torn tail and folds again
    assert entries(root) == {**folded, key(3): entries(root)[key(3)]}
    assert (root / ".aitopsy" / "index.journal").read_bytes().count(b"\n") == 1
    damaged = b"0" * 16 + b" {}\n"  # a complete line that fails its checksum, then records
    with (root / ".aitopsy" / "index.journal").open("ab") as handle:
        handle.write(damaged + journal.split(b"\n", 1)[1])
    with pytest.raises(SinkError, match="journal is damaged"):
        restart(root).upsert(key(4), doc(4))
    assert restart(root).verify([key(3)]).ok  # readers still answer from what is intact


ABRUPT_BATCH = '''
root, count = sys.argv[1], int(sys.argv[2])
sink = MarkdownVaultSink(root)
with sink.batch_save():
    acked = [sink.upsert(key(i), doc(i)).remote_id for i in range(count)]
    sink.retract(key(0))
    print(json.dumps(acked), flush=True)
    os._exit(9)  # no flush, no cleanup, mid-batch
'''


def test_an_abrupt_exit_inside_a_batch_loses_no_acknowledgment(root: Path,
                                                                tmp_path: Path) -> None:
    proc = child(ABRUPT_BATCH, str(root), "40", cwd=tmp_path)
    assert proc.returncode == 9, proc.stderr[-2000:]
    acked = json.loads(proc.stdout)
    assert not (root / ".aitopsy" / "index.json").exists()  # nothing was folded
    fresh = restart(root)
    assert fresh.verify([key(i) for i in range(1, 40)]).ok
    assert fresh.verify([key(0)]).missing == (key(0),) and not (root / acked[0]).exists()
    fresh.upsert(key(99), doc(99))
    assert set(entries(root)) == {key(i) for i in range(1, 40)} | {key(99)}


ABRUPT_WRITE = '''
from aitopsy.sinks import vault_index
root, where = sys.argv[1], sys.argv[2]
sink = MarkdownVaultSink(root)
sink.upsert(key(1), doc(1))
if where == "before":
    vault_index.VaultStore.write_file = lambda self, rel, text: os._exit(9)
else:
    vault_index.Txn.commit = lambda self, k: os._exit(9)
sink.upsert(key(1), doc(1, version=2, body="Second answer."))
'''


@pytest.mark.parametrize("where", ["before", "after"])
def test_an_abrupt_exit_between_journal_and_note_is_settled_from_disk(
        root: Path, tmp_path: Path, where: str) -> None:
    proc = child(ABRUPT_WRITE, str(root), where, cwd=tmp_path)
    assert proc.returncode == 9, proc.stderr[-2000:]
    second = doc(1, version=2, body="Second answer.")
    fresh = restart(root)
    assert fresh.verify([key(1)]).ok
    expected = second if where == "after" else doc(1)
    assert fresh.lookup(key(1)).content_hash == document_hash(expected)
    repeat = fresh.upsert(key(1), second)  # the unacknowledged write, sent again
    assert repeat.status is COMMITTED
    assert bool(repeat.detail.get("unchanged")) is (where == "after")
    assert not [p for p in root.rglob("*") if p.name.endswith(vault_index.TEMP_SUFFIX)]
    assert restart(root).verify([key(1)]).ok


# -- concurrency -------------------------------------------------------------------------------
WRITER = '''
root, worker, count, batched = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sink = MarkdownVaultSink(root)
done = []
with sink.batch_save() if batched == "1" else contextlib.nullcontext():
    for i in range(count):
        n = worker * 1000 + i
        if sink.upsert(key(n), doc(n)).status.value == "COMMITTED":
            done.append(key(n))
        if i % 5 == 4:
            sink.retract(key(n))
            done.remove(key(n))
print(json.dumps(done), flush=True)
'''


def test_six_concurrent_processes_lose_no_committed_receipt(root: Path,
                                                            tmp_path: Path) -> None:
    procs = [subprocess.Popen([sys.executable, "-B", "-c", HELPERS + WRITER, str(root),
                               str(w), "30", str(w % 2)], cwd=tmp_path, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
             for w in range(6)]
    results = [p.communicate(timeout=300) for p in procs]
    assert [p.returncode for p in procs] == [0] * 6, [err[-2000:] for _out, err in results]
    committed = [k for out, _err in results for k in json.loads(out)]
    assert len(committed) == 6 * 24
    assert restart(root).verify(committed).ok
    assert set(entries(root)) == set(committed)  # the last fold holds every client's work
    notes = [p for p in (root / "knowledge-doc").iterdir()]
    assert len(notes) == len(committed)


def test_six_threads_with_their_own_clients_lose_no_receipt(root: Path) -> None:
    barrier = threading.Barrier(6)
    done: list[list[str]] = [[] for _ in range(6)]

    def work(w: int) -> None:
        sink = MarkdownVaultSink(root)
        barrier.wait(10)
        with sink.batch_save() if w % 2 else contextlib.nullcontext():
            for i in range(20):
                n = w * 1000 + i
                assert sink.upsert(key(n), doc(n)).status is COMMITTED
                done[w].append(key(n))

    threads = [threading.Thread(target=work, args=(w,)) for w in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    committed = [k for part in done for k in part]
    assert len(committed) == 120 and restart(root).verify(committed).ok
    assert set(entries(root)) == set(committed)


# -- batching ----------------------------------------------------------------------------------
def test_batch_save_folds_the_index_once_and_reports_flush_failures(
        root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rewrites: list[int] = []
    real = vault_module.atomic_write_text

    def count(path: Path, text: str) -> None:
        if Path(path).name == "index.json":
            rewrites.append(len(text))
        real(path, text)

    monkeypatch.setattr(vault_module, "atomic_write_text", count)
    sink = MarkdownVaultSink(root)
    with sink.batch_save():
        for i in range(60):
            assert sink.upsert(key(i), doc(i)).status is COMMITTED
            assert sink.verify([key(i)]).ok
        assert rewrites == []
        assert restart(root).verify([key(i) for i in range(60)]).ok  # visible to others
    assert len(rewrites) == 1 and len(entries(root)) == 60
    with sink.batch_save():
        pass  # a batch that wrote nothing folds nothing
    assert len(rewrites) == 1
    _failing(monkeypatch, ".json")
    sink = restart(root)
    with pytest.raises(SinkError, match="journaled"), sink.batch_save():
        sink.upsert(key(60), doc(60))
    with pytest.raises(RuntimeError, match="boom") as err, sink.batch_save():
        sink.upsert(key(61), doc(61))
        raise RuntimeError("boom")
    assert any("flush also failed" in note for note in err.value.__notes__)
    monkeypatch.undo()
    assert restart(root).verify([key(60), key(61)]).ok
    restart(root).upsert(key(62), doc(62))
    assert len(entries(root)) == 63


def _queue(conn: Any, paths: AppPaths, n: int) -> list[int]:
    store = ObjectStore(conn, paths.objects_dir)
    ids = []
    for i in range(n):
        env = delivery.write_envelope(
            store, artifact_id=f"ar_v{i}", version=1, kind="knowledge_doc",
            project_key="p", lane="local_only", bucket="general_dev",
            title=f"Vault batch {i}", body=f"Run `make check-{i}` in src/vault_{i}.py first.")
        item, _ = outbox.enqueue(conn, "markdown_vault", f"ar_v{i}", env)
        ids.append(item.outbox_id)
    return ids


def test_sync_outbox_drains_into_the_vault_with_one_index_fold(
        board: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state").ensure()
    vault = tmp_path / "vault"
    config = AitopsyConfig(sink=SinkConfig(kind="markdown_vault", destination=str(vault)))
    rewrites: list[str] = []
    real = vault_module.atomic_write_text

    def count(path: Path, text: str) -> None:
        if Path(path).name == "index.json":
            rewrites.append(text)
        real(path, text)

    monkeypatch.setattr(vault_module, "atomic_write_text", count)
    ids = _queue(board, paths, 25)
    result = sync_outbox(board, paths, config)
    assert result["ok"] and result["committed"] == 25
    assert len(rewrites) == 1
    keys = [delivery_key_for("markdown_vault", f"ar_v{i}") for i in range(25)]
    assert set(entries(vault)) == set(keys) and restart(vault).verify(keys).ok
    assert all(outbox.get(board, i).state is outbox.OutboxState.COMMITTED for i in ids)


def test_a_failed_index_fold_at_the_end_of_a_sync_reaches_the_caller(
        board: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = resolve_paths(state_dir=tmp_path / "state").ensure()
    vault = tmp_path / "vault"
    config = AitopsyConfig(sink=SinkConfig(kind="markdown_vault", destination=str(vault)))
    ids = _queue(board, paths, 4)
    _failing(monkeypatch, ".json")
    with pytest.raises(SinkError, match="journaled"):
        sync_outbox(board, paths, config)
    monkeypatch.undo()
    assert [len(outbox.receipts(board, i)) for i in ids] == [1, 1, 1, 1]  # settled one by one
    keys = [delivery_key_for("markdown_vault", f"ar_v{i}") for i in range(4)]
    assert restart(vault).verify(keys).ok  # every acknowledged note survives in the journal
    assert not (vault / ".aitopsy" / "index.json").exists()
    MarkdownVaultSink(vault).upsert(key(1), doc(1))  # the next write folds them in
    assert set(entries(vault)) == {*keys, key(1)}
