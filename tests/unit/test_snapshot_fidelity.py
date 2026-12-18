"""Snapshot fidelity: proven hardlink reuse, rejected incomplete copies, linear lookups.

Every store here is synthetic and lives below ``tmp_path``.
"""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import stat
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import aitopsy.snapshot as snapshot
from aitopsy.domain.source import Snapshot, SnapshotMethod, SnapshotSpec
from aitopsy.errors import AccessError, ExitCode
from aitopsy.pipeline import delta_sources
from aitopsy.snapshot import (
    LISTING_CACHE_SNAPSHOTS,
    SnapshotDamagedError,
    SnapshotIncompleteError,
    clear_listing_cache,
    freeze_path,
    frozen_files,
    frozen_member,
)
from aitopsy.snapshot import jsonl_freeze as jf
from aitopsy.sources.antigravity import AntigravityAdapter
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.codex import CodexAdapter

LINE = b'{"type":"user","text":"keep the build limit at 10 during the release"}\n'
PROOF_FIELDS = ("ctime_ns", "frozen_ino", "frozen_mtime_ns", "frozen_at_ns", "proof")


@pytest.mark.parametrize("body", [
    b"Use the backup profile only for staged imports.",
    b"The migration finished.\nExcept for the entries held for review.",
    b"Preserve both records.\r\nThe full comparison failed.\r\n",
])
def test_brain_document_includes_its_last_line(tmp_path: Path, body: bytes) -> None:
    root = tmp_path / "brain"
    source = root / "example" / "walkthrough.md"
    source.parent.mkdir(parents=True)
    source.write_bytes(body)
    spec = SnapshotSpec("antigravity:documents", SnapshotMethod.FILE_COPY, str(root),
                        str(tmp_path / "snaps"))
    adapter = AntigravityAdapter()
    snap = adapter.take_snapshot(spec)
    assert snap.watermark["lines"] == len(body.splitlines())
    assert snap.watermark["partial_tail_bytes"] == 0
    (ref,), issues = adapter.list_chats(snap)
    assert not issues
    (message,) = adapter.read_chat(snap, ref)
    assert message["text"] == body.decode()
    assert message["byte_end"] == len(body)
    assert adapter.take_snapshot(spec).snapshot_id == snap.snapshot_id

    # A caller using the ordinary append-log contract must not reuse a final
    # document line without a delimiter, even if it shares the cache directory.
    logs = freeze_path(root, spec.target_dir, store_id=spec.store_id, patterns=("*.md",))
    assert frozen_files(logs)[0][1].read_bytes() == body[:body.rfind(b"\n") + 1]
    assert adapter.take_snapshot(spec).snapshot_id == snap.snapshot_id


def test_brain_document_change_during_copy_refuses_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "brain"
    source = root / "example" / "task.md"
    source.parent.mkdir(parents=True)
    original = b"Keep the local invoice summary"
    source.write_bytes(original)
    spec = SnapshotSpec("antigravity:documents", SnapshotMethod.FILE_COPY, str(root),
                        str(tmp_path / "snaps"))
    adapter = AntigravityAdapter()
    real = os.fstat

    def append_after_open(fd: int) -> os.stat_result:
        info = real(fd)
        if info.st_size == len(original) and source.stat().st_size == len(original):
            with source.open("ab") as writer:
                writer.write(b" until the audit completes.")
        return info

    with monkeypatch.context() as change:
        change.setattr(jf.os, "fstat", append_after_open)
        with pytest.raises(SnapshotIncompleteError):
            adapter.take_snapshot(spec)
    assert not list(Path(spec.target_dir).glob("snap-*"))
    snap = adapter.take_snapshot(spec)
    assert frozen_files(snap)[0][1].read_bytes() == original + b" until the audit completes."


def test_frozen_decoder_fingerprint_also_works_in_a_zip(tmp_path: Path) -> None:
    """Direct wheel execution must prove the same decoder bytes as unpacked execution."""
    digest = delta_sources._decoder_sources_digest()
    assert digest and len(digest) == 64
    package = Path(delta_sources.__file__).resolve().parents[1]
    archive = tmp_path / "offline sources.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for path in package.rglob("*.py"):
            out.write(path, path.relative_to(package.parent).as_posix())
    code = (
        "import sys; sys.path.insert(0,sys.argv[1]); "
        "from aitopsy.pipeline.delta_sources import _decoder_sources_digest; "
        "print(_decoder_sources_digest())"
    )
    proc = subprocess.run([sys.executable, "-IBS", "-c", code, str(archive)], cwd=tmp_path,
                          capture_output=True, check=True, text=True)
    assert proc.stdout.strip() == digest


def _store(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _entries(snap: Snapshot) -> dict[str, dict[str, Any]]:
    data = json.loads((Path(snap.path) / "manifest.json").read_text(encoding="utf-8"))
    return {entry["rel"]: entry for entry in data["files"]}


def _frozen(snap: Snapshot, rel: str) -> Path:
    return Path(snap.path) / "files" / rel


def _writable(path: Path) -> None:
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if path.is_dir() else 0))


def _rewrite(path: Path, data: bytes) -> None:
    """Change a file's bytes the way a later write does: a later modification time."""
    before = path.stat()
    _writable(path)
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))


def _settle_clock() -> None:
    """Let a coarse filesystem clock tick, so a later write gets a later change time."""
    time.sleep(0.03)


@pytest.fixture()
def reuse_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Expected proof on the real test volume after the safety window."""
    # Filesystem and wall clocks can tick together on Windows. Advance only
    # the mocked freeze time past the safety window, leaving real file times intact.
    clock = SimpleNamespace(time_ns=lambda: time.time_ns() + jf.RACY_NS + 1_000_000_000)
    monkeypatch.setattr(jf, "time", clock)
    if os.name == "nt":
        assert not jf.change_time_trusted(tmp_path.stat().st_dev)
    return "change_time" if jf.change_time_trusted(tmp_path.stat().st_dev) else "content"


# -- in-place edits and proven reuse ------------------------------------------------------
@pytest.mark.parametrize("native", [True, False], ids=["native", "force-content"])
def test_same_size_edit_with_restored_mtime_is_a_new_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    """Windows (creation-time ctime), WSL drive mounts and Linux all detect the edit."""
    if not native:
        monkeypatch.setattr(jf, "change_time_trusted", lambda _device: False)
    trusted = jf.change_time_trusted(tmp_path.stat().st_dev)
    if os.name == "nt":
        assert not trusted  # creation time cannot prove an unchanged Windows file
    monkeypatch.setattr(jf, "RACY_NS", 0)
    src = _store(tmp_path / "src", {"p/a.jsonl": LINE * 3, "p/b.jsonl": LINE})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    _settle_clock()
    live = src / "p" / "a.jsonl"
    before = live.stat()
    edited = (LINE * 3).replace(b"at 10", b"at 91", 1)
    assert edited != LINE * 3 and len(edited) == before.st_size
    live.write_bytes(edited)
    os.utime(live, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (live.stat().st_mtime_ns, live.stat().st_size) == (before.st_mtime_ns, before.st_size)
    second = freeze_path(src, snaps, store_id="s")
    assert second.snapshot_id != first.snapshot_id
    assert _frozen(second, "p/a.jsonl").read_bytes() == edited
    assert _frozen(first, "p/a.jsonl").read_bytes() == LINE * 3  # history is immutable
    entries = _entries(second)
    assert entries["p/a.jsonl"]["proof"] == "copy"
    assert entries["p/b.jsonl"]["proof"] == ("change_time" if trusted else "content")
    shared = _frozen(second, "p/b.jsonl").stat().st_ino
    assert shared == _frozen(first, "p/b.jsonl").stat().st_ino != (src / "p/b.jsonl").stat().st_ino


def test_unchanged_members_are_linked_read_only_with_recorded_proof(
    tmp_path: Path, reuse_proof: str
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE * 2, "b.jsonl": LINE})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    assert {e["proof"] for e in _entries(first).values()} == {"copy"}
    assert all(f in e for e in _entries(first).values() for f in PROOF_FIELDS)
    (src / "c.jsonl").write_bytes(LINE)
    second = freeze_path(src, snaps, store_id="s")
    proofs = {rel: e["proof"] for rel, e in _entries(second).items()}
    assert proofs == {"a.jsonl": reuse_proof, "b.jsonl": reuse_proof, "c.jsonl": "copy"}
    linked = _frozen(second, "a.jsonl").stat()
    assert linked.st_ino == _frozen(first, "a.jsonl").stat().st_ino
    assert linked.st_ino != (src / "a.jsonl").stat().st_ino  # never the live source
    if os.name == "posix":
        assert stat.S_IMODE(linked.st_mode) == 0o400
    again = freeze_path(src, snaps, store_id="s")
    assert (again.snapshot_id, again.path) == (second.snapshot_id, second.path)


def test_racy_and_changed_change_times_fall_back_to_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE, "b.jsonl": LINE * 2})
    snaps = tmp_path / "snaps"
    freeze_path(src, snaps, store_id="s")  # just written: racily recent
    (src / "c.jsonl").write_bytes(LINE)
    racy = freeze_path(src, snaps, store_id="s")
    assert {_entries(racy)[r]["proof"] for r in ("a.jsonl", "b.jsonl")} == {"content"}
    _settle_clock()
    os.chmod(src / "b.jsonl", 0o600)  # status change only: the bytes still decide
    monkeypatch.setattr(jf, "RACY_NS", 0)
    (src / "d.jsonl").write_bytes(LINE)
    later = freeze_path(src, snaps, store_id="s")
    trusted = jf.change_time_trusted(src.stat().st_dev)
    assert _entries(later)["a.jsonl"]["proof"] == ("change_time" if trusted else "content")
    assert _entries(later)["b.jsonl"]["proof"] == "content"
    # Also exercise a changed POSIX ctime on platforms without a native one.
    monkeypatch.setattr(jf, "change_time_trusted", lambda _device: True)
    live = (src / "b.jsonl").stat()
    assert jf._change_time_proves({"ctime_ns": 10, "mtime_ns": 8, "frozen_at_ns": 12},
                                  SimpleNamespace(st_ctime_ns=10, st_dev=1))
    prior = dict(_entries(later)["b.jsonl"], ctime_ns=live.st_ctime_ns - 1)
    assert not jf._change_time_proves(prior, live)


def test_changed_cache_files_are_never_linked(tmp_path: Path, reuse_proof: str) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE * 2, "b.jsonl": LINE * 3})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    cached = _frozen(first, "a.jsonl")
    _rewrite(cached, (LINE * 2).replace(b"at 10", b"at 55", 1))  # same size, new bytes
    (src / "c.jsonl").write_bytes(LINE)
    second = freeze_path(src, snaps, store_id="s")
    entries = _entries(second)
    assert entries["a.jsonl"]["proof"] == "copy" and entries["b.jsonl"]["proof"] == reuse_proof
    assert _frozen(second, "a.jsonl").read_bytes() == LINE * 2
    assert _frozen(second, "a.jsonl").stat().st_ino != cached.stat().st_ino


def test_legacy_cache_entries_are_hashed_before_any_reuse(tmp_path: Path) -> None:
    src = _store(tmp_path / "src", {"good.jsonl": LINE * 2, "bad.jsonl": LINE * 3})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    root = Path(first.path)
    legacy = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    legacy["format"] = "aitopsy.freeze.v1"
    for entry in legacy["files"]:  # an older release recorded no reuse proof at all
        for key in PROOF_FIELDS:
            entry.pop(key)
    _writable(root)
    _writable(root / "manifest.json")
    (root / "manifest.json").write_text(json.dumps(legacy), encoding="utf-8")
    bad = root / "files" / "bad.jsonl"
    _writable(bad)
    bad.write_bytes((LINE * 3).replace(b"at 10", b"at 77", 1))  # even at an unchanged mtime
    (src / "c.jsonl").write_bytes(LINE)
    second = freeze_path(src, snaps, store_id="s")
    entries = _entries(second)
    assert entries["good.jsonl"]["proof"] == "content"
    assert _frozen(second, "good.jsonl").stat().st_ino == (root / "files/good.jsonl").stat().st_ino
    assert entries["bad.jsonl"]["proof"] == "copy"
    assert _frozen(second, "bad.jsonl").read_bytes() == LINE * 3


def test_damaged_reuse_caches_fall_back_to_fresh_copies(
    tmp_path: Path, reuse_proof: str
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE, "b.jsonl": LINE * 2})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    root = Path(first.path)
    _writable(root / "files")
    _writable(root / "files" / "a.jsonl")  # Windows requires the file to be writable too
    (root / "files" / "a.jsonl").unlink()  # a cache file disappeared
    (src / "c.jsonl").write_bytes(LINE)
    second = freeze_path(src, snaps, store_id="s")
    assert _entries(second)["a.jsonl"]["proof"] == "copy"
    assert _entries(second)["b.jsonl"]["proof"] == reuse_proof
    for snap in (first, second):  # every prior manifest is now unreadable
        _writable(Path(snap.path))
        _writable(Path(snap.path) / "manifest.json")
        (Path(snap.path) / "manifest.json").write_text("{not json", encoding="utf-8")
    (src / "d.jsonl").write_bytes(LINE)
    third = freeze_path(src, snaps, store_id="s")
    assert {e["proof"] for e in _entries(third).values()} == {"copy"}
    assert (root / "manifest.json").read_text(encoding="utf-8") == "{not json"  # untouched


def test_existing_snapshot_holding_other_bytes_fails_and_stays_untouched(
    tmp_path: Path,
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE * 2})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    frozen = _frozen(first, "a.jsonl")
    tampered = (LINE * 2).replace(b"at 10", b"at 66", 1)
    _rewrite(frozen, tampered)
    with pytest.raises(SnapshotDamagedError) as err:
        freeze_path(src, snaps, store_id="s")
    assert err.value.code == "snapshot_damaged" and err.value.exit_code == ExitCode.VERIFICATION
    assert err.value.details["mismatched_members"] == 1
    assert frozen.read_bytes() == tampered  # existing evidence is never overwritten
    assert not list(snaps.glob(".partial-*"))


# -- incomplete enumeration and copies -----------------------------------------------------
def test_unreadable_member_rejects_the_snapshot_and_a_retry_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE, "b.jsonl": LINE, "c.jsonl": LINE})
    snaps = tmp_path / "snaps"
    real = jf.freeze_file

    def flaky(path: Path, dest: Path) -> dict[str, Any]:
        if path.name == "b.jsonl":
            raise PermissionError(errno.EACCES, "temporarily unreadable", str(path))
        return real(path, dest)

    monkeypatch.setattr(jf, "freeze_file", flaky)
    with pytest.raises(SnapshotIncompleteError) as err:
        freeze_path(src, snaps, store_id="s")
    exc = err.value
    assert isinstance(exc, AccessError) and exc.exit_code == ExitCode.DEPENDENCY
    assert exc.code == "snapshot_incomplete"
    assert exc.details["unreadable_members"] == 1 and exc.details["reasons"] == ["EACCES"]
    assert not list(snaps.glob("snap-*")) and not list(snaps.glob(".partial-*"))
    monkeypatch.setattr(jf, "freeze_file", real)
    retry = freeze_path(src, snaps, store_id="s")
    assert sorted(_entries(retry)) == ["a.jsonl", "b.jsonl", "c.jsonl"]


def test_every_unreadable_member_is_accounted_without_copying_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _store(tmp_path / "src", {f"m{i}.jsonl": LINE for i in range(6)})
    copied: list[str] = []
    real = jf.freeze_file

    def flaky(path: Path, dest: Path) -> dict[str, Any]:
        copied.append(path.name)
        if path.name == "m1.jsonl":
            raise OSError(errno.EIO, "transient I/O error", str(path))
        return real(path, dest)

    real_open = open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(os.fsdecode(file)).name == "m4.jsonl":
            raise PermissionError(errno.EACCES, "denied", os.fsdecode(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(jf, "freeze_file", flaky)
    monkeypatch.setattr("builtins.open", guarded_open)
    with pytest.raises(SnapshotIncompleteError) as err:
        freeze_path(src, tmp_path / "snaps", store_id="s")
    monkeypatch.undo()
    assert err.value.details["unreadable_members"] == 2
    assert err.value.details["reasons"] == ["EACCES", "EIO"]
    assert copied == ["m0.jsonl", "m1.jsonl"]  # nothing is copied once incomplete


def test_unlistable_subtree_rejects_but_an_excluded_one_is_never_entered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _store(tmp_path / "src", {"keep/a.jsonl": LINE, "flaky/b.jsonl": LINE,
                                    "forgotten/c.jsonl": LINE})
    real = os.scandir
    entered: list[str] = []

    def scandir(path: Any = ".") -> Any:
        name = "" if isinstance(path, int) else Path(os.fsdecode(path)).name
        entered.append(name)
        if name in ("flaky", "forgotten"):
            raise PermissionError(errno.EACCES, "denied", os.fsdecode(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(SnapshotIncompleteError) as err:
        freeze_path(src, tmp_path / "snaps", store_id="s")
    assert err.value.details["examples"] == ["flaky", "forgotten"]
    entered.clear()

    def admitted(rel: str) -> bool:
        return not rel.startswith(("flaky", "forgotten"))

    snap = freeze_path(src, tmp_path / "snaps", store_id="s", path_filter=admitted)
    assert [rel for rel, _path in frozen_files(snap)] == ["keep/a.jsonl"]
    assert "forgotten" not in entered and "flaky" not in entered


def test_vanished_root_is_incomplete_not_an_empty_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE})
    real = os.scandir

    def scandir(path: Any = ".") -> Any:
        if not isinstance(path, int) and Path(os.fsdecode(path)) == src:
            raise FileNotFoundError(errno.ENOENT, "vanished", os.fsdecode(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(SnapshotIncompleteError) as err:
        freeze_path(src, tmp_path / "snaps", store_id="s")
    assert err.value.details["examples"] == ["."]


def test_mid_copy_truncation_is_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE * 2})
    target = tmp_path / "snaps"
    opened = Path.open

    def short_read(path: Path, mode: str = "r", *args: Any, **kw: Any) -> Any:
        handle = opened(path, mode, *args, **kw)
        if path == src / "a.jsonl" and mode == "rb":
            # The first full line can be read but the file ends before its opening size.
            read = handle.read
            handle.read = lambda n: read(len(LINE)) if handle.tell() == 0 else b""
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", short_read)
        with pytest.raises(SnapshotIncompleteError):
            freeze_path(src, target, store_id="s")
    assert not list(target.glob("snap-*"))
    assert _frozen(freeze_path(src, target, store_id="s"), "a.jsonl").read_bytes() == LINE * 2


def test_unfinished_final_line_is_cut_and_never_an_error(tmp_path: Path) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE + b'{"type":"us'})
    snaps = tmp_path / "snaps"
    first = freeze_path(src, snaps, store_id="s")
    assert _frozen(first, "a.jsonl").read_bytes() == LINE
    assert _entries(first)["a.jsonl"]["partial_tail_bytes"] == len(b'{"type":"us')
    assert freeze_path(src, snaps, store_id="s").snapshot_id == first.snapshot_id
    with (src / "a.jsonl").open("ab") as handle:
        handle.write(b'er"}\n')
    done = freeze_path(src, snaps, store_id="s")
    assert done.snapshot_id != first.snapshot_id and done.watermark["lines"] == 2


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
def test_fifo_members_are_skipped_not_opened(tmp_path: Path) -> None:
    src = _store(tmp_path / "src", {"a.jsonl": LINE})
    os.mkfifo(src / "pipe.jsonl")  # opening it would block until a writer appears
    snap = freeze_path(src, tmp_path / "snaps", store_id="s")
    assert [rel for rel, _path in frozen_files(snap)] == ["a.jsonl"]


# -- the cached member index ----------------------------------------------------------------
def test_member_index_is_parsed_once_and_resolves_only_listed_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_listing_cache()
    snap = freeze_path(_store(tmp_path / "a", {f"p/s{i}.jsonl": LINE for i in range(40)}),
                       tmp_path / "snaps", store_id="store-a")
    other = freeze_path(_store(tmp_path / "b", {"p/s0.jsonl": LINE * 2}),
                        tmp_path / "snaps", store_id="store-b")
    reads: list[Any] = []
    real = snapshot.read_manifest
    monkeypatch.setattr(snapshot, "read_manifest", lambda d: reads.append(d) or real(d))
    for _ in range(3):
        for i in range(40):
            assert frozen_member(snap, f"p/s{i}.jsonl") == _frozen(snap, f"p/s{i}.jsonl")
        listed = [rel for rel, _p in frozen_files(snap)]
        assert listed == sorted(f"p/s{i}.jsonl" for i in range(40))  # stable walk order
    assert len(reads) == 1
    assert frozen_member(other, "p/s0.jsonl") == _frozen(other, "p/s0.jsonl")
    for fabricated in ("../manifest.json", "p/../p/s1.jsonl", "/etc/hosts", "p/s99.jsonl", ""):
        assert frozen_member(snap, fabricated) is None
    forged = dataclasses.replace(snap, snapshot_id=other.snapshot_id)
    with pytest.raises(ValueError):  # a snapshot object pointing at another's directory
        frozen_files(forged)


def test_member_index_rejects_unsafe_manifests_and_follows_replacements(tmp_path: Path) -> None:
    clear_listing_cache()
    root = tmp_path / "snap-x"
    (root / "files").mkdir(parents=True)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"rel": "../escape.jsonl"}]}), encoding="utf-8")
    snap = Snapshot("snap-x", "s", SnapshotMethod.FILE_COPY, str(root), "d" * 64, 0, "now")
    with pytest.raises(ValueError):
        frozen_files(snap)
    fresh = root / "manifest.next"
    fresh.write_text(json.dumps({"files": [{"rel": "sub/ok.jsonl"}]}), encoding="utf-8")
    os.replace(fresh, manifest)
    assert frozen_member(snap, "sub/ok.jsonl") == root / "files" / "sub" / "ok.jsonl"


def test_member_index_cache_is_bounded(tmp_path: Path) -> None:
    clear_listing_cache()
    for i in range(LISTING_CACHE_SNAPSHOTS + 5):
        snap = freeze_path(_store(tmp_path / f"s{i}", {"a.jsonl": LINE}), tmp_path / "snaps",
                           store_id=f"store-{i}")
        assert frozen_member(snap, "a.jsonl") is not None
    assert len(snapshot._LISTINGS) == LISTING_CACHE_SNAPSHOTS


def _claude_home(home: Path, n: int) -> Path:
    for i in range(n):
        sid = f"00000000-0000-4000-8000-{i:012d}"
        rows = [{"type": role, "uuid": f"{i}-{j}", "sessionId": sid, "cwd": "/work/demo",
                 "timestamp": f"2026-01-02T10:{j:02d}:00Z",
                 "message": {"role": role, "content": f"step {j} of session {i}"}}
                for j, role in enumerate(("user", "assistant", "user"))]
        path = home / ".claude" / "projects" / f"-work-p{i % 4}" / f"{sid}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return home / ".claude" / "projects"


def _codex_home(home: Path, n: int) -> Path:
    day = home / ".codex" / "sessions" / "2026" / "01" / "03"
    day.mkdir(parents=True)
    for i in range(n):
        sid = f"10000000-0000-4000-8000-{i:012d}"
        rows: list[dict[str, Any]] = [{"timestamp": "2026-01-03T09:00:00Z",
                                       "type": "session_meta",
                                       "payload": {"id": sid, "cwd": "/work/net"}}]
        rows += [{"timestamp": f"2026-01-03T09:0{j + 1}:00Z", "type": "response_item",
                  "payload": {"type": "message", "role": role, "content": [
                      {"type": "input_text" if role == "user" else "output_text",
                       "text": f"step {j} of rollout {i}"}]}}
                 for j, role in enumerate(("user", "assistant"))]
        out = day / f"rollout-2026-01-03T09-00-00-{sid}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return home / ".codex" / "sessions"


@pytest.mark.parametrize("kind", ["claude_code", "codex"])
def test_reading_every_chat_of_a_large_store_is_linear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    clear_listing_cache()
    n = 150
    if kind == "claude_code":
        adapter: Any = ClaudeCodeAdapter()
        root = _claude_home(tmp_path / "home", n)
    else:
        adapter = CodexAdapter()
        root = _codex_home(tmp_path / "home", n)
    spec = SnapshotSpec(f"{kind}:fixture", SnapshotMethod.FILE_COPY, str(root),
                        str(tmp_path / "snaps"))
    snap = adapter.take_snapshot(spec)
    work: Counter[str] = Counter()
    real_read, real_members = snapshot.read_manifest, snapshot.FrozenListing.members

    def read(directory: Any) -> dict[str, Any]:
        data = real_read(directory)
        work["reads"] += 1
        work["entries"] += len(data.get("files", []))
        return data

    def members(listing: Any) -> list[tuple[str, Path]]:
        work["listings"] += 1
        return real_members(listing)

    monkeypatch.setattr(snapshot, "read_manifest", read)
    monkeypatch.setattr(snapshot.FrozenListing, "members", members)
    manifest = adapter.manifest(snap)
    records = sum(len(list(adapter.read_chat(snap, ref))) for ref in manifest.chats)
    changes = adapter.changes(snap, None)
    assert len(manifest.chats) == len(changes.added) == n and records >= 2 * n
    assert work["reads"] == 1 and work["entries"] == n
    assert work["listings"] <= 3  # per pass over the store, never per chat


def test_only_unmodified_builtin_adapters_qualify_for_the_short_path(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = SimpleNamespace(adapter_id="claude_code", kind="dir")
    assert delta_sources.builtin_adapter(claude, ClaudeCodeAdapter())
    patched = ClaudeCodeAdapter()
    patched.read_chat = lambda *_a: iter(())  # type: ignore[method-assign]
    assert not delta_sources.builtin_adapter(claude, patched)

    class Custom(ClaudeCodeAdapter):
        pass

    assert not delta_sources.builtin_adapter(claude, Custom())
    assert not delta_sources.builtin_adapter(SimpleNamespace(adapter_id="codex"),
                                             ClaudeCodeAdapter())
    first = delta_sources.decoder_fingerprint(claude, ClaudeCodeAdapter())
    assert first is not None and first == delta_sources.decoder_fingerprint(
        claude, ClaudeCodeAdapter())
    assert delta_sources.decoder_fingerprint(claude, Custom()) is None
    config = delta_sources.AitopsyConfig()
    scope = delta_sources.scope_hash(claude, ClaudeCodeAdapter(), config, roots=None,
                                     exclusions=())
    monkeypatch.setattr(delta_sources, "_decoder_sources_digest", lambda: "0" * 64)
    upgraded = delta_sources.scope_hash(claude, ClaudeCodeAdapter(), config, roots=None,
                                        exclusions=())
    assert upgraded != scope  # new decoder code re-baselines instead of trusting old digests
