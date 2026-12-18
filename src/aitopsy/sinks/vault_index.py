"""Crash-safe, shared write path for the Markdown vault index (``<vault>/.aitopsy/``).

``index.json`` keeps its contract and layout: ``{"version": 1, "entries": {delivery_key:
{"path", "content_hash", "file_hash", "artifact_id", ...}}}``, rewritten atomically and read
without locks by search and older releases. This module decides who may change it and how
a change becomes durable:

* **One writer per operation.** A writer holds an in-process lock and an OS lock on
  ``.aitopsy/index.lock`` (``fcntl.flock`` / ``msvcrt.locking``; the OS releases both if
  the process dies) for one sink operation: it re-reads what other clients changed, acts
  and releases. Readers never lock, create or write anything.
* **Journal before files.** ``.aitopsy/index.journal`` holds checksummed lines. An *intent*
  (``i``) names the key's entry before (a digest) and after, and the files it writes or
  deletes; it is fsynced before the first file is touched. A *commit* (``c``) or *abort*
  (``x``) follows; a *set* (``s``) changes the index only. A torn tail is ignored and cut.
* **Checkpoints.** The journal is folded into ``index.json`` (one atomic rewrite) after
  each operation outside a batch, when the outermost batch closes and, inside a batch,
  every ``max(512, entries // 4)`` records; the journal then restarts under a new random
  epoch. An acknowledged change is on disk before the receipt is returned.
* **Compare-and-set replay.** A record applies only while its key still holds the entry the
  record started from, so replaying a journal that was already folded in, or that predates
  a foreign rewrite of ``index.json``, never undoes later work. An intent with neither
  commit nor abort is settled from the disk: its writes happened when every written file
  has the recorded hash, its deletions when every deleted file is gone.
* **Lost index.** When ``index.json`` is missing, a writer re-registers the generated notes
  it finds (``<kind>/<slug>-<key10>.md`` whose frontmatter names that key; two directory
  levels, links never followed, at most ``MAX_SCAN_ENTRIES`` names) as *unproven* entries
  (``file_hash: null``, ``proof: "observed"``) that are never overwritten or deleted.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import secrets
import stat
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.errors import SinkError

INDEX_VERSION = 1
JOURNAL_FORMAT = 1
LOCK_TIMEOUT_S = 120.0
CHECKPOINT_RECORDS = 512
CHECKPOINT_BYTES = 32 * 1024 * 1024
MAX_SCAN_ENTRIES = 500_000
MAX_FRONTMATTER = 64 * 1024
TEMP_SUFFIX = ".aitopsy-tmp"
OBSERVED = "observed"  # registered from the notes themselves after the index was lost
RECEIPT = "receipt"  # registered from the board's last receipt for the delivery

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NOTE = re.compile(r"^.+-(?P<k10>[0-9a-f]{10})(?P<incoming>\.incoming)?\.md$")
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NOINHERIT = getattr(os, "O_NOINHERIT", 0)
_LINK_TAGS = (getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
              getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))

Entry = dict[str, Any]
Writer = Callable[[Path, str], None]


# -- paths -------------------------------------------------------------------------------
def safe_rel(rel: Any) -> str | None:
    """``rel`` as a vault-relative POSIX path that cannot leave the vault, else ``None``."""
    if not isinstance(rel, str) or not rel or len(rel) > 1024:
        return None
    if any(c in rel for c in ("\x00", "\\", ":")) or rel.startswith("/"):
        return None
    parts = rel.split("/")
    if any(not p or p in (".", "..") or p.startswith(".") for p in parts):
        return None
    return rel


def temp_path(path: Path) -> Path:
    """The fixed sibling a vault file is staged in (at most one per file, never piled up)."""
    return path.with_name(f".{path.name}{TEMP_SUFFIX}")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_digest(entry: Entry | None) -> str | None:
    if entry is None:
        return None
    text = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def proven(entry: Entry) -> bool:
    """The entry's ``file_hash`` is what this sink wrote (not a recovered registration)."""
    return not entry.get("proof") and isinstance(entry.get("file_hash"), str)


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    tag = getattr(st, "st_reparse_tag", 0)
    return bool(tag) and tag in _LINK_TAGS


def _sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


@dataclass(frozen=True, slots=True)
class Seen:
    """One look at a vault path: ``missing``, a regular ``file`` (bytes, hash) or ``foreign``.

    ``foreign`` is anything this sink must not treat as its own document: an unsafe path,
    a link (or a path below one), a directory or another special file.
    """

    state: str
    data: bytes | None = None
    sha: str | None = None
    unsafe: bool = False


def classify(seen: Seen, entry_hash: Any, is_proven: bool) -> str:
    """``missing`` | ``owned`` | ``edited`` | ``unproven`` | ``foreign`` for an entry's file."""
    if seen.state != "file":
        return seen.state
    if is_proven and isinstance(entry_hash, str):
        return "owned" if seen.sha == entry_hash else "edited"
    return "unproven"


def note_identity(data: bytes) -> tuple[str, str | None, str | None] | None:
    """``(delivery_key, content_hash, artifact_id)`` from a generated note's frontmatter."""
    text = data[:MAX_FRONTMATTER].decode("utf-8", errors="replace").replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return None
    block, sep, _rest = text[4:].partition("\n---\n")
    if not sep:
        return None
    front: dict[str, Any] = {}
    for line in block.split("\n"):
        name, colon, value = line.partition(": ")
        if colon and name in ("aitopsy_delivery_key", "content_hash", "artifact_id"):
            try:
                front[name] = json.loads(value)
            except ValueError:
                return None
    key, chash, aid = (front.get(k) for k in ("aitopsy_delivery_key", "content_hash",
                                              "artifact_id"))
    if not isinstance(key, str) or not _HEX64.match(key):
        return None
    return (key, chash if isinstance(chash, str) and _HEX64.match(chash) else None,
            aid if isinstance(aid, str) else None)


# -- journal encoding ----------------------------------------------------------------------
def _encode(record: dict[str, Any]) -> bytes:
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    raw = body.encode("ascii")
    return hashlib.sha256(raw).hexdigest()[:16].encode("ascii") + b" " + raw + b"\n"


def _decode(data: bytes) -> tuple[list[dict[str, Any]], int]:
    """Intact records at the start of ``data`` and the offset just past the last one."""
    records: list[dict[str, Any]] = []
    pos = 0
    while True:
        end = data.find(b"\n", pos)
        if end < 0:
            break
        line = data[pos:end]
        body = line[17:]
        if (len(line) < 18 or line[16:17] != b" "
                or hashlib.sha256(body).hexdigest()[:16].encode("ascii") != line[:16]):
            break
        try:
            record = json.loads(body)
        except ValueError:
            break
        if not isinstance(record, dict):
            break
        records.append(record)
        pos = end + 1
    return records, pos


def _header(epoch: str) -> bytes:
    return _encode({"t": "h", "v": JOURNAL_FORMAT, "epoch": epoch})


def _epoch(records: list[dict[str, Any]]) -> str | None:
    first = records[0] if records else None
    if first is None or first.get("t") != "h" or first.get("v") != JOURNAL_FORMAT:
        return None
    value = first.get("epoch")
    return value if isinstance(value, str) else None


def _parse_index(raw: bytes | None, path: Path) -> dict[str, Entry]:
    if raw is None:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
        entries = (data.get("entries") or {}) if isinstance(data, dict) else None
        if not isinstance(data, dict) or not isinstance(entries, dict):
            raise ValueError("not a vault index")
        version = data.get("version", INDEX_VERSION)
        if version != INDEX_VERSION:
            raise SinkError(
                "the vault index has an unsupported format version; nothing was changed",
                details={"index": str(path), "version": version})
        for key, entry in entries.items():
            if not isinstance(key, str) or not isinstance(entry, dict) or "path" not in entry:
                raise ValueError("malformed entry")
    except (UnicodeDecodeError, ValueError) as exc:
        raise SinkError(
            "the vault index is unreadable; nothing was changed. Restore it from a backup, or "
            "move it aside so the next sync re-registers the notes it finds as unproven",
            details={"index": str(path), "error": type(exc).__name__}) from exc
    return dict(entries)


def _read_fd(fd: int, start: int, size: int) -> bytes:
    os.lseek(fd, start, os.SEEK_SET)
    chunks: list[bytes] = []
    while size > 0:
        chunk = os.read(fd, min(size, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _write_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _read_file(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | _O_BINARY | _O_NOFOLLOW)
    try:
        return _read_fd(fd, 0, os.fstat(fd).st_size)
    finally:
        os.close(fd)


def write_atomic(path: Path, text: str) -> None:
    """``text`` as UTF-8 into ``path``: staged in its fixed temp sibling, fsynced, replaced.

    A stale temp left by an abrupt exit is replaced (a link there is removed, never
    followed), so the vault never accumulates temporary files.
    """
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path(path)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY | _O_NOINHERIT, 0o600)
    try:
        try:
            _write_fd(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _replace(src: Path, dst: Path) -> None:
    """``os.replace``; on Windows retried briefly while another program holds ``dst`` open."""
    attempts = 40 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.025)


# -- locks -------------------------------------------------------------------------------------
class _FileLock:
    """Exclusive OS lock on one byte of ``path``; polls (with back-off) up to ``timeout``."""

    def __init__(self, path: Path, timeout: float) -> None:
        self.path, self.timeout = path, timeout
        self.fd: int | None = None

    def __enter__(self) -> _FileLock:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | _O_BINARY | _O_NOINHERIT | _O_NOFOLLOW,
                     0o600)
        deadline = time.monotonic() + self.timeout
        delay = 0.0005
        try:
            while not _try_lock(fd):
                if time.monotonic() >= deadline:
                    raise SinkError("the Markdown vault is busy with another writer; retry",
                                    details={"lock": str(self.path), "waited_s": self.timeout})
                time.sleep(delay)
                delay = min(delay * 2, 0.025)
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        fd, self.fd = self.fd, None
        if fd is None:
            return
        try:
            _unlock(fd)
        finally:
            os.close(fd)


if os.name == "nt":  # pragma: no cover - exercised by the Windows qualification
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLOCK, errno.EAGAIN):
                return False
            raise SinkError("the vault's file system does not support file locks",
                            details={"errno": exc.errno}) from exc
        return True

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                return False
            raise SinkError("the vault's file system does not support file locks",
                            details={"errno": exc.errno}) from exc
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


# -- state -------------------------------------------------------------------------------------
@dataclass(slots=True)
class _State:
    entries: dict[str, Entry]
    present: bool  # index.json existed when loaded (or was written since)
    index_sig: tuple[int, int, int] | None
    journal_sig: tuple[int, int, int] | None = None
    epoch: str | None = None
    jlen: int = 0  # journal bytes applied (writers) / read (views)
    records: int = 0  # journal records since the last checkpoint
    dirty: bool = False  # in-memory changes that are not journaled (lost-index recovery)
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)


def _cas(entries: dict[str, Entry], record: dict[str, Any]) -> None:
    key, after = record.get("k"), record.get("a")
    if not isinstance(key, str) or (after is not None and not isinstance(after, dict)):
        return
    if entry_digest(entries.get(key)) != record.get("b"):
        return  # already applied, or the key changed since: later work wins
    if after is None:
        entries.pop(key, None)
    else:
        entries[key] = after


@dataclass(slots=True)
class Txn:
    """One locked operation: journal its changes, in order, and apply them to the state."""

    store: VaultStore
    state: _State
    fd: int
    durable: bool = True  # fsync intents (inside a batch, the index is folded later)
    open: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get(self, key: str) -> Entry | None:
        return self.state.entries.get(key)

    def entries(self) -> dict[str, Entry]:
        return self.state.entries

    def _append(self, record: dict[str, Any], *, sync: bool = False) -> None:
        line = _encode(record)
        _write_fd(self.fd, line)
        if sync:
            os.fsync(self.fd)
        self.state.jlen += len(line)
        self.state.records += 1

    def set(self, key: str, after: Entry | None) -> None:
        """Change the index only (no file effect to wait for)."""
        record = {"t": "s", "k": key, "b": entry_digest(self.get(key)), "a": after}
        self._append(record)
        _cas(self.state.entries, record)

    def begin(self, key: str, after: Entry | None, *, writes: Iterable[tuple[str, str]] = (),
              deletes: Iterable[tuple[str, str | None]] = ()) -> None:
        """Announce a file operation before any file is touched.

        Inside a batch the intent is fsynced first: it is what makes the receipt durable
        until the batch folds the index. Outside one the index is folded (and fsynced)
        before the receipt returns; an exit keeps the unsynced intent in the page cache.
        """
        record = {"t": "i", "k": key, "b": entry_digest(self.get(key)), "a": after,
                  "w": [list(w) for w in writes], "d": [list(d) for d in deletes]}
        self._append(record, sync=self.durable)
        self.open[key] = record

    def commit(self, key: str) -> None:
        record = self.open.pop(key)
        self._append({"t": "c", "k": key})
        _cas(self.state.entries, record)

    def abort(self, key: str) -> None:
        record = self.open.pop(key, None)
        if record is None:
            return
        self._append({"t": "x", "k": key})
        self.store.discard_temps(record)

    def settle_open(self) -> None:
        """Intents left open by an exception mid-operation: settle each from the disk."""
        for key, record in list(self.open.items()):
            if self.store.settled(record):
                self.commit(key)
            else:
                self.abort(key)


_STORES: weakref.WeakValueDictionary[str, VaultStore] = weakref.WeakValueDictionary()
_STORES_LOCK = threading.Lock()


def vault_store(root: Path, write: Writer) -> VaultStore:
    """The process-wide store of one vault (every sink instance on it shares one snapshot)."""
    key = os.path.normcase(os.path.realpath(root))
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = VaultStore(root, write)
            _STORES[key] = store
        return store


def _after_fork_in_child() -> None:  # a forked child never inherits a held lock
    global _STORES_LOCK
    _STORES_LOCK = threading.Lock()
    for store in list(_STORES.values()):
        store.mutex = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class VaultStore:
    """Index, journal and lock of one vault root (see the module docstring)."""

    lock_timeout = LOCK_TIMEOUT_S

    def __init__(self, root: Path, write: Writer) -> None:
        self.root = root
        self.write = write
        self.mutex = threading.RLock()
        self._state: _State | None = None  # writer-validated
        self._view: _State | None = None  # lock-free snapshot

    @property
    def meta(self) -> Path:
        return self.root / ".aitopsy"

    @property
    def index_path(self) -> Path:
        return self.meta / "index.json"

    @property
    def journal_path(self) -> Path:
        return self.meta / "index.journal"

    @property
    def lock_path(self) -> Path:
        return self.meta / "index.lock"

    # -- files ---------------------------------------------------------------------------
    def _meta_is_link(self) -> bool:
        try:
            return _is_link(os.lstat(self.meta))
        except FileNotFoundError:
            return False

    def _check_meta(self) -> None:
        if self._meta_is_link():
            raise SinkError("refusing a linked .aitopsy directory inside the vault",
                            details={"path": str(self.meta)})

    def _parent_ok(self, rel: str) -> bool:
        current = self.root
        for part in rel.split("/")[:-1]:
            current = current / part
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                return True
            if _is_link(st) or not stat.S_ISDIR(st.st_mode):
                return False
        return True

    def inspect(self, rel: Any) -> Seen:
        """Look at a vault path without following links and without writing."""
        safe = safe_rel(rel)
        if safe is None:
            return Seen("foreign", unsafe=True)
        if not self._parent_ok(safe):
            return Seen("foreign")
        path = self.root / safe
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return Seen("missing")
        except OSError:
            return Seen("foreign")
        if _is_link(st) or not stat.S_ISREG(st.st_mode):
            return Seen("foreign")
        try:
            data = _read_file(path)
        except FileNotFoundError:
            return Seen("missing")
        except OSError:
            return Seen("foreign")
        return Seen("file", data, digest(data))

    def is_file(self, rel: Any) -> bool:
        """A regular file (not a link) at a safe path, checked without reading it."""
        safe = safe_rel(rel)
        if safe is None or not self._parent_ok(safe):
            return False
        try:
            st = os.lstat(self.root / safe)
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode) and not _is_link(st)

    def write_file(self, rel: str, text: str) -> None:
        """Atomically (re)write a vault file whose parents are real directories."""
        safe = safe_rel(rel)
        if safe is None or not self._parent_ok(safe):
            raise SinkError("refusing to write through a link or outside the vault",
                            details={"path": str(rel)})
        path = self.root / safe
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self._parent_ok(safe):  # created concurrently as a link
            raise SinkError("refusing to write through a link", details={"path": safe})
        self.write(path, text)

    def remove_file(self, rel: str) -> None:
        safe = safe_rel(rel)
        if safe is None or not self._parent_ok(safe):
            raise SinkError("refusing to delete through a link or outside the vault",
                            details={"path": str(rel)})
        (self.root / safe).unlink(missing_ok=True)

    def discard_temps(self, record: dict[str, Any]) -> None:
        for item in record.get("w") or ():
            safe = safe_rel(item[0]) if isinstance(item, list) and item else None
            if safe is not None and self._parent_ok(safe):
                with contextlib.suppress(OSError):
                    temp_path(self.root / safe).unlink(missing_ok=True)

    def settled(self, record: dict[str, Any]) -> bool:
        """Whether an intent without commit or abort took effect (judged from the disk)."""
        writes = [w for w in record.get("w") or () if isinstance(w, list) and len(w) == 2]
        if writes:
            return all(self.inspect(rel).sha == sha for rel, sha in writes)
        deletes = [d for d in record.get("d") or () if isinstance(d, list) and d]
        return bool(deletes) and all(self.inspect(d[0]).state == "missing" for d in deletes)

    # -- loading -------------------------------------------------------------------------------
    def _replay(self, state: _State, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            kind, key = record.get("t"), record.get("k")
            if not isinstance(key, str):
                continue
            if kind == "s":
                _cas(state.entries, record)
            elif kind == "i":
                earlier = state.pending.pop(key, None)
                if earlier is not None and self.settled(earlier):
                    _cas(state.entries, earlier)
                state.pending[key] = record
            elif kind == "c":
                opened = state.pending.pop(key, None)
                if opened is not None:
                    _cas(state.entries, opened)
            elif kind == "x":
                state.pending.pop(key, None)

    def _load(self, raw: bytes | None, journal: bytes, index_sig: tuple[int, int, int] | None
              ) -> tuple[_State, int, bool]:
        """State from ``index.json`` bytes plus the journal; ``(state, valid_len, corrupt)``."""
        state = _State(_parse_index(raw, self.index_path), raw is not None, index_sig)
        records, end = _decode(journal)
        state.epoch = _epoch(records)
        if state.epoch is None:
            return state, 0, b"\n" in journal
        state.jlen, state.records = end, len(records) - 1
        self._replay(state, records[1:])
        return state, end, b"\n" in journal[end:]

    def view(self) -> dict[str, Entry]:
        """Current entries for reading: no lock, no file is created or written."""
        with self.mutex:
            self._check_meta()
            sigs = (_sig(self.index_path), _sig(self.journal_path))
            for state in (self._state, self._view):
                if state is not None and (state.index_sig, state.journal_sig) == sigs:
                    return state.entries
            for _ in range(3):
                raw = journal = None
                with contextlib.suppress(FileNotFoundError):
                    raw = _read_file(self.index_path)
                with contextlib.suppress(FileNotFoundError):
                    journal = _read_file(self.journal_path)
                again = (_sig(self.index_path), _sig(self.journal_path))
                if again == sigs:
                    break
                sigs = again
            state, _end, _corrupt = self._load(raw, journal or b"", sigs[0])
            for key, record in list(state.pending.items()):  # mid-operation elsewhere
                if self.settled(record):
                    _cas(state.entries, record)
                del state.pending[key]
            state.journal_sig = sigs[1]
            self._view = state
            return state.entries

    # -- writing -------------------------------------------------------------------------------
    @contextlib.contextmanager
    def transaction(self, *, batched: bool) -> Iterator[Txn]:
        """Serialize one operation with every other client of the vault and journal it.

        Outside a batch the operation is folded into ``index.json`` before returning. A
        checkpoint error is raised unless another error is already propagating (the journal
        keeps every change either way).
        """
        with self.mutex:
            self._check_meta()
            self.meta.mkdir(parents=True, exist_ok=True)
            self._check_meta()
            with _FileLock(self.lock_path, self.lock_timeout):
                fd = os.open(self.journal_path, os.O_RDWR | os.O_CREAT | os.O_APPEND
                             | _O_BINARY | _O_NOINHERIT | _O_NOFOLLOW, 0o600)
                try:
                    try:
                        state = self._sync(fd)
                    except BaseException:
                        self._state = None  # never serve a half-synced snapshot
                        raise
                    txn = Txn(self, state, fd, durable=batched)
                    try:
                        yield txn
                    except BaseException as exc:
                        try:
                            self._finish(txn, batched)
                        except Exception as flush:  # the journal still holds every change
                            exc.add_note(f"vault index checkpoint also failed: {flush}")
                        raise
                    else:
                        try:
                            self._finish(txn, batched)
                        except Exception as exc:
                            raise _flush_error(exc) from exc
                    finally:
                        state.journal_sig = _sig(self.journal_path)
                finally:
                    os.close(fd)

    def _finish(self, txn: Txn, batched: bool) -> None:
        txn.settle_open()
        if self._due(txn.state, batched):
            self._checkpoint(txn)

    def flush(self) -> None:
        """Fold every journaled change (this and other clients') into ``index.json``."""
        if not self.meta.is_dir():
            return
        with self.transaction(batched=True) as txn:
            if txn.state.records or txn.state.dirty:
                try:
                    self._checkpoint(txn)
                except Exception as exc:
                    raise _flush_error(exc) from exc

    @staticmethod
    def _due(state: _State, batched: bool) -> bool:
        if not (state.records or state.dirty):
            return False
        if not batched:
            return True
        return (state.records >= max(CHECKPOINT_RECORDS, len(state.entries) // 4)
                or state.jlen >= CHECKPOINT_BYTES)

    def _sync(self, fd: int) -> _State:
        """The writer state, brought up to date with every other client (lock held)."""
        size = os.fstat(fd).st_size
        records, _end = _decode(_read_fd(fd, 0, min(size, 512)))
        epoch, index_sig = _epoch(records), _sig(self.index_path)
        state = self._state
        if (state is not None and epoch is not None and state.epoch == epoch
                and state.index_sig == index_sig and size >= state.jlen):
            if size > state.jlen:
                tail = _read_fd(fd, state.jlen, size - state.jlen)
                found, end = _decode(tail)
                if end < len(tail):
                    self._cut(fd, state.jlen + end, b"\n" in tail[end:])
                self._replay(state, found)
                state.jlen += end
                state.records += len(found)
                self._resolve(state, fd)
            return state
        return self._reload(fd, index_sig)

    def _cut(self, fd: int, length: int, corrupt: bool) -> None:
        if corrupt:
            raise SinkError(
                "the vault journal is damaged; nothing was changed. Move "
                ".aitopsy/index.journal aside to continue from index.json",
                details={"journal": str(self.journal_path), "valid_bytes": length})
        os.ftruncate(fd, length)  # a torn final line from an abrupt exit

    def _reload(self, fd: int, index_sig: tuple[int, int, int] | None) -> _State:
        raw = None
        if index_sig is not None:
            try:
                raw = _read_file(self.index_path)
            except OSError as exc:
                raise SinkError("the vault index could not be read; nothing was changed",
                                details={"index": str(self.index_path)}) from exc
        journal = _read_fd(fd, 0, os.fstat(fd).st_size)
        state, end, corrupt = self._load(raw, journal, index_sig)
        if state.epoch is None:
            if corrupt:
                self._cut(fd, 0, True)
            state.epoch = secrets.token_hex(8)
            os.ftruncate(fd, 0)
            header = _header(state.epoch)
            _write_fd(fd, header)
            state.jlen, state.records = len(header), 0
        elif end < len(journal):
            self._cut(fd, end, corrupt)
        self._resolve(state, fd)
        if not state.present:
            self._recover_lost(state)
        self._state = state
        return state

    def _resolve(self, state: _State, fd: int) -> None:
        """Settle intents an abruptly ended writer left open, and journal the outcome."""
        txn = Txn(self, state, fd)
        for key, record in list(state.pending.items()):
            del state.pending[key]
            txn.open[key] = record
            if self.settled(record):
                txn.commit(key)
            else:
                txn.abort(key)

    def _recover_lost(self, state: _State) -> None:
        """Register generated notes found on disk for keys the journal does not know."""
        found: dict[str, list[tuple[str, tuple[str, str | None, str | None]]]] = {}
        incoming: set[str] = set()
        for rel, is_incoming in scan_notes(self.root):
            if is_incoming:
                incoming.add(rel)
                continue
            seen = self.inspect(rel)
            ident = note_identity(seen.data) if seen.state == "file" and seen.data else None
            if ident is None or rel.rsplit("-", 1)[-1][:10] != ident[0][:10]:
                continue  # not a note this sink generated for the key it names
            if ident[0] not in state.entries:
                found.setdefault(ident[0], []).append((rel, ident))
        for key, notes in found.items():
            (main, ident), *rest = sorted(notes)
            others = [rel for rel, _ in rest]
            entry: Entry = {"artifact_id": ident[2], "content_hash": ident[1],
                            "file_hash": None, "path": main, "proof": OBSERVED}
            side = main[: -len(".md")] + ".incoming.md"
            if side in incoming:
                entry["incoming"] = {"file_hash": None, "path": side}
            if others:
                entry["orphans"] = [{"file_hash": None, "path": rel} for rel in others]
            state.entries[key] = entry
            state.dirty = True

    def _checkpoint(self, txn: Txn) -> None:
        """Fold the journal into ``index.json`` and restart the journal (lock held)."""
        state = txn.state
        text = json.dumps({"version": INDEX_VERSION,
                           "entries": dict(sorted(state.entries.items()))},
                          indent=2, sort_keys=True) + "\n"
        self.write(self.index_path, text)
        state.present, state.dirty = True, False
        state.index_sig = _sig(self.index_path)
        state.epoch = secrets.token_hex(8)
        header = _header(state.epoch)
        os.ftruncate(txn.fd, 0)
        _write_fd(txn.fd, header)
        state.jlen, state.records = len(header), 0


def _flush_error(exc: Exception) -> Exception:
    if isinstance(exc, SinkError):
        return exc
    return SinkError("the vault index could not be updated; every acknowledged change is "
                     "journaled and is applied by the next write",
                     details={"error": type(exc).__name__, "message": str(exc)[:200]})


def scan_notes(root: Path, limit: int | None = None) -> Iterator[tuple[str, bool]]:
    """``(rel, is_incoming)`` of note-named files two levels deep; links are never followed."""
    cap = MAX_SCAN_ENTRIES if limit is None else limit
    seen = 0
    try:
        top = os.scandir(root)
    except (FileNotFoundError, NotADirectoryError):
        return
    with top:
        for folder in top:
            seen += 1
            if seen > cap:
                raise _scan_limit(root, cap)
            try:
                if folder.name.startswith(".") or _is_link(folder.stat(follow_symlinks=False)) \
                        or not folder.is_dir(follow_symlinks=False):
                    continue
                inner = os.scandir(folder.path)
            except OSError:
                continue
            with inner:
                for item in inner:
                    seen += 1
                    if seen > cap:
                        raise _scan_limit(root, cap)
                    match = _NOTE.match(item.name)
                    if match is None or item.name.startswith("."):
                        continue
                    try:
                        if not item.is_file(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    yield f"{folder.name}/{item.name}", bool(match["incoming"])


def _scan_limit(root: Path, cap: int) -> SinkError:
    return SinkError(
        "the vault index is missing and the vault is too large to re-register its notes "
        "safely; restore .aitopsy/index.json from a backup",
        details={"root": str(root), "limit": cap})


__all__ = [
    "INDEX_VERSION",
    "OBSERVED",
    "RECEIPT",
    "Seen",
    "Txn",
    "VaultStore",
    "classify",
    "digest",
    "entry_digest",
    "note_identity",
    "proven",
    "safe_rel",
    "scan_notes",
    "temp_path",
    "vault_store",
    "write_atomic",
]
