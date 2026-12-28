"""Immutable-generation storage for a single-lane ``aitopsy server``.

Layout under ``root`` (strictly one lane per process — ``open`` OR ``private``):
    root/
      staging/                      # transient uploads; NEVER visible to MCP
      generations/<machine>/<gen>/  # immutable, verified generation payloads
      pointers/<machine>.json       # atomically replaced active/withdrawn pointer
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.changes import ServerChangeLog
from aitopsy.errors import UsageError
from aitopsy.remote.bundle import (
    DEFAULT_MAX_EXPANDED_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    pack_machine_dir,
    unpack_machine_bundle,
    validate_generation_id,
    validate_machine_name,
)
from aitopsy.remote.delta import (
    apply_delta_bundle,
    compute_delta_plan,
    compute_machine_delta_index,
)
from aitopsy.telemetry import TELEMETRY_MANIFEST_NAME, validate_machine_telemetry_dir


def _utc_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


class _RWLock:
    """Writer-preferring reader-writer lock protecting per-machine generations."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False

    @contextlib.contextmanager
    def read_lock(self) -> Iterator[None]:
        with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextlib.contextmanager
    def write_lock(self) -> Iterator[None]:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()


class ServerLaneStore:
    """Thread-safe immutable-generation store for one lane (``open`` or ``private``)."""

    def __init__(self, root: Path, *, lane: str = "open") -> None:
        if lane not in ("open", "private"):
            raise UsageError(f"server lane must be 'open' or 'private', got {lane!r}")
        self.lane = lane
        self.manifest_lane = "open" if lane == "open" else "hidden"
        self.root = root.expanduser().resolve()
        self.staging_dir = self.root / "staging"
        self.generations_dir = self.root / "generations"
        self.pointers_dir = self.root / "pointers"
        self.indexes_dir = self.root / "indexes"
        self.mcp_state_dir = self.root / "mcp_state"
        self._lane_marker = self.root / ".aitopsy-lane"
        self._lock = threading.RLock()
        self._machine_locks: dict[str, _RWLock] = {}
        self._evict_hooks: list[Callable[[str], None]] = []
        for d in (
            self.root,
            self.staging_dir,
            self.generations_dir,
            self.pointers_dir,
            self.indexes_dir,
            self.mcp_state_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(d, 0o700)
        self._verify_or_init_lane_marker()
        self._sweep_staging()
        self.change_log = ServerChangeLog(self.root / "change_log.sqlite")
        with contextlib.suppress(OSError, sqlite3.Error):
            self.reconcile_change_log()

    def add_evict_hook(self, callback: Callable[[str], None]) -> None:
        """Register a callback invoked before a machine's generations are deleted/withdrawn."""
        with self._lock:
            self._evict_hooks.append(callback)

    def _notify_evict(self, machine: str) -> None:
        for cb in list(self._evict_hooks):
            with contextlib.suppress(Exception):
                cb(machine)

    def reconcile_change_log(self) -> int:
        """Backfill or repair ``change_log.sqlite`` against committed on-disk pointers.

        Handles upgrades from pre-v0.4.0 server roots as well as any commit whose
        pointer swap succeeded before a transient SQLite lock interrupted logging.
        """
        recorded = 0
        with self._lock:
            for ptr in self.list_machines():
                if ptr.get("lane") != self.lane:
                    continue
                mach = ptr.get("machine")
                if not isinstance(mach, str):
                    continue
                status = ptr.get("status")
                gen = ptr.get("generation")
                st = self.change_log.get_machine_state(mach)
                if status == "active" and isinstance(gen, str):
                    if st is not None and st["status"] == "active" and st["generation"] == gen:
                        continue
                    gdir = self._generation_dir(mach, gen)
                    if not gdir.is_dir() or gdir.is_symlink():
                        continue
                    idx = self._load_or_build_delta_index(mach, gen)
                    new_convs = dict(idx.get("conv_digests") or {})
                    prev_convs = dict(st["convs"]) if st is not None else {}
                    recorded += self.change_log.record_diff(mach, gen, prev_convs, new_convs)
                elif status == "withdrawn":
                    if st is not None and st["status"] == "withdrawn":
                        continue
                    prev_convs = dict(st["convs"]) if st is not None else {}
                    recorded += self.change_log.record_machine_withdrawal(mach, prev_convs)
        return recorded

    def read_changes(
        self,
        *,
        since: int = 0,
        limit: int = 100,
        include_text: bool = False,
    ) -> dict[str, Any]:
        """Read the change feed against one consistent committed snapshot."""
        with self._lock:
            self.reconcile_change_log()
            committed = self.resolve_committed_machines()
            return self.change_log.read_changes(
                lane=self.lane,
                committed_machines=committed,
                since=since,
                limit=limit,
                include_text=include_text,
            )

    def _verify_or_init_lane_marker(self) -> None:
        if self._lane_marker.is_symlink():
            raise UsageError(f"symlinked lane marker refused: {self._lane_marker}")
        if self._lane_marker.is_file():
            try:
                data = json.loads(self._lane_marker.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise UsageError(f"unreadable server lane marker: {exc}") from exc
            recorded = data.get("lane") if isinstance(data, dict) else None
            if recorded != self.lane:
                raise UsageError(
                    f"server root {self.root} is bound to lane {recorded!r}; "
                    f"refusing to start --lane {self.lane} against it"
                )
            return
        # Refuse binding an unmarked root that already contains foreign-lane pointers
        for p in self.pointers_dir.glob("*.json"):
            if p.is_file() and not p.is_symlink():
                try:
                    ptr = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    ptr = None
                if isinstance(ptr, dict) and ptr.get("lane") not in (None, self.lane):
                    raise UsageError(
                        f"server root {self.root} already holds lane {ptr.get('lane')!r} "
                        f"pointers; refusing to start --lane {self.lane} against it"
                    )
        _atomic_write_json(self._lane_marker, {"lane": self.lane})

    def _sweep_staging(self) -> None:
        for entry in list(self.staging_dir.iterdir()):
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    entry.unlink()

    def _pointer_path(self, machine: str) -> Path:
        validate_machine_name(machine)
        return self.pointers_dir / f"{machine}.json"

    def _generation_dir(self, machine: str, generation: str) -> Path:
        validate_machine_name(machine)
        validate_generation_id(generation)
        return self.generations_dir / machine / generation

    def mcp_state_path(self, machine: str) -> Path:
        validate_machine_name(machine)
        return self.mcp_state_dir / f"{machine}.json"

    def _remove_mcp_state(self, machine: str) -> None:
        sp = self.mcp_state_path(machine)
        if sp.exists() and not sp.is_symlink():
            with contextlib.suppress(OSError):
                sp.unlink()
        for tmp in self.mcp_state_dir.glob(f".{machine}.json.*.tmp"):
            if tmp.is_file() and not tmp.is_symlink():
                with contextlib.suppress(OSError):
                    tmp.unlink()

    def machine_write_lock(self, machine: str) -> contextlib.AbstractContextManager[None]:
        """Acquire exclusive per-machine write lock (outer lock before ``self._lock``)."""
        validate_machine_name(machine)
        return self._machine_rwlock(machine).write_lock()

    def commit_staged_generation_locked(
        self,
        machine: str,
        generation: str,
        stage_dir: Path,
        *,
        origin: str = "mcp_ingest",
    ) -> dict[str, Any]:
        """Commit an already-verified ``stage_dir`` while holding ``machine_write_lock``."""
        validate_machine_name(machine)
        validate_generation_id(generation)
        final_dir = self._generation_dir(machine, generation)
        with self._lock:
            current = self.get_pointer(machine)
            cur_epoch = self._pointer_epoch(current)
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            if not final_dir.exists():
                os.replace(stage_dir, final_dir)
            else:
                ok_ex, _reason_ex = validate_machine_telemetry_dir(
                    self.root,
                    final_dir,
                    expected_lane=self.manifest_lane,
                    machine_name=machine,
                    verify_markdown_digest=True,
                )
                if not ok_ex:
                    shutil.rmtree(final_dir, ignore_errors=True)
                    os.replace(stage_dir, final_dir)
            next_epoch = cur_epoch + 1
            pointer: dict[str, Any] = {
                "machine": machine,
                "lane": self.lane,
                "generation": generation,
                "status": "active",
                "epoch": next_epoch,
                "updated_at": _utc_now(),
                "bundle_sha256": None,
                "origin": origin,
            }
            prev_gen_for_log = (
                str(current["generation"])
                if isinstance(current, dict)
                and current.get("status") == "active"
                and isinstance(current.get("generation"), str)
                else None
            )
            prev_convs: dict[str, str] = {}
            if prev_gen_for_log:
                with contextlib.suppress(OSError, UsageError):
                    prev_convs = dict(
                        self._load_or_build_delta_index(machine, prev_gen_for_log).get(
                            "conv_digests"
                        )
                        or {}
                    )
            _atomic_write_json(self._pointer_path(machine), pointer)
            new_convs: dict[str, str] | None = None
            with contextlib.suppress(OSError, UsageError):
                idx = compute_machine_delta_index(final_dir, expected_lane=self.manifest_lane)
                new_convs = dict(idx.get("conv_digests") or {})
                _atomic_write_json(self._index_path(machine, generation), idx)
            if new_convs is not None:
                with contextlib.suppress(OSError, sqlite3.Error):
                    self.change_log.record_diff(machine, generation, prev_convs, new_convs)
            self._gc_old_indexes(machine, generation)
            self._notify_evict(machine)
            mach_gen_root = self.generations_dir / machine
            if mach_gen_root.is_dir():
                for old in list(mach_gen_root.iterdir()):
                    if old.name != generation and old.is_dir() and not old.is_symlink():
                        shutil.rmtree(old, ignore_errors=True)
            return {**pointer, "committed": True, "noop": False}

    def _index_path(self, machine: str, generation: str) -> Path:
        validate_machine_name(machine)
        validate_generation_id(generation)
        return self.indexes_dir / f"{machine}-{generation}.json"

    def _load_or_build_delta_index(self, machine: str, generation: str) -> dict[str, Any]:
        idx_path = self._index_path(machine, generation)
        if idx_path.is_file() and not idx_path.is_symlink():
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("files"), dict):
                    return data
            except (OSError, ValueError):
                pass
        gdir = self._generation_dir(machine, generation)
        built = compute_machine_delta_index(gdir, expected_lane=self.manifest_lane)
        with contextlib.suppress(OSError):
            _atomic_write_json(idx_path, built)
        return built

    def _gc_old_indexes(self, machine: str, keep_generation: str | None) -> None:
        pat = re.compile(rf"^{re.escape(machine)}-[0-9a-f]{{64}}\.json$")
        keep_name = f"{machine}-{keep_generation}.json" if keep_generation else None
        if not self.indexes_dir.is_dir():
            return
        for entry in list(self.indexes_dir.iterdir()):
            if not pat.match(entry.name):
                continue
            if keep_name and entry.name == keep_name:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()

    def get_pointer(self, machine: str) -> dict[str, Any] | None:
        p = self._pointer_path(machine)
        with self._lock:
            if not p.is_file() or p.is_symlink():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None

    def list_machines(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._lock:
            if not self.pointers_dir.is_dir():
                return []
            for p in sorted(self.pointers_dir.glob("*.json"), key=lambda x: x.name.lower()):
                if p.is_symlink() or not p.is_file():
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(data, dict) and isinstance(data.get("machine"), str):
                    rows.append(data)
        rows.sort(key=lambda r: str(r.get("machine", "")).lower())
        return rows

    def resolve_committed_machines(self) -> dict[str, Path]:
        """Return ``{machine: generation_dir}`` for active committed pointers ONLY.

        ``staging/``, withdrawn machines, foreign-lane pointers, and uncommitted
        generations are invisible.
        """
        resolved: dict[str, Path] = {}
        with self._lock:
            for ptr in self.list_machines():
                if ptr.get("status") != "active" or ptr.get("lane") != self.lane:
                    continue
                mach = ptr.get("machine")
                gen = ptr.get("generation")
                if not isinstance(mach, str) or not isinstance(gen, str):
                    continue
                try:
                    gdir = self._generation_dir(mach, gen)
                except UsageError:
                    continue
                if gdir.is_dir() and not gdir.is_symlink():
                    resolved[mach] = gdir
        return resolved

    def _machine_rwlock(self, machine: str) -> _RWLock:
        with self._lock:
            rw = self._machine_locks.get(machine)
            if rw is None:
                rw = _RWLock()
                self._machine_locks[machine] = rw
            return rw

    @staticmethod
    def _pointer_epoch(ptr: dict[str, Any] | None) -> int:
        if not isinstance(ptr, dict):
            return 0
        raw = ptr.get("epoch")
        return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else 0

    def commit_bundle(
        self,
        machine: str,
        generation: str,
        bundle_bytes: bytes,
        *,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
    ) -> dict[str, Any]:
        """Stage, validate, install immutably, and atomically swap the machine pointer."""
        validate_machine_name(machine)
        validate_generation_id(generation)

        with self._lock:
            existing = self.get_pointer(machine)
            start_epoch = self._pointer_epoch(existing)
            if (
                existing is not None
                and existing.get("status") == "active"
                and existing.get("generation") == generation
                and self._generation_dir(machine, generation).is_dir()
            ):
                return {
                    "machine": machine,
                    "lane": self.lane,
                    "generation": generation,
                    "status": "active",
                    "committed": False,
                    "noop": True,
                    "epoch": start_epoch,
                    "bundle_sha256": existing.get("bundle_sha256"),
                }

        stage_dir = self.staging_dir / f"{machine}-{uuid.uuid4().hex}"
        try:
            stage_dir.mkdir(parents=True, exist_ok=False)
            unpack_machine_bundle(
                bundle_bytes,
                stage_dir,
                expected_lane=self.manifest_lane,
                max_upload_bytes=max_upload_bytes,
                max_expanded_bytes=max_expanded_bytes,
            )

            manifest_path = stage_dir / TELEMETRY_MANIFEST_NAME
            if not manifest_path.is_file():
                raise UsageError("sync bundle missing .telemetry.manifest.json")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise UsageError(f"unreadable .telemetry.manifest.json: {exc}") from exc
            if not isinstance(manifest, dict):
                raise UsageError("invalid .telemetry.manifest.json")
            if manifest.get("lane") != self.manifest_lane:
                raise UsageError(
                    f"lane mismatch: server expects {self.manifest_lane!r} "
                    f"(--lane {self.lane}), bundle has {manifest.get('lane')!r}"
                )
            if manifest.get("machine") != machine:
                raise UsageError(
                    f"machine mismatch: URL has {machine!r}, manifest has "
                    f"{manifest.get('machine')!r}"
                )
            if manifest.get("generation") != generation:
                raise UsageError(
                    f"generation mismatch: URL has {generation!r}, manifest has "
                    f"{manifest.get('generation')!r}"
                )

            ok, reason = validate_machine_telemetry_dir(
                self.root,
                stage_dir,
                expected_lane=self.manifest_lane,
                machine_name=machine,
                verify_markdown_digest=True,
            )
            if not ok:
                raise UsageError(f"bundle failed telemetry verification: {reason}")

            bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
            final_dir = self._generation_dir(machine, generation)
            with self._machine_rwlock(machine).write_lock(), self._lock:
                current = self.get_pointer(machine)
                cur_epoch = self._pointer_epoch(current)
                if (
                    current is not None
                    and cur_epoch != start_epoch
                    and current.get("status") == "withdrawn"
                ):
                    raise UsageError(
                        f"machine {machine!r} was withdrawn while upload was in progress",
                        details={"http_status": 409, "machine": machine},
                    )
                final_dir.parent.mkdir(parents=True, exist_ok=True)
                if not final_dir.exists():
                    os.replace(stage_dir, final_dir)
                else:
                    # Verify existing immutable directory still passes full verification
                    ok_ex, _reason_ex = validate_machine_telemetry_dir(
                        self.root,
                        final_dir,
                        expected_lane=self.manifest_lane,
                        machine_name=machine,
                        verify_markdown_digest=True,
                    )
                    if not ok_ex:
                        shutil.rmtree(final_dir, ignore_errors=True)
                        os.replace(stage_dir, final_dir)
                next_epoch = cur_epoch + 1
                pointer = {
                    "machine": machine,
                    "lane": self.lane,
                    "generation": generation,
                    "status": "active",
                    "epoch": next_epoch,
                    "updated_at": _utc_now(),
                    "bundle_sha256": bundle_sha,
                }
                prev_gen_for_log = (
                    str(current["generation"])
                    if isinstance(current, dict)
                    and current.get("status") == "active"
                    and isinstance(current.get("generation"), str)
                    else None
                )
                prev_convs: dict[str, str] = {}
                if prev_gen_for_log:
                    with contextlib.suppress(OSError, UsageError):
                        prev_convs = dict(
                            self._load_or_build_delta_index(machine, prev_gen_for_log).get(
                                "conv_digests"
                            )
                            or {}
                        )
                _atomic_write_json(self._pointer_path(machine), pointer)
                self._remove_mcp_state(machine)
                # Cache delta index for fast subsequent incremental pushes
                new_convs: dict[str, str] | None = None
                with contextlib.suppress(OSError, UsageError):
                    idx = compute_machine_delta_index(
                        final_dir, expected_lane=self.manifest_lane
                    )
                    new_convs = dict(idx.get("conv_digests") or {})
                    _atomic_write_json(self._index_path(machine, generation), idx)
                if new_convs is not None:
                    with contextlib.suppress(OSError, sqlite3.Error):
                        self.change_log.record_diff(machine, generation, prev_convs, new_convs)
                self._gc_old_indexes(machine, generation)
                self._notify_evict(machine)
                # GC superseded generations for this machine while holding exclusive write lock
                mach_gen_root = self.generations_dir / machine
                if mach_gen_root.is_dir():
                    for old in list(mach_gen_root.iterdir()):
                        if old.name != generation and old.is_dir() and not old.is_symlink():
                            shutil.rmtree(old, ignore_errors=True)
                return {**pointer, "committed": True, "noop": False}
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def plan_delta(
        self,
        machine: str,
        generation: str,
        client_files: dict[str, str],
        client_convs: dict[str, str],
    ) -> dict[str, Any]:
        """Negotiate which files & conversations are missing relative to committed base."""
        validate_machine_name(machine)
        validate_generation_id(generation)
        with self._machine_rwlock(machine).read_lock():
            with self._lock:
                ptr = self.get_pointer(machine)
                if (
                    ptr is None
                    or ptr.get("status") != "active"
                    or ptr.get("lane") != self.lane
                    or not isinstance(ptr.get("generation"), str)
                ):
                    return {
                        "machine": machine,
                        "lane": self.lane,
                        "already_committed": False,
                        "need_full": True,
                        "base_generation": None,
                    }
                base_gen = str(ptr["generation"])
                if base_gen == generation and self._generation_dir(machine, base_gen).is_dir():
                    return {
                        "machine": machine,
                        "lane": self.lane,
                        "already_committed": True,
                        "need_full": False,
                        "base_generation": base_gen,
                        "needed_files": [],
                        "delete_files": [],
                        "needed_convs": [],
                        "delete_convs": [],
                        "unchanged_files": len(client_files),
                        "unchanged_convs": len(client_convs),
                    }
                base_dir = self._generation_dir(machine, base_gen)
                if not base_dir.is_dir() or base_dir.is_symlink():
                    return {
                        "machine": machine,
                        "lane": self.lane,
                        "already_committed": False,
                        "need_full": True,
                        "base_generation": None,
                    }
            base_idx = self._load_or_build_delta_index(machine, base_gen)
            diff = compute_delta_plan(
                base_idx,
                client_files,
                client_convs,
                expected_lane=self.manifest_lane,
            )
            return {
                "machine": machine,
                "lane": self.lane,
                "already_committed": False,
                "need_full": False,
                "base_generation": base_gen,
                **diff,
            }

    def commit_delta(
        self,
        machine: str,
        base_generation: str,
        generation: str,
        delta_bytes: bytes,
        *,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
    ) -> dict[str, Any]:
        """Apply a delta bundle onto committed ``base_generation`` and atomically swap pointer."""
        validate_machine_name(machine)
        validate_generation_id(base_generation)
        validate_generation_id(generation)

        with self._lock:
            existing = self.get_pointer(machine)
            start_epoch = self._pointer_epoch(existing)
            if (
                existing is not None
                and existing.get("status") == "active"
                and existing.get("generation") == generation
                and self._generation_dir(machine, generation).is_dir()
            ):
                return {
                    "machine": machine,
                    "lane": self.lane,
                    "generation": generation,
                    "status": "active",
                    "committed": False,
                    "noop": True,
                    "mode": "delta",
                    "epoch": start_epoch,
                    "bundle_sha256": existing.get("bundle_sha256"),
                }
            if (
                existing is None
                or existing.get("status") != "active"
                or existing.get("generation") != base_generation
            ):
                raise UsageError(
                    f"delta base generation {base_generation!r} is no longer current for "
                    f"{machine!r}",
                    details={"http_status": 409, "machine": machine},
                )
            base_dir = self._generation_dir(machine, base_generation)
            if not base_dir.is_dir() or base_dir.is_symlink():
                raise UsageError(
                    f"base generation directory missing for {machine!r}",
                    details={"http_status": 409, "machine": machine},
                )

        stage_dir = self.staging_dir / f"{machine}-delta-{uuid.uuid4().hex}"
        try:
            with self._machine_rwlock(machine).read_lock():
                applied = apply_delta_bundle(
                    base_dir,
                    stage_dir,
                    delta_bytes,
                    expected_lane=self.manifest_lane,
                    expected_machine=machine,
                    expected_generation=generation,
                    expected_base_generation=base_generation,
                    max_upload_bytes=max_upload_bytes,
                    max_expanded_bytes=max_expanded_bytes,
                )

            ok, reason = validate_machine_telemetry_dir(
                self.root,
                stage_dir,
                expected_lane=self.manifest_lane,
                machine_name=machine,
                verify_markdown_digest=True,
            )
            if not ok:
                raise UsageError(f"reconstructed delta failed verification: {reason}")

            delta_sha = hashlib.sha256(delta_bytes).hexdigest()
            final_dir = self._generation_dir(machine, generation)
            with self._machine_rwlock(machine).write_lock(), self._lock:
                current = self.get_pointer(machine)
                cur_epoch = self._pointer_epoch(current)
                if (
                    current is None
                    or current.get("status") != "active"
                    or current.get("generation") != base_generation
                    or cur_epoch != start_epoch
                ):
                    raise UsageError(
                        f"machine {machine!r} changed while delta was being staged",
                        details={"http_status": 409, "machine": machine},
                    )
                final_dir.parent.mkdir(parents=True, exist_ok=True)
                if not final_dir.exists():
                    os.replace(stage_dir, final_dir)
                else:
                    shutil.rmtree(final_dir, ignore_errors=True)
                    os.replace(stage_dir, final_dir)
                next_epoch = cur_epoch + 1
                pointer = {
                    "machine": machine,
                    "lane": self.lane,
                    "generation": generation,
                    "status": "active",
                    "epoch": next_epoch,
                    "updated_at": _utc_now(),
                    "bundle_sha256": delta_sha,
                }
                prev_convs: dict[str, str] = {}
                with contextlib.suppress(OSError, UsageError):
                    prev_convs = dict(
                        self._load_or_build_delta_index(machine, base_generation).get(
                            "conv_digests"
                        )
                        or {}
                    )
                _atomic_write_json(self._pointer_path(machine), pointer)
                self._remove_mcp_state(machine)
                new_convs: dict[str, str] | None = None
                with contextlib.suppress(OSError, UsageError):
                    idx = compute_machine_delta_index(
                        final_dir, expected_lane=self.manifest_lane
                    )
                    new_convs = dict(idx.get("conv_digests") or {})
                    _atomic_write_json(self._index_path(machine, generation), idx)
                if new_convs is not None:
                    with contextlib.suppress(OSError, sqlite3.Error):
                        self.change_log.record_diff(machine, generation, prev_convs, new_convs)
                self._gc_old_indexes(machine, generation)
                self._notify_evict(machine)
                mach_gen_root = self.generations_dir / machine
                if mach_gen_root.is_dir():
                    for old in list(mach_gen_root.iterdir()):
                        if old.name != generation and old.is_dir() and not old.is_symlink():
                            shutil.rmtree(old, ignore_errors=True)
                return {
                    **pointer,
                    "committed": True,
                    "noop": False,
                    "mode": "delta",
                    "upserted_convs": applied["upserted_convs"],
                    "deleted_convs": applied["deleted_convs"],
                    "upserted_files": applied["upserted_files"],
                    "deleted_files": applied["deleted_files"],
                }
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def withdraw_machine(self, machine: str) -> dict[str, Any]:
        """Atomically record a withdrawal tombstone AND erase stored generations on disk."""
        validate_machine_name(machine)
        with self._machine_rwlock(machine).write_lock(), self._lock:
            current = self.get_pointer(machine)
            next_epoch = self._pointer_epoch(current) + 1
            pointer = {
                "machine": machine,
                "lane": self.lane,
                "generation": None,
                "status": "withdrawn",
                "epoch": next_epoch,
                "updated_at": _utc_now(),
                "bundle_sha256": None,
            }
            prev_convs: dict[str, str] = {}
            if (
                isinstance(current, dict)
                and current.get("status") == "active"
                and isinstance(current.get("generation"), str)
            ):
                with contextlib.suppress(OSError, UsageError):
                    prev_convs = dict(
                        self._load_or_build_delta_index(machine, str(current["generation"])).get(
                            "conv_digests"
                        )
                        or {}
                    )
            _atomic_write_json(self._pointer_path(machine), pointer)
            self._remove_mcp_state(machine)
            with contextlib.suppress(OSError, sqlite3.Error):
                self.change_log.record_machine_withdrawal(machine, prev_convs)
            self._gc_old_indexes(machine, None)
            self._notify_evict(machine)
            mach_gen_root = self.generations_dir / machine
            if mach_gen_root.exists() and not mach_gen_root.is_symlink():
                shutil.rmtree(mach_gen_root, ignore_errors=True)
            return pointer

    def pack_committed_generation(
        self,
        machine: str,
        generation: str,
        *,
        max_expanded_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
    ) -> tuple[bytes, str] | None:
        """Pack and return the active committed generation for ``machine``."""
        validate_machine_name(machine)
        validate_generation_id(generation)
        with self._machine_rwlock(machine).read_lock():
            with self._lock:
                ptr = self.get_pointer(machine)
                if (
                    ptr is None
                    or ptr.get("status") != "active"
                    or ptr.get("lane") != self.lane
                    or ptr.get("generation") != generation
                ):
                    return None
                gdir = self._generation_dir(machine, generation)
                if not gdir.is_dir() or gdir.is_symlink():
                    return None
            return pack_machine_dir(
                gdir,
                expected_lane=self.manifest_lane,
                max_expanded_bytes=max_expanded_bytes,
            )


__all__ = ["ServerLaneStore"]
