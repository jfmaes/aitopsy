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
import shutil
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aitopsy.errors import UsageError
from aitopsy.remote.bundle import (
    DEFAULT_MAX_EXPANDED_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    pack_machine_dir,
    unpack_machine_bundle,
    validate_generation_id,
    validate_machine_name,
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
        self._lane_marker = self.root / ".aitopsy-lane"
        self._lock = threading.RLock()
        self._machine_locks: dict[str, _RWLock] = {}
        for d in (self.root, self.staging_dir, self.generations_dir, self.pointers_dir):
            d.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(d, 0o700)
        self._verify_or_init_lane_marker()
        self._sweep_staging()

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
                _atomic_write_json(self._pointer_path(machine), pointer)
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
            _atomic_write_json(self._pointer_path(machine), pointer)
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
