"""Transactional local patch engine: ``preview`` / ``apply`` / ``revert``.

* ``preview`` re-hashes every target, proves each diff reproduces its ``new_hash``,
  and reports conflicts (target mutated since the proposal) without writing anything.
* ``apply(..., commit=False)`` is a pure dry run returning the preview (zero writes).
* ``apply(..., commit=True)`` writes SHA-256-addressed, re-verified backups plus a
  manifest under ``<backup_root>/<apply_id>/``, then atomically replaces each target
  (temp file + ``os.replace``). Any failure mid-apply restores already-written files.
* ``revert`` verifies backup digests, skips targets the user edited after apply
  (unless ``force``), and atomically restores the exact original bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from aitopsy.actuators.diffing import apply_diff
from aitopsy.domain.change import (
    ApplyReceipt,
    BackupRecord,
    FilePatch,
    PatchOp,
    PatchSet,
    RevertReceipt,
)
from aitopsy.errors import InvariantError, UsageError, VerificationError

MANIFEST = "manifest.json"


class PatchConflictError(VerificationError):
    code = "patch_conflict"


class RevertError(VerificationError):
    code = "revert_failed"


@dataclass(frozen=True, slots=True)
class FilePreview:
    target: str
    op: PatchOp
    current_hash: str | None
    base_ok: bool
    conflict: str | None
    unified_diff: str


@dataclass(frozen=True, slots=True)
class PreviewResult:
    patch_set_id: str
    files: tuple[FilePreview, ...]

    @property
    def conflicts(self) -> tuple[str, ...]:
        return tuple(f"{f.target}: {f.conflict}" for f in self.files if f.conflict)

    @property
    def ok(self) -> bool:
        return not self.conflicts

    @property
    def diff(self) -> str:
        return "".join(f.unified_diff for f in self.files)


@dataclass(frozen=True, slots=True)
class _Step:
    patch: FilePatch
    path: Path
    old: bytes | None
    new: bytes | None


def default_backup_root(root: str | Path) -> Path:
    return Path(root) / ".aitopsy" / "backups"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _resolve(root: Path, target: str) -> Path:
    rel = Path(target)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise UsageError(f"patch target must be a relative path inside the root: {target!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise UsageError(f"patch target escapes the root: {target!r}")
    return path


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".aitopsy-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check(patch: FilePatch, path: Path) -> tuple[_Step | None, FilePreview]:
    old = _read(path)
    current = _sha(old) if old is not None else None
    conflict: str | None = None
    new: bytes | None = None
    if patch.op is PatchOp.CREATE:
        base_ok = old is None
        conflict = None if base_ok else "target already exists"
    else:
        base_ok = current is not None and current == patch.base_hash
        if not base_ok:
            conflict = "target missing" if old is None else "target changed since proposal"
    if conflict is None and patch.op is not PatchOp.DELETE:
        try:
            text = apply_diff("" if old is None else old.decode("utf-8"), patch.unified_diff)
            new = text.encode("utf-8")
        except (UnicodeDecodeError, InvariantError) as exc:
            conflict = f"diff does not apply: {exc}"
        else:
            if _sha(new) != patch.new_hash:
                conflict = "diff does not reproduce new_hash"
    preview = FilePreview(patch.target, patch.op, current, base_ok, conflict, patch.unified_diff)
    step = _Step(patch, path, old, new) if conflict is None else None
    return step, preview


def _plan(patch_set: PatchSet, root: Path) -> tuple[list[_Step], PreviewResult]:
    targets = [p.target for p in patch_set.patches]
    if len(set(targets)) != len(targets):
        raise UsageError(f"patch set {patch_set.patch_set_id} touches a target twice")
    steps, previews = [], []
    for patch in patch_set.patches:
        step, preview = _check(patch, _resolve(root, patch.target))
        previews.append(preview)
        if step is not None:
            steps.append(step)
    return steps, PreviewResult(patch_set.patch_set_id, tuple(previews))


def preview(patch_set: PatchSet, *, root: str | Path | None = None) -> PreviewResult:
    """Unified-diff preview with hash verification. Never writes."""
    return _plan(patch_set, Path(root) if root is not None else Path.cwd())[1]


def _write_manifest(jdir: Path, manifest: dict[str, object]) -> None:
    data = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    _atomic_write(jdir / MANIFEST, data)


def _restore(step: _Step) -> None:
    if step.old is None:
        step.path.unlink(missing_ok=True)
    else:
        _atomic_write(step.path, step.old)


def apply(
    patch_set: PatchSet,
    backup_root: str | Path,
    commit: bool = False,
    *,
    root: str | Path | None = None,
) -> PreviewResult | ApplyReceipt:
    """Dry-run preview unless ``commit=True``; then journal, back up, and apply atomically."""
    base = Path(root) if root is not None else Path.cwd()
    steps, pv = _plan(patch_set, base)
    if not commit:
        return pv
    if not pv.ok:
        raise PatchConflictError(
            f"patch set {patch_set.patch_set_id} conflicts with the working tree",
            details={"conflicts": list(pv.conflicts)},
        )
    apply_id = f"ap-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(4)}"
    jdir = Path(backup_root) / apply_id
    (jdir / "objects").mkdir(parents=True, exist_ok=False)
    backups: list[BackupRecord] = []
    for step in steps:
        digest = None
        if step.old is not None:
            digest = _sha(step.old)
            obj = jdir / "objects" / digest
            _atomic_write(obj, step.old)
            if _sha(obj.read_bytes()) != digest:
                raise InvariantError(f"backup verification failed for {step.patch.target}")
        backups.append(BackupRecord(step.patch.target, digest, step.old is not None))
    applied_at = _now()
    manifest: dict[str, object] = {
        "apply_id": apply_id,
        "patch_set_id": patch_set.patch_set_id,
        "proposal_id": patch_set.proposal_id,
        "applied_at": applied_at,
        "status": "applying",
        "entries": [
            {
                "target": s.patch.target,
                "op": s.patch.op.value,
                "existed": s.old is not None,
                "backup_hash": None if s.old is None else _sha(s.old),
                "new_hash": s.patch.new_hash,
            }
            for s in steps
        ],
    }
    _write_manifest(jdir, manifest)
    done: list[_Step] = []
    try:
        for step in steps:
            if step.new is None:
                step.path.unlink()
            else:
                _atomic_write(step.path, step.new)
            done.append(step)
    except BaseException:
        for step in reversed(done):
            _restore(step)
        manifest["status"] = "rolled_back"
        _write_manifest(jdir, manifest)
        raise
    manifest["status"] = "applied"
    _write_manifest(jdir, manifest)
    return ApplyReceipt(patch_set.patch_set_id, apply_id, applied_at, tuple(backups))


def revert(
    receipt_or_id: ApplyReceipt | str,
    backup_root: str | Path,
    *,
    root: str | Path | None = None,
    force: bool = False,
) -> RevertReceipt:
    """Restore SHA-256-verified backups atomically; skip user-edited targets unless forced."""
    base = Path(root) if root is not None else Path.cwd()
    jid = receipt_or_id.journal_id if isinstance(receipt_or_id, ApplyReceipt) else receipt_or_id
    if not jid or "/" in jid or "\\" in jid or jid in (".", ".."):
        raise UsageError(f"invalid apply id {jid!r}")
    jdir = Path(backup_root) / jid
    try:
        manifest = json.loads((jdir / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RevertError(f"no apply journal {jid} under the backup root") from exc
    status = manifest.get("status")
    if status != "applied" and not (force and status == "partially_reverted"):
        hint = " (pass force=True to finish it)" if status == "partially_reverted" else ""
        raise RevertError(
            f"apply {jid} is {status!r}; only 'applied' reverts{hint}",
            details={"journal_id": jid, "status": status},
        )
    entries = manifest["entries"]
    blobs: dict[str, bytes] = {}
    for entry in entries:
        if entry["existed"]:
            data = (jdir / "objects" / entry["backup_hash"]).read_bytes()
            if _sha(data) != entry["backup_hash"]:
                raise RevertError(f"backup for {entry['target']} failed SHA-256 verification")
            blobs[entry["target"]] = data
    restored: list[str] = []
    skipped: list[str] = []
    for entry in reversed(entries):
        path = _resolve(base, entry["target"])
        current = _read(path)
        current_hash = None if current is None else _sha(current)
        if current_hash == entry["backup_hash"]:  # already restored (e.g. a partial revert)
            restored.append(entry["target"])
            continue
        if current_hash != entry["new_hash"] and not force:
            skipped.append(entry["target"])
            continue
        if entry["existed"]:
            _atomic_write(path, blobs[entry["target"]])
            if _sha(path.read_bytes()) != entry["backup_hash"]:
                raise RevertError(f"restored bytes for {entry['target']} do not verify")
        else:
            path.unlink(missing_ok=True)
        restored.append(entry["target"])
    reverted_at = _now()
    manifest["status"] = "reverted" if not skipped else "partially_reverted"
    manifest["reverted_at"] = reverted_at
    manifest["skipped_user_edited"] = skipped
    _write_manifest(jdir, manifest)
    return RevertReceipt(jid, reverted_at, tuple(reversed(restored)), tuple(reversed(skipped)))


__all__ = [
    "FilePreview",
    "PatchConflictError",
    "PreviewResult",
    "RevertError",
    "apply",
    "default_backup_root",
    "preview",
    "revert",
]
