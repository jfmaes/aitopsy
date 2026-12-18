"""Journaled change contracts for ``apply`` / ``revert`` of harness files."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PatchOp(StrEnum):
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"


@dataclass(frozen=True, slots=True)
class FilePatch:
    """One file edit with the base hash used for 3-way user-edit conflict detection."""

    target: str
    op: PatchOp
    base_hash: str | None
    new_hash: str | None
    unified_diff: str

    def __post_init__(self) -> None:
        if self.op is PatchOp.CREATE and self.base_hash is not None:
            raise ValueError("CREATE patches must not carry a base_hash")
        if self.op is PatchOp.DELETE and self.new_hash is not None:
            raise ValueError("DELETE patches must not carry a new_hash")
        if self.op is PatchOp.MODIFY and (self.base_hash is None or self.new_hash is None):
            raise ValueError("MODIFY patches require base_hash and new_hash")


@dataclass(frozen=True, slots=True)
class PatchSet:
    patch_set_id: str
    proposal_id: str
    patches: tuple[FilePatch, ...]
    context_token_delta: int = 0

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(p.target for p in self.patches)


@dataclass(frozen=True, slots=True)
class BackupRecord:
    target: str
    backup_object_hash: str | None  # None when the target did not exist
    existed: bool


@dataclass(frozen=True, slots=True)
class ApplyReceipt:
    patch_set_id: str
    journal_id: str
    applied_at: str
    backups: tuple[BackupRecord, ...]
    conflicts: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.conflicts


@dataclass(frozen=True, slots=True)
class RevertReceipt:
    journal_id: str
    reverted_at: str
    restored: tuple[str, ...]
    skipped_user_edited: tuple[str, ...] = ()


__all__ = ["ApplyReceipt", "BackupRecord", "FilePatch", "PatchOp", "PatchSet", "RevertReceipt"]
