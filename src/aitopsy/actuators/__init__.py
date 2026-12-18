"""Actuator compilers (``A1``-``A10``) and the transactional apply/revert engine.

Compilers are pure: they turn proposals into ``PatchSet`` objects (unified diffs plus
base/new SHA-256 hashes). Only :mod:`aitopsy.actuators.apply_engine` touches disk, and
only with ``commit=True`` after explicit per-proposal consent.
"""

from aitopsy.actuators.apply_engine import (
    PatchConflictError,
    PreviewResult,
    RevertError,
    apply,
    default_backup_root,
    preview,
    revert,
)
from aitopsy.actuators.compiler_registry import compile_proposal, compile_proposal_patch
from aitopsy.actuators.diffing import CompiledPatch, apply_diff, file_patch, make_diff
from aitopsy.actuators.hook_compiler import CompiledHook, CoverageStatus, HookSpec, compile_hook
from aitopsy.actuators.rules_patcher import RuleBlock, RulesPatchResult, patch_rules
from aitopsy.actuators.skill_compiler import (
    CompiledSkill,
    InsufficientSupportError,
    SkillExample,
    SkillSpec,
    compile_skill,
)

__all__ = [
    "CompiledHook",
    "CompiledPatch",
    "CompiledSkill",
    "CoverageStatus",
    "HookSpec",
    "InsufficientSupportError",
    "PatchConflictError",
    "PreviewResult",
    "RevertError",
    "RuleBlock",
    "RulesPatchResult",
    "SkillExample",
    "SkillSpec",
    "apply",
    "apply_diff",
    "compile_hook",
    "compile_proposal",
    "compile_proposal_patch",
    "compile_skill",
    "default_backup_root",
    "file_patch",
    "make_diff",
    "patch_rules",
    "preview",
    "revert",
]
