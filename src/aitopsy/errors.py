"""Typed error hierarchy with a deterministic mapping onto CLI exit codes.

Exit codes are a frozen public contract (see docs/SOFTWARE_PLAN.md section 2):

    0  success
    2  usage or configuration error
    3  missing dependency or access/permission problem
    4  incomplete coverage or failed verification invariant
    5  retryable backend or sink failure
    6  policy or budget block

``1`` is reserved for unexpected internal bugs (an exception that is not an
``AitopsyError``); typed errors never produce it.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any


class ExitCode(IntEnum):
    OK = 0
    INTERNAL = 1
    USAGE = 2
    DEPENDENCY = 3
    VERIFICATION = 4
    RETRYABLE = 5
    POLICY = 6


class AitopsyError(Exception):
    """Base class for every expected, user-facing failure."""

    exit_code: ExitCode = ExitCode.USAGE
    code: str = "aitopsy_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "exit_code": int(self.exit_code),
            "details": self.details,
        }


# -- exit 2: usage / configuration -------------------------------------------------
class UsageError(AitopsyError):
    exit_code = ExitCode.USAGE
    code = "usage_error"


class ConfigError(UsageError):
    code = "config_error"


class CommandNotImplementedError(UsageError):
    code = "command_not_implemented"


# -- exit 3: missing dependency / access -----------------------------------------
class MissingDependencyError(AitopsyError):
    exit_code = ExitCode.DEPENDENCY
    code = "missing_dependency"


class AccessError(MissingDependencyError):
    code = "access_denied"


# -- exit 4: coverage / verification -------------------------------------------------
class VerificationError(AitopsyError):
    exit_code = ExitCode.VERIFICATION
    code = "verification_failed"


class CoverageError(VerificationError):
    code = "coverage_incomplete"


class InvariantError(VerificationError):
    code = "invariant_violated"


class InvalidTransitionError(InvariantError):
    code = "invalid_transition"


# -- exit 5: retryable backend / sink ---------------------------------------------
class RetryableError(AitopsyError):
    exit_code = ExitCode.RETRYABLE
    code = "retryable"


class BackendError(RetryableError):
    code = "backend_error"


class SinkError(RetryableError):
    code = "sink_error"


class BoardBusyError(RetryableError):
    code = "board_busy"


class LeaseError(RetryableError):
    code = "lease_error"


# -- exit 6: policy / budget ------------------------------------------------------
class PolicyBlockedError(AitopsyError):
    exit_code = ExitCode.POLICY
    code = "policy_blocked"


class BudgetExceededError(PolicyBlockedError):
    code = "budget_exceeded"


def exit_code_for(exc: BaseException | None) -> int:
    """Return the deterministic process exit code for ``exc`` (``None`` means success)."""
    if exc is None:
        return int(ExitCode.OK)
    if isinstance(exc, AitopsyError):
        return int(exc.exit_code)
    return int(ExitCode.INTERNAL)


__all__ = [
    "AccessError",
    "AitopsyError",
    "BackendError",
    "BoardBusyError",
    "BudgetExceededError",
    "CommandNotImplementedError",
    "ConfigError",
    "CoverageError",
    "ExitCode",
    "InvalidTransitionError",
    "InvariantError",
    "LeaseError",
    "MissingDependencyError",
    "PolicyBlockedError",
    "RetryableError",
    "SinkError",
    "UsageError",
    "VerificationError",
    "exit_code_for",
]
