"""Headless CLI subscription worker (``claude -p``, ``codex exec``, ``gemini``, ``ollama run``).

Only binaries on :data:`ALLOWED_CLI_BINARIES` may run; argv is a fixed list built
here (never ``shell=True``), the prompt travels on stdin, and every prompt is
gated by the egress airlock for the CLI's privacy lane before the process starts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass

from aitopsy.config import PrivacyConfig
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import ConfigError, MissingDependencyError, PolicyBlockedError
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    BackendTransientError,
    egress_gate,
    parse_json_object,
)
from aitopsy.policy.taint import TaintLabel


@dataclass(frozen=True, slots=True)
class CliProfile:
    binary: str
    args: tuple[str, ...]
    lane: PrivacyLane
    needs_model: bool = False
    json_envelope_key: str | None = None


ALLOWED_CLI_BINARIES: dict[str, CliProfile] = {
    "claude": CliProfile(
        "claude", ("-p", "--output-format", "json"), PrivacyLane.CLOUD, json_envelope_key="result"
    ),
    "codex": CliProfile("codex", ("exec", "-"), PrivacyLane.CLOUD),
    "gemini": CliProfile("gemini", (), PrivacyLane.CLOUD),
    "llm": CliProfile("llm", (), PrivacyLane.CLOUD),
    "ollama": CliProfile("ollama", ("run",), PrivacyLane.LOCAL_ONLY, needs_model=True),
}


def _canonical_binary_name(path: str) -> str:
    name = os.path.basename(path).lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def resolve_cli(worker: str | None) -> tuple[CliProfile, str]:
    """Validate ``worker`` against the allowlist and locate it on ``PATH``."""
    if not worker:
        raise ConfigError("inference.mode = 'cli_driver' requires [inference].worker")
    if any(sep in worker for sep in ("/", "\\")) or " " in worker.strip():
        raise PolicyBlockedError(
            "cli_driver worker must be a bare allowlisted binary name",
            details={"rule": "cli.allowlist", "allowed": sorted(ALLOWED_CLI_BINARIES)},
        )
    profile = ALLOWED_CLI_BINARIES.get(worker.strip().lower())
    if profile is None:
        raise PolicyBlockedError(
            f"cli_driver worker {worker!r} is not allowlisted",
            details={"rule": "cli.allowlist", "allowed": sorted(ALLOWED_CLI_BINARIES)},
        )
    located = shutil.which(profile.binary)
    if located is None:
        raise MissingDependencyError(
            f"{profile.binary!r} was not found on PATH; install it or choose another backend",
            details={"binary": profile.binary},
        )
    if _canonical_binary_name(located) != profile.binary:
        raise PolicyBlockedError(
            "resolved CLI binary does not match the allowlisted name",
            details={"rule": "cli.allowlist", "binary": profile.binary},
        )
    return profile, located


def render_prompt(request: InferenceRequest) -> str:
    blocks = [f"[{m.get('role', 'user').upper()}]\n{m['content']}" for m in request.messages]
    blocks.append(
        "[OUTPUT CONTRACT]\nRespond with exactly one JSON object and nothing else."
        + (f"\nSchema: {request.response_schema}" if request.response_schema else "")
    )
    return "\n\n".join(blocks)


class CliDriverBackend:
    def __init__(
        self,
        worker: str | None,
        *,
        model: str | None = None,
        timeout_s: float = 600.0,
        privacy: PrivacyConfig | None = None,
        context_window: int = 200_000,
        canaries: tuple[str, ...] = (),
    ) -> None:
        self.profile, self.binary_path = resolve_cli(worker)
        if self.profile.needs_model and not model:
            raise ConfigError(f"cli_driver worker {self.profile.binary!r} needs [inference].model")
        self.model = model
        self.timeout_s = timeout_s
        self.privacy = privacy or PrivacyConfig()
        self.context_window = context_window
        self.canaries = canaries
        self.lane = self.profile.lane
        self.backend_id = f"cli:{self.profile.binary}"

    def argv(self) -> list[str]:
        argv = [self.binary_path, *self.profile.args]
        if self.profile.needs_model and self.model:
            argv.append(self.model)
        elif self.model and self.profile.binary == "llm":
            argv.extend(["-m", self.model])
        return argv

    def complete(
        self, request: InferenceRequest, *, label: TaintLabel | None = None
    ) -> InferenceResponse:
        prompt = render_prompt(request)
        egress_gate(
            destination=f"cli://{self.profile.binary}",
            lane=self.lane,
            payload={"prompt": prompt},
            label=label,
            privacy=self.privacy,
            canaries=self.canaries,
        )
        started = time.monotonic()
        try:
            proc = subprocess.run(  # fixed allowlisted argv, never a shell
                self.argv(),
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendTransientError(
                f"{self.profile.binary} timed out after {self.timeout_s:.0f}s"
            ) from exc
        except OSError as exc:
            raise BackendTransientError(f"cannot start {self.profile.binary}: {exc}") from exc
        if proc.returncode != 0:
            raise BackendTransientError(
                f"{self.profile.binary} exited with status {proc.returncode}",
                details={"stderr": proc.stderr[-300:]},
            )
        text = proc.stdout
        if self.profile.json_envelope_key:
            try:
                envelope = json.loads(text)
            except json.JSONDecodeError:
                envelope = None
            if isinstance(envelope, dict):
                if envelope.get("is_error"):
                    raise BackendRejectedError(f"{self.profile.binary} reported an error")
                text = str(envelope.get(self.profile.json_envelope_key, text))
        return InferenceResponse(
            cache_key=request.cache_key,
            payload=parse_json_object(text),
            latency_s=time.monotonic() - started,
        )


__all__ = ["ALLOWED_CLI_BINARIES", "CliDriverBackend", "CliProfile", "render_prompt", "resolve_cli"]
