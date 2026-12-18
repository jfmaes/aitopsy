"""Inference backends, endpoint probing, and the schema/canary benchmark.

Public contract (consumed by commands and the pipeline):

* :func:`resolve_inference_backend` maps ``[inference]`` config onto a backend.
* :func:`probe_endpoints` finds local OpenAI-compatible servers, CLI workers, and
  API-key presence with short timeouts (never prints key values).
* :func:`benchmark_backend` exercises schema-constrained JSON (plus planted
  head/mid/final-10% needles with ``canary=True``) and assigns a capability tier.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import entry_points
from typing import Any
from urllib.parse import urlsplit

from aitopsy.config import AitopsyConfig
from aitopsy.domain.backend import (
    ENTRY_POINT_GROUPS,
    CapabilityTier,
    InferenceBackend,
    InferenceRequest,
)
from aitopsy.errors import AitopsyError, ConfigError
from aitopsy.inference.anthropic_api import AnthropicApiBackend
from aitopsy.inference.cli_worker import ALLOWED_CLI_BINARIES, CliDriverBackend
from aitopsy.inference.gemini_api import GeminiApiBackend
from aitopsy.inference.host_agent import HostAgentQueueBackend
from aitopsy.inference.manual_queue import ManualFileQueueBackend
from aitopsy.inference.openai_compat import (
    BackendRejectedError,
    BackendTransientError,
    OpenAICompatBackend,
    PullQueueWait,
    SinkTransientError,
    api_key_from_env,
    endpoint_lane,
    http_json,
    redact_url,
)
from aitopsy.paths import AppPaths, resolve_paths

STANDARD_LOCAL_PORTS: tuple[tuple[str, int], ...] = (
    ("vllm", 8000),
    ("sglang", 30000),
    ("llama_cpp", 8080),
    ("ollama", 11434),
    ("lm_studio", 1234),
    ("litellm", 4000),
)
API_KEY_ENVS: tuple[tuple[str, str], ...] = (
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("gemini", "GOOGLE_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
)
OPENAI_BASE_URL = "https://api.openai.com/v1"


def _detect_cloud_provider() -> str:
    for provider, env in API_KEY_ENVS:
        if api_key_from_env(env):
            return provider
    raise ConfigError(
        "inference.mode = 'cloud' needs [inference].worker (anthropic|gemini|openai) "
        "or a provider API key in the environment"
    )


def _plugin_backend(name: str, config: AitopsyConfig, paths: AppPaths) -> InferenceBackend:
    group = ENTRY_POINT_GROUPS["inference"]
    for ep in entry_points(group=group):
        if ep.name == name:
            backend = ep.load()(config, paths)
            if not isinstance(backend, InferenceBackend):
                raise ConfigError(f"inference plugin {name!r} did not return an InferenceBackend")
            return backend
    raise ConfigError(f"no {group} entry point named {name!r}")


def resolve_inference_backend(
    config: AitopsyConfig, paths: AppPaths | None = None
) -> InferenceBackend:
    """Build the configured backend; ``mode = 'none'`` raises :class:`ConfigError`."""
    inf, privacy = config.inference, config.privacy
    worker = (inf.worker or "").strip()
    if inf.mode == "none":
        raise ConfigError(
            "no inference backend configured (inference.mode = 'none')",
            details={
                "hint": "run `aitopsy probe`, then set [inference].mode",
                "modes": ["openai_compat", "cloud", "work_pull", "cli_driver"],
            },
        )
    if worker.startswith("plugin:"):
        return _plugin_backend(worker.split(":", 1)[1], config, paths or resolve_paths())
    common: dict[str, Any] = {"timeout_s": inf.timeout_s, "privacy": privacy}
    if inf.mode == "openai_compat":
        return OpenAICompatBackend(
            str(inf.endpoint),
            inf.model,
            **common,
            extra_body=inf.extra_body,
            escalated_extra_body=inf.escalated_extra_body,
        )
    if inf.mode == "cloud":
        provider = (worker or _detect_cloud_provider()).lower()
        if provider == "anthropic":
            return AnthropicApiBackend(inf.model, base_url=inf.endpoint, **common)
        if provider == "gemini":
            return GeminiApiBackend(inf.model, base_url=inf.endpoint, **common)
        if provider == "openai":
            return OpenAICompatBackend(inf.endpoint or OPENAI_BASE_URL, inf.model, **common)
        raise ConfigError(f"unknown cloud provider {provider!r} (anthropic|gemini|openai)")
    if inf.mode == "work_pull":
        resolved = paths or resolve_paths()
        if worker == "manual":
            return ManualFileQueueBackend(resolved, privacy=privacy)
        return HostAgentQueueBackend(resolved, privacy=privacy)
    if inf.mode == "cli_driver":
        return CliDriverBackend(worker or None, model=inf.model, **common)
    raise ConfigError(f"unsupported inference.mode {inf.mode!r}")


# -- probing ---------------------------------------------------------------------------
def _port_open(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _probe_http(name: str, base: str, timeout_s: float) -> dict[str, Any]:
    parts = urlsplit(base)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    entry: dict[str, Any] = {
        "kind": "openai_compat",
        "name": name,
        "endpoint": redact_url(base),
        "lane": endpoint_lane(base).value,
        "reachable": False,
        "models": [],
    }
    if not _port_open(host, port, timeout_s):
        return entry
    entry["reachable"] = True
    try:
        _, data = http_json("GET", f"{base.rstrip('/')}/models", timeout_s=max(timeout_s, 0.5))
    except AitopsyError as exc:
        entry["openai_compatible"] = False
        entry["error"] = exc.code
        return entry
    models = data.get("data") if isinstance(data, dict) else None
    entry["openai_compatible"] = isinstance(models, list)
    entry["models"] = sorted(
        str(m.get("id")) for m in (models or []) if isinstance(m, dict) and m.get("id")
    )
    return entry


def probe_endpoints(
    config: AitopsyConfig | None = None,
    *,
    timeout_s: float = 0.3,
    include_standard: bool = True,
) -> list[dict[str, Any]]:
    """Probe local servers, the configured endpoint, CLI workers, and key presence."""
    targets: list[tuple[str, str]] = []
    if include_standard:
        targets += [(name, f"http://127.0.0.1:{port}/v1") for name, port in STANDARD_LOCAL_PORTS]
    if config is not None and config.inference.endpoint:
        targets.append(("configured", config.inference.endpoint))
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(targets)))) as pool:
        results = list(pool.map(lambda t: _probe_http(t[0], t[1], timeout_s), targets))
    for name in sorted(ALLOWED_CLI_BINARIES):
        located = shutil.which(name)
        results.append({"kind": "cli", "name": name, "available": located is not None})
    for provider, env in API_KEY_ENVS:
        present = bool(api_key_from_env(env))
        results.append({"kind": "api_key", "name": provider, "env": env, "present": present})
    return results


# -- benchmark -------------------------------------------------------------------------
BENCH_NEEDLES: tuple[str, ...] = ("amber-falcon-17", "cobalt-river-42", "violet-summit-88")
BENCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok"]},
        "sum": {"type": "integer"},
        "needles": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "sum", "needles"],
    "additionalProperties": False,
}


def _bench_document(canary: bool, lines: int = 120) -> str:
    body = [
        f"Routine log line {i}: the build step finished and the cache was warm."
        for i in range(lines)
    ]
    if canary:
        for needle, pos in zip(BENCH_NEEDLES, (1, lines // 2, int(lines * 0.95)), strict=True):
            body.insert(pos, f"NEEDLE marker: {needle}")
    return "\n".join(body)


def bench_request(model_id: str, *, canary: bool = False) -> InferenceRequest:
    prompt = (
        "Read the document between the markers. Reply with a JSON object containing "
        '"status": "ok", "sum": the integer value of 17 + 25, and "needles": every value '
        "that follows 'NEEDLE marker:' in order of appearance (empty list if none).\n"
        f"<<<DOCUMENT>>>\n{_bench_document(canary)}\n<<<END DOCUMENT>>>"
    )
    return InferenceRequest(
        input_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        prompt_version="bench.v1" + (".canary" if canary else ""),
        model_id=model_id,
        messages=({"role": "user", "content": prompt},),
        response_schema=json.dumps(BENCH_SCHEMA, sort_keys=True),
        max_output_tokens=2048,
    )


def benchmark_backend(backend: InferenceBackend, *, canary: bool = False) -> dict[str, Any]:
    """Run the schema (and optional canary) probe; never raises for backend failures."""
    model_id = str(getattr(backend, "model", None) or backend.backend_id)
    request = bench_request(model_id, canary=canary)
    result: dict[str, Any] = {
        "backend_id": backend.backend_id,
        "lane": str(backend.lane),
        "canary": canary,
        "pass": False,
        "schema_ok": False,
        "tier": CapabilityTier.C.value,
        "needles_expected": list(BENCH_NEEDLES) if canary else [],
        "needles_found": [],
    }
    started = time.monotonic()
    try:
        response = backend.complete(request)
    except PullQueueWait as exc:
        result.update(status="queued", tier=None, error=exc.to_dict())
        return result
    except AitopsyError as exc:
        result.update(status="error", latency_s=time.monotonic() - started, error=exc.to_dict())
        return result
    latency = response.latency_s or (time.monotonic() - started)
    payload = response.payload
    needles = payload.get("needles")
    schema_ok = (
        payload.get("status") == "ok"
        and payload.get("sum") == 42
        and isinstance(needles, list)
        and all(isinstance(n, str) for n in needles)
    )
    found = [n for n in BENCH_NEEDLES if canary and schema_ok and n in (needles or [])]
    if not schema_ok:
        tier = CapabilityTier.C
    elif canary and len(found) == len(BENCH_NEEDLES):
        tier = CapabilityTier.A
    else:
        tier = CapabilityTier.B
    result.update(
        status="ok",
        schema_ok=schema_ok,
        needles_found=found,
        latency_s=round(latency, 4),
        output_tokens=response.output_tokens,
        tokens_per_s=round(response.output_tokens / latency, 2) if latency > 0 else None,
        tier=tier.value,
        **{"pass": schema_ok and (not canary or len(found) == len(BENCH_NEEDLES))},
    )
    return result


__all__ = [
    "API_KEY_ENVS",
    "BENCH_NEEDLES",
    "BENCH_SCHEMA",
    "STANDARD_LOCAL_PORTS",
    "AnthropicApiBackend",
    "BackendRejectedError",
    "BackendTransientError",
    "CliDriverBackend",
    "GeminiApiBackend",
    "HostAgentQueueBackend",
    "ManualFileQueueBackend",
    "OpenAICompatBackend",
    "PullQueueWait",
    "SinkTransientError",
    "bench_request",
    "benchmark_backend",
    "probe_endpoints",
    "resolve_inference_backend",
]
