"""Typed, stdlib-only configuration loaded from ``config.toml``.

Missing files yield safe defaults: no inference backend, no cloud egress, the
zero-dependency Markdown vault sink, and onboarding starting at ``S0``. Unknown
sections/keys and wrongly typed values raise :class:`ConfigError` (exit code 2)
so typos never silently weaken privacy or budget policy.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.deployment import SINK_KINDS
from aitopsy.errors import ConfigError

LANES: tuple[str, ...] = ("cloud", "local_only", "private")
DEFAULT_BUCKETS: tuple[str, ...] = (
    "general_dev",
    "offsec_tradecraft",
    "work_confidential",
    "personal",
    "infra_ops",
)
DEFAULT_BUCKET_FLOORS: dict[str, str] = {
    "work_confidential": "private",
    "personal": "private",
    "offsec_tradecraft": "local_only",
    "infra_ops": "local_only",
    "general_dev": "cloud",
}

ONBOARDING_STATES: tuple[str, ...] = (
    "S0_BOOTSTRAP",
    "S1_DISCOVER",
    "S2_EXPORT_WIZARD",
    "S3_INGEST",
    "S4_TIER0_REPORT",
    "S5_COMPUTE_PLAN",
    "S6_RAG_SINK",
    "S7_PILOT",
    "S8_FULL_RUN",
    "S9_PROMOTE",
    "S10_CONTINUOUS",
)


@dataclass(slots=True)
class InferenceConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "mode": ("none", "openai_compat", "cloud", "work_pull", "cli_driver"),
        "worker_lane": LANES,
    }
    mode: str = "none"
    worker: str | None = None
    endpoint: str | None = None
    model: str | None = None
    timeout_s: float = 120.0
    budget_usd: float = 0.0
    max_tokens_per_run: int = 0
    standard_slots: int = 1
    long_context_slots: int = 0
    # Egress boundary for pull-queue (``work_pull``) workers: ``cloud`` workers never
    # receive ``local_only``/``private`` units unless the operator opts in locally.
    worker_lane: str = "cloud"
    extra_body: dict[str, Any] = field(default_factory=dict)
    escalated_extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PrivacyConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "default_lane": ("cloud", "local_only", "private"),
        "personal_lane": ("local_only", "private"),
    }
    default_lane: str = "local_only"
    personal_lane: str = "private"
    allow_cloud_egress: bool = False
    parameterize_secrets: bool = True
    parameterize_hosts: bool = True
    # Optional rule IDs from ``aitopsy.policy.secret_patterns`` / ``pii`` to skip when scrubbing.
    disabled_rules: list[str] = field(default_factory=list)
    private_backend: str | None = None
    cloud_allowlist: list[str] = field(default_factory=list)
    buckets: list[str] = field(default_factory=lambda: list(DEFAULT_BUCKETS))
    bucket_floors: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BUCKET_FLOORS))
    bucket_descriptions: dict[str, str] = field(default_factory=dict)
    # User-local *additive* restricted workspace terms (``stem*`` = token prefix). The
    # built-in floor in :mod:`aitopsy.policy.restricted` can never be removed.
    restricted_terms: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SinkConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "kind": (
            "markdown_vault",
            "jsonl_bundle",
            "sqlite",
            "ragflow",
            *SINK_KINDS,
            "llamaindex",
            "qdrant",
            "pgvector",
            "lancedb",
            "external_exec",
            "external_http",
            "plugin",
        ),
    }
    kind: str = "markdown_vault"
    destination: str | None = None
    plugin: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SinkRouteConfig:
    """One ``[[sink.routes]]`` entry: a sink destination scoped to lanes/buckets."""

    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {"kind": SinkConfig.CHOICES["kind"]}
    route_id: str = ""
    kind: str = "markdown_vault"
    destination: str | None = None
    plugin: str | None = None
    lanes: list[str] = field(default_factory=list)
    buckets: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)


def configured_sink_id(sink: SinkConfig | SinkRouteConfig) -> str:
    """Stable delivery id shared by the compiler, the default sync path and plugins."""
    return str(sink.options.get("sink_id") or (sink.plugin if sink.kind == "plugin" else None)
               or sink.kind)


@dataclass(slots=True)
class SourcesConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {}
    roots: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    include_web_exports: bool = True
    inbox_dir: str | None = None
    segment_turns: int = 50
    # ``[sources.max_trust]``: entry-point name -> TrustTier cap. Only listed third-party
    # ``aitopsy.sources.v1`` plugins are ever loaded by probe/plan-run/run.
    max_trust: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class UtilizationConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {}
    min_episodes: int = 5
    min_sessions: int = 3
    min_days: int = 2
    effective_threshold: float = 0.80
    harmful_threshold: float = 0.80
    decay_half_life_days: int = 90
    context_token_budget: int = 2000
    holdout_fraction: float = 0.0


@dataclass(slots=True)
class OnboardingConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {"initial_state": ONBOARDING_STATES}
    initial_state: str = "S0_BOOTSTRAP"
    pilot_fraction: float = 0.03
    audit_rate: float = 0.05


@dataclass(slots=True)
class TranscriptsConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "isolated": ("skip", "hidden", "open"),
        "unknown_workspace": ("skip", "hidden", "open"),
        "unknown_model": ("hidden", "open"),
        "tool_paths": ("skip", "hidden", "open"),
        "detail": ("prose", "full"),
    }
    isolated: str = "skip"
    unknown_workspace: str | None = None
    unknown_model: str | None = None
    tool_paths: str | None = None
    detail: str = "prose"
    out: str | None = None
    local_models: list[str] = field(default_factory=list)
    hide: list[str] = field(default_factory=list)
    private_sources: list[str] = field(default_factory=list)
    recover_codex_gaps: list[str] = field(default_factory=list)
    # Whether to scrub secrets/hosts in local-only ``hidden/`` transcripts (default: true).
    # Set to false to preserve raw passwords/tokens/IPs in private local stores.
    scrub_hidden: bool = True
    # Parallel worker processes for transcript mirror (0 = auto up to 24 cores, 1 = serial).
    workers: int = 0


SYNC_LANES: tuple[str, ...] = ("open", "private")


@dataclass(slots=True)
class SyncConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "backend": ("none", "aitopsy_server", "s3", "azure_blob", "lancedb"),
    }
    backend: str = "none"
    endpoint: str | None = None
    private_endpoint: str | None = None
    bucket: str | None = None
    prefix: str = "aitopsy"
    region: str | None = None
    account_url: str | None = None
    credential_env: str | None = None
    lanes: list[str] = field(default_factory=lambda: ["open"])
    token_env: str | None = None
    private_token_env: str | None = None
    max_upload_mb: int = 256
    max_expanded_mb: int = 512
    timeout_s: float = 60.0


@dataclass(slots=True)
class ServerConfig:
    CHOICES: ClassVar[dict[str, tuple[str, ...]]] = {
        "lane": SYNC_LANES,
    }
    lane: str = "open"
    host: str = "127.0.0.1"
    port: int = 8120
    root: str | None = None
    token_env: str | None = None
    machine_tokens: dict[str, str] = field(default_factory=dict)
    max_upload_mb: int = 256
    max_expanded_mb: int = 512
    allow_mcp_ingest: bool = False
    allow_cf_mcp_ingest: bool = False


_SECTIONS: dict[str, type] = {
    "inference": InferenceConfig,
    "privacy": PrivacyConfig,
    "sink": SinkConfig,
    "sources": SourcesConfig,
    "utilization": UtilizationConfig,
    "onboarding": OnboardingConfig,
    "transcripts": TranscriptsConfig,
    "sync": SyncConfig,
    "server": ServerConfig,
}


@dataclass(slots=True)
class AitopsyConfig:
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    sink: SinkConfig = field(default_factory=SinkConfig)
    sources: SourcesConfig = field(default_factory=SourcesConfig)
    utilization: UtilizationConfig = field(default_factory=UtilizationConfig)
    onboarding: OnboardingConfig = field(default_factory=OnboardingConfig)
    transcripts: TranscriptsConfig = field(default_factory=TranscriptsConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    source_path: str | None = None
    sink_routes: list[SinkRouteConfig] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _type_ok(value: Any, default: Any, annotation: str) -> bool:
    if value is None:
        return "None" in annotation
    if "list[" in annotation:
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if "dict[" in annotation:
        return isinstance(value, dict)
    if annotation.startswith("bool"):
        return isinstance(value, bool)
    if annotation.startswith("int"):
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation.startswith("float"):
        return isinstance(value, int | float) and not isinstance(value, bool)
    if annotation.startswith("str"):
        return isinstance(value, str)
    return isinstance(value, type(default))


def _build_section(cls: type, raw: Any, section: str) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a table", details={"section": section})
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ConfigError(
            f"unknown key(s) in [{section}]: {', '.join(unknown)}",
            details={"section": section, "unknown": unknown},
        )
    instance = cls()
    choices: dict[str, tuple[str, ...]] = getattr(cls, "CHOICES", {})
    for key, value in raw.items():
        annotation = str(fields[key].type)
        if not _type_ok(value, getattr(instance, key), annotation):
            raise ConfigError(
                f"[{section}].{key} has invalid type {type(value).__name__}; expected {annotation}",
                details={"section": section, "key": key, "expected": annotation},
            )
        if key in choices and value is not None and value not in choices[key]:
            raise ConfigError(
                f"[{section}].{key} must be one of {', '.join(choices[key])}",
                details={"section": section, "key": key, "allowed": list(choices[key])},
            )
        if isinstance(value, int | float) and not isinstance(value, bool) and value < 0:
            raise ConfigError(f"[{section}].{key} must be non-negative")
        if annotation.startswith("float") and isinstance(value, int):
            value = float(value)
        setattr(instance, key, value)
    return instance


def config_from_mapping(data: dict[str, Any], source_path: str | None = None) -> AitopsyConfig:
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ConfigError(
            f"unknown config section(s): {', '.join(unknown)}",
            details={"unknown": unknown, "allowed": sorted(_SECTIONS)},
        )
    raw_sink = data.get("sink", {})
    raw_routes: Any = []
    if isinstance(raw_sink, dict) and "routes" in raw_sink:
        raw_sink = dict(raw_sink)
        raw_routes = raw_sink.pop("routes")
    sections = {
        name: _build_section(cls, raw_sink if name == "sink" else data.get(name, {}), name)
        for name, cls in _SECTIONS.items()
    }
    cfg = AitopsyConfig(**sections, source_path=source_path, sink_routes=_build_routes(raw_routes))
    _validate_cross_field(cfg)
    return cfg


def _build_routes(raw: Any) -> list[SinkRouteConfig]:
    if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
        raise ConfigError("[[sink.routes]] must be an array of tables", details={"section": "sink"})
    routes: list[SinkRouteConfig] = []
    for idx, entry in enumerate(raw):
        label = f"sink.routes[{idx}]"
        route = _build_section(SinkRouteConfig, entry, label)
        if not route.route_id:
            raise ConfigError(f"[{label}].route_id is required", details={"section": label})
        if route.route_id in {r.route_id for r in routes}:
            raise ConfigError(f"duplicate sink route_id {route.route_id!r}")
        bad = sorted(set(route.lanes) - set(LANES))
        if bad:
            raise ConfigError(
                f"[{label}].lanes has unknown lane(s): {', '.join(bad)}",
                details={"section": label, "allowed": list(LANES)},
            )
        if route.kind == "plugin" and not route.plugin:
            raise ConfigError(f"[{label}] kind = 'plugin' requires plugin (entry point name)")
        routes.append(route)
    return routes


def _validate_privacy_buckets(privacy: PrivacyConfig) -> None:
    if privacy.disabled_rules:
        from aitopsy.policy.pii import all_rule_ids

        valid = set(all_rule_ids())
        bad_rules = sorted(set(privacy.disabled_rules) - valid)
        if bad_rules:
            raise ConfigError(
                f"[privacy].disabled_rules contains unknown rule id(s): {', '.join(bad_rules)}",
                details={"section": "privacy", "unknown": bad_rules, "allowed": sorted(valid)},
            )
    for bucket, floor in privacy.bucket_floors.items():
        if floor not in LANES:
            raise ConfigError(
                f"privacy.bucket_floors.{bucket} must be one of {', '.join(LANES)}",
                details={"section": "privacy", "bucket": bucket, "allowed": list(LANES)},
            )


def validate_codex_gaps(keys: list[str]) -> None:
    if not keys:
        return
    from aitopsy.snapshot._common import is_sha256

    if not all(is_sha256(key) for key in keys):
        raise ConfigError("transcripts.recover_codex_gaps requires lowercase SHA-256 digests")


def _validate_cross_field(cfg: AitopsyConfig) -> None:
    _validate_privacy_buckets(cfg.privacy)
    validate_codex_gaps(cfg.transcripts.recover_codex_gaps)
    if cfg.privacy.default_lane == "cloud" and not cfg.privacy.allow_cloud_egress:
        raise ConfigError(
            "privacy.default_lane = 'cloud' requires privacy.allow_cloud_egress = true",
            details={"section": "privacy"},
        )
    if cfg.inference.mode == "openai_compat" and not cfg.inference.endpoint:
        raise ConfigError("inference.mode = 'openai_compat' requires inference.endpoint")
    if cfg.sink.kind == "plugin" and not cfg.sink.plugin:
        raise ConfigError("sink.kind = 'plugin' requires sink.plugin (entry point name)")
    if not 0.0 <= cfg.utilization.holdout_fraction <= 0.5:
        raise ConfigError("utilization.holdout_fraction must be within [0.0, 0.5]")
    for name in ("effective_threshold", "harmful_threshold"):
        if not 0.5 <= getattr(cfg.utilization, name) <= 1.0:
            raise ConfigError(f"utilization.{name} must be within [0.5, 1.0]")
    if not 0.0 < cfg.onboarding.audit_rate <= 1.0:
        raise ConfigError("onboarding.audit_rate must be within (0.0, 1.0]")
    if cfg.sources.segment_turns < 1:
        raise ConfigError("sources.segment_turns must be >= 1")
    _validate_max_trust(cfg.sources.max_trust)
    _validate_sync_and_server(cfg.sync, cfg.server)


def _validate_exact_origin_url(value: str, label: str) -> None:
    from urllib.parse import urlsplit

    parsed = urlsplit(value.strip())
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError(
            f"{label} must be an exact http(s) origin URL without credentials, query, or fragment",
            details={"section": label.split(".")[0]},
        )


def _validate_sync_and_server(sync: SyncConfig, server: ServerConfig) -> None:
    bad_lanes = sorted(set(sync.lanes) - set(SYNC_LANES))
    if bad_lanes:
        raise ConfigError(
            f"[sync].lanes has unknown lane(s): {', '.join(bad_lanes)}",
            details={"section": "sync", "allowed": list(SYNC_LANES)},
        )
    if sync.max_upload_mb < 1:
        raise ConfigError("sync.max_upload_mb must be >= 1")
    if sync.max_expanded_mb < 1:
        raise ConfigError("sync.max_expanded_mb must be >= 1")
    if sync.timeout_s <= 0:
        raise ConfigError("sync.timeout_s must be > 0")
    if sync.endpoint is not None and sync.endpoint.strip():
        _validate_exact_origin_url(sync.endpoint, "sync.endpoint")
    if sync.private_endpoint is not None and sync.private_endpoint.strip():
        _validate_exact_origin_url(sync.private_endpoint, "sync.private_endpoint")
    if sync.account_url is not None and sync.account_url.strip():
        _validate_exact_origin_url(sync.account_url, "sync.account_url")
    if "\x00" in sync.prefix or ".." in sync.prefix.split("/"):
        raise ConfigError("sync.prefix must not contain NUL bytes or '..' segments")
    if server.port > 65535:
        raise ConfigError("server.port must be within [0, 65535]")
    if server.max_upload_mb < 1:
        raise ConfigError("server.max_upload_mb must be >= 1")
    if server.max_expanded_mb < 1:
        raise ConfigError("server.max_expanded_mb must be >= 1")
    import re

    safe_mach_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    for mach, env_name in server.machine_tokens.items():
        if not isinstance(mach, str) or not safe_mach_re.match(mach) or mach.isdigit():
            raise ConfigError(
                f"server.machine_tokens key {mach!r} must be a valid machine name"
            )
        if not isinstance(env_name, str) or not env_name.strip():
            raise ConfigError(
                f"server.machine_tokens.{mach} must be a non-empty environment variable name"
            )


TRUST_TIERS: tuple[str, ...] = (
    "TRUSTED_USER", "PEER_AGENT", "UNTRUSTED_TOOL_OR_WEB", "SYSTEM_INJECTED",
)


def _validate_max_trust(caps: dict[str, Any]) -> None:
    for name, tier in caps.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("sources.max_trust keys must be non-empty entry-point names")
        if not isinstance(tier, str) or tier not in TRUST_TIERS:
            raise ConfigError(
                f"sources.max_trust.{name} must be one of {', '.join(TRUST_TIERS)}",
                details={"section": "sources.max_trust", "allowed": list(TRUST_TIERS)},
            )


def load_config(
    path: str | Path | None, *, activate_source_plugins: bool = True
) -> AitopsyConfig:
    """Load ``path``; a missing (or ``None``) path returns safe defaults.

    By default, loading activates the config's ``[sources.max_trust]`` plugin allow-list
    (defaults: no third-party source plugin is ever imported).
    """
    if path is None or not Path(path).exists():
        cfg = AitopsyConfig()
        if activate_source_plugins:
            _activate_plugin_policy(cfg)
        return cfg
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"config path is not a file: {cfg_path}", details={"path": str(cfg_path)})
    try:
        with cfg_path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"invalid TOML in {cfg_path}: {exc}", details={"path": str(cfg_path)}
        ) from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config {cfg_path}: {exc}") from exc
    cfg = config_from_mapping(data, source_path=str(cfg_path))
    if activate_source_plugins:
        _activate_plugin_policy(cfg)
    return cfg


def _activate_plugin_policy(cfg: AitopsyConfig) -> None:
    """The loaded config's ``[sources.max_trust]`` becomes the process plugin allow-list."""
    from aitopsy.sources.plugin_policy import activate  # local: sources imports config

    activate(cfg)


__all__ = [
    "DEFAULT_BUCKETS",
    "DEFAULT_BUCKET_FLOORS",
    "LANES",
    "ONBOARDING_STATES",
    "SYNC_LANES",
    "TRUST_TIERS",
    "AitopsyConfig",
    "InferenceConfig",
    "OnboardingConfig",
    "PrivacyConfig",
    "ServerConfig",
    "SinkConfig",
    "SinkRouteConfig",
    "SourcesConfig",
    "SyncConfig",
    "TranscriptsConfig",
    "UtilizationConfig",
    "config_from_mapping",
    "load_config",
]
