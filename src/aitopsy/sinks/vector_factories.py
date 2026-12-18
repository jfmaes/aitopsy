"""Config factories for the vector sinks (registry kinds ``qdrant``/``pgvector``/``lancedb``).

Each route/sink builds its own embedder from *its* options; lanes are derived
from the destination address and options may only narrow them.
"""

from __future__ import annotations

from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import EmbedderBackend, KnowledgeSink
from aitopsy.errors import ConfigError
from aitopsy.inference.openai_compat import api_key_from_env
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import expand
from aitopsy.sinks.vector_common import dsn_is_local, require, strict_lanes, uri_is_remote
from aitopsy.sinks.vector_optional import LanceDbSink, PgVectorSink, QdrantHttpSink


# -- factories (registry entry points for kinds qdrant / pgvector / lancedb) -----------
def _embedder(config: AitopsyConfig | None, paths: AppPaths, sink: SinkConfig) -> EmbedderBackend:
    from aitopsy.embedding import resolve_embedder

    return resolve_embedder(config or AitopsyConfig(sink=sink), paths, options=sink.options)


def build_qdrant_sink(
    sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
) -> KnowledgeSink:
    opts = dict(sink.options)
    dest = sink.destination or "http://127.0.0.1:6333"
    if not dest.startswith(("http://", "https://")):
        require("qdrant_client", "qdrant")
        raise ConfigError("embedded Qdrant paths are not supported; run Qdrant and use its URL")
    return QdrantHttpSink(
        dest,
        _embedder(config, paths, sink),
        collection=str(opts.get("collection", "aitopsy")),
        sink_id=str(opts.get("sink_id") or sink.kind),
        api_key_env=str(opts.get("api_key_env", "QDRANT_API_KEY")),
        timeout_s=float(opts.get("timeout_s", 30.0)),
        privacy=config.privacy if config else None,
        options=opts,
    )


def build_pgvector_sink(
    sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
) -> KnowledgeSink:
    opts = dict(sink.options)
    dsn = api_key_from_env(str(opts.get("dsn_env", "AITOPSY_PGVECTOR_DSN"))) or sink.destination
    if not dsn:
        raise ConfigError("pgvector sink needs sink.destination or the env var named by dsn_env")
    return PgVectorSink(
        dsn,
        _embedder(config, paths, sink),
        table=str(opts.get("table", "aitopsy_documents")),
        sink_id=str(opts.get("sink_id") or sink.kind),
        lanes=strict_lanes(dsn_is_local(dsn), opts, "pgvector"),
        privacy=config.privacy if config else None,
    )


def build_lancedb_sink(
    sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
) -> KnowledgeSink:
    opts = dict(sink.options)
    uri = sink.destination or str(paths.state_dir / "sinks" / "lancedb")
    remote = uri_is_remote(uri)
    return LanceDbSink(
        uri if remote else str(expand(uri.removeprefix("file://"))),
        _embedder(config, paths, sink),
        table=str(opts.get("table", "aitopsy_documents")),
        sink_id=str(opts.get("sink_id") or sink.kind),
        lanes=strict_lanes(not remote, opts, "lancedb", default_private=True),
        privacy=config.privacy if config else None,
    )


__all__ = ["build_lancedb_sink", "build_pgvector_sink", "build_qdrant_sink"]
