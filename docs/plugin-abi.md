# Plugin ABI v1

`aitopsy` exposes five extension seams as typed `Protocol`s plus
`importlib.metadata` entry-point groups. Listing plugins reads entry-point metadata
only; a plugin module is imported **only** when the user's config selects it.

| Group | Protocol | Module |
|---|---|---|
| `aitopsy.sources.v1` | `SourceAdapter` | `aitopsy.domain.source` |
| `aitopsy.inference.v1` | `InferenceBackend` | `aitopsy.domain.backend` |
| `aitopsy.embedders.v1` | `EmbedderBackend` | `aitopsy.domain.backend` |
| `aitopsy.rerankers.v1` | `Reranker` | `aitopsy.domain.backend` |
| `aitopsy.sinks.v1` | `KnowledgeSink` | `aitopsy.domain.backend` |

Register an implementation in your distribution's `pyproject.toml`:

```toml
[project.entry-points."aitopsy.sinks.v1"]
my_sink = "my_pkg.sink:MySink"
```

For source adapters, an entry point may name a class (instantiated with no arguments),
a factory, or an instance; its `SourceDescriptor.abi_version` must be `1`. Plugins that
fail to import or declare another ABI are reported as load issues instead of crashing
discovery.

## Common rules

- **Stdlib-first.** Heavy SDKs are lazy-imported inside the plugin and declared as an
  extra; a missing extra raises `MissingDependencyError` (CLI exit `3`).
- **Typed errors.** Raise `aitopsy.errors` types: `BackendError` / `SinkError`
  (retryable, exit `5`), `PolicyBlockedError` (exit `6`), `ConfigError` (exit `2`).
- **Privacy lanes.** Every backend and sink declares the `PrivacyLane`s it may receive
  (`cloud`, `local_only`, `private`). Data only flows to an equal or stricter lane;
  the kernel's airlock enforces this before any call.
- **No secrets in config.** Credentials come from environment variables named in config
  (for example `token_env`), never from literal values.
- **Provenance travels with data.** Every payload a plugin receives was released under a
  `TaintLabel(lane, project_id)` (`aitopsy.policy.taint`). The kernel refuses lane
  downgrades (`taint.lane_downgrade`), unknown-provenance egress
  (`taint.unknown_provenance`), and cross-compartment flows (`taint.compartment_cross`)
  before your code runs.
- **HTTP is guarded.** Every built-in HTTP backend, embedder, and sink goes through
  `aitopsy.inference.http_guard` (see [HTTP security policy](#http-security-policy)).
  Third-party HTTP plugins should follow the same rules.

## `aitopsy.sources.v1` — `SourceAdapter`

```python
class SourceAdapter(Protocol):
    descriptor: SourceDescriptor   # adapter_id, display_name, surface, abi_version,
                                   # store_globs, supported_schema_versions, optional_extra
    def discover(self, roots: DiscoveryRoots) -> Iterable[StoreCandidate]: ...
    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch: ...
    def snapshot_spec(self, candidate: StoreCandidate, target_dir: str) -> SnapshotSpec: ...
    def manifest(self, snapshot: Snapshot) -> ChatManifest: ...
    def changes(self, snapshot: Snapshot, cursor: Cursor | None) -> ChangeSet: ...
    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]: ...
```

Adapters are read-only, decode only closed kernel snapshots (`sqlite_backup`,
`file_copy`, `archive_member`, `immutable_read`), and return `supported=False` from
`fingerprint()` for unknown schema versions. See the `aitopsy-adapter-author` skill.

## `aitopsy.inference.v1` — `InferenceBackend`

```python
class InferenceBackend(Protocol):
    backend_id: str
    lane: PrivacyLane
    context_window: int
    def complete(self, request: InferenceRequest) -> InferenceResponse: ...
```

`InferenceRequest` is a pure function call: `(input_hash, prompt_version, model_id,
messages, response_schema, max_output_tokens, long_context)`; its `cache_key` makes
every response replayable. `InferenceResponse` carries `payload` (schema-validated JSON),
token counts, `cost_usd`, and `latency_s`. `aitopsy bench --canary` assigns capability
tier `A`/`B`/`C` from planted-needle and schema checks.

## `aitopsy.embedders.v1` — `EmbedderBackend`

```python
@runtime_checkable
class EmbedderBackend(Protocol):
    embedder_id: str
    lane: PrivacyLane
    dimensions: int

    def fingerprint(self) -> str: ...          # partitions collections per model

    def embed(self, texts: Sequence[str], *, label: Any | None = None) -> list[list[float]]:
        """Embed ``texts``; ``label`` is an optional egress/audit tag (lane, bucket, run)."""
        ...
```

The Protocol types `label` as `Any | None` so that older plugins still satisfy it
structurally. At run time, however, **every** call is made by the kernel's
`aitopsy.embedding.embed_texts`, which always passes a
`aitopsy.policy.taint.TaintLabel`. Implement the parameter as
`label: TaintLabel | None = None`, as the built-in `openai_http` embedder does.

The provenance check in `embed_texts` fails closed:

1. A missing or non-`TaintLabel` label is refused (`embedder.label_required`, exit `6`).
2. The embedder's `lane` is treated as its destination (an unknown lane counts as
   `cloud`). The call passes `egress_gate(..., require_label=True)`, which runs the lane
   lattice for every embedder plus the cloud allowlist and the full airlock for cloud
   embedders.
3. If `embed` accepts `label=` (or `**kwargs`), it is called with the label. Re-check it
   in your plugin if you forward text anywhere.
4. A legacy `embed(texts)` without `label` is accepted **only** for an in-process
   `private`-lane embedder; anything else is refused (`embedder.label_unsupported`).

Built-in embedders are selected with `options.embedder`:

| Value | `embedder_id` | Lane |
|---|---|---|
| `fts5_bm25` (default) | `fts5_bm25` | `private` (in-process, zero dependencies) |
| `openai_http` | `openai_http:<host>:<model>` | derived from `embedding_endpoint` (loopback `local_only`, `private_backend` `private`, else `cloud`) |
| `local` | `local:<library>:<model>` | `private` (needs the `[local-embed]` extra) |
| `plugin:<name>` | your `embedder_id` | your declared `lane` |

Under `[[sink.routes]]`, each route builds its own embedder from its own `options`, and
a route **never** inherits `[inference].endpoint`. An embedder whose lane cannot accept
the route's widest lane is a configuration error (`embedder.lane_downgrade` at delivery
time).

## `aitopsy.rerankers.v1` — `Reranker`

```python
class Reranker(Protocol):
    reranker_id: str
    lane: PrivacyLane
    def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[tuple[int, float]]: ...
```

## `aitopsy.sinks.v1` — `KnowledgeSink`

```python
class KnowledgeSink(Protocol):
    sink_id: str
    capabilities: SinkCapabilities   # upsert, retract, readback, retrieval, async_ingest,
                                     # max_doc_bytes, lanes
    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt: ...
    def retract(self, delivery_key: str) -> SinkReceipt: ...
    def lookup(self, delivery_key: str) -> LookupMatch | None: ...
    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult: ...
```

Delivery is a transactional outbox: `aitopsy sync` claims rows, calls the sink, and
records a `SinkReceipt` (`COMMITTED`, `ACCEPTED_ASYNC`, `RETRACTED`, `REJECTED`). Writes
**must be idempotent per `delivery_key`**. After an ambiguous timeout,
`aitopsy sync --retry` calls `lookup()` first so a crash between the remote write and the
local ACK converges to exactly one logical document.

Select a plugin sink with:

```toml
[sink]
kind = "plugin"
plugin = "my_sink"          # entry-point name
```

### Multi-route dispatch (`[[sink.routes]]`)

A plugin sink can also be one route among several:

```toml
[[sink.routes]]
route_id = "team-kb"
kind = "plugin"
plugin = "my_sink"
lanes = ["cloud"]
buckets = ["general_dev"]
[sink.routes.options]
embedder = "fts5_bm25"
projects = ["my-service-1a2b3c4d"]   # optional: compartments this route may hold
```

The kernel handles routing so that sinks do not have to:

- **Selection.** Routes are evaluated in order, and the first route whose `buckets`,
  `lanes` (intersected with the sink's declared `capabilities.lanes`), and optional
  `options.projects` admit the artifact's `TaintLabel` wins.
- **Re-check before every call.** `check_route` runs before **every** `lookup`, `upsert`,
  `verify`, and `retract` (`route.bucket_not_eligible`, `sink.lane_not_accepted`,
  `taint.compartment_cross`, `embedder.lane_downgrade`). Cloud destinations also pass
  the full airlock.
- **Unrouted artifacts.** Once any route exists, `[sink]` is no longer a delivery
  target, and an artifact no route admits is held as `unrouted` instead of falling back.
- **Delivery keys.** Routed delivery keys are derived from
  `["aitopsy.delivery.v2", sink_id, route_id, artifact_id]`, so the same artifact on two
  routes yields two independent idempotency domains.
- **Fenced outbox.** Rows are claimed with a fresh `claim_token`
  (compare-and-swap) before your sink is called. Before writing, the engine reconciles by
  read-back: if `lookup()` returns the same `content_hash` and `verify()` passes, the
  row commits as `reconciled` with no second write.
- **Destination ownership.** Each queued envelope records a fingerprint of the sink
  family, the address or path and the space it was queued for. For a plugin sink it also
  covers the plugin name. Your sink never receives it. If the configured destination changes while work is queued, the engine leaves the
  work for the old destination untouched and reports `owner_mismatch`. A plugin that
  maps one address to several internal collections must keep that mapping stable, because
  the fingerprint cannot see it.
- **Batching.** A sink may offer an optional `batch_save()` context manager to coalesce
  local index writes. The engine drains each route inside one batch. An error raised when
  the batch closes must propagate, so a failed flush never reads as a successful sync.
- **Closing.** The engine closes the sinks it builds itself and leaves sinks passed in
  by a caller open.

## `ExternalExecSink` (`aitopsy.sink.exec.v1`)

For sinks written in any language. Each operation runs the configured argv once (never
a shell string), writes one JSON line to stdin, and reads one JSON line from stdout.

```text
{"protocol": "aitopsy.sink.exec.v1", "op": "upsert", "delivery_key", "content_hash", "document"}
    -> {"ok": true, "status": "COMMITTED" | "ACCEPTED_ASYNC", "remote_id", "content_hash"}
{"op": "retract", "delivery_key"}        -> {"ok": true, "status": "RETRACTED"}
{"op": "lookup", "delivery_key"}         -> {"ok": true, "found", "remote_id", "content_hash"}
{"op": "verify", "delivery_keys": [...]} -> {"ok": true, "missing": [], "mismatched": []}
failure                                  -> {"ok": false, "error": "...", "retryable": true|false}
```

Timeouts and non-zero exits are retryable. Configuration:

```toml
[sink]
kind = "external_exec"
options = { command = ["my-rag-ingest"], args = ["--collection", "notes"], timeout_s = 30.0, lanes = ["local_only", "private"] }
```

## `ExternalHttpSink` (`aitopsy.sink.http.v1`)

A generic REST/webhook contract relative to `[sink].destination` (`{key}` is the
64-hex delivery key):

```text
PUT    {base}/documents/{key}   {"delivery_key", "content_hash", "document"}
                                -> 2xx {"remote_id"?, "content_hash"?, "status"?}
GET    {base}/documents/{key}   -> 200 {"remote_id", "content_hash"} | 404
DELETE {base}/documents/{key}   -> 2xx | 404
```

`PUT` must be idempotent per key. A bearer token is read from the environment variable
named by `options.token_env`. Loopback destinations (`127.0.0.1`, `localhost`) receive
the `local_only` lane (plus `private` with `options.accept_private = true`); anything else
is treated as the `cloud` lane and must pass the egress airlock
(`[privacy].allow_cloud_egress = true`). `options.lanes` may narrow the default.

```toml
[sink]
kind = "external_http"
destination = "https://rag.example.com/api"
options = { token_env = "MY_RAG_TOKEN", timeout_s = 30.0 }
```

Both external sinks let private or proprietary RAG systems integrate with **zero** code
or names in this repository.

## HTTP security policy

`aitopsy.inference.http_guard` is shared by the OpenAI-compatible, Anthropic, and
Gemini backends, the `openai_http` embedder, and the RAGFlow, external HTTP, and vector
HTTP sinks:

- **Parsed origins, not string prefixes.** `parse_origin` refuses whitespace,
  backslashes, NUL, any scheme other than `http`/`https`, userinfo or `@` in the
  authority, empty hosts, and invalid ports. Hosts are lowercased, trailing-dot
  stripped, and IP literals are canonicalized.
- **Allowlist matching.** A URL entry in `privacy.cloud_allowlist` or
  `privacy.private_backend` must match the exact origin (scheme, host, port) and a path
  prefix on a segment boundary. A bare-host entry matches that host, or (allowlist only)
  a subdomain on a label boundary. So `https://api.example.com/v1` does not cover
  `https://api.example.com.attacker.test/` or `https://api.example.com/v10`.
- **No redirects, ever.** `NoRedirectHandler` turns every 3xx into an error
  (`http.redirect_refused`), so an allowed origin cannot bounce a payload to another
  host.
- **Lane from address.** Unparseable → `cloud` (fail closed); matches `private_backend` →
  `private`; loopback (`localhost`, `127.0.0.1`, `::1`) → `local_only`; anything else →
  `cloud`. Loopback requests bypass environment proxies.
- **Egress gate.** Every request body passes `egress_gate`: the lane lattice, then
  (for cloud) `allow_cloud_egress`, the allowlist, and the airlock's residual-secret,
  canary, and scan-bound checks. Error strings recorded on the outbox are scrubbed of
  secrets and PII, and destinations in error details pass through `redact_url`, which
drops query, fragment, and userinfo.

## Optional canonical documents

A sink can implement `aitopsy.sinks.canonical.CanonicalDocSink` in addition to
the regular sink ABI. `upsert_canonical` receives keyword arguments
`source_key`, `title`, `content_text`, `metadata`, `idempotency_key` and
`version_tag`. It returns a mapping with a stable `document_id` and
`version_id`. `purge_document(doc_id)` returns true when removed, false when
already absent, and raises on an uncertain result. Support is checked before
changing a destination. The built-in Markdown and SQLite sinks adapt their
regular write, verify and retract operations. Private canonical files require
an eligible private destination, such as an opted-in local SQLite route.
