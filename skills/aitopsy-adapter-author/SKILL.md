---
name: aitopsy-adapter-author
description: Use when adding support for a new AI chat store (aitopsy.sources.v1) or a new knowledge sink (aitopsy.sinks.v1), or when `aitopsy probe` reports a store as DETECTED_UNSUPPORTED. Step-by-step guide plus templates and conformance checks.
---

# Authoring an aitopsy plugin

Two plugin kinds are covered here. Full ABI details: `docs/plugin-abi.md`.

| Kind | Entry-point group | Protocol |
|---|---|---|
| Source adapter | `aitopsy.sources.v1` | `aitopsy.domain.source.SourceAdapter` |
| Knowledge sink | `aitopsy.sinks.v1` | `aitopsy.domain.backend.KnowledgeSink` |

## Ground rules

- Standard library only in the default code path; third-party SDKs are lazy-imported
  inside the adapter and declared as an optional extra.
- Keep modules focused and split them by responsibility.
- Fixtures are **synthetic** and generated in tests. Never commit real transcripts,
  personal home paths, private IPs, hostnames, or credentials. Use placeholders such as
  `<USER_HOME>` and documentation IPs (`192.0.2.x`).
- Adapters are **read-only** and decode only closed snapshots produced by the kernel.

## A. New source adapter

1. **Capture a fingerprint, not data.** Run `aitopsy probe --json` and copy the
   `fingerprint` and `diagnostics` of the `DETECTED_UNSUPPORTED` store (table names,
   JSON keys, file layout). Do not copy any message content.
2. **Create the module** (in-tree `src/aitopsy/sources/<id>.py`, or your own package):

```python
from collections.abc import Iterable, Iterator
from typing import Any

from aitopsy.domain.source import (
    ChangeSet, ChatManifest, Cursor, DiscoveryRoots, NativeChatRef, SchemaMatch,
    Snapshot, SnapshotMethod, SnapshotSpec, SourceDescriptor, StoreCandidate,
)


class MyToolAdapter:
    descriptor = SourceDescriptor(
        adapter_id="my_tool",
        display_name="My Tool",
        surface="cli",                      # cli | ide | desktop | web_export
        store_globs=(".my_tool/sessions",),
        supported_schema_versions=("v3",),
    )

    def discover(self, roots: DiscoveryRoots) -> Iterable[StoreCandidate]: ...
    def fingerprint(self, candidate: StoreCandidate) -> SchemaMatch: ...
    def snapshot_spec(self, candidate: StoreCandidate, target_dir: str) -> SnapshotSpec:
        # SQLITE_BACKUP for databases (WAL-safe), FILE_COPY for JSONL trees.
        ...
    def manifest(self, snapshot: Snapshot) -> ChatManifest: ...
    def changes(self, snapshot: Snapshot, cursor: Cursor | None) -> ChangeSet: ...
    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]: ...
```

3. **Register it.** In-tree: add `"my_tool": "aitopsy.sources.my_tool:MyToolAdapter"` to
   `BUILTIN_ADAPTERS` in `src/aitopsy/sources/registry.py` and home-relative globs to
   `ROOT_MATRIX` in `src/aitopsy/discovery/roots.py`. Out-of-tree:

```toml
[project.entry-points."aitopsy.sources.v1"]
my_tool = "my_pkg.adapter:MyToolAdapter"
```

4. **Unknown versions stay visible.** `fingerprint()` must return
   `supported=False` (never raise) for unrecognized schemas so the store lands in
   `DETECTED_UNSUPPORTED` rather than disappearing from the coverage denominator.
5. **Write conformance tests** with a recipe-generated fixture in `tmp_path`:
   - `discover()` finds the store under a synthetic home and nothing outside it;
   - `fingerprint()` -> `READY` for the known version, `DETECTED_UNSUPPORTED` otherwise;
   - `manifest()` counts every chat; zero-turn chats are reported, not dropped;
   - `read_chat()` yields turns with stable ordering and role/author envelopes;
   - snapshotting a store with an open writer loses no committed rows.
6. **Verify:** `uv run pytest`, `uv run ruff check src tests scripts`,
   `python3 scripts/check_hygiene.py`, then `aitopsy probe --root <fixture> --json`.

## B. New knowledge sink

1. Implement the `KnowledgeSink` protocol. Every write is keyed by an idempotent
   `delivery_key`; `lookup()` lets `aitopsy sync --retry` reconcile ambiguous timeouts.

```python
from collections.abc import Sequence
from typing import Any

from aitopsy.domain.backend import (
    LookupMatch, ReceiptStatus, SinkCapabilities, SinkReceipt, VerifyResult,
)


class MySink:
    sink_id = "my_sink"
    capabilities = SinkCapabilities(readback=True)

    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        remote_id = ...  # write; must be idempotent per delivery_key
        return SinkReceipt(self.sink_id, delivery_key, ReceiptStatus.COMMITTED, remote_id)

    def retract(self, delivery_key: str) -> SinkReceipt: ...
    def lookup(self, delivery_key: str) -> LookupMatch | None: ...
    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult: ...
```

2. Register under `aitopsy.sinks.v1` and select it with
   `[sink] kind = "plugin"`, `plugin = "<entry point name>"`.
3. No Python? Use `ExternalExecSink` (JSONL over stdin/stdout) or `ExternalHttpSink`
   instead; see `docs/plugin-abi.md`. Private sinks need **zero** code or names in this repo.
4. Conformance: upsert 3 synthetic docs -> `verify` -> re-upsert (no duplicates) ->
   simulated timeout then `lookup` -> `retract`. Respect `capabilities.lanes`: a sink that
   does not list `private` must never receive private-lane documents.
