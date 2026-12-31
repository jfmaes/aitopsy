# Central Server & Remote Sync (Optional)

Standalone `aitopsy` requires no daemon and makes zero network calls. When you want to sync
transcripts and telemetry across multiple machines (e.g. a workstation + laptop), `aitopsy`
adds an optional client/server sync layer plus S3, Azure Blob, and private remote LanceDB
support.

The core package remains zero-dependency (`dependencies = []`). S3 (`aitopsy[s3]`), Azure Blob
(`aitopsy[azure]`), and LanceDB (`aitopsy[lancedb]`) are optional extras that lazy-import only
when selected.

## 1. Single-lane central `aitopsy server` (100% stdlib)

Run one isolated process and root directory per lane (`--lane open` or `--lane private`). Each
root writes a `.aitopsy-lane` marker on first start and refuses to be reused by the opposite
lane.

```bash
# Open lane (e.g. port 8120)
export AITOPSY_OPEN_TOKEN="replace-with-random-token"
aitopsy server --lane open --root ~/aitopsy-server/open --host 127.0.0.1 --port 8120 \
  --token-env AITOPSY_OPEN_TOKEN

# Private lane (separate process, separate root, Tailscale/LAN only)
export AITOPSY_PRIVATE_TOKEN="replace-with-different-random-token"
aitopsy server --lane private --root ~/aitopsy-server/private --host 127.0.0.1 --port 8121 \
  --token-env AITOPSY_PRIVATE_TOKEN
```

Every upload stages into `staging/`, verifies `.telemetry.manifest.json`, `markdown_digest`,
and hardened SQLite integrity, installs immutably into `generations/<machine>/<gen>/`, and
atomically swaps `pointers/<machine>.json`. Read-only `POST /mcp` serves only committed active
pointers; `staging/` and uncommitted generations are invisible.

If ChatGPT returns `UNAUTHORIZED` and explicitly asks you to reconnect Aitopsy, reconnect
the app in ChatGPT's settings. Then retry a read-only call such as `summarize_telemetry`.
A successful machine sync verifies the upload path only. Reconnecting the app does not
require rotating machine tokens or changing lane permissions.

For multi-machine write isolation, configure per-machine tokens in `config.toml`:

```toml
[server]
lane = "open"
root = "/var/lib/aitopsy/open"

[server.machine_tokens]
laptop-a = "AITOPSY_TOKEN_LAPTOP_A"
workstation = "AITOPSY_TOKEN_WORKSTATION"
```

## 2. Pushing and pulling between machines

```bash
# Laptop: export locally, then push open and private lanes
aitopsy transcripts --out ~/aitopsy-transcripts
aitopsy push --root ~/aitopsy-transcripts --lane open \
  --endpoint http://127.0.0.1:8120 --token-env AITOPSY_OPEN_TOKEN --json
aitopsy push --root ~/aitopsy-transcripts --lane private \
  --endpoint http://127.0.0.1:8121 --token-env AITOPSY_PRIVATE_TOKEN --json

# Second machine: pull into a dedicated cache directory (never your live mirror)
aitopsy pull --out ~/aitopsy-cache --lane open \
  --endpoint http://127.0.0.1:8120 --token-env AITOPSY_OPEN_TOKEN --json
```

- **Fail-closed egress:** Pushing `private` to any non-loopback host requires an exact-origin
  `[sync].private_endpoint` match in `config.toml` (bare-host `[privacy].private_backend` is
  never accepted). Pushing `open` to any non-loopback host requires
  `[privacy].allow_cloud_egress = true`.
- **Proxy & redirect safety:** Private and loopback sync traffic refuses HTTP 3xx redirects
  and bypasses `HTTP_PROXY` / `HTTPS_PROXY` environment variables.
- **Withdrawals are explicit:** When a machine's local lane is empty and you run
  `aitopsy push --machine <name> --withdraw`, `aitopsy` sends an authenticated withdrawal
  tombstone that physically deletes stored generation files on the server and purges pulled
  laptop caches. Without `--withdraw`, a push naming a machine that is absent locally but
  present on the remote is refused (exit 2) instead of erasing it; `--withdraw` without
  `--machine`, or for a machine that still exists locally, is refused too. `--dry-run
  --withdraw` reports `would_withdraw` and changes nothing.
- **Isolated conversations stay off the open lane:** `aitopsy push --lane open` is refused
  while any `[transcripts]` isolation mode (`isolated`, `unknown_workspace`, `tool_paths`,
  after inheritance) is `"open"`, because those modes write conversations of excluded or
  unchecked workspaces into `open/`. Set them to `"hidden"` or `"skip"` and re-export
  (`aitopsy transcripts --force`), or pass `--allow-isolated-open` when you mean to publish
  them. Projects marked with `.aitopsy-private` are always in `hidden/` and never reach the
  open lane in any mode.

## 3. S3 / S3-compatible & Azure Blob backends

```bash
# Install optional SDK extra
pip install 'aitopsy[s3]'      # AWS S3, Cloudflare R2, Garage, RustFS
pip install 'aitopsy[azure]'   # Azure Blob Storage
```

```toml
[sync]
backend = "s3"
bucket = "my-aitopsy-sync"
prefix = "aitopsy"
region = "us-east-1"
# For self-hosted S3-compatible (Garage/RustFS) private lane:
private_endpoint = "https://garage.example.test:3900"
```

Objects are stored under `<prefix>/<lane>/generations/<machine>/<gen>.tar.gz` (uploaded first)
and `<prefix>/<lane>/pointers/<machine>.json` (swapped last).

- **S3 exact origin:** The S3 client uses path-style addressing (the bucket never moves into
  the host name), and every request the SDK is about to send is checked against the
  authorized endpoint's scheme, host and port. A virtual-hosted rewrite, a region redirect or
  an endpoint swap is refused (`sync.s3_origin_drift`) before anything leaves the machine.
- **Azure errors carry no SAS:** Azure failures report the operation, exception type, HTTP
  status and Azure error code only. The SDK's message (which can quote the request URL and its
  `sig=`) is never repeated, the original exception is not chained, and query strings are
  stripped from SDK URLs before they are authorized.

> Note: Physical deletion of withdrawn generations removes current objects, but buckets with
> object versioning or Azure soft delete retain historical versions according to your bucket
> lifecycle policy.

## 4. Private remote LanceDB (semantic vector search)

Remote LanceDB URIs (`s3://`, `az://`, `https://`) default to `cloud`-only. To store private
distilled notes on a self-hosted S3/Azure/LAN LanceDB endpoint, configure an exact-origin
`[sync].private_endpoint` and opt in explicitly with `accept_private = true`:

```toml
[sync]
private_endpoint = "https://garage.example.test:3900"
region = "garage"

[sink]
kind = "lancedb"
destination = "s3://private-bucket/lancedb"

[sink.options]
accept_private = true
storage_options = { aws_endpoint = "https://garage.example.test:3900" }
```
