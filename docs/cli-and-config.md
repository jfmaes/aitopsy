# CLI & configuration reference

This page documents every `aitopsy` subcommand, every flag, the frozen exit-code
contract, the environment variables the kernel honors, and the complete `config.toml`
schema. Everything here is derived from `src/aitopsy/cli.py`,
`src/aitopsy/commands/__init__.py`, `src/aitopsy/errors.py`, `src/aitopsy/paths.py`, and
`src/aitopsy/config.py`; `aitopsy <command> --help` is always authoritative for the
build you have installed.

- [Global flags and the `--json` envelope](#global-flags-and-the---json-envelope)
- [Exit codes](#exit-codes)
- [Environment variables](#environment-variables)
- [State, config, and cache locations](#state-config-and-cache-locations)
- [Commands](#commands)
- [`config.toml` schema](#configtoml-schema)

---

## Global flags and the `--json` envelope

```text
aitopsy [-h] [--version] [--json] [--config CONFIG] [--state-dir STATE_DIR] <command> ...
```

| Flag | Meaning |
|---|---|
| `--json` | Emit one machine-readable JSON document on stdout. Accepted **before or after** the subcommand (`aitopsy next --json` is the agent contract). |
| `--config PATH` | Use this `config.toml`. A path that does not exist is an error (exit `2`). |
| `--state-dir DIR` | Relocate the state directory (blackboard, journal, reports, inbox). When set, the cache also moves to `<DIR>/cache` unless `AITOPSY_CACHE_DIR` is set, so `--state-dir` fully isolates a run. |
| `--version` | Print `aitopsy <version>` and exit. |

With `--json`, every command prints exactly one envelope:

```json
{"ok": true,  "command": "probe", "data": { ... }}
{"ok": false, "command": "apply", "error": {"code": "usage_error", "message": "...", "exit_code": 2, "details": { ... }}}
```

Without `--json`, success prints `message` (if any) followed by `key: value` lines, and
errors print `aitopsy: error: <message>` (plus the usage line) on stderr.

## Exit codes

Exit codes are a frozen public contract (`aitopsy.errors.ExitCode`). Typed errors never
produce `1`.

| Code | `ExitCode` | Error classes (`error.code`) | Typical cause |
|---|---|---|---|
| `0` | `OK` | — | Success. |
| `1` | `INTERNAL` | `internal_error` | An unexpected exception (a bug). `details.traceback` is included. |
| `2` | `USAGE` | `UsageError` (`usage_error`), `ConfigError` (`config_error`), `CommandNotImplementedError` (`command_not_implemented`) | Bad arguments, unknown/mistyped config keys, invalid onboarding answers. |
| `3` | `DEPENDENCY` | `MissingDependencyError` (`missing_dependency`), `AccessError` (`access_denied`, `read_refused`, `snapshot_incomplete`) | A required optional extra or pipeline feature is missing; a store or file is not accessible; a read-only command cannot read a sealed profile copy honestly; a selected store could not be read completely. |
| `4` | `VERIFICATION` | `VerificationError` (`verification_failed`), `CoverageError` (`coverage_incomplete`), `InvariantError` (`invariant_violated`, `snapshot_damaged`), `InvalidTransitionError` (`invalid_transition`) | `UNACCOUNTED > 0`, an invariant `I1`–`I18` failed, a cached snapshot is damaged, `doctor --strict` found a failing check. |
| `5` | `RETRYABLE` | `RetryableError` (`retryable`), `BackendError` (`backend_error`), `SinkError` (`sink_error`), `BoardBusyError` (`board_busy`), `LeaseError` (`lease_error`) | A model endpoint or sink timed out, the board was busy, a lease was superseded. Safe to retry. |
| `6` | `POLICY` | `PolicyBlockedError` (`policy_blocked`), `BudgetExceededError` (`budget_exceeded`) | A privacy lane, egress airlock, compartment, or budget rule refused the operation. |

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `AITOPSY_STATE_DIR` | `paths.py` | State directory (below `--state-dir`, above platform defaults). |
| `AITOPSY_CONFIG` | `paths.py` | Path to `config.toml` (below `--config`, above platform defaults). |
| `AITOPSY_CACHE_DIR` | `paths.py` | Cache directory (snapshots live in `<cache>/snapshots`). |
| `AITOPSY_WINDOWS_HOME` | `discovery/roots.py` | Inside WSL2, the Windows profile to scan in addition to the Linux home (precedence: `AITOPSY_WINDOWS_HOME` → translated `USERPROFILE` → auto-detection). |
| `AITOPSY_HYGIENE_DENYLIST` | `scripts/check_hygiene.py` | User-local private terms the OSS hygiene gate must reject: a file path, or a comma-separated list. Terms are never echoed. |
| `AITOPSY_CASS_BIN` | `integrations/cass.py` | Path to an optional `cass` binary (lexical search accelerator over the sanitized projection). |
| `AITOPSY_CM_BIN` | `integrations/cm.py` | Path to an optional `cm` binary (procedural-playbook bridge). |
| `AITOPSY_PGVECTOR_DSN` | `sinks/vector_factories.py` | Default env var holding the pgvector DSN (override the name with `options.dsn_env`). |
| `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `OPENAI_API_KEY` | `inference/` | Credentials for `[inference] mode = "cloud"` workers (checked in that order when `worker` is unset). |
| any name you choose | `token_env`, `api_key_env`, `dsn_env` options | Sinks and embedders read credentials only from environment variables **named** in config, never from literal values. |

## State, config, and cache locations

Precedence (highest first): CLI flag → `AITOPSY_*` env → platform default.

| Platform | State dir (blackboard) | Config file | Cache dir |
|---|---|---|---|
| Linux / WSL2 / POSIX | `${XDG_STATE_HOME:-~/.local/state}/aitopsy` | `${XDG_CONFIG_HOME:-~/.config}/aitopsy/config.toml` | `${XDG_CACHE_HOME:-~/.cache}/aitopsy` |
| macOS | `~/Library/Application Support/aitopsy` (XDG honored if set) | `~/Library/Application Support/aitopsy/config.toml` | `~/Library/Caches/aitopsy` |
| Windows | `%LOCALAPPDATA%\aitopsy\state` | `%APPDATA%\aitopsy\config.toml` | `%LOCALAPPDATA%\aitopsy\cache` |

Inside the state dir: `blackboard.sqlite` (WAL), `projection.sqlite` (FTS5 evidence
projection), `objects/` (overflow object store), `journal/<journal_id>/` (apply/revert),
`reports/` (`tier0.json|html`, `full.json|html`), `inbox/` (staged web exports), and
`schedules/`. The state dir **must** be on a local filesystem: `aitopsy doctor` fails on
9P/drvfs (WSL `/mnt/<drive>`), NFS, SMB/CIFS, and SSHFS.

WSL and native Windows keep separate default state directories. A profile planned
under WSL records Windows workspaces as `/mnt/<drive>/...` paths. A native Windows
build maps those records back to drive paths when it looks for instruction files and
checkouts. Upgrade and back up each platform's state on its own. Run one build at a
time against a shared Markdown vault.

Read-only commands open a board, projection or SQLite knowledge base in place. When
the directory is sealed (a read-only mount, or no write permission for anyone) and
the database is a cleanly closed WAL file, they read it in SQLite immutable mode and
check the files before and after the open. A copy they cannot read honestly, such as
an uncheckpointed WAL without its `-shm` file or a hot journal, is refused with
`read_refused` (exit `3`) and guidance. Write commands refuse a sealed directory
instead of changing its permissions. Native Windows never treats a copy as sealed.

The config file is user-owned and never auto-created; `aitopsy answer` merges validated
changes into it.

---

## Commands

Every command accepts `--json`, `--config`, and `--state-dir`. Argument shapes come from
`PLANNED_COMMANDS` (the frozen contract) plus the non-breaking extras in
`commands/__init__.py:EXTRA_ARGS`.

### `next`

```text
aitopsy next [--json]
```

Show the current onboarding state (`S0_BOOTSTRAP` … `S10_CONTINUOUS`) and the next
blocking decision. Auto-advances any state whose questions are answered and whose exit
gate has opened. `data` keys: `state`, `next_step`, `blocking_question`,
`optional_questions`, `options`, `command_hint`, `gate_blocked`, `skipped`, `complete`,
`progress {index, total, percent, completed_states}`, `facts {stores, runs, latest_run,
open_proposals, outbox_pending, inbox_items}`, `answers`, `auto_advanced`. See
[onboarding.md](onboarding.md) for the full state table.

### `answer`

```text
aitopsy answer <question_id> <value> [--json]
```

Validate and record one onboarding answer, apply its side effects (config merges, inbox
creation), and advance when the state is complete and its gate passes. Adds
`recorded {question_id, value}`, `advanced`, `previous_state`, and `effects`
(`config_file`, `config_updates`, `inbox_dir`, `export_guides`) to the `next` shape.
Invalid values, or questions from a later state, exit `2` with the allowed options in
`error.details`.

### `probe`

```text
aitopsy probe [--root DIR]... [--offline] [--no-record] [--json]
```

| Flag | Meaning |
|---|---|
| `--root DIR` | Scan only this directory (repeatable; the first acts as the profile home). Hermetic: no WSL/Windows cross-mounts. Same resolver as `plan-run --root`. |
| `--offline` | Skip local inference endpoint probing. |
| `--no-record` | Do not register discovered stores on the blackboard. |

`data`: `roots`, `stores` (candidates with `store_id`, `adapter_id`, `path`, `kind`,
`status`, `schema_version`, `fingerprint`), `summary {stores, by_status, recorded}`,
`host {aitopsy, python, sqlite {version, fts5, json1}, uv, extras, hardware}`,
`endpoints`, `sinks`, `web_exports`. Store statuses: `READY`, `DETECTED_UNSUPPORTED`,
`LOCKED`, `EMPTY`.

### `doctor`

```text
aitopsy doctor [--strict] [--json]
```

Run environment diagnostics. Each check is `{id, status: pass|warn|fail, message,
remediation}`. Checks: `python.version`, `sqlite.features`, `state.wal_safe`,
`board.migrations`, `board.wal`, `board.integrity` (`PRAGMA quick_check`),
`sources.permissions`, `outbox.health`, `config.integrity`, `config.permissions`
(group/world-writable config is a warning), `sinks.reachable`, `helpers.uv`.
`data`: `status`, `summary {pass, warn, fail}`, `checks`, `paths`. `--strict` turns any
failing check into exit `4`. Mirror checks also warn about incomplete exports,
stale web archives and missing or expired server tokens when applicable.

### `import-export`

```text
aitopsy import-export <path> [--provider {chatgpt,claude,grok,gemini,perplexity}] [--json]
```

Stage an official web-app export (`.zip`, `.tar`, `.tar.gz`, `.tgz`, or a bare `.json`)
into `<state_dir>/inbox` through the bounded archive unpacker, and register it as a
`web_export` store. The staging key is derived from the archive's SHA-256, so
re-importing the same file returns `already_registered: true`. `--provider` overrides
auto-detection. `data`: `already_registered`, `store_id`, `adapter_id`, `provider`,
`snapshot_id`, `path`, `members`, `next` (`"aitopsy plan-run --json"`).

To stage completed downloads from all resolved profiles, including the Windows
profile under WSL, run the following command without a path or `--provider`.

```sh
aitopsy import-export --scan-drops --json
```

The scan checks the top level of `Downloads` and `Desktop`. It applies source
exclusions and restricted terms before opening files, skips symlinks, and
validates each recognized archive or JSON export before registration. It returns
four counts. `scanned_dirs` counts folders read, `imported` counts new stores,
`already_registered` counts repeat downloads, and `skipped_incomplete` counts
unfinished downloads and unreadable, unsafe or incomplete candidates. Browser
suffixes `.crdownload`, `.part`, `.partial`, `.download` and `.tmp` are skipped.
Unrelated files and excluded paths stay out of the report.

Staging leaves the downloads in place. `plan-run` reads the state inbox.
To refresh a mirror, rerun your usual `transcripts` command with the downloads
still present or include the inbox as an additional `--root` after the profile
root. Existing isolation and `hidden/` rules still apply.

### `plan-run`

```text
aitopsy plan-run [--preset {fast,balanced,deep}] [--budget TOKENS] [--root DIR]... [--exclude GLOB]... [--json]
```

Snapshot every included store, freeze the coverage denominator (chat + segment ledgers),
build work packs, and estimate tokens and cost.

| Flag | Default | Meaning |
|---|---|---|
| `--preset` | `balanced` | Budget/coverage preset (`fast`, `balanced`, `deep`; see [architecture.md](architecture.md#budget-engine)). |
| `--budget TOKENS` | none | Positive token budget for this run; units that do not fit are visibly deferred as `EXCLUDED_BUDGET_DEFERRED` (never silently dropped). Echoed as `budget_tokens`. |
| `--root DIR` | home and configured roots, plus the Windows profile under WSL when available | Replace automatic profile discovery with these directories (repeatable). The selected state's export inbox is also included. |
| `--exclude GLOB` | — | Exclude matching paths (repeatable). |

### `run`

```text
aitopsy run (--plan PLAN_ID [--resume | --pilot] | --pilot | --resume) [--backend MODE] [--json]
aitopsy run --incremental [--store ID] [--backend MODE] [--json]
```

Execute a frozen plan or check for new conversations. A run queues eligible documents
in the outbox. Use `sync` to deliver them.

| Flag | Meaning |
|---|---|
| `--plan PLAN_ID` | Run this frozen plan. |
| `--resume` | Resume the specified run. Without a plan ID, continue the latest run or start an incremental check if it completed. |
| `--incremental` | Check selected stores for new or changed conversations and resume any matching unfinished check. |
| `--store ID` | Limit an incremental check to one store. |
| `--pilot` | Map only a pilot sample: the highest-scoring `ceil(pilot_fraction × units)` by triage score (`[onboarding].pilot_fraction`, default 3%). The rest are visibly deferred. |
| `--backend MODE` | Override `[inference].mode` for this invocation: `none`, `openai_compat`, `cloud`, `work_pull`, `cli_driver`. |

With `mode = "none"` or `"work_pull"` no in-process backend is constructed. `none`
finishes as `TIER0_ONLY`/`TIER0_COMPLETE` (detectors only). `work_pull` finishes as
`AWAITING_WORKERS` until every pack has been claimed and submitted through
`aitopsy work`.

A completed run can include quarantined segments. Both normal and incremental
runs return `quality_warnings` when checks flag concentrated categories or
quarantines. Inspect the counters with `aitopsy review-loss --quarantine --json`.
The [Map retry contract](map-receipts.md#mixed-submissions-and-the-retry-contract)
explains when a run stops.

### `work`

```text
aitopsy work claim   [--run RUN_ID] [--out PATH] [--worker ID] [--json]
aitopsy work submit  <lease_id> <file|-> [--json]
aitopsy work release <lease_id> [--json]
```

The pull-queue interface for external workers (your coding-agent subscription, a human,
or another machine).

- **`claim`** leases the next eligible pack (respecting `[inference].worker_lane`).
  Without `--out`, `data.lease` is the full pack. With `--out PATH`, the full pack is
  written atomically to `PATH` with `0600` permissions and stdout carries only compact
  lease metadata (`lease_id`, `pack_id`, `worker`, `fence`, `lease_until`, `schema`,
  `egress_receipt`, `prompt_version`, `run_id`, `worker_lane`, `est_tokens`, `units`,
  `out`, `bytes`, `sha256`) plus `submit_hint` and `release_hint`. Returns
  `{"lease": null, "message": "no work available"}` when the queue is empty.
  `--worker` sets a stable worker id (default `cli-<pid>`).
- **`submit`** reads a `map.v1` JSON document from a file (or stdin with `-`) and runs it
  through the anti-lazy validators. `--out`/`--run` are rejected here. The CLI supplies
  the lease, so the document needs only `schema` and `dispositions`. An optional
  `pack_id` or `lease_token` must match the lease. The kernel creates every citation
  from the submitted quote. An optional `usage` object reports the worker's metered
  tokens, and the pack estimate is charged without it. Invalid candidates are pruned
  and listed in `pruned[]` when a valid candidate survives in the same unit.
  When only some units fail, `partial: true` reports which units were isolated.
  Continue claiming work for the same run. A retry can carry `retry_checks` on
  the affected unit. Review that unit's visible evidence against the named
  checks. A successful partial submission never authorizes resubmitting its
  accepted units.
- **Withdrawals during a lease.** If evidence of a leased unit was withdrawn after the
  claim, nothing from that answer is saved. The reply exits `0` with
  `accepted: false`, withdrawn units are excluded with the reason
  `withdrawn:<REASON>`, and the healthy units are reissued in a fresh pack without
  costing an attempt. Claim them again.
- **`est_tokens`** is the estimate for the claiming worker's view of the pack. A pack
  that no longer fits the budget is deferred visibly as `EXCLUDED_BUDGET_DEFERRED`.
  Estimates are approximate (about four characters per token plus fixed overheads).
- **`release`** returns a held lease (`released_to: "RETRY_PENDING"`). A superseded token
  fails with `LeaseError` (exit `5`).

### `show`

```text
aitopsy show <span_ref> [--project PROJECT] [--lane {cloud,local_only,private}] [--json]
aitopsy show canonical:<doc_key>@<blob> [--json]
aitopsy show <span_ref> --run RUN_ID --project PROJECT [--lane {cloud,local_only,private}] [--json]
```

Resolve a `SpanRef` (`conv_id:turn_start-turn_end#char_start-char_end@hash8`) back to
verified raw text from the evidence projection. The project compartment is inferred from
the span when `--project` is omitted. Zero or several compartments are refused, and an
explicit `--project`/`--lane` that conflicts with the span's provenance exits `6`. The
reader lane defaults to `private` (the local terminal). `data`: `span_ref`, `text`,
`project_id`, `project_source`, `privacy_lane`, `reader_lane`, `lane_source`,
`author_kinds`, `verified`.

The command is read-only. It refuses a citation whose current text no longer matches,
reasoning, `meta`, hidden or truncated turns (`evidence.hidden`), suppressed or
restricted evidence (`evidence.withdrawn`) and a personal statement for a reader below
`private` (`lane.personal`). A single visible tool result can be opened, including a
failed check. Tool call arguments stay closed. A `canonical:` citation reopens the
committed Git blob and checks its hash.

`--run RUN_ID --project PROJECT` opens the version that run froze, after the source has
changed. `--project` is required and must equal the project the frozen evidence records.
The reader lane is the strictest of the frozen lane, today's lane, current decision
floors and the personal-statement rule. The command never falls back to current text.
A run that froze no pin for that conversation opens a span only while that exact revision
is still live. It refuses an unknown run (`unknown_run`), a missing or damaged pin, tool
calls and output with an unknown status. The reply adds `run_id`, `evidence` (`pinned` or
`frozen_live`) and `source_revision`.

Both forms treat citations from an `__unknown__:` scope, such as a web archive or chats
without a project, as `private`. Only a private reader opens them. The MCP tool
`aitopsy_open_span` is narrower than `show`. It opens only typed user turns of the bound
project at the server's lane.

Withdrawing an individual note protects the cited passage inside longer
requests and identical messages in the same conversation. A separate
sentence can still open on its own if the reader can verify the exact
boundary. In that conversation the MCP tool omits neighbouring turns and
limits the returned message text to the verified excerpt. A `truncated`
flag can indicate this cut or the ordinary display limit.

### `report`

```text
aitopsy report [--tier0 | --full] [--limit N] [--json]
```

Generate the utilization forensics report into `<state_dir>/reports/{tier0,full}.{json,html}`.
`--tier0` (the default when `--full` is absent) runs the zero-LLM detector sweep on demand.
`--limit` (default `5`) caps top proposals. `data`: `tier`, `generated_at`, `llm_calls`
(`0`), `metrics` (per detector `D1`–`D16`: `events`, `conversations`, `mean_severity`),
`telemetry`, `coverage {stores_by_status, latest_run, accounting}`, `proposals`, `sweep`
(Tier-0), `files {json, html}`; `--full` adds `interventions`, `outbox`, `artifacts`,
`ai_usage` (per harness/model/task-class/day), `projects` (per-project decisions, mysteries,
and top proposals), `reuse_and_skills`, and `customization_hygiene` (skill/MCP/plugin
`MERGE`/`KILL`/`OPTIMIZE`/`KEEP` recommendations).

A report can be shared as JSON or HTML, so every branch is filtered before rendering.
Each active decision is re-checked against the turns it cites, as frozen by the run that
cited them, and carries its honest `tier`. An open question follows the same evidence
withdrawals. A row that fails is withheld and counted by reason in the project's
`withheld` map. Nothing is deleted, edited or relabeled on the board.

| Reason | Meaning |
|---|---|
| `withdrawn` | Its evidence is suppressed, by range or whole conversation. |
| `out_of_scope` | It cites another project or a restricted workspace. |
| `hidden` | It cites only reasoning, `meta` or hidden content. |
| `personal` | It is an identity claim, a biography or `personal` bucket material. |
| `unproven` | It has no evidence the report can check. |
| `mismatched` | It no longer matches its evidence or its fold record. |
| `disputed` | The user's next typed reply disputes the cited turn. |
| `unsupported` | The statement says more than its evidence. |

Restrictions come from the operator's current configuration. A project disappears when its
key or any workspace its conversations recorded is restricted. Reports match path names
in all sources. Only absolute local workspace paths recorded by trusted stores can
trigger a check of linked worktrees and Git remotes or a scan of workspace files.
The comparison against existing instructions also skips roots you restricted after
planning. Restricted directories are excluded from scans for rules, skills, MCP servers
and plugins. The top-level `withheld` counts `restricted_projects` and
`restricted_entries`. `--tier0` applies the same restrictions and the same proposal
grouping and visibility as a full run. Withheld counts cover the rows examined, at most
200 per project and kind.

### `bench`

```text
aitopsy bench [--canary] [--backend MODE] [--json]
```

Benchmark the configured (or `--backend`-overridden) inference backend. `--canary` runs
planted-needle and schema-conformance probes and assigns capability tier `A`, `B`, or `C`.

### `proposals`

```text
aitopsy proposals list [--ranked] [--limit N] [--status STATUS] [--json]
aitopsy proposals show <proposal_id> [--json]
```

`list` (default `--limit 20`) orders by `created_at` or, with `--ranked`, by
`rank_score`; `--status` is one of `OPEN`, `ACCEPTED`, `REJECTED`, `APPLIED`, `REVERTED`,
`SUPERSEDED`. `show` adds `targets`, `diff`, `default_root`, and a `preview_hint`.

```text
aitopsy proposals compact [--dry-run] [--no-preview-check] [--json]
```

`compact` recomputes Tier-0/Tier-1 proposals over canonical utilization scopes, then
moves `OPEN` proposals to `SUPERSEDED` when they are rooted in restricted/sub-agent or
throwaway scopes, are 1-off `A3`/`A4` skills (`< 3` sessions or episodes; `D16` and
merges exempt), are unclustered Tier-1 skill/workflow claims, are `D12` violations of a
prose "command", duplicate a better proposal of the same canonical group, or fail an
`apply --preview` compile. Restricted-scope friction events no surviving proposal cites
are deleted. Nothing is deleted from `utilization_proposals`, intervention-linked
proposals are never touched, and `evidence_json` is never rewritten (`I10` holds).

### `audit-claims`

```text
aitopsy audit-claims [--run ID] [--harness NAME] [--term TEXT]... [--limit N] [--json]
aitopsy audit-claims --antigravity-root BRAIN ... [--before TIME] [--term TEXT]... [--json]
```

See [claim review](claim-review.md). The default run is the latest. Board mode
opens existing files read-only. Source mode bypasses the board and cannot be
combined with a run or harness filter. Use up to 20 literal terms of 256 characters
each. `--limit` caps active artifact IDs per term at 0–1000, default 10.
Counts include all matching turns in scope regardless of this sample limit.
The optional source cutoff requires a timezone, for example `2026-01-01T00:00:00Z`.
It skips events at or after the cutoff, and events without a usable timestamp.
Board mode requires schema 007 or newer. It does not upgrade the board.

### Local review commands

These commands read the board, the evidence projection and local knowledge stores. They
never migrate a board, start a worker, send text anywhere or change a destination. They
read older boards in place and report unavailable counts as unavailable. Project scope
comes from `--project KEY` or `--workspace DIR`. `--workspace` derives the key from the
enclosing Git worktree. For a folder outside Git, find the key with `--list-projects` and
pass it with `--project`. Restricted and unknown compartments are refused as projects.

| Command | Default reader | Guide |
|---|---|---|
| `search` | `local_only` (`--max-lane` changes it, `cloud` needs `allow_cloud_egress`) | [scoped search](scoped-search.md) |
| `lessons` | `local_only` | [lessons and loss review](lessons-and-loss-review.md) |
| `review-loss` | counters only with `--limit 0` | [lessons and loss review](lessons-and-loss-review.md) |
| `review-repeats` | `local_only` | [review repeats](review-repeats.md) |
| `review-signals` | `local_only` for a project, `private` required for a store | [review signals](review-signals.md) |

#### `search`

```text
aitopsy search QUERY (--project KEY | --workspace DIR) [--max-lane {cloud,local_only,private}] [--limit N] [--offset N] [--json]
aitopsy search --browse (--project KEY | --workspace DIR) [--kind KIND] [--bucket BUCKET] [--max-lane LANE] [--limit N] [--offset N] [--json]
aitopsy search --list-projects [--with-evidence [--max-lane LANE]] [--json]
```

Results come in three groups. Reviewed canonical documents come first, then notes the
last `sync` delivered, then raw typed chat turns marked `current`, `unreviewed` or
`historical`. A delivered note is served only while its local copy matches the board's
receipt, its support still passes the delivery review and nothing withdrew it. An edited
copy is withheld as `edited`. Answers carry `citations`, `authority` and
`citation_runs` (`{span_ref: run_id}`) for `show --run`. `--limit` is 1 to 25. Pass
`next_offset` as `--offset` for the next page. `--browse` lists current verified notes
newest first. With `--browse`, `--offset` is a position and `--limit 0` prints counts by
kind and bucket only. `--list-projects --with-evidence` lists only projects in which the
reader can open a conversation, a current note or a canonical document.

Use `view` to display a search or browse result. For a delivered note, read
`original` first. It contains a cited excerpt or a way to open the source if
the preview cannot show it. `original.truncated` marks a clipped quotation.
The title, summary and categories are machine review aids. `review_aid` identifies
them in structured output. Check the speaker and the date of the source before
relying on a summary.

With `--max-lane private`, repeating a question exactly can also find notes
citing the assistant's next reply. These carry `"match": "next_reply"` and
their original evidence tier. Check the citation before relying on the reply.
A preview cut short ends in an ellipsis and carries `snippet_truncated: true`.
See [scoped search](scoped-search.md#find-the-reply-to-a-question-you-asked)
for eligibility and limits.

#### `lessons`

```text
aitopsy lessons [QUERY] (--project KEY | --workspace DIR) [--max-lane LANE] [--run ID] [--status STATUS] [--limit N] [--offset N] [--scan-offset N] [--json]
aitopsy lessons --list-projects [--json]
```

Lists sequences in one conversation where a check failed with a typed status, a change
followed, and the same check passed with a typed success and the runner's own passing
summary. `--status` is `all`, `confirmed`, `regressed`, `failed_attempt`, `unverified`,
`pass_without_change` or `unresolved`. An edit counts only when its own result is a
typed success. An assistant sentence that reports a change is labeled
`assistant_report` and adds the uncertainty `change_reported_only`. Each step carries a
`span_ref` you can reopen. `command_ref` is a digest of the shown command for matching
only. It grants no access to tool calls. Read pages with `next_offset` first, then move
the scan window with `--scan-offset` (`next_scan_offset`) and reset `--offset` to `0`.
Add `--run` to keep the selection fixed.

#### `review-loss`

```text
aitopsy review-loss [--run ID] [--limit N] [--offset N] [--json]
aitopsy review-loss [--run ID] --quarantine [--json]
```

Explains what a frozen run did not deliver. `--limit 0` prints the fixed counters and
nothing else. A positive limit (at most 200) adds examples, `actions` with the exact next
command, and `next_offset`. Verified leads match a held note's statement word for word in
a visible turn of the same frozen unit. Paraphrase leads are `review_only`. The counters
split decisions without a document into `missing_decision_restricted`, `_suppressed`,
`_withdrawn`, `_held`, `_draft` and `_unexplained`. They split deliverable documents into
`delivery_receipted`, `_queued`, `_unconfirmed`, `_held` and `_unrouted` from board
records only. A current support count is not a delivery receipt. Check `delivery_*`
before you rely on a copy at a destination.

`--quarantine` reports counts only, including for a failed run. It reads a single
board snapshot without opening the transcript projection. Omit pagination. Each of
`run`, `sample` and `original_packs` counts a quarantined segment once. `sample`
follows the initial sample through split retries. `original_packs` counts only
segments still assigned to the original packs, for comparison with older reports.
`sample_units` is the full initial denominator. `repacked_from_sample` counts
quarantines that moved to another pack. When there was no initial sample, use
`run`. See [how to read the counts](map-receipts.md#reading-quarantine-counts).

#### `review-repeats`

```text
aitopsy review-repeats [QUERY] (--project KEY | --workspace DIR) [--run ID] [--max-lane LANE] [--limit N] [--offset N] [--json]
aitopsy review-repeats --list-projects [--json]
```

Lists exact user requests repeated in three or more independent conversations of one
project. It never infers an instruction from them. Every listed reference is reopened
through `show --run` before it is printed.

#### `review-signals`

```text
aitopsy review-signals [QUERY] (--project KEY | --workspace DIR) [--run ID] [--max-lane LANE] [--coverage {all,cited,uncited}] [--category CATEGORY] [--limit N] [--offset N] [--json]
aitopsy review-signals [QUERY] --store STORE_ID [--unassigned] --max-lane private [...]
aitopsy review-signals --list-sources [--unassigned] --max-lane private [--json]
```

Lists short visible observations and whether a Map candidate cites them. `--limit 0`
prints counters only. Every item is reopened through `show --run` before it is printed.
Stores need `--max-lane private`. `--unassigned` reads only a native store's chats without
a project. Code inside fences is never listed.

### `carry-withdrawals`

```text
aitopsy carry-withdrawals --from-state OLD_DIR [--json]
aitopsy --state-dir NEW_DIR carry-withdrawals --from-state OLD_DIR --commit [--json]
```

Carries an older profile's explicit withdrawals into a freshly planned profile before any
`work claim`. It opens only the older `blackboard.sqlite`, sealed and read-only. Without
`--commit` it writes nothing. `--commit` needs an explicit `--state-dir` and records
evidence blocks in one transaction. The output holds counters only. Review the `absent`,
`ambiguous` and `unresolved` groups before you commit. Then run the preview again and
expect `additions` `0`. See [carrying withdrawals](carry-withdrawals.md).


### `transcripts`

```text
aitopsy transcripts --out DIR [--hide-list FILE] [--root DIR]... [--tz ZONE] [--machine NAME]
                    [--source NAME]... [--isolated {skip,hidden,open}]
                    [--unknown-workspace {skip,hidden,open}] [--unknown-model {hidden,open}]
                    [--recover-codex-gap SHA256]... [--tool-paths {skip,hidden,open}]
                    [--detail {prose,full}] [--explain] [--force] [--json]
```

Writes every admitted conversation from the selected `--source` adapters (default: all 15
built-in adapters) as one Markdown file below `DIR/open/<MACHINE>/` or
`DIR/hidden/<MACHINE>/`, with one file per active day under `days/YYYY-MM-DD.md` and a
single-file SQLite+FTS5 telemetry index (`<lane>/<MACHINE>/telemetry.sqlite` paired with
`.telemetry.manifest.json`, written in rollback-journal `DELETE` mode with zero `-wal` /
`-shm` sidecars for conflict-free multi-PC sync). Because
the output is a stateless mirror of the selected sources for `<MACHINE>`, passing a
`--source` subset replaces `<MACHINE>`'s mirror with only those adapters; unknown adapter
names fail before any file is touched. It reads the chat stores directly and never opens
the board, so it needs no `plan-run`. Named IANA time zones (`--tz Europe/Brussels`)
require system zoneinfo data (or `tzdata` on Windows); `--tz UTC` and the default local
zone work everywhere with the standard library alone.

- `--detail prose` (default): keeps exported bodies restricted to visible `You` /
  `Assistant` / `Other agent` prose while recording per-turn timestamps (`ts_utc`,
  `local_ts`, `local_day`), speakers, per-turn `model`, structured invocation facets
  (`builtin_tool`, `mcp_tool`, `skill_invoke`, `plugin_hook`, `subagent_spawn`), status
  codes, character lengths, and token counts in `telemetry.sqlite` and frontmatter.
  Structured tool inputs (`command`, `target_path`) and `err_sig` are omitted in `prose`.
- `--detail full`: explicitly opts into also exporting positively verified assistant
  `reasoning` traces, `tool_call` bodies (with sanitized `command`, `target_path`, and
  `err_sig`), and compacted `tool_result` outputs into `telemetry.sqlite` (and FTS5) as
  well as collapsible `<details>` blocks in the Markdown files.

A conversation answered by a model you run yourself (`[transcripts].local_models` or
`model:` lines of `hide.txt`), named by `[transcripts].hide` or a `hide.txt` pattern, or
containing `/private` stays in `hidden/`. By default (`--isolated skip` or
`[transcripts].isolated = "skip"`), conversations of excluded or restricted workspaces,
ordinary workspaces whose tool calls touched an excluded/restricted path, and
conversations with no workspace on record are not written (and excluded stores are not
opened). Pass `--unknown-workspace {skip,hidden,open}` and `--tool-paths
{skip,hidden,open}` (or set `[transcripts].unknown_workspace` and
`[transcripts].tool_paths`) to route workspace-less chats and incidental tool-path touches
independently (for example to `hidden/` while keeping `isolated = "skip"`).
`--unknown-model {hidden,open}` controls replies with missing model metadata in stores
that can run local models. A missing workspace never overrides a restricted project key
or tool path. Explicit restrictions propagate to linked copies, forks and subagents.
A missing workspace alone does not affect a sibling with a known workspace. Any `open/` masking failure moves the full conversation (and its
copies/forks) to `hidden/` across both Markdown and `telemetry.sqlite`. See
[transcripts.md](transcripts.md).

For an interrupted Codex response, `--explain --json` returns eligible fingerprints in
`data.codex_gap_candidates`. Review the interruption before accepting a fingerprint.
Repeat `--recover-codex-gap SHA256` for each verified gap. The command-line list replaces
the configured list for that run. See [recovering interrupted Codex responses](transcripts.md#recovering-interrupted-codex-responses).

### `transcripts-mcp`

```text
aitopsy transcripts-mcp --root DIR [--host HOST] [--port PORT] [--cf-access-config FILE]
                        [--allowed-host HOST]... [--stdio] [--allow-unauthenticated-loopback]
```

Serves a single exported transcript lane directory (point `--root` at `<out>/open`; the
server refuses paths containing `hidden/` or `private/` lane folders) over read-only MCP
(`list_days`, `search_transcripts`, `read_transcript`, `query_events`,
`summarize_telemetry`, `recall_transcripts`, `recall_evidence`). Like `mcp serve`, `transcripts-mcp`
speaks MCP JSON-RPC directly and rejects `--json` with exit code `2`.

- `--root DIR` (required): exported `open/` directory to serve.
- `--host HOST` (default `127.0.0.1`) and `--port PORT` (default `8110`): Streamable HTTP
  (`POST /mcp`) bind address.
- `--cf-access-config FILE` (default `~/.config/aitopsy/cf-access.json`): JSON object with
  `team_domain` (`https://<team>.cloudflareaccess.com`), `audience` (Cloudflare Access AUD
  tag), `email` (authorized owner email), and optional `hostname` (added to the `Host` /
  `Origin` allowlist). Every HTTP request must carry a valid RS256
  `Cf-Access-Jwt-Assertion` verified against Cloudflare's JWKS endpoint.
- `--allowed-host HOST` (repeatable): extra `Host` / `Origin` hostnames accepted beyond
  loopback and `hostname`.
- `--stdio`: speak UTF-8 LF-delimited JSON-RPC over stdin/stdout instead of binding HTTP.
- `--allow-unauthenticated-loopback`: allow HTTP without Cloudflare Access JWT when bound
  to a loopback address (`127.0.0.1`, `::1`, `localhost`) for local development only.

### `suppress`, `re-envelope`, `pin-runs`, `federate-specs`

```text
aitopsy suppress --reason {TIER0_COMPLIANCE,PROJECT_STOPPED,BIO_CORRECTION,NOISE_COHORT,OPERATOR_RETRACT}
                 [--cohort NAME] [--ids ID[,ID...]]... [--ids-file PATH]
                 [--conv-ids CONV[,CONV...]]... [--sql-conv-ids SQL] [--evidence CONV:START-END]...
                 [--backfill-retracted] [--no-cascade] [--re-envelope [--rekind]] [--dry-run]
aitopsy re-envelope [--run ID | --ids ID[,ID...]...] [--rekind] [--dry-run]
aitopsy pin-runs [--run ID]... [--dry-run]
aitopsy federate-specs [--manifest PATH] [--only DOC_KEY]... [--dry-run] [--purge-missing]
```

`suppress` writes `artifact_suppressions` / `evidence_suppressions` tombstones, flips the
artifacts to `RETRACTED`, cancels never-sent UPSERTs and enqueues one `RETRACT` per
destination that may hold a copy (atomic per batch). Naming a compiled decision
artifact also suppresses its owner. Withdrawing a conversation or turn range covers the
same underlying chat recorded under another workspace, including matching turns that moved.
Use `--dry-run` to see the expanded count. An overlapping range blocks the whole
decision, including an older citation covering multiple turns. Memory maps citing suppressed
evidence are suppressed too unless `--no-cascade`. `--sql-conv-ids` runs exactly one
read-only `SELECT`/`WITH` whose first column lists conversation ids.

If you withdraw a sentence, another note that quotes a longer passage containing
that sentence is withheld too. Even a partial overlap counts. A citation ending
where the withdrawn sentence starts stays separate. Suppressing a memory map
alone leaves its source notes available.

The preview reports `overlapping_copies` for the cited chats, including
repeats within a chat. A run's frozen version can establish that a message
was repeated even after someone edits the original. Applying the request
can also find copies in other branches that the preview did not count.
The request cancels unsent overlapping quotations and queues retractions
where the destination might already have a copy. For a whole-turn withdrawal,
a repeat that was never sent can stay queued and appear as `blocked` at sync.
It leaves the other note's own status and independent words alone. With
`--no-cascade`, overlapping memory maps keep their queued deliveries. The
delivery check still blocks writes based on withdrawn evidence. Repeating the
request can retire copies an older build left behind. Look for
`overlapping_copies_retired`, `overlap_outbox_cancelled` and
`overlap_retracts_enqueued` under `applied` when work was needed.

An import that reports `withdrawal_kept_on_copy` protected a previously
verified copy on a branch outside the current scan. See
[shared beginnings](carry-withdrawals.md#when-conversations-share-a-beginning)
for how this can affect the message and its citations.

Run `aitopsy sync --retry` and check the destination receipts before assuming
a copy is gone. If the projection was missing or damaged, repeat the
withdrawal after recovery. Without the frozen evidence, a reader can
withhold a note whose identity is too uncertain for a retraction.

`re-envelope` re-stamps surviving artifacts with provenance and enqueues an in-place UPSERT (`--rekind`
re-derives kinds, e.g. preference -> `memory_map`). `pin-runs` freezes historical
evidence pins per conversation. `federate-specs` reads `federation.toml` next to
`config.toml` unless `--manifest` is given (see `examples/federation.example.toml`); a
`--dry-run` never contacts a sink or writes the board. Federation reads committed `HEAD`
blobs only, unless a `repo`/`file` source sets `allow_worktree = true`: then each of its
*exact* paths (no `*`, `?` or `[`; no absolute or `..` repo path, else `ConfigError`) is
read from the working tree when it is untracked or differs from `HEAD` (`origin = "file"`,
no commit). The restricted gate still runs before any file is opened, and a symlink, a
path that resolves outside the checkout, a non-regular file or one over 1 MiB is skipped.
A plain file outside Git uses a bounded on-disk read. The registry used for discovery
goes through the same file and checkout checks. An incomplete scan, empty result,
render failure or failed delivery holds `--purge-missing`. Review `purge_held`,
`skipped` and `render_errors` before retrying. Dry runs preview local state and
routing. They cannot establish remote access or remote contents.
Follow approved curation changes with `aitopsy sync --retry` to deliver the queued rows.

### `apply`

```text
aitopsy apply --proposal PROPOSAL_ID [--preview | --commit] [--root DIR] [--json]
```

A dry-run preview unless `--commit` is passed (`--preview` and `--commit` are mutually
exclusive). A proposal without a stored patch is compiled first. Preview `data`:
`mode: "preview"`, `ok`, `conflicts`, `files [{target, op, base_ok, conflict}]`, `diff`,
`writes: 0`, `compiled`, `noop`, `commit_hint`. Commit `data`: `mode: "commit"`,
`journal_id`, `applied_at`, `intervention_id`, `targets`, `root`, `revert_hint`.
`--root` sets the directory patch targets resolve against (default: the root stored with
the patch, else `~`). Only `OPEN`/`ACCEPTED` proposals can be committed.

### `revert`

```text
aitopsy revert <journal_id> [--root DIR] [--force] [--json]
```

Restore the original bytes of every file an applied proposal changed. Files the user has
edited since the apply are skipped (`skipped_user_edited`) unless `--force`. `data`:
`journal_id`, `reverted_at`, `restored`, `skipped_user_edited`, `proposal_id`, `root`.

### `verify`

```text
aitopsy verify [--level {quick,all}] [--run RUN_ID] [--json]
```

Independently recompute invariants. `quick` (default) checks `I1`, `I2`, `I12`. `all`
checks `I1`–`I18` (see [architecture.md](architecture.md#invariants-i1i18)). `--run`
defaults to the latest run. A failed report exits `4`. The command opens the board
read-only and never migrates it. `I17` and `I18` apply to runs planned by 0.2.0 or
later. Older runs are verified under the policy they recorded.

### `sync`

```text
aitopsy sync [--run RUN_ID] [--retry] [--json]
```

Deliver verified documents from the transactional outbox to the configured routes.
Before claiming a write, sync checks the evidence, withdrawals and the route's
lane, bucket and project rules. If the board or projection changes during review,
sync checks again. Continuing changes can leave a row `blocked` with
`board_busy` and the reason `store_changed`. Run sync again
once the stores are stable. A new withdrawal cannot recall a request already
claimed for delivery.

Each claim uses a fresh `claim_token`. Sync reads the destination with `lookup`
and `verify` before writing. Each row reports `committed`, `retracted`,
`reconciled`, `superseded`, `failed`, `blocked` or `skipped`. Rows without an
eligible route count as `unrouted` and remain undelivered. `--retry` also
retries `FAILED_RETRYABLE` rows and recovers stale `IN_FLIGHT` claims older
than 600 seconds.

Each delivery queued by 0.2.0 records a fingerprint of its route, sink and destination.
The fingerprint is a digest of the configured identity. It covers the sink family, the
resolved local path (including the built-in default paths) or the address and space, and
where the sink has one, the collection, table, dataset, exec command and arguments,
bridge URL, the name of the DSN environment variable or the plugin name. It cannot see
where that environment variable points, so the same name can lead elsewhere without a
config change. A plugin can also map one address to several stores internally. The
envelope cannot establish either case. Sync reports these fields.

| Field | Meaning and next step |
|---|---|
| `owner_mismatch` | Work queued for another destination. A route or `[sink]` was repointed or renamed. Restore the original destination, then run `aitopsy sync --retry`. |
| `unrouted` / `unrouted_routes` | Work whose route no longer exists in this sync's scope. Restore the route. |
| `owner_unverified` | Work queued before 0.2.0 without a fingerprint. It uses the earlier matching and depends on the original route staying unchanged. |
| `awaiting_replacement` | Withdrawals waiting until their replacement lands at the same destination. |
| `remedy` | Present when the sync cannot finish. It names the fix. |

Any of the first two, or any waiting, failed or blocked item, sets `ok` to `false` and
keeps the work queued. Never repoint a route that has pending work. To move from the
default `[sink]` to `[[sink.routes]]`, keep `[sink]` configured until its queued
withdrawals clear. If you repoint a destination and compile again, the old store's copy
is withdrawn first and the new delivery follows. A retry after an interrupted delivery
is safe. The read-back check finds a copy that landed before the acknowledgment was lost
and commits it without a second write.

`sync --run RUN_ID` delivers that run's own work and withdraws earlier
copies affected by its replacements or tighter privacy requirements.
Unrelated pending work stays queued. A privacy withdrawal takes priority over
a pending replacement. If the destination is read-only, restore write access
and retry with `sync --run RUN_ID --retry`. Either affected run can retry
that withdrawal. See [Map receipts](map-receipts.md) for redelivery.

### When new conversations appear

Aitopsy does not watch your files in the background. Each incremental run checks
the latest applicable plan's source roots and exclusions, including the state's
export inbox. Without explicit roots, discovery may include your home and the
Windows profile under WSL. Verify the source scope before starting a run.
Web exports need a fresh archive to include later conversations.

An integration can invoke one incremental check at the end of a session.

```text
aitopsy hook session-end [--store ID] [--harness ID] [--backend MODE] [--json]
aitopsy hook mirror [--out DIR] [--machine NAME] [--harness ID] [--push] [--lane {open,private}] [--detach] [--protocol {default,antigravity,cursor}] [--json]
aitopsy hook recall [--harness {claude,codex,antigravity,cursor,raw}] [--out DIR] [--endpoint URL] [--token-env VAR] [--project KEY] [--project-only] [--limit N] [--max-chars N] [--timeout S] [--query TEXT] [--cwd DIR] [--explain] [--json]
aitopsy hook status [--dir DIR] [--json]
aitopsy hook {install,uninstall} [--target {claude,codex,antigravity,cursor,grok,all}] [--out DIR] [--machine NAME] [--push] [--lane {open,private}] [--recall] [--endpoint URL] [--token-env VAR] [--project-only] [--dir DIR] [--commit] [--json]
```

`hook mirror` is a zero-daemon one-shot session-end hook that refreshes the transcript mirror
strictly via the warm incremental cache (`require_warm=True`, exiting `0` with `skipped: "cold"`
or `skipped: "busy"` instead of ever blocking or triggering a cold rebuild). With `--push`, it
pushes the lane via HTTP delta sync (`POST /v1/machines/<m>/delta/plan` + `commit`, falling
back to full bundle upload on `404`/`409`) whenever the generation digest changed or a previous
offline push is still pending (`hook-sync-state.json` under the cache directory tracks
`last_acked_generation` and `pending_generation` and retries automatically on the next hook);
with `--detach`, it launches one short-lived detached child and returns immediately. Pass
`--protocol antigravity` to emit strict `{"decision": ""}` or `--protocol cursor` to emit `{}`
on stdout for harness-native Stop hook contracts.

`hook recall` is an early-dispatched, fail-open prompt-time hook (`UserPromptSubmit` for Claude
Code and Codex, `PreInvocation` gated on `invocationNum == 0` for Antigravity, `sessionStart`
for Cursor) that queries local `open/` `telemetry.sqlite` FTS5 indexes (or `POST /v1/recall`
when `--endpoint` is set), abstains on trivial prompts, refuses recall inside `.aitopsy-private`
or restricted workspaces, excludes the active session via frontmatter `session_hashes`,
deduplicates previously injected conversations per session in `recall-dedup.json`, and wraps
recalled pointers in `<aitopsy-recalled-context trust="historical-reference">`. `hook install`
and `hook uninstall` wire or remove `hook mirror --detach` (and, with `--recall`, `hook recall`)
for Claude Code (`~/.claude/settings.json`), Codex (`~/.codex/hooks.json`), Antigravity
(`~/.gemini/config/hooks.json`), Cursor (`~/.cursor/hooks.json`), and Grok Build
(`~/.grok/hooks/aitopsy-mirror.json`) — `--target all` automatically detects which harness
directories exist on disk — preview-only by default, writing only with `--commit` and
preserving all unrelated user hooks. `hook status` inspects installed mirror and recall hooks
across all supported harnesses. Its `last_mirror` field reports the last local mirror
worker outcome and UTC time. A detached launch alone does not count as a refresh.
`cold` needs a regular export, `busy` means another export held the lock, and
`incomplete` or `error` warrants checking `aitopsy status`. Check push status separately.
Relative paths (including relative `[transcripts].out`,
resolved against the current working directory) are converted to absolute paths before writing.
Neither `session-end` nor `mirror` reads stdin; `hook recall` reads only the harness event JSON
from stdin.

In pull mode, `AWAITING_WORKERS` means the input is staged. Process the packs
and run the same check again to finalize it. A conversation that arrived after
the snapshot is eligible on a later check. Verify the completed run and use
`aitopsy sync --run RUN_ID` for delivery. Review the reported issues even when
the status is `NO_CHANGES`. An inaccessible store may have been skipped.
`stores_without_decode` counts stores proven unchanged without decoding each chat.
If you see `snapshot_incomplete`, restore access to the named store and retry.
For `snapshot_damaged`, preserve the old snapshot and inspect its integrity before
rebuilding the cache. Neither error means the source conversations were deleted.

### `schedule`

```text
aitopsy schedule {install,uninstall,status} [--cadence {nightly,weekly}] [--flavor {systemd,launchd,windows,cron}] [--json]
```

`install` writes files for `aitopsy run --incremental --json` to
`<state_dir>/schedules`. The command retains the selected state directory and
explicit config path. The default is weekly at 03:00 using the native scheduler.
The response includes the host's `activation_commands` for separate approval.

`status` reports whether a local manifest exists (`installed`) and whether the
files still match its checksums (`valid`). On Linux and WSL, `host_units` lists
`aitopsy*.timer` files in `~/.config/systemd/user/`, even if `installed` is false.
A read-only `systemctl --user is-active` check reports `host_active` as true if any
timer is active, false if all are inactive, or null when no timers are found,
the check is unavailable, or it times out after 1.5 seconds.
`uninstall` removes generated files. Deactivate any host job separately.

### `mcp`

```text
aitopsy mcp serve (--project KEY | --workspace DIR) [--max-lane {cloud,local_only,private}]
```

Serve one project's knowledge to a coding agent over MCP JSON-RPC on stdio. `--json` is
refused because the protocol owns stdout. The tools are `aitopsy_search_local`,
`aitopsy_open_span`, `aitopsy_repo_briefing` and `aitopsy_record_feedback`. The default
lane is `cloud`, which needs `allow_cloud_egress`. Keep a cloud agent on `cloud`. The
server reads the board read-only and opens it for writing only to record feedback. It
re-reads withdrawals on every call and re-reads `config.toml` when the file changes. It
refuses every call while the configuration is invalid. When a database it holds can no
longer be read honestly, it answers `unavailable` and writes one fixed line to stderr.

The briefing checks each open question against its original citations, the project
that recorded them and the current reader's permissions. It omits questions with
missing or disputed support, unreadable workspace information or a withdrawn
source. It also skips a question that would have to be cut short to fit the
briefing. A hidden question can still be open on the local board.

### `init`, `status`, `find`, `audit-mirror`, `skill`

```text
aitopsy init [--mirror-dir DIR] [--config-out FILE] [--root DIR]... [--detail {prose,full}] [--force] [--json]
aitopsy status [--out DIR] [--scan] [--root DIR]... [--json]
aitopsy find [QUERY] [--out DIR] [--lane {open,hidden}] [--files | --summary | --days]
             [--project TEXT] [--harness NAME] [--machine NAME] [--from YYYY-MM-DD] [--to YYYY-MM-DD]
             [--role ROLE] [--tool NAME] [--skill NAME] [--mcp-server NAME] [--model TEXT]
             [--errors] [--include-delegated] [--no-dedupe] [--limit N] [--offset N] [--json]
aitopsy audit-mirror [--out DIR] [--lane {open,hidden}] [--project TEXT] [--harness NAME]
                     [--machine NAME] [--model TEXT] [--from YYYY-MM-DD] [--to YYYY-MM-DD]
                     [--include-delegated] [--limit N] [--html FILE] [--json]
aitopsy skill {show,install} [--target {agents,claude,codex,cursor}] [--dir DIR] [--force] [--json]
```

- **`init`** creates a starter `config.toml` (0600) and `hide.txt` and probes local harnesses.
  When interactive and `--detail` is omitted, it asks whether to default to fast `prose` or
  `full` command/tool traces. Symlinked existing configs are reported as `exists` without error;
  `--force` only overwrites an unmodified starter template and refuses files with custom rules.
- **`status`** reads mirror manifests and cached export metadata by default,
  reports the active `config.toml` origin (`flag`, `env`, or `default`) and symlink target,
  warns when any isolation mode is set to `"open"`, and lists installed AI agent skills. Pass
  `--scan` (or `--root DIR`) to probe live local harness stores.
  The `last_exports[].open_unknown_workspaces` counts include open delegated chats,
  grouped by harness. An empty map means zero. An absent field means the count is
  unavailable. A stale report describes the previous export. The `hidden` map tracks
  routing reasons separately. `OPEN FROZEN` includes known issue codes and
  `not_written` counts. A missing cause in an older cache is marked unavailable.
  Each machine in `mirror.open` and `mirror.hidden` reports `harnesses` with
  conversation counts and the newest indexed timestamp (`latest_activity`).
  `WEB EXPORT UNKNOWN` means the provider has indexed conversations but no
  machine or lane reports a usable activity timestamp. After staging, rerun
  your usual `aitopsy transcripts` command with the export in scope and check
  `latest_activity` in `aitopsy status --json`.
  Older manifests use a bounded, read-only telemetry query. `WEB EXPORT STALE`
  indicates that the newest indexed conversation for that web provider across
  all machines and lanes is over 30 days old. The `schedule` block reports the
  local spec and host timers. With `[sync].backend = "aitopsy_server"`, status
  and doctor check each lane's `token_env` or `private_token_env` in the
  current process. If the variable is unset or blank, set it in your shell
  before syncing manually. A scheduled service may use different credentials,
  so this warning alone tells you nothing about its health.
  They can flag a JWT expiry without contacting the server. An opaque token's
  expiry and server acceptance cannot be determined offline.
- **`find`** queries exported transcript mirrors read-only (`open/` by default; `--lane hidden`
  locally only). By default it runs instant SQLite FTS5 event search (falling back to Markdown
  search when no `telemetry.sqlite` exists); `--files` searches Markdown directly, `--summary`
  shows aggregated harness/model/tool/error rollups, and `--days` lists daily index files.
  `--errors` selects tool results before pagination using the same criteria as summary
  and audit counts. A true error flag, nonzero exit, failure, cancellation or timeout
  counts even if another field indicates success. A stored error signature alone counts
  only when the error flag and exit code are absent and status is not `succeeded`.
  The CLI labels these hits `[signature only]`. The MCP `is_error` filter still matches
  the literal flag. Re-export older mirrors to refresh inferred flags and signatures.
  Event search groups matching prose from distinct harnesses in the same project on
  the same machine. Each echo must be within five minutes of the newest event in its
  group, or within one minute for text under 24 characters or at most three words.
  Results report `echo_count`, `echo_harnesses` and `duplicates_collapsed`. Pass `--no-dedupe`
  to inspect every raw event row.
  Local `find` skips full-file SHA-256 and table-wide `typeof` scans while preserving
  symlink, header, manifest, schema, metadata, and per-row type checks; when the cached
  export status reports `open_frozen`, `complete=false`, or `stale`, `find`,
  `audit-mirror`, and `doctor` surface warnings with exact remediation commands.
- **`audit-mirror`** runs a read-only crime-scene audit directly over exported `telemetry.sqlite`
  mirrors (zero LLM calls, zero board setup): flags unverified completion claims using the same
  `DONE_CLAIM_RE` + `verification_gap` rules as Tier-0 `D10` and `aitopsy lessons`, and prints
  per-harness/per-model reliability scorecards with `(machine, conv_id, rel_path, turn_index)`
  references only (no excerpts or raw commands). Pass `--html FILE` to write a self-contained,
  zero-CDN HTML crime-scene report (written `0600` when `--lane hidden`).
- **`skill`** prints (`show`) or installs (`install`) the bundled AI Agent Skill (`SKILL.md`).

### `server`, `push`, `pull`

```text
aitopsy server [--lane {open,private}] [--root DIR] [--host HOST] [--port PORT]
               [--token-env ENV] [--cf-access-config FILE] [--allowed-host HOST]...
               [--allow-mcp-ingest] [--allow-cf-mcp-ingest]
               [--allow-unauthenticated-loopback]
aitopsy push --root DIR [--lane {open,private}] [--backend {aitopsy_server,s3,azure_blob}]
             [--endpoint URL] [--bucket NAME] [--prefix PREFIX] [--token-env ENV]
             [--machine NAME] [--withdraw] [--allow-isolated-open] [--dry-run] [--json]
aitopsy pull --out DIR [--lane {open,private}] [--backend {aitopsy_server,s3,azure_blob}]
             [--endpoint URL] [--bucket NAME] [--prefix PREFIX] [--token-env ENV]
             [--machine NAME] [--dry-run] [--json]
```

The server's MCP endpoint is read-only by default. To enable `log_conversation`
for authorized bearer tokens, pass `--allow-mcp-ingest` or set `allow_mcp_ingest = true`
under `[server]`. On the open lane, verified Cloudflare Access identities can also write
if you enable `--allow-cf-mcp-ingest` or `[server].allow_cf_mcp_ingest` in addition.

See [remote-sync.md](remote-sync.md) for authentication, exact-origin egress enforcement,
`--withdraw` erasure guards, `--allow-isolated-open`, and S3/Azure Blob options.

### `recall`

```text
aitopsy recall QUERY [--out DIR] [--remote] [--endpoint URL] [--token-env VAR]
               [--lane {open,private}] [--project KEY] [--project-only]
               [--limit N] [--max-chars N] [--exclude-conv ID ...]
               [--exclude-session ID ...] [--force] [--explain] [--json]
```

Fast direct-FTS5 episodic conversation recall over local `telemetry.sqlite` mirrors or a remote
`aitopsy server` (`POST /v1/recall`). Scores candidates using BM25, query-term coverage,
same-project boost, and recency decay, abstaining cleanly on vague or short prompts unless
`--force` is supplied. Output pointers are wrapped in
`<aitopsy-recalled-context trust="historical-reference">` so coding agents treat them as
historical references rather than live instructions.

### `changes`

```text
aitopsy changes [--out DIR] [--remote] [--endpoint URL] [--token-env VAR]
                [--lane {open,private}] [--since CURSOR] [--cursor-file FILE]
                [--commit] [--limit N] [--include-text] [--json]
```

Incremental, deduplicated, withdrawal-aware change feed for external RAG pipelines (such as
Ragnarok-2.0 or custom indexers). In local mode, diffs the mirror against a cursor snapshot
file and advances it only when `--commit` is passed; in remote mode, polls `GET /v1/changes`
using a monotonic integer cursor. Withdrawn or superseded conversations never replay stale
text (`superseded: true` when a newer revision or withdrawal exists).

### `liveness`, `interventions`, `replay`, `adapter`

```text
aitopsy liveness [--workspace DIR] [--run ID] [--retract-stale] [--json]
aitopsy interventions {list,evaluate} [--intervention ID] [--json]
aitopsy replay (--verify | --refold) [--run ID] [--json]
aitopsy adapter list | init NAME --kind {source,sink} [--dir DIR] | verify ADAPTER_ID [--roots DIR ...]
```

`liveness` checks decisions and artifacts against the workspace's Git `HEAD`.
`--retract-stale` queues withdrawals of stale copies for the next `sync`. `interventions`
lists applied proposals or evaluates them against observed sessions. A withdrawn
proposal shows no title or project key and carries `withheld: true`.

`replay --verify` checks the stored record. `replay --refold` recomputes a
completed run in memory using today's deterministic rules. It restores the
speaker of each cited turn and opens the projection read-only to check the
frozen version when a later import changed the source. It makes no model
calls and leaves the saved decisions untouched. A difference can come from
a corrected comparison rule, a missing historical pin or an earlier model
proposal. A locked or corrupt projection can stop either check.

`adapter` lists, scaffolds or conformance-tests third-party adapters (see
[plugin-abi.md](plugin-abi.md)).

---

## `config.toml` schema

A missing file means safe defaults: no inference backend, no cloud egress, the
zero-dependency Markdown vault sink, onboarding at `S0_BOOTSTRAP`. **Unknown sections,
unknown keys, wrong types, out-of-range values, and negative numbers are rejected with
exit `2`**, so a typo can never silently weaken privacy or budget policy. Secrets never
belong in this file. A fully commented example lives at
[`examples/config.example.toml`](../examples/config.example.toml).

### `[inference]`

| Key | Type | Default | Values / notes |
|---|---|---|---|
| `mode` | str | `"none"` | `none`, `openai_compat`, `cloud`, `work_pull`, `cli_driver`. |
| `worker` | str? | unset | `cloud`: `anthropic`, `gemini`, `openai` (unset = the first provider whose API key is present). `cli_driver`: `claude`, `codex`, `gemini`, `llm`, `ollama` (bare allowlisted names only; `ollama` is the only local-lane CLI). `work_pull`: unset = host-agent queue, `manual` = file queue for a human. Any mode: `plugin:<name>` loads an `aitopsy.inference.v1` entry point. |
| `endpoint` | str? | unset | **Required** for `openai_compat` (e.g. `http://127.0.0.1:8000/v1`). |
| `model` | str? | unset | Model id sent to the backend. |
| `timeout_s` | float | `120.0` | Per-request timeout. |
| `budget_usd` | float | `0.0` | `0` = no paid calls allowed. |
| `max_tokens_per_run` | int | `0` | `0` = unlimited (bounded by `budget_usd`). `plan-run --budget` overrides per run. |
| `standard_slots` | int | `1` | Concurrent short-pack worker slots in `aitopsy run`. |
| `long_context_slots` | int | `0` | Concurrent long-context slots. |
| `worker_lane` | str | `"cloud"` | `cloud`, `local_only`, `private`. Egress boundary for `work_pull` workers: a `cloud` worker never receives `local_only`/`private` units. |

### `[privacy]`

| Key | Type | Default | Values / notes |
|---|---|---|---|
| `default_lane` | str | `"local_only"` | `cloud`, `local_only`, `private`. `cloud` requires `allow_cloud_egress = true`. |
| `personal_lane` | str | `"private"` | `local_only`, `private`. |
| `allow_cloud_egress` | bool | `false` | Master switch for any cloud backend or sink. |
| `parameterize_secrets` | bool | `true` | Replace credentials with placeholders; `false` retains raw credentials strictly on the `private` lane (cloud egress still scrubs unconditionally). |
| `disabled_rules` | list[str] | `[]` | Specific secret/PII rule IDs from `secret_patterns.py` to skip during masking (unknown IDs fail config validation with exit `2`). |
| `parameterize_hosts` | bool | `true` | Replace infrastructure literals (hosts, private IPs, home paths) except where disabled on `local_only`/`private` lanes (cloud egress still scrubs unconditionally). |
| `private_backend` | str? | unset | A non-loopback endpoint trusted as private (e.g. `https://gpu.example.com/v1`). A URL entry matches by parsed origin (scheme, host, port) + path prefix; a bare host matches exactly. |
| `cloud_allowlist` | list[str] | `[]` | When non-empty, cloud egress is limited to these entries. A bare host matches that host and its subdomains; a URL entry must match the exact origin and path prefix. Redirects are always refused. |
| `buckets` | list[str] | `general_dev`, `offsec_tradecraft`, `work_confidential`, `personal`, `infra_ops` | Sensitivity buckets assigned per candidate/artifact. |
| `bucket_floors` | table | see below | Bucket → minimum lane. Each value must be `cloud`, `local_only`, or `private`. An unknown bucket is floored at `private`. |
| `restricted_terms` | list[str] | `[]` | Additive restricted-workspace terms (`stem*` = token prefix, `_seg` = exact segment), matched as tokens of paths, worktrees, git remotes and project keys and stripped from federated content. Public builds start with an empty list. A downstream build may supply a mandatory floor. |

Default `[privacy.bucket_floors]`:

```toml
[privacy.bucket_floors]
general_dev = "cloud"
offsec_tradecraft = "local_only"
infra_ops = "local_only"
work_confidential = "private"
personal = "private"
```

### `[sink]`

| Key | Type | Default | Values / notes |
|---|---|---|---|
| `kind` | str | `"markdown_vault"` | `markdown_vault`, `jsonl_bundle`, `sqlite`, `ragflow`, `llamaindex`, `qdrant`, `pgvector`, `lancedb`, `external_exec`, `external_http`, `plugin`. |
| `destination` | str? | unset | Path or URL. |
| `plugin` | str? | unset | **Required** with `kind = "plugin"`: an `aitopsy.sinks.v1` entry-point name. |
| `options` | table | `{}` | Sink- and embedder-specific options (below). |

Common `[sink.options]` keys: `embedder` (`fts5_bm25` zero-dep default, `openai_http`,
`local`, or `plugin:<name>`), `embedding_endpoint`, `embedding_model`,
`embedding_dimensions`, `lanes` (may only **narrow** the lanes derived from the
destination; widening is a `ConfigError`), `accept_private` (a loopback network sink,
such as RAGFlow, external HTTP, Qdrant, or pgvector on `127.0.0.1` or a unix socket, needs
`true` before it receives `private` data), `token_env` / `api_key_env` / `dsn_env` (names
of env vars holding credentials), `timeout_s`, plus per-sink keys such as `dataset_id`
(RAGFlow), `collection` (Qdrant), `bridge_url` (LlamaIndex), and `command` / `args` (external exec).

Lane derivation by sink kind: `markdown_vault`, `jsonl_bundle`, `sqlite`, and
`llamaindex` are fixed at `local_only` + `private`. Network sinks (`ragflow`,
`external_http`, `qdrant`) are `cloud` for any non-loopback address, and `local_only`
(plus `private` with `accept_private`) on loopback. `pgvector` is local only when every
DSN host is loopback or a unix socket. `lancedb` is local, including `private`, unless
its URI is remote. `external_exec` uses `options.lanes` as given (default `local_only`,
`private`).

### `[[sink.routes]]`

Zero or more route tables. With at least one route, each route builds its own sink
**and its own embedder** from its own `options`, and the single `[sink]` table is no
longer a delivery target. A route never inherits `[inference].endpoint` for embeddings.
Routes are evaluated **in order** and the first admissible route wins. An artifact that
no route admits stays in the outbox as `unrouted`; it is never sent to `[sink]`.

| Key | Type | Default | Notes |
|---|---|---|---|
| `route_id` | str | — | **Required**, unique across routes. |
| `kind` | str | `"markdown_vault"` | Same choices as `[sink].kind`. |
| `destination` | str? | unset | Path or URL. |
| `plugin` | str? | unset | Required when `kind = "plugin"`. |
| `lanes` | list[str] | `[]` | Lanes this route accepts (`cloud`, `local_only`, `private`). |
| `buckets` | list[str] | `[]` | Buckets this route accepts. |
| `options` | table | `{}` | As `[sink.options]`; `options.projects` restricts which project compartments the route may hold. |

At build time each route is checked: its lanes must intersect the sink's
address-derived lanes, its buckets must be configured, and its embedder's lane must
accept the route's widest lane. Before every `lookup`/`upsert`/`verify`/`retract` the route
re-checks bucket eligibility (`route.bucket_not_eligible`), lane
(`sink.lane_not_accepted`), compartment (`taint.compartment_cross`), and embedder lane
(`embedder.lane_downgrade`). Cloud destinations also pass the full egress airlock. See the routing example in the [README](../README.md#monotonic-privacy-classification-and-multi-route-sink-routing).

### `[sources]`

| Key | Type | Default | Notes |
|---|---|---|---|
| `roots` | list[str] | `[]` | Extra directories to scan in addition to built-in locations. |
| `exclude` | list[str] | `[]` | Globs to exclude. |
| `include_web_exports` | bool | `true` | Scan the inbox for staged exports. |
| `inbox_dir` | str? | unset | Drop folder for official web-export ZIPs. |
| `segment_turns` | int | `50` | Segment size for the coverage ledger (`>= 1`). |

### `[utilization]`

> **Status in this build:** every `[utilization]` key is parsed and validated, so the
> schema is stable, but the closed loop does not read these values yet. The evaluator
> runs with built-in `LoopPolicy` defaults that use the same thresholds
> (`effective_threshold = harmful_threshold = 0.80`). The evidence gates that are
> enforced today are per actuator: a skill needs 3 distinct episodes, and a hook needs
> at least 3 violations across at least 2 sessions. Treat the rows below as the
> reserved contract.

| Key | Type | Default | Constraint / intended meaning |
|---|---|---|---|
| `min_episodes` | int | `5` | Intended evidence floor before a proposal is raised (reserved). |
| `min_sessions` | int | `3` | Reserved. |
| `min_days` | int | `2` | Reserved. |
| `effective_threshold` | float | `0.80` | Within `[0.5, 1.0]`. The posterior `P(treated > baseline)` needed for an `EFFECTIVE` verdict. |
| `harmful_threshold` | float | `0.80` | Within `[0.5, 1.0]`. The posterior `P(treated < baseline)` needed for a `HARMFUL` verdict. |
| `decay_half_life_days` | int | `90` | Intended evidence decay (reserved). |
| `context_token_budget` | int | `2000` | Intended always-loaded token cap per harness (reserved). |
| `holdout_fraction` | float | `0.0` | Within `[0.0, 0.5]`. Opt-in causal holdout (reserved). |

### `[onboarding]`

| Key | Type | Default | Constraint |
|---|---|---|---|
| `initial_state` | str | `"S0_BOOTSTRAP"` | One of `S0_BOOTSTRAP`, `S1_DISCOVER`, `S2_EXPORT_WIZARD`, `S3_INGEST`, `S4_TIER0_REPORT`, `S5_COMPUTE_PLAN`, `S6_RAG_SINK`, `S7_PILOT`, `S8_FULL_RUN`, `S9_PROMOTE`, `S10_CONTINUOUS`. |
| `pilot_fraction` | float | `0.03` | Share of units mapped by `run --pilot`. |
| `audit_rate` | float | `0.05` | Within `(0.0, 1.0]`: false-negative audit sampling rate. |

### `[transcripts]`

| Key | Type | Default | Values / notes |
|---|---|---|---|
| `isolated` | str | `"skip"` | `skip`, `hidden`, `open`. Policy for excluded/restricted workspaces and project keys (overridden by `--isolated`). When `"skip"`, excluded stores/folders remain unread. |
| `unknown_workspace` | str? | unset | `skip`, `hidden`, `open`. Policy for chats with no workspace on record (e.g. web exports); inherits effective `isolated` when unset (overridden by `--unknown-workspace`). |
| `unknown_model` | str? | unset | `hidden` or `open` for replies with no recorded model in local-capable stores. Defaults to hidden unless the effective isolation mode is open. Override with `--unknown-model`. |
| `recover_codex_gaps` | list[str] | `[]` | Reviewed SHA-256 fingerprints of interrupted Codex responses. Preserves routing and the original files. |
| `tool_paths` | str? | unset | `skip`, `hidden`, `open`. Policy for ordinary-workspace chats whose tool calls touched an excluded or restricted path; inherits effective `isolated` when unset (overridden by `--tool-paths`). |
| `detail` | str | `"prose"` | `prose`, `full`. Default detail level for `aitopsy transcripts` (overridden by `--detail`). |
| `out` | str? | unset | Default mirror directory used by `aitopsy hook mirror` when `--out` is omitted. |
| `scrub_hidden` | bool | `true` | Scrub secrets/PII in local-only `hidden/` transcripts too (`false` retains raw credentials in `hidden/` while `open/` stays scrubbed). |
| `workers` | int | `0` | Multi-process worker count for `aitopsy transcripts` (`0` = auto; `1` = serial). |
| `private_sources` | list[str] | `[]` | Harness IDs (e.g. `["opencode"]`) routed unconditionally to `hidden/`. |
| `local_models` | list[str] | `[]` | Wildcard patterns for models you run yourself (kept in `hidden/`; merged additively with `hide.txt` `model:` lines). |
| `hide` | list[str] | `[]` | Conversation, project, or workspace globs kept in `hidden/` (merged additively with `hide.txt`). |

### Cross-field validation

- `privacy.default_lane = "cloud"` requires `privacy.allow_cloud_egress = true`.
- `inference.mode = "openai_compat"` requires `inference.endpoint`.
- `sink.kind = "plugin"` (and any route with `kind = "plugin"`) requires `plugin`.
- Route `lanes` must be known lanes; `route_id` values must be unique.
- Numeric ranges as listed above; every number must be non-negative.
