# Aitopsy

Aitopsy reads local coding-agent chat stores and official web exports read-only, enforces monotonic privacy lanes in deterministic Python, and helps you verify what you and your agents actually ran and decided.

Chat transcripts mix useful bug fixes and reversals with client paths, credentials, local-model sessions, and `"all tests pass"` replies where no test ever ran. Search and browse show the original excerpt first; machine summaries and categories stay review aids. Use `aitopsy show` to inspect the cited wording before treating an old reply as a current instruction.

Aitopsy works in two modes:

1. **Stateless transcript mirror and turn-level telemetry (`aitopsy transcripts` + `transcripts-mcp`):** Markdown transcripts, daily indexes, and a single-file SQLite telemetry store (with FTS5 when compiled into Python's SQLite) split into `open/<MACHINE>/` (masked for cross-machine sync) and `hidden/<MACHINE>/` (meant to stay on the origin host). Needs no blackboard and zero model calls.
2. **Forensic ledger, `$0` Tier-0 diagnostics, and cited extraction (`plan-run`, `lessons`, `report`, `search`, `run`, `sync`):** a frozen coverage ledger where `lessons` checks observed tool outcomes rather than assistant claims, `D1` through `D16` detect recurring harness friction, and optional LLM extraction is gated by `SpanRef` citations and contradiction rules.

Reports, search, transcript mirroring, telemetry queries, and the review commands all run offline without a model. Extracting new synthesized notes requires a worker that you explicitly choose and approve.

**v0.2.0 · Python 3.11+ · MIT · no third-party runtime dependencies by default**

### Supported chat stores (Linux, macOS, Windows, and WSL2 cross-mounts)

| Surface | Readers (`15` built-in adapters) |
|---|---|
| **CLI & terminal agents** | Claude Code (`claude_code`), Codex (`codex`), OpenCode v1 JSON & v2 SQLite (`opencode`), Gemini CLI (`gemini_cli`), Grok Build (`grok_build`), Aider (`aider`) |
| **Desktop & IDE harnesses** | T3 Code (`t3_code`), Antigravity transcripts & trajectory DBs (`antigravity`), Cursor (`cursor`), Claude Desktop local agent sessions (`claude_desktop`), VS Code / Insiders / VSCodium Chat (`vscode_chat`) |
| **Official web archives** | ChatGPT (`chatgpt_export`), Claude.ai (`claude_export`), Grok (`grok_export`), Gemini & Perplexity (`generic_export`) |

## Try it without your chat history

The quickest first try uses two generated Claude Code sessions. It needs no
account, model, worker, network connection or installation. The demo plans a
local run, lists the project's lessons, reopens the cited test result and prints
a short summary. Everything lives in a new temporary directory that is removed
afterwards.

Run it from a source checkout on Linux, macOS or WSL.

```bash
PYTHONPATH=src python3 -S examples/lessons_demo.py
```

In Windows PowerShell, set the path once and run the same file.

```powershell
$env:PYTHONPATH = "src"
python -S examples/lessons_demo.py
```

Expect one `confirmed` lesson. Its steps cite the request, the failing check,
the change and the passing re-run `12 passed in 0.84s`, and `reopened` is
`true`. The change step is the assistant's own report of an edit, so the lesson
also carries the uncertainty code `change_reported_only`. The second session
ends with the assistant saying that the tests pass without a passing run. It
stays `unresolved` with one unsupported claim. `units_waiting_for_a_worker`
shows that nothing was extracted. A confirmed lesson records an observed order
of events. It does not prove that the change caused the passing check.

The second demo exercises the full pipeline with a deterministic worker
response. It writes one Markdown note, verifies the run and replays it.

```bash
PYTHONPATH=src python3 -S examples/offline_demo.py
```

Expect one document, 18 checks, zero unaccounted units and a successful replay.
The demo checks the pipeline. It cannot measure a model's accuracy.

Both demos also run from a built wheel without installing it. Keep the example
files from the source tree and put the wheel on `PYTHONPATH`. Replace the wheel
path with the one you built.

```bash
PYTHONPATH=dist/aitopsy-0.2.0-py3-none-any.whl python3 -S examples/lessons_demo.py
PYTHONPATH=dist/aitopsy-0.2.0-py3-none-any.whl python3 -S examples/offline_demo.py
```

```powershell
$env:PYTHONPATH = "dist\aitopsy-0.2.0-py3-none-any.whl"
python -S examples/lessons_demo.py
python -S examples/offline_demo.py
```

## Start with your own data

Install from a reviewed source checkout with `uv tool install .` or
`python -m pip install .` in a virtual environment. For local development,
`uv run aitopsy --help` uses the checkout directly.

Start with a cold profile. These commands read your stores and keep everything
on this machine. The first command records nothing. The second writes
snapshots and a new board only into the state directory you name. `--root ~`
limits discovery to this home folder.

```bash
aitopsy probe --offline --no-record --root ~ --json
aitopsy plan-run --root ~ --state-dir ~/aitopsy-trial/state --json
```

Review the discovered stores and configure exclusions before you plan a run.
Without `--root`, discovery reads your home folder and, under WSL, the Windows
profile too. Planning copies snapshots and can use considerable disk space.
Use `--budget TOKENS` to limit metered work. Source adapters leave the original
stores unchanged. Configuration, snapshots, reports and delivery receipts can
contain sensitive information. Keep them out of version control. Keep the state
directory on a local disk. Under WSL that means the Linux file system, away from
`/mnt/<drive>`.

Commands differ in what they change.

| Effect | Commands |
|---|---|
| Read only, never migrate | `transcripts` (writes only to `--out`), `transcripts-mcp`, `probe --no-record`, `doctor`, `verify`, `replay`, `search`, `show`, `lessons`, `review-loss`, `review-repeats`, `review-signals`, `audit-claims`, `carry-withdrawals` without `--commit`, and `--dry-run` of `suppress`, `re-envelope`, `pin-runs` and `federate-specs` |
| Write local state | `next`, `answer`, `probe`, `import-export`, `plan-run`, `run`, `work`, `hook`, `report`, `proposals`, `apply --preview` (stores a compiled patch), `liveness`, `interventions`, `suppress`, `re-envelope`, `pin-runs`, `carry-withdrawals --commit` |
| Send text to a worker | `run` with a configured backend, and every pack handed out by `work claim` |
| Update a destination or files | `sync`, `federate-specs`, `apply --commit`, `revert` |

`suppress`, `liveness --retract-stale` and `re-envelope` only queue withdrawals and
updates. `sync` delivers them.

A write command applies pending board migrations. Back up the state directory
before the first write after an upgrade. See
[upgrading existing runs](docs/upgrading-existing-runs.md).

| Goal | Start here |
|---|---|
| Mirror chats to Markdown + query turn/skill/MCP/reasoning telemetry | [Mirror transcripts and query telemetry](#mirror-transcripts-and-query-telemetry) |
| Find a decision or note in one project | [Search one project](#search-one-project) |
| Recover a failure and its verified fix | [Recover a fix](#recover-a-fix) |
| Check that a new setting replaced an old one | [Confirm a replacement](#confirm-that-a-new-setting-replaced-an-old-one) |
| See what extraction missed or held | [Review omissions](#review-what-extraction-missed-or-held) |
| Audit harness friction & repeated prompts at `$0` | [Local report](#3-zero-llm-tier-0-forensics-only-or-cloud-apis-behind-the-airlock) |
| Use your coding agent subscription or local GPUs | [Worker options](#three-ways-to-run-aitopsy) |
| Check a questionable personal or biographical fact | [Claim review](#review-a-claim) |
| Prefer curated repo specs over old chat drafts | [Canonical documents](#canonical-documents) |
| Check store formats and workspace exclusions | [Source support](docs/source-support.md) and [privacy](SECURITY.md) |
| Build, test or contribute | [Contributor guide](CONTRIBUTING.md) |

## Mirror transcripts and query telemetry

`aitopsy transcripts` is a stateless mirror of your chat stores. It never opens the blackboard, calls no model, and contacts no network service. Each run snapshots the selected stores read-only, collapses proven duplicate copies and compatible wrapper threads across harnesses, and places every conversation into one of three buckets:

- **Not written (`--isolated skip`, the default):** any conversation touching an excluded path, a `[privacy].restricted_terms` workspace, or an unknown workspace (`--isolated hidden` retains these inside local `hidden/`, and `[transcripts]` in `config.toml` or `--unknown-workspace` / `--tool-paths` lets you route workspace-less web exports and incidental tool-path touches to `hidden/` while keeping hard-excluded stores at `skip`).
- **`hidden/<MACHINE>/` (meant to stay on the origin machine):** conversations where you typed `/private` at the start of a line, sessions matching `[transcripts].hide` / `hide.txt` or `[transcripts].local_models` / `model:` rules, isolation categories set to `hidden`, stores that can run local models without recording which model answered, and chats whose `open/` masking fails to converge. Restrictions propagate monotonically (`skip > hidden > open`) across copies and forks; isolation, `/private`, and hide rules also propagate between a parent session and its sub-agents (while a local-model sub-agent stays hidden without hiding a hosted-model parent).
- **`open/<MACHINE>/` (masked for cross-machine sync):** everything else, after hosts and secrets pass fixed-point sanitization with zero residual findings. Pattern masking cannot catch every sensitive detail in prose; review [Known limits](docs/transcripts.md#known-limits) before syncing `open/` off-box.

```bash
# Default (--detail prose): visible human/assistant turns + structured facet counts
aitopsy transcripts --out ~/aitopsy-transcripts --json

# Opt into sanitized assistant reasoning traces and tool calls/results (<details> blocks + FTS5)
aitopsy transcripts --out ~/aitopsy-transcripts --detail full --json
```

With the default `--detail prose`, exported bodies hold only what a person or an assistant visibly wrote; structured tool-call `command`, `target_path`, and `err_sig` fields plus reasoning and tool-output bodies are withheld from `open/` (note that the header's host/secret-masked `workspace` and any paths written directly inside visible human or assistant prose remain). Passing `--detail full` opts into exporting positively verified assistant reasoning traces and sanitized tool I/O. Explicitly declared hidden flags (`hidden: true`, `visibility: hidden`) and redacted reasoning blocks stay excluded in both modes.

Alongside the Markdown files and `days/YYYY-MM-DD.md` indexes, each non-empty lane receives `<lane>/<MACHINE>/telemetry.sqlite` paired with `.telemetry.manifest.json`. The database is published atomically in `journal_mode=DELETE` with zero `-wal` or `-shm` sidecars, so syncing `~/aitopsy-transcripts/open` across machines with Syncthing or Tailscale cannot corrupt an active WAL journal.

Each event row records `ts_utc`, `local_ts`, and `local_day` (so a date query like `2026-01-01` to `2026-01-05` slices exact turns inside long multi-day threads), speaker role (`user`, `assistant`, `reasoning`, `tool_call`, `tool_result`, `peer_agent`, `system`), per-turn `model` (`model_observed`), single-counted token usage, and structured `invocation_kind` facets (`builtin_tool`, `mcp_tool`, `skill_invoke`, `plugin_hook`, `subagent_spawn`) paired across `tool_call_id`.

Expose `open/` to your agents over stdio or behind Cloudflare Zero Trust Access JWT verification:

```bash
# Read-only HTTP MCP server gated by Cloudflare Zero Trust Access (refuses hidden/ or mixed roots)
aitopsy transcripts-mcp --root ~/aitopsy-transcripts/open --host 127.0.0.1 --port 8110 --cf-access-config ~/.config/aitopsy/cf-access.json

# Local stdio MCP mode (for Claude Code, Codex, OpenCode, or T3 Code mcpServers):
aitopsy transcripts-mcp --root ~/aitopsy-transcripts/open --stdio
```

`transcripts-mcp` exposes five read-only tools: `list_days`, `search_transcripts`, and `read_transcript` (which read the Markdown files directly), plus `query_events` and `summarize_telemetry` (which query each machine's `telemetry.sqlite` and skip any machine folder that is mid-sync or fails manifest/SHA-256 verification with `partial: true`). Sync **`~/aitopsy-transcripts/open` only** across machines with Syncthing (leaving `hidden/` on the origin machine); for remote HTTP access, put a Cloudflare Tunnel (`^/mcp$` only) and Zero Trust Access Application in front of `127.0.0.1:8110`. See [docs/transcripts.md](docs/transcripts.md).

## Use what you already have

Every command in this section reads the local board and projection. None of them
migrates the board, starts a worker or contacts a service. Search, lessons and the
review commands read as `local_only` by default. Add `--max-lane private` only in a
session you trust with private material. `show` reads as the local owner
(`private`) unless you pass `--lane`.

### Search one project

Search looks within one project. It returns reviewed canonical
documents, delivered notes and raw typed chat turns, in that order. A raw
turn is a lead to review. It carries the status `current`, `unreviewed` or
`historical`.

A project key is the workspace folder name plus a short hash of its full path.
Inside a Git checkout, `--workspace` derives the key. For a folder outside Git,
list the keys first and name one directly.

```bash
aitopsy search "pool timeout" --workspace ~/projects/shop
aitopsy search --list-projects --with-evidence
aitopsy search "pool timeout" --project shop-2107c5b8
aitopsy search --browse --project shop-2107c5b8 --kind knowledge_doc
```

Search only sees what this machine already holds. Notes appear after a run and
`aitopsy sync`. Canonical documents appear after `aitopsy federate-specs`. A
delivered note is served only while its local copy matches the board's receipt.
A verified citation lets you reopen the original wording. Check who said
it and whether a later turn corrected it before relying on a number or
treating a suggestion as an adopted decision. The [follow-up check](docs/claim-review.md#why-some-facts-are-held)
can catch an immediate reversal. A record marked `current` can still describe
a past event. A summary may say a change happened and omit that it was
undone. Read the full passage before using it as an instruction.
See [evidence labels](#evidence-labels)
and [scoped search](docs/scoped-search.md).

### Recover a fix

`lessons` lists sequences in one conversation where a check failed with a typed
status, something changed and the same check passed with its own passing
summary. Those are `confirmed`. Regressions, failed attempts, unverified passes
and unresolved failures are listed separately. It works on planned history
before any worker runs.

```bash
aitopsy lessons --list-projects
aitopsy lessons "discount" --project shop-2107c5b8
aitopsy lessons --project shop-2107c5b8 --status unresolved
```

An edit counts only when its own result reports success. When several checks
are failing, the change must also name a file associated with that check.
An assistant's account of a change carries `change_reported_only` if there is
no observed edit. A confirmed sequence still leaves the cause of the pass
open. A rerun that started before the failure was recorded never answers it.

Use a step's `span_ref` to reopen the evidence. Edit calls show only a turn
number. The `command_ref` digest identifies the command shown in the lesson
and grants no access to raw tool calls. See
[lessons and loss review](docs/lessons-and-loss-review.md).

### Confirm that a new setting replaced an old one

Project fold keeps one active decision per fact. A supported correction
supersedes the earlier value, and search serves only the current one as an
answer. The superseded value can still appear as a `historical` raw turn, listed
last. Reopen both citations to see who said what and when.

```bash
aitopsy search "cache ttl" --project shop-2107c5b8 --json
aitopsy show 'claude_code-1b7cd2e631579660:4-4#0-52@3b14f738' --project shop-2107c5b8
```

A later unconfirmed assistant claim never replaces an instruction you typed. An
older restatement imported late never replaces a newer value. Both stay in the
fold history. `review-loss` counts them as `fold_history_unconfirmed_contradiction`
and `fold_history_stale_restatement`.

### Review what extraction missed or held

`review-loss` explains what a frozen run did not deliver. `--limit 0` prints
fixed counters only. A positive limit adds examples and the exact next command.

```bash
aitopsy review-loss --run RUN_ID --limit 0 --json
aitopsy review-loss --run RUN_ID --limit 20
aitopsy review-signals "timeout" --project shop-2107c5b8 --coverage uncited
aitopsy review-repeats --project shop-2107c5b8
```

A verified lead points to a visible statement in the same frozen unit that
matches a held note word for word. A paraphrase lead is marked `review_only`.
Neither proves the statement true. `review-signals` lists short visible
observations, cited by the mapper or not, so you can see what a first pass
skipped inside long turns. `review-repeats` lists exact user requests repeated
in three or more independent conversations. All three are local review tools.
None of them turns a lead into project knowledge. A held note stays held until
new evidence or a fresh confirmation supports it.

A web archive or a native store's chats without a project have no project key.
Review them one store at a time with `--store` and `--max-lane private`. Add
`--unassigned` for a native store. An archive is refused when a chat with content
is bound to another compartment, lacks its recorded binding or was merged with
another store. Empty or unreadable members do not block it. See
[review signals](docs/review-signals.md).

```bash
aitopsy review-signals --list-sources --max-lane private
aitopsy review-signals --store chatgpt_export:0123456789ab --max-lane private --coverage uncited
```

### Reopen an old citation

A citation keeps working after its source changes. Name the run that froze it
and the project it belongs to.

```bash
aitopsy show 'claude_code-1b7cd2e631579660:5-5#0-18@3b14f738' --run RUN_ID --project shop-2107c5b8
```

`show` without `--run` reads the current local copy and refuses a citation whose
text has changed. With `--run`, it reads the frozen version and never falls back
to current text. Both forms recheck project, lane, withdrawals and restrictions on
every call. Citations from a web archive or other chats without a project belong
to an `__unknown__:` scope. Both forms treat them as private, so only a private
reader can open them. Search results carry `citation_runs` so you know which run
to name.

The local owner with a verified `SpanRef` can use `show` to open visible prose and
the cited excerpt of a visible tool result, such as a passing check. Tool call
arguments, reasoning and hidden turns stay closed. The MCP tool `aitopsy_open_span`
is narrower. It opens only typed user turns of the project the server was started
for, at the lane the server was started with.

## Review a claim

An exact quote proves that a turn contains certain words. The author could
still be speculating, quoting a draft, or correcting a mistake. For example,
“I never co-founded PineWorks” cannot support “I co-founded PineWorks.”

```bash
aitopsy audit-claims --harness antigravity --term pineworks --term draft.example --json
aitopsy audit-claims --antigravity-root /path/to/brain --term pineworks --json
```

The first command reviews the latest run. The second reads current transcript
pairs without ingesting them. Add `--before 2026-01-01T00:00:00Z` to the
second command to exclude later discussion of the question itself.
Results count matching turns by source, with one result per search term in
order. Reports omit message text. A match can be a correction. Check the
original citation before suppressing an artifact.

New extractions omit model thinking from worker prompts. A candidate needs a
quote from one visible turn, and every generated statement must restate what
its quote says. Personal details and founding-role claims need a complete,
first-person typed statement preserved verbatim and stay on the private lane.
The checks are conservative heuristics. They can miss indirect phrasing and
reject valid paraphrases. See [limitations and recovery](docs/claim-review.md).

## How it works

```mermaid
flowchart LR
    A["15 chat stores and web exports"] --> T["Stateless mirror: open/ and hidden/ Markdown + telemetry.sqlite"]
    T --> M["transcripts-mcp: days, FTS5 events, skill/MCP/model summaries"]
    A --> B["Read-only snapshots and privacy labels"]
    B --> C["Tier-0 usage report and proposals"]
    B --> L["Lessons, scoped search and claim review"]
    B --> D["Optional worker extraction and SpanRef checks"]
    D --> E["Project Fold decisions and cited notes"]
    E --> F["Outbox and read-back sync"]
    F --> G["Configured vector or local sinks"]
    H["Allowlisted repo specs"] --> G
```

A frozen ledger gives every discovered conversation and segment a disposition,
including duplicates, exclusions, budget deferrals and quarantines. Zero
unaccounted units means coverage is complete for that inventory. It does not
measure how many useful facts were extracted. The quality of the extracted
statements needs a separate review. See [architecture](docs/architecture.md)
for the verification contract and invariants `I1` to `I18`.

## When new conversations appear

Aitopsy does not watch your files in the background. Answering the schedule
question records a cadence and activates nothing. `aitopsy schedule install`
writes scheduler files under the state directory and prints the host commands.
`schedule status` reports those local files, and `host_active` stays unknown.
Something you control must run the incremental check, the worker loop, `verify`
and `sync`.

```bash
aitopsy run --incremental --json
aitopsy hook session-end --json
```

See [when new conversations appear](docs/cli-and-config.md#when-new-conversations-appear)
for the full loop and [Do I need to import my conversations again?](docs/upgrading-existing-runs.md)
before you upgrade an existing profile.

## Measure on synthetic data

The usefulness benchmark generates 60 sessions in three transcript formats with
30 planted lessons and 30 misleading claims. It drives the real CLI with a
copy-only fixture worker and checks citations against the stored bytes.

```bash
PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py
```

On this generated fixture, all 30 planted lessons are accepted, delivered,
found in the top five results and cited exactly, and all 30 misleading claims
are pruned. One run of this fixture took under three seconds on a Linux
workstation, and timings depend on the machine. The result describes the
fixture and the kernel's checks. It says nothing about a model's extraction
quality or recall on real history.

## Optional dependencies

Optional extras are lazy-imported inside their adapters. A missing extra fails
cleanly with `missing_dependency` (exit `3`).

| Extra | Enables |
|---|---|
| `[protobuf]` | Decoding Antigravity `.pb` conversation blobs. |
| `[local-embed]` | In-process `sentence-transformers` embeddings (`embedder = "local"`). |
| `[qdrant]` | The Qdrant vector sink. |
| `[pgvector]` | The PostgreSQL + pgvector sink. |
| `[lancedb]` | The LanceDB sink. |
| `[llamaindex]` | The LlamaIndex sink. |
| `[eval]` | Inspect AI counterfactual evaluation. |

```bash
uv tool install '.[qdrant,local-embed]'
```

---

## Three ways to run `aitopsy`

### 1. Agent-native: drive it from your coding agent (subscription `work_pull`)

Clone the repo, open it in Claude Code, Codex, T3 Code, OpenCode, Cursor, or another
agent, and say:

> **"Read `AGENTS.md` and onboard me with aitopsy."**

The agent loops on the deterministic `S0` → `S10` state machine. The CLI owns every fact
and side effect. The agent owns the conversation and your consent.

```bash
uv run aitopsy next --json                     # state, blocking question, exact command hint
uv run aitopsy answer "$QUESTION_ID" "$VALUE" --json
```

Choosing `inference_mode = work_pull` lets your **existing agent subscription** act as the
Map worker. Two rules keep token use linear in the number of packs.

- **One fresh, ephemeral subagent per pack.** Never relay pack prompts through the parent
  agent. Each claimed pack would stay in the parent transcript, and every later turn
  would re-read all of them (`O(N²)` tokens). `work claim --out` writes the pack to a
  `0600` file and prints only compact lease metadata. A fresh subagent then reads the
  file, answers in `map.v1`, submits, and exits.

  ```bash
  aitopsy work claim --out /tmp/pack.json --json          # stdout: lease_id, units, sha256, hints
  # fresh subagent: read /tmp/pack.json, write result.json, then
  aitopsy work submit <lease_id> result.json --json
  aitopsy work release <lease_id> --json                  # if the subagent gives up
  ```

- **Budget deferral.** `plan-run --preset fast` caps metered modes
  (`work_pull`, `cloud`) at 250,000 tokens unless you set a budget, and every admission
  keeps 15% headroom in reserve. Estimates are approximate and follow the worker that
  will read the pack. Units that do not fit become `EXCLUDED_BUDGET_DEFERRED`. They
  stay visible in the ledger and can be re-admitted later with `--preset deep` or a
  larger `--budget`. Never widen a worker's lane just to get more coverage.

`[inference].worker_lane` is the egress boundary for pull workers. A cloud-lane worker
never receives `local_only` or `private` units, and receives nothing at all while
`allow_cloud_egress = false`. Only `worker_lane = "private"` lets a pull worker read
private chats. Configuring a private destination or a separate private backend address
gives a pull worker no extra permission.

### 2. Local inference or your own GPU cluster

Point `openai_compat` at any OpenAI-compatible server, such as Ollama, LM Studio,
llama.cpp, vLLM or SGLang.

```toml
[inference]
mode = "openai_compat"
endpoint = "http://127.0.0.1:8000/v1"   # or a trusted private box (see [privacy].private_backend)
model = "example-model"
standard_slots = 4
long_context_slots = 1
```

```bash
aitopsy bench --canary --json          # planted-needle + schema probes → capability tier A/B/C
aitopsy plan-run --preset deep --json  # 140K-char packs, 10% FN audit, no default token cap
aitopsy run --resume --json
```

To use a GPU box elsewhere on your network as private compute, set
`[privacy].private_backend = "https://gpu.example.com/v1"`. It is matched by parsed origin
(scheme, host, port) and path prefix, and redirects are refused. A loopback endpoint or a
local command is never assumed private, because either can forward text to a remote model.

### 3. Zero-LLM Tier-0 forensics only, or cloud APIs behind the airlock

**Tier-0 only** (`mode = "none"`, the default) gives you discovery, snapshots, ledgers,
the `D1`–`D16` detector sweep, config-level proposals, lessons, search over raw typed
turns and the review commands at **$0 with zero LLM calls**.

```bash
aitopsy probe --offline --no-record --json
aitopsy plan-run --root ~ --json
aitopsy report --tier0 --json          # writes <state_dir>/reports/tier0.{json,html}
aitopsy proposals list --ranked --json
```

**Cloud APIs** (`mode = "cloud"`, `worker = "anthropic" | "gemini" | "openai"`, keys read
from `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) / `OPENAI_API_KEY`)
work only after `allow_cloud_egress = true`. Even then, only parameterized,
cloud-eligible units leave the machine, and `cloud_allowlist` can pin the exact origins.

---

## Monotonic privacy classification and multi-route sink routing

Every conversation, segment, candidate, and artifact carries a `PrivacyLane`.

```text
cloud  <  local_only  <  private
```

A unit's lane is the **strictest** of its source lane, its bucket floor, and the Map
model's `recommended_lane`. The model can only ever make data *more* private. Python
enforces the floor, so a model that misclassifies a secret as `general_dev` cannot
downgrade it. The Fold carries the union of input `span_refs` and lanes forward, so
dropping a citation cannot launder a lane either.

With `[[sink.routes]]`, each route has its own sink **and its own embedder** (a route
never inherits `[inference].endpoint`). Each route is re-checked against lane, bucket
floor, and project compartment (`options.projects`) before every
`lookup`/`upsert`/`verify`/`retract`. An artifact that no route admits is held as
`unrouted` and is never sent to a looser destination.

```toml
[privacy]
default_lane = "local_only"
allow_cloud_egress = true                 # needed for the shared route below
cloud_allowlist = ["vectors.example.com", "api.example.com"]

[privacy.bucket_floors]
general_dev = "cloud"                     # parameterized dev knowledge may be shared
offsec_tradecraft = "local_only"
infra_ops = "local_only"
work_confidential = "private"
personal = "private"

# Routes are evaluated in order. The first route whose lanes, buckets, and project
# compartments admit the artifact wins.

# Route 1: cloud-lane general_dev fixes (already parameterized) go to a shared store.
[[sink.routes]]
route_id = "shared-kb"
kind = "qdrant"
destination = "https://vectors.example.com"
lanes = ["cloud"]
buckets = ["general_dev"]
[sink.routes.options]
embedder = "openai_http"
embedding_endpoint = "https://api.example.com/v1"
embedding_model = "example-embedding-model"
api_key_env = "QDRANT_API_KEY"            # credentials only ever come from env vars

# Route 2: everything stricter (confidential, personal, or local-only general_dev)
# stays on this machine, embedded in-process.
[[sink.routes]]
route_id = "private-kb"
kind = "sqlite"
destination = "~/aitopsy-kb.sqlite"
lanes = ["local_only", "private"]
buckets = ["general_dev", "work_confidential", "personal", "infra_ops", "offsec_tradecraft"]
[sink.routes.options]
embedder = "fts5_bm25"                    # zero-dependency, never leaves the machine
accept_private = true                     # explicit opt-in before private notes land here
```

Extraction and delivery are separate permissions. A private worker may map
private chats, and the resulting private notes are still held until a destination
opts in. A loopback network sink needs `accept_private = true` before it receives
private data.

Each queued delivery remembers the destination it was queued for. If you repoint a
route or the default `[sink]` while work is pending, `sync` leaves that work queued,
reports `owner_mismatch` and sets `ok` to false. Restore the original destination
and run `aitopsy sync --retry`. Never repoint a route that has pending work. When
you move from the default `[sink]` to routes, keep `[sink]` configured until its
queued withdrawals clear. Deliveries queued by earlier releases are counted as
`owner_unverified` and depend on the original route staying unchanged. See
[the delivery reference](docs/cli-and-config.md#sync).

---

## Knowledge curation: suppression, provenance, federation

**Durable suppression.** `aitopsy suppress` tombstones decisions and artifacts by id *and*
by evidence digest, so a later remap that mints a new id for the same evidence cannot
resurrect them. It can also block raw evidence, either an inclusive turn range or a
whole conversation via `--conv-ids` or a read-only `--sql-conv-ids` SELECT. Each batch
runs in one `BEGIN IMMEDIATE` transaction. Tombstones are written, artifacts flip to
`RETRACTED`, never-sent UPSERTs are cancelled, and every destination that may hold a copy
gets exactly one `RETRACT` reusing that destination's own UPSERT payload.
`decision_records` and the Fold log are never touched. Suppressed decisions are hidden
through the `active_decisions` view, so `replay --verify` and `verify --level all` stay
green. Withdrawals reach worker input, Fold, search, `show`, lessons, the review commands
and reports. Reasons are `TIER0_COMPLIANCE`, `PROJECT_STOPPED`, `BIO_CORRECTION`,
`NOISE_COHORT` and `OPERATOR_RETRACT`. Preview every batch with `--dry-run` first.

**Fresh profiles.** `aitopsy carry-withdrawals --from-state OLD_DIR` reads an older
profile's withdrawals sealed and read-only and previews how they map onto a freshly
planned profile. Review the `absent`, `ambiguous` and `unresolved` counters, then rerun
with `--commit` and an explicit `--state-dir` before any `aitopsy work claim`. See
[carrying withdrawals](docs/carry-withdrawals.md).

### Evidence labels

| Label | Meaning |
|---|---|
| `canonical_doc` | An allowlisted project document or curated file |
| `human_verified` | Every sentence matches a plain statement the user typed at that point in the chat |
| `chat_extract` | A paraphrase, pasted human material or summary that passed automated checks |
| `assistant_uncorroborated` | Assistant, peer, tool, missing or mixed evidence |

Labels describe provenance. Even a human-only citation can be inaccurate.
The author's words can also be superseded later in the conversation. Search
and browse lead with evidence. A stored document can start with the machine's
title and interpretation. Treat those fields as review aids even when the
record is current. Read the original passage and look for corrections before
acting on it or giving it to another tool.
Adding one user turn to model output never upgrades the whole note to
`human_verified`. Chat notes have no canonical aliases. The re-stamping command
uses frozen evidence. Run `aitopsy re-envelope --dry-run --json` to see
`held_grounding` totals and `hold_reasons` before making any changes. A
review hold prevents a new delivery and leaves earlier remote copies in place.

### Restricted workspaces

Set `[privacy].restricted_terms` in your local config before discovery.
Use an exact token such as `clientco` or a token prefix like `internalteam*`.
The public build ships with no site-specific exclusion list. File paths,
worktrees, remotes, and project keys are checked. Configure `[sources].exclude`
for additional paths. Term matching cannot identify every client reference.
Discovery counts restricted paths and never prints them.

### Canonical documents

For a minimal local trial, add this route to your configuration.

```toml
[[sink.routes]]
route_id = "reference"
kind = "markdown_vault"
destination = "~/aitopsy-reference"
lanes = ["local_only"]
buckets = ["general_dev"]
```

Create a separate `federation.toml` next to it. Replace `sample` with a
checkout under your projects directory.

```toml
[federation]
projects_root = "~/projects"

[[federation.sources]]
repo = "sample"
paths = ["README.md"]
bucket = "general_dev"
aliases = ["sample project overview"]
```

```bash
aitopsy federate-specs --dry-run --json
aitopsy federate-specs --json
```

By default, repository sources use committed Git blobs. `allow_worktree = true`
permits exact named files, including untracked drafts. Use it deliberately.
A search hit on a canonical document cites the committed blob, for example
`canonical:sample/README.md@<blob>`, and `show` reopens and hashes that blob.
CSS files are rendered as a token table plus the verbatim stylesheet. SVG files
are reduced to a structural summary of size, titles, colors and element counts.
Aitopsy matches that text and does not interpret artwork visually.
The built-in Markdown and SQLite sinks support canonical documents. See
[the example manifest](examples/federation.example.toml) and [sink contract](docs/plugin-abi.md).
Named routes replace default delivery, so include routes for all desired buckets.

**Utilization hygiene.** Proposals are grouped by a utilization-only canonical scope.
Worktrees and path-hash twins of one repository pool together, and sub-agent and
throwaway scratch scopes are dropped. User-level home-config actuators collapse to one
global proposal. Skill and command proposals need at least 3 sessions and 3 episodes,
and rule commands need executable structure. `aitopsy proposals compact` supersedes
duplicate, excluded, unsupported and non-previewable `OPEN` proposals without touching
history or interventions. A proposal that touches withdrawn or restricted evidence is
hidden everywhere, and an applied one can still be reverted.

**Historical evidence pins.** `aitopsy pin-runs` freezes, per conversation, every run's
not-yet-pinned evidence whose frozen revision still matches the projection, so a later
re-ingest can never strand a completed run's verification.

---

## CLI quick reference

| Command | Purpose |
|---|---|
| `aitopsy next` / `answer <id> <value>` | Drive the `S0`–`S10` onboarding state machine. |
| `aitopsy probe [--root DIR] [--offline] [--no-record]` | Discover stores, hardware, endpoints, and sinks. |
| `aitopsy doctor [--strict]` | Diagnose WAL safety, migrations, permissions, and sink health without migrating. |
| `aitopsy import-export <archive> [--provider P]` | Stage an official ChatGPT / Claude / Grok / Gemini / Perplexity export. |
| `aitopsy plan-run [--preset fast\|balanced\|deep] [--budget TOKENS] [--root DIR]` | Snapshot, freeze the coverage denominator, and estimate cost. |
| `aitopsy run --plan ID \| --pilot \| --resume \| --incremental [--backend MODE]` | Map → validate → audit → Fold → Store-Diff → Compile, or check for new conversations. |
| `aitopsy work claim [--out FILE] \| submit <lease_id> <result_file> \| release <lease_id>` | Pull-queue for external (subscription or human) workers. |
| `aitopsy search QUERY (--project KEY \| --workspace DIR)` | Search one project's notes, canonical documents and raw typed turns (read-only). |
| `aitopsy search --browse (--project KEY \| --workspace DIR) \| --list-projects [--with-evidence]` | Browse one project's verified notes or list project keys (read-only). |
| `aitopsy show <span_ref> [--run ID --project KEY]` | Reopen a citation from the current copy or from the version a run froze. |
| `aitopsy lessons [QUERY] (--project KEY \| --workspace DIR)` | Observed failure, change and re-run sequences (read-only). |
| `aitopsy review-loss [--run ID] [--limit N]` | What a frozen run did not deliver, with leads (read-only). |
| `aitopsy review-signals [QUERY] (--project KEY \| --workspace DIR \| --store ID --max-lane private)` | Short visible observations, cited or not (read-only). |
| `aitopsy review-repeats [QUERY] (--project KEY \| --workspace DIR)` | Exact repeated user requests (read-only). |
| `aitopsy audit-claims [--run ID] [--harness NAME] [--term TEXT]...` | Review evidence sources and potential profile errors offline. |
| `aitopsy report [--tier0\|--full]` | Utilization forensics report (JSON + HTML). |
| `aitopsy bench [--canary]` | Benchmark a backend and assign capability tier `A`/`B`/`C`. |
| `aitopsy proposals list \| show <proposal_id> \| compact [--dry-run] [--no-preview-check]` | Ranked QoL, skill, workflow, hook, and rule proposals. `compact` shrinks the `OPEN` backlog. |
| `aitopsy apply --proposal ID [--preview\|--commit]` | Dry-run by default. A commit is journaled. |
| `aitopsy revert <journal_id> [--force]` | Restore original bytes and skip files you edited since. |
| `aitopsy verify [--level quick\|all]` | Recompute invariants `I1`–`I18`. |
| `aitopsy sync [--run ID] [--retry]` | Deliver the outbox to sinks with read-back reconciliation. |
| `aitopsy replay (--verify \| --refold) [--run ID]` | Zero-LLM, read-only re-verification of frozen evidence, objects, fold logs, and outbox. |
| `aitopsy suppress --reason R [--cohort C] (--ids … \| --ids-file F \| --conv-ids … \| --sql-conv-ids SQL \| --evidence CONV:A-B \| --backfill-retracted) [--no-cascade] [--re-envelope [--rekind]] [--dry-run]` | Durably tombstone decisions/artifacts/evidence and atomically retract their deliveries. |
| `aitopsy carry-withdrawals --from-state DIR [--state-dir NEW_DIR --commit]` | Carry an older profile's withdrawals into a fresh planned profile. |
| `aitopsy re-envelope [--run ID \| --ids …] [--rekind] [--dry-run]` | Re-stamp compiled artifacts with 4-tier provenance and enqueue in-place updates. |
| `aitopsy pin-runs [--run ID] [--dry-run]` | Freeze evidence pins for every run's not-yet-pinned conversations (before a re-ingest). |
| `aitopsy federate-specs [--manifest PATH] [--only KEY] [--dry-run] [--purge-missing]` | Federate committed canonical specs and brand kits into knowledge spaces. |
| `aitopsy schedule install\|uninstall\|status` | Generate scheduler files. Activation on the host is a separate step. |
| `aitopsy mcp serve (--project KEY \| --workspace DIR) [--max-lane LANE]` | Serve one project's knowledge to a coding agent over MCP stdio. |
| `aitopsy transcripts --out DIR [--source NAME]... [--isolated {skip,hidden,open}] [--unknown-workspace {skip,hidden,open}] [--tool-paths {skip,hidden,open}] [--detail {prose,full}]` | Export conversations to clean Markdown (`open/` + `hidden/`) with daily indexes and per-machine SQLite+FTS5 telemetry. |
| `aitopsy transcripts-mcp --root DIR/open [--cf-access-config FILE \| --stdio]` | Serve exported `open/` transcripts and telemetry over read-only Streamable HTTP (Cloudflare Access JWT) or stdio MCP (`list_days`, `search_transcripts`, `read_transcript`, `query_events`, `summarize_telemetry`). |

Every command except `mcp serve` and `transcripts-mcp` takes `--json`; all commands accept `--config PATH` and `--state-dir DIR`. See [Mirror transcripts and query telemetry](#mirror-transcripts-and-query-telemetry) and [docs/cli-and-config.md](docs/cli-and-config.md).

### Exit codes (frozen contract)

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Unexpected internal error (a bug, typed errors never return `1`) |
| `2` | Usage or configuration error |
| `3` | Missing dependency or access/permission problem |
| `4` | Incomplete coverage or failed verification invariant |
| `5` | Retryable backend, sink, board-busy, or lease failure |
| `6` | Policy or budget block |

---

## Security and privacy summary

- **Read-only sources.** Ingestion uses closed snapshots. The transcript preview
  reads current logs in place and discards files changed during the scan.
  On POSIX, snapshots are staged in `0700` directories with `0600` files, then
  made read-only. On Windows, use a profile directory whose access control
  list restricts access to the intended account. A read-only file can still
  be readable by other accounts.
- **Local state.** The blackboard must sit on a local filesystem. `doctor` fails on
  9P/drvfs, NFS, SMB/CIFS, and SSHFS. Read-only commands can open a sealed copy of a
  profile and refuse a copy they cannot read honestly (`read_refused`).
- **No secrets in config.** Every credential is read from an environment variable named
  in config (`token_env`, `api_key_env`, `dsn_env`). Redaction events store a value hash
  and placeholder, never the raw value.
- **Default deny for egress.** `allow_cloud_egress = false` by default. Cloud
  destinations can be pinned with `cloud_allowlist`, and HTTP redirects are always
  refused.
- **Compartmented evidence.** `aitopsy show` refuses ambiguous or conflicting project
  compartments (exit `6`). Agents inspect evidence through the CLI, never by reading raw
  stores into their context.
- **Consent-gated file changes.** `apply` is a preview unless `--commit`. Commits are
  journaled under `<state_dir>/journal/<journal_id>` and reversible with `revert`.
- **OSS hygiene gate.** `python3 scripts/check_hygiene.py --public` checks for personal paths,
  RFC 1918 addresses, credential-shaped tokens and PEM keys, user-denylisted terms
  (`AITOPSY_HYGIENE_DENYLIST`), forbidden files, oversized text, non-empty base
  dependencies and private release material with `--public`.
- **Restricted workspaces and suppression.** Restricted filesystem paths are refused before read (discovery, federation); rows inside SQLite databases or archives whose workspace is only known after decoding are filtered at triage (`T0e`) before mapping or utilization. Separately, `aitopsy transcripts` applies its own isolation check to decoded workspaces, project keys, unknown workspaces, and tool paths (omitting them under the default `skip`, keeping them in `hidden/` under `hidden`, or routing `unknown_workspace` and `tool_paths` separately via `[transcripts]` / CLI flags with `skip > hidden > open` family precedence). Operator suppressions are durable, digest-keyed tombstones whose retractions reach every delivered copy.

---

## Documentation

| Document | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent onboarding loop and contributor contract (`CLAUDE.md` points here). |
| [CHANGELOG.md](CHANGELOG.md) | Release notes, upgrade notes and known limits. |
| [docs/transcripts.md](docs/transcripts.md) | Stateless Markdown mirror (`open/` vs `hidden/`), `--detail {prose,full}`, `telemetry.sqlite` schema, multi-PC sync, and `transcripts-mcp`. |
| [docs/upgrading-existing-runs.md](docs/upgrading-existing-runs.md) | Whether an upgrade needs a new import, and the read-only checks to run first. |
| [docs/scoped-search.md](docs/scoped-search.md) | Search, browse, project keys, ranking and citations. |
| [docs/lessons-and-loss-review.md](docs/lessons-and-loss-review.md) | Lessons, outcomes and the loss review. |
| [docs/review-signals.md](docs/review-signals.md) | Uncited observations of a project, a web archive or unassigned chats. |
| [docs/review-repeats.md](docs/review-repeats.md) | Exact repeated requests across independent conversations. |
| [docs/carry-withdrawals.md](docs/carry-withdrawals.md) | Carrying withdrawals into a fresh profile. |
| [docs/map-receipts.md](docs/map-receipts.md) | What a worker sees, omission receipts and the usefulness benchmark. |
| [docs/claim-review.md](docs/claim-review.md) | Evidence policy, support checks, contested statements and recovery. |
| [docs/architecture.md](docs/architecture.md) | Technical architecture and security reference: snapshots, identity collapse, privacy lattice, blackboard schema, anti-lazy Map, Fold, Compile, invariants, utilization engine. |
| [docs/cli-and-config.md](docs/cli-and-config.md) | Every command, flag, exit code, environment variable, and `config.toml` key. |
| [docs/onboarding.md](docs/onboarding.md) | The `S0`–`S10` state machine, questions, and exit gates. |
| [docs/source-support.md](docs/source-support.md) | Supported chat stores, locations, snapshot methods, and web exports. |
| [docs/local-session-readers.md](docs/local-session-readers.md) | The Grok Build and Claude Desktop session readers and their limits. |
| [docs/plugin-abi.md](docs/plugin-abi.md) | Plugin ABI v1: sources, inference, embedders, rerankers, sinks, external exec/HTTP sinks. |
| [docs/SOFTWARE_PLAN.md](docs/SOFTWARE_PLAN.md) | Master software architecture and milestone plan. |
| [docs/decisions/ADR-0001-kernel-boundaries-and-reuse.md](docs/decisions/ADR-0001-kernel-boundaries-and-reuse.md) | Kernel boundaries, ecosystem interop (`cass`, `cm`, Inspect AI), OSS hygiene. |
| [docs/decisions/ADR-0002-evidence-and-distribution.md](docs/decisions/ADR-0002-evidence-and-distribution.md) | Evidence contract and the boundary for site-specific builds. |
| [docs/exports/](docs/exports/chatgpt.md) | Step-by-step export guides: [ChatGPT](docs/exports/chatgpt.md), [Claude.ai](docs/exports/claude.md), [Grok](docs/exports/grok.md), [Gemini](docs/exports/gemini.md), [Perplexity](docs/exports/perplexity.md). |
| [skills/aitopsy-onboard/SKILL.md](skills/aitopsy-onboard/SKILL.md) | Agent skill that drives onboarding through the CLI only. |
| [skills/aitopsy-adapter-author/SKILL.md](skills/aitopsy-adapter-author/SKILL.md) | Agent skill for authoring new source adapters and sinks. |
| [examples/config.example.toml](examples/config.example.toml) | Fully commented configuration example. |
| [examples/federation.example.toml](examples/federation.example.toml) | `federate-specs` manifest example (repos, explicit files, registry, discovery globs, aliases, private lane). |
| [examples/external_exec_sink.py](examples/external_exec_sink.py) | Reference `aitopsy.sink.exec.v1` sink program. |

## License

[MIT](LICENSE)
