# `aitopsy` — 6-Eyes Master Software Architecture & Engineering Plan

- **Review Panel (6-Eyes Principle):** Claude Mythos 5.2 · GPT-6.2 Astra · Gemini 4 Carbon
- **Date:** 2026-12-10
- **License:** MIT (zero machine-specific or proprietary coupling)
- **Target Platforms:** Linux, macOS, Windows, and WSL2 (cross-mount aware)

---

## 1. Executive Summary & Ten Architectural Invariants

`aitopsy` is an open-source, agent-bootstrapped engine that discovers a user's multi-surface AI chat history, enforces **100% accounted forensic extraction (`UNACCOUNTED == 0`)**, delivers deduplicated knowledge to the user's chosen RAG stack, compiles cross-harness **Skills (`SKILL.md`)**, **Workflows**, and **Guardrail Hooks**, and continuously diagnoses **how the user utilizes AI** to propose verifiable Quality-of-Life (QoL) upgrades.

### Ten Non-Negotiable Design Invariants

1. **Deterministic Kernel, LLM as a Pure Function**: The CLI owns all state, snapshots, leases, validation, redaction, and file edits. Every LLM call is `(input_hash, prompt_version, model_id) -> schema_validated_json`, cached and replayable. No LLM worker opens the Blackboard SQLite DB or mutates user files directly.
2. **Zero-Dependency Base Package + Value Before Configuration**: Base `aitopsy` uses Python 3.11+ standard library only (`0` third-party runtime dependencies) and delivers a zero-LLM **Tier-0 Utilization Report + initial config QoL proposals in <10 minutes at $0** (`S4`) *before* asking the user to configure an LLM or RAG sink (`S5`–`S6`).
3. **Frozen Coverage Denominator (`UNACCOUNTED == 0`)**: Every discovered conversation and every half-open 50-turn branch interval `[0,50), [50,100), ...` is frozen before inference and must reach an explicit terminal ledger state. Unreadable stores or missing web exports remain visibly flagged rather than silently omitted.
4. **Dual Verdicts Per Unit (`knowledge_verdict` + `episodes[]`)**: A 60-turn abandoned debugging spiral may yield `knowledge_verdict = NO_SIGNAL` for RAG/Skills while remaining **mandatory high-value evidence** for Pillar 4 Utilization Forensics.
5. **Stateless Parallel Map + Chronological Project Fold**: Map workers never read mutable scratchpad state (keeping Map embarrassingly parallel, order-independent, and cacheable). A sequential per-project **Fold (`R1`)** processes Map tuples in timestamp order to build `project_scratchpad` (`ADD_DECISION`, `SUPERSEDE`, `OPEN_MYSTERY`, `RESOLVE_MYSTERY`).
6. **Pointers Through Reduce, Raw `SpanRef` Pullback at Compile**: Map emits `<= 40`-word claims anchored to literal identifiers + immutable `SpanRef`s. Final artifacts (`SKILL.md`, workflows, hooks, RAG docs) are compiled by pulling back **verbatim raw source turns, commands, and diffs** (`<= 20%` `# synthesized` code-line cap).
7. **Cloud-First Parameterized Routing, Local-Private Vault**: Credentials and infrastructure literals are irreversibly parameterized (`${API_KEY}`, `<HOST>`) *before* any egress so reusable technical knowledge defaults to the user's primary (often cloud-embedded) RAG lane, while personal-life and raw secret records route strictly to a local-private lane (or `EXCLUDED_PRIVATE_DEFERRED` if no local backend exists).
8. **Two-Tier Hardware-Adaptive Slot & Capability Scheduling**: `aitopsy bench --canary` classifies any inference backend into Capability Tier `A / B / C` and schedules across separate `standard_slots` (short `<= 4`-chat packs at `24K–64K` + single sessions up to `200K`) and `long_context_slots` (`200K–1M` intact marathons, Project Fold, Span-Pullback Compile, and Tier-2 Contrastive Forensics), plus independent GPU/CPU offloading for local embeddings and cross-encoder reranking.
9. **No Finding Without a Proposal, Preregistered Metric, Guardrail & Revert Bundle**: Analytics without an actuator are cut. Every QoL proposal specifies an opportunity predicate, target metric, guardrail metric, context-token cost, and atomic rollback journal.
10. **Budgeted Context Surface & Honest Causal Labels**: Each harness has a strict always-loaded token cap for `aitopsy`-managed instructions/skills; promoting past budget forces retirement of the lowest-ROI artifact. Observational before/after tracking (differenced against untreated task classes) is labeled observational; opt-in holdout/switchback mode is labeled causal.

---

## 2. Package Architecture, CLI Surface & Dependency Budget

Keep modules cohesive. Release hygiene checks content, dependencies, file types and scan coverage.

```text
aitopsy/
  LICENSE  README.md  AGENTS.md  CLAUDE.md  pyproject.toml  uv.lock
  .github/workflows/{ci,integrations,release-hygiene}.yml
  docs/
    SOFTWARE_PLAN.md  onboarding.md  source-support.md  plugin-abi.md
    exports/{chatgpt,claude,grok,gemini,perplexity}.md
    decisions/ADR-0001-kernel-boundaries-and-reuse.md
  examples/{config.example.toml,external_exec_sink.py}
  schemas/v1/{cli,plugin,manifest,map-v1,fold-v1,artifact,proposal,sink-receipt}.json
  skills/{aitopsy-onboard,aitopsy-adapter-author}/SKILL.md
  src/aitopsy/
    cli.py  config.py  paths.py  errors.py
    commands/{next_step,probe,doctor,import_export,plan_run,run,work}.py
    commands/{show,report,proposals,apply,verify,sync,schedule}.py
    domain/{source,evidence,coverage,artifact,policy,backend,utilization,change}.py
    discovery/{roots,profiles,signatures,inventory}.py
    snapshot/{files,archives,sqlite_backup,windows_helper,watermarks}.py
    sources/
      api.py  registry.py
      {codex,claude_code,cowork,cursor,windsurf,cline_family,opencode}.py
      {antigravity,t3,grok_build,aider,zed,continue_,ollama,openwebui}.py
      {chatgpt_export,claude_export,grok_export,gemini_export,perplexity_export}.py
    evidence/{objects,normalize,authorship,lineage,spans}.py
    board/{connection,migrate,inventory,ledger,jobs,receipts,outbox,interventions}.py
    board/sql/{001_evidence,002_coverage,003_artifacts,004_utilization_loop}.sql
    policy/{classify,parameterize,egress}.py
    pipeline/{canary,planner,worker,validators,fold,cluster,compiler,auditor}.py
    utilization/{tier0_metrics,detectors,forensics,proposals,evaluator,decay}.py
    inference/{api,openai_compat,cloud,cli_driver,work_pull,slots}.py
    embedding/{api,openai_compat,ollama,sentence_transformers,voyage,rerank}.py
    sinks/{api,markdown_vault,jsonl_bundle,sqlite_sink,ragflow,llamaindex}.py
    sinks/{qdrant,pgvector,lancedb,external_exec,external_http}.py
    actuators/{claude_code,codex,opencode,cursor,antigravity,cm_bridge}.py
    integrations/{cass_bridge,cm_bridge}.py
  tests/{unit,contracts,golden,platform,hygiene}/
```

### Optional Dependency Extras (`pyproject.toml`)
- **Base (`pip install aitopsy` / `uv run aitopsy`)**: `0` external packages (stdlib only; supports discovery, snapshots, Tier-0 utilization report, OpenAI-compatible/HTTP inference & embeddings, RAGFlow/HTTP sinks, Markdown/Obsidian & JSONL & SQLite sinks, skill/hook emitters, apply/rollback).
- **Optional extras**: `[protobuf]` (`.pb` stores), `[local-embed]` (`sentence-transformers` / `Qwen3-Embedding` & `Qwen3-Reranker`), `[qdrant]`, `[pgvector]`, `[lancedb]`, `[llamaindex]`, `[eval]` (`inspect-ai` sandboxed replay & trigger evals).

### Deterministic CLI Contract & Exit Codes

Exit codes: `0` success · `2` usage/config error · `3` missing dependency/permission · `4` incomplete coverage or failed invariant · `5` retryable backend/sink error · `6` policy or budget block. All commands accept `--json`.

| Command | Deterministic Responsibility |
|---|---|
| `aitopsy next` / `answer <id> <val>` | Onboarding state-machine driver (`S0`–`S10`); returns current state, blocking decision schema + evidence facts, or next exact CLI command. |
| `aitopsy probe` | Cross-OS store discovery, hardware survey (CUDA VRAM, Apple Silicon unified RAM, CPU), reachable LLM/embedding endpoints, and cloud-export interview schema. |
| `aitopsy doctor` | Validates filesystem WAL safety (blocks placing Blackboard on SMB/drvfs/9P), permissions, helper binaries, model context limits, and sink health. |
| `aitopsy import-export <PATH>` | Content-addressed staging, zip-bomb/traversal check, provider/schema auto-detection, and idempotent registration of official export archives. |
| `aitopsy report --tier0 \| --full` | Generates static local HTML + JSON utilization forensics report and populates ranked QoL proposals (`0` LLM calls required in `--tier0`); runs the Tier-0 (+ fused Tier-1) detector sweep on demand when no friction is recorded yet. |
| `aitopsy bench --canary` | Runs synthetic planted-needle & schema benchmark (`head`, `mid`, `final-10%` needles) to assign backend to Capability Tier `A/B/C` and measure tok/s. |
| `aitopsy plan-run [--budget <tokens>]` | Snapshots active sources, freezes chat/segment denominator, estimates runtime, token volume, and currency cost across Fast / Balanced / Deep presets. Units beyond the token budget are visibly deferred as `EXCLUDED_BUDGET_DEFERRED` (accounted, never silently dropped). |
| `aitopsy run --plan <ID> [--pilot \| --resume]` | Executes leased Map -> Fold -> Cluster -> Pullback Compile -> False-Negative Audit within budget; `--pilot` maps a small stratified sample first (onboarding `S7`), `--resume` finishes it (`S8`); crash-safe and idempotent on resume. |
| `aitopsy work claim \| submit \| release` | Pull-queue interface allowing coding-agent subscription subagents, local GPU pools, or cloud drivers to process leased Map/Compile units identically. `claim --out <file>` writes the pack to a `0600` file and prints only lease metadata, so a parent agent hands a *path* to a fresh 1-pack subagent (no `O(N^2)` context snowball); `release <lease_id>` gives an unfinished lease back. |
| `aitopsy show <span_ref>` | Resolves `conv_id:turn_start-turn_end#char_range@hash8` back to exact local raw bytes (verifying digest) without dumping full databases into agent context. Infers the span's single project compartment when `--project` is omitted; an explicit conflicting `--project`/`--lane` exits `6`. |
| `aitopsy search \| lessons \| review-loss \| review-repeats \| review-signals` | Read-only, project-scoped review of delivered notes, canonical documents, raw typed turns, observed fix sequences, undelivered material, repeated requests and uncited observations. Every listed citation reopens through `show` (`show --run` for the version a run froze). None of them migrates the board or contacts a worker. |
| `aitopsy proposals list \| show` | Lists ranked QoL, Skill, Workflow, Hook, and Rule proposals with evidence spans, target/guardrail metrics, context-token cost, and unified diff. |
| `aitopsy apply` / `revert` | Previews (`--preview`), atomically journals & applies (`--commit`), or restores (`revert <ID>`) target harness files with 3-way user-edit conflict safety. Proposals without a stored patch compile lazily through the per-actuator registry against the current target bytes (CRLF-exact); the journal is written before any board mutation, and `revert --force` finishes a `partially_reverted` journal. |
| `aitopsy verify --level all` | Independently recomputes invariants `I1`–`I18` from snapshots (`UNACCOUNTED == 0`, bijective receipts, valid anchors, `0` lane leaks, acyclic supersession, durable decision outcomes, claims that restate their evidence). |
| `aitopsy sync --run <ID>` | Delivers verified RAG documents from transactional `routing_outbox` to configured `KnowledgeSink`(s) (`[sink]` plus optional `[[sink.routes]]` entries scoped to privacy lanes/buckets), reconciling ambiguous timeouts via `DeliveryKey` readback. |
| `aitopsy schedule install` | Installs non-daemon incremental watermark runner (`systemd --user`, `launchd`, `cron`, or Windows Task Scheduler) for weekly digests & closed-loop evaluation. |

---

## 3. Agent-Guided Onboarding State Machine (`S0` → `S10`)

| State | Deterministic CLI Action | Coding Agent Conversational Role | Exit Gate |
|---|---|---|---|
| **S0 Bootstrap** | `doctor`: checks Python 3.11+, places Blackboard on native local ext4/APFS/NTFS (never 9P/NFS). | Explains any environment remediation. | `doctor` green |
| **S1 Discover** | `probe`: scans Linux, macOS, Windows, and cross-WSL2 user roots; classifies each store (`READY`, `DETECTED_UNSUPPORTED`, `LOCKED`, `EMPTY`). | Confirms included/excluded stores & custom roots with user. | Inventory confirmed |
| **S2 Export Wizard** | `import-export` & `./inbox/` signature scanner (`REQUESTED`, `WAITING`, `VALIDATED`). | Asks which web apps user uses (ChatGPT, Claude.ai, Grok, Gemini, Perplexity) & gives 3-click export steps. | **Non-blocking** (late ZIPs enter via watermark) |
| **S3 Ingest** | WAL-safe snapshots -> normalize -> transport authorship -> shingle/ID lineage dedup -> secret parameterization -> 50-turn segmentation. | Reports normalized chat/episode counts & deduplicated wrapper overlaps. | Frozen denominator committed |
| **S4 Tier-0 Value** | `report --tier0`: computes 21 deterministic utilization metrics + first 3–5 zero-LLM config QoL proposals. | Walks user through immediate findings (earns trust before any setup cost!). | User reviewed Tier-0 insights |
| **S5 Compute & Plan** | `bench --canary` + `plan-run`: probes GPUs/APIs/CLI subscriptions, assigns Tier `A/B/C`, estimates wall-clock time & `$` cost. | Helps user pick inference/embedding backend, privacy posture, and budget preset. | Frozen Run Plan approved |
| **S6 BYO-RAG Sink** | `sink advise` + round-trip smoke (`upsert` 3 synthetic docs -> `verify` -> `retract`). | Explains RAG options (`Markdown`, `RAGFlow`, `LlamaIndex`, `Qdrant`, `LanceDB`, `External Plugin`) & wires choice. | Sink smoke test green |
| **S7 Stratified Pilot** | Runs ~40 stratified chats (~3%) end-to-end including 5% skip audit & raw `SpanRef` pullback samples. | Presents 5 sample skills/docs/upgrades + refined full-run time/cost interval. | User approves full run |
| **S8 Full Run** | `run --resume` + `verify --level all`. | Streams concise progress milestones; surfaces any quarantined units. | `verify` exits `0` (`UNACCOUNTED == 0`) |
| **S9 Promote** | `proposals list --ranked` -> `apply --preview` -> `apply --commit` + `sync`. | Reviews top proposals one-by-one; applies consented upgrades; syncs RAG corpus. | Top proposals triaged & corpus synced |
| **S10 Continuous** | `schedule install`: incremental watermarks + intervention posterior evaluation + confidence decay. | Confirms weekly/nightly schedule. | First scheduled tick passes |

---

## 4. Source Acquisition, WAL-Safe Snapshots & Evidence Identity

### Cross-OS & WSL2 Snapshot Safety
- **Native-OS SQLite Online Backup**: Never copy a live `.sqlite` file sequentially while committed turns sit in `-wal`. On local OS stores, use `sqlite3.Connection.backup()` over a read-only connection, then verify `PRAGMA quick_check`. When running in WSL2 against Windows NTFS stores (`%USERPROFILE%\.codex\`, `%APPDATA%\Cursor\`, `%USERPROFILE%\.t3\`), invoke `windows_helper.py` via Windows Python (or safe immutable fallback check) to produce a closed single-file snapshot on Windows temp before moving it to WSL `ext4` (`?mode=ro&immutable=1`).
- **Honest Support Matrix + `aitopsy-adapter-author` Skill**: Detection probes all 20+ known stores (`Codex` JSONL+SQLite, `Claude Code`, `Claude Desktop Cowork`, `Cursor` `state.vscdb`+`conversation-search.db`, `Windsurf`, `Cline/Roo/Kilo`, `OpenCode`, `Antigravity` `brain`+`.pb`/`.db`, `T3 Code`, `Grok Build`, `Aider`, `Zed`, `Continue`, `Ollama/OpenWebUI`, plus 5 official web export ZIP formats). Only schema fingerprints with passing golden fixtures decode automatically; unknown versions enter `DETECTED_UNSUPPORTED` with a diagnostic fingerprint so the bundled `aitopsy-adapter-author` skill lets an agent add and conformance-test a new parser cleanly.
- **Optional `cass` & `cm` Acceleration**: When `cass` is installed, `aitopsy` can invoke `cass` against an isolated sanitized staging directory for sub-50ms Tantivy lexical queries without mutating the user's live `cass` database or trusting ranked search hits as the coverage denominator. Verified procedural rules export optionally to `cm` (`cass_memory_system`).

### Three-Tier Identity & Transport-First Authorship
1. **`Occurrence`**: Exact observation in a snapshot (`JSON pointer`, `SQLite table/row/part`, `byte range`, or `ZIP member`) backed by content-addressed raw bytes.
2. **`Event`**: Logical message revision merging duplicate wrapper occurrences (e.g., T3 Code `orchestration_events` wrapping a child Claude Code or Codex session, joined via provider session ID or a trusted wrapper link). Copies merge only when proven equivalent. Author class, visibility, case-sensitive text and typed tool status must match. Conversation-level duplicates also need proof and never use a similarity threshold. An identical sequence is `EXCLUDED_DUPLICATE_LINEAGE`, a strict prefix re-snapshot is `EXCLUDED_DUPLICATE_PREFIX`, and a fork keeps its own turns while its copied prefix is recorded once.
3. **`Episode`**: Goal-bounded interaction span within a conversation branch (`intent -> resolution | abandonment`), forming the unit of behavioral analysis.
- **Authorship Tagging**: Determined from transport envelopes *before* text parsing (`human_typed`, `human_pasted`, `harness_injected`, `assistant`, `tool_call`, `tool_result`, `peer_agent`), plus a cross-session block-hash backstop. A `"user"`-role block appearing verbatim across `>= 5` sessions, such as a `<system-reminder>`, a `CLAUDE.md` echo or a previously promoted `aitopsy` rule, is retagged `harness_injected` when it ever appeared inside a mixed message or with an automation signal, so the engine never confirms its own output. A block that only ever appeared on its own stays `human_pasted`. Multi-agent council/brainstorm threads tag `peer_agent` so speculative ideas are never mined as user preferences.

---

## 5. SQLite Blackboard, Anti-Lazy Map/Fold/Compile & `I1–I18` Verification

### Core Blackboard Tables (`~/.local/state/aitopsy/blackboard.sqlite`, WAL Single-Writer)
- **Inventory & Evidence**: `schema_version`, `source`, `snapshot`, `watermark`, `native_chat`, `occurrence`, `event`, `event_occurrence`, `episode`, `episode_view`, `view_event`, `span_ref`.
- **Execution & Coverage Proof**: `run`, `run_source`, `expected_chat`, `segment` (`[0,50), [50,100), ...`), `coverage_ledger` (terminal states: `MAPPED_SIGNAL`, `MAPPED_NO_SIGNAL`, `EXCLUDED_DUPLICATE_LINEAGE`, `EXCLUDED_DUPLICATE_PREFIX`, `EXCLUDED_USER`, `EXCLUDED_PRIVATE_DEFERRED`, `EXCLUDED_EMPTY`, `UNPARSEABLE`, `QUARANTINED`), `job` (fenced leases `lease_until` + monotonic `fence`), `receipt`, `disposition`, `llm_calls`, `false_neg_audit`.
- **Synthesis & Closed Loop**: `candidate_board`, `project_scratchpad` (append-only ops), `artifact`, `artifact_claim`, `routing_outbox` (`delivery_key` idempotent outbox), `findings`, `proposals`, `change_journal`, `interventions`, `intervention_evals`, `metrics_daily`.

### Anti-Laziness Map Contract (`map.v1`) & Deterministic Submit Validators
- **Adaptive Pack Sizing**: Standard Map packs contain **at most `4` short units (`<= 24K–64K` tokens depending on Tier `A/B/C`)**; single marathon sessions run segmented (`50`-turn units) plus a whole-session pass when a verified `200K–1M` `long_context_slot` is available. Data blocks use randomized `<<<DATA nonce=...>>>` delimiters against prompt injection, with rules restated after the data block.
- **Eight Deterministic Submit Checks** (rejected before DB commit on failure):
  1. **Manifest Bijection (`I2`)**: `dispositions[].unit` must match leased unit IDs `1:1`.
  2. **Seeded `tail_receipt` Proof**: Model must echo the exact first 8 words of a CLI-selected random turn in the final third of each unit (proving attention reached the end of every chat).
  3. **Substring Anchor Match (`I3`)**: `quote` (usually `8–20` words) must whitespace-match inside one visible part of the cited turn. A complete short typed instruction, correction or self-report may be quoted whole. One whole visible sentence of `21–40` words (at most 420 characters) is accepted when the claim repeats it exactly and a shorter excerpt would drop its qualification. This exception never covers questions, drafts, commands, code, tool output or personal details.
  4. **Specificity Linter**: `claim` (`<= 40` words) must contain at least one literal identifier/command/flag/path/error from the cited span and zero banned filler phrases (*"best practices"*, *"ensure proper"*, *"robust solution"*).
  5. **`NO_SIGNAL` Gist Check**: Even skipped units must name `>= 2` top-IDF domain terms present in that unit.
  6. **Positional-Third Lazy-Tail Detector**: Compares extracted candidate density in the final third vs. Stage-0's deterministic signal prior (commands, errors, diffs, negations); tail collapse automatically re-queues the tail alone at the head of a fresh prompt.
  7. **Mandatory Episode Coverage**: `episodes[]` must cover `>= 80%` of human turns in every unit.
  8. **5% Stratified False-Negative Audit (`I5`)**: Stratified sample of `MAPPED_NO_SIGNAL` units re-audited by a higher-tier/peer model assuming signal was missed; strata exceeding a `10%` upper miss bound automatically re-queue one tier higher.

### Reduce & Raw Pullback Pipeline (`R0` → `R6`)
- **`R0` Load** (deterministic) -> **`R1` Project Fold** (sequential per project over candidate tuples -> `ADD_DECISION`, `SUPERSEDE(old->new)`, `OPEN_MYSTERY`, `RESOLVE_MYSTERY`, ensuring acyclic supersession `I8`) -> **`R2` Hybrid Cluster** (anchor overlap + local/configured embeddings + cross-encoder rerank `@512` where available, **preserving high-severity singleton corrections/recoveries**) -> **`R3` Raw `SpanRef` Pullback Compile** (pulls verbatim raw source spans + `R1` head-only status so superseded `v1` hacks are excluded; enforces `>= 80%` code-line traceability to pulled spans `I4`) -> **`R4` Cross-Model/Adversarial Verify** (`shfmt`/lint, secret rescan `I7`, sandbox replay) -> **`R5` Cloud-First/Private Outbox Delivery (`I6`)** -> **`R6` Contrastive Utilization Forensics**.

---

## 6. Pluggable Inference, Embedding & BYO-RAG (`KnowledgeSink`) ABIs

All five extension seams expose typed Python `Protocol`s and `importlib.metadata` entry points (`aitopsy.{sources,inference,embedders,rerankers,sinks}.v1`) so metadata listing never imports unconfigured plugins:

- **`InferenceBackend` & Two-Tier Slot Scheduler**: Supports OpenAI-compatible local/cluster servers (with `standard_slots` vs `long_context_slots` semaphores, `1024`-aligned static prefix caching, and SSE `TTFT` co-tenancy auto-throttling), cloud APIs, and `aitopsy work claim/submit` CLI subscription workers.
- **`EmbedderBackend` & `Reranker`**: Supports local OpenAI-compatible / `llama-server` / Ollama / `sentence-transformers` (`Qwen3-Embedding-4B` + `Qwen3-Reranker-4B` with embedding-fingerprint collection partitioning and parity probe) alongside `Voyage` and `OpenAI` cloud embeddings.
- **`KnowledgeSink` (BYO-RAG)**:
  - **In-tree**: `MarkdownVaultSink` (zero-dep Obsidian/Markdown default with user-edit conflict protection), `JsonlBundleSink`, `SQLiteSink`, `RAGFlowSink` (async ingestion status reconciliation), `LlamaIndexSink`, `QdrantSink`, `PgVectorSink`, `LanceDBSink`.
  - **Out-of-tree**: `ExternalExecSink` (stdin JSONL `DeliveryEnvelope` -> stdout JSONL `DeliveryReceipt`) and `ExternalHttpSink`, enabling private or custom enterprise/personal RAG engines to connect with **zero code or configuration markers in this repository**.

---

## 7. Pillar 4: Personal AI Utilization Pattern-Recognition & Closed-Loop QoL Engine

Pillar 4 operates across three tiers (**T0** zero-LLM SQL/AST telemetry on every ingest; **T1** episode/correction labels piggybacked on Map; **T2** long-context contrastive forensic passes comparing the user's worst friction episodes against their own top-decile wins in the same `task_class`) with a minimum-support floor (`>= 5` episodes across `>= 3` sessions and `>= 2` days, with Wilson confidence intervals).

### 16 Concrete Detectors → 10 Actuators (`A1`–`A10`)
- **`D1` Permission Friction** (`>= 95%` approval over `>= 20` prompts for a read-only command family) $\rightarrow$ **`A1`** Harness permission allowlist patch.
- **`D2` Manual Prompt Macro** (`>= 5` recurring human prompts across sessions) $\rightarrow$ **`A3/A4`** Parameterized slash command or `SKILL.md`.
- **`D3` Exploration Tax** (`rediscovery_set`: same files read in first 10 tool calls across `>= 30%` of a project's sessions) $\rightarrow$ **`A8`** Repo architecture/memory map (`.serena/memories` / `AGENTS.md`).
- **`D4` Context Starvation** (low `first_prompt_specificity` correlated with `MISREAD_INTENT` / `WRONG_ENV_ASSUMPTION`) $\rightarrow$ **`A4/A10`** Task-class prompt template or active Habit Card (max 2 active).
- **`D5` Context Bloat & Compaction Tax** (correction inflection past empirical `context_knee` + high `injected_share`) $\rightarrow$ **`A2/A7`** Prune/relocate dead rules (`D13`) + session-split nudge hook.
- **`D6/D7` Planning Mismatch** (premature edits in classes where user's planned runs win, or ceremony with zero outcome gain) $\rightarrow$ **`A9`** Per-class plan-first workflow gate (or gate removal).
- **`D8/D9` Model & Effort Misrouting** (`routing_matrix`: frontier model burned on `trivial_qa`, or low-effort/small model suffering `FALSE_DONE` / 4+ repair loops on `refactor`/`bugfix`) $\rightarrow$ **`A6`** Empirical per-class routing/effort defaults.
- **`D10/D11` False-Done & Tool-Failure Loops** (success claimed with `verification_gap`, or recurring `err_sig`) $\rightarrow$ **`A3/A5`** Stop-time verification hook + verbatim recovery skill.
- **`D12` Covered-But-Violated Escalation Ladder** (`>= 3` confirmed post-rule violations across `>= 2` sessions): escalates `prose rule -> emphasized rule -> checklist skill -> advisory post-hook -> blocking pre-hook` (compiling to hooks only when a deterministic command/path/diff predicate exists; auto-de-escalating if user overrides `> 20%` of blocks).
- **`D14/D15/D16` Abandonment Clusters, Cross-Harness Handoff Tax & Friction-Matched Unused Features** (`F3` abandonment root causes; `D16` surfaces an unused harness feature *only* when paired with a live friction detector it solves).

**Tier-0 + Tier-1 fusion.** Workspace `AGENTS.md`/`CLAUDE.md` bullets that forbid a literal command (and stored `rule` artifacts) become deterministic `RulePredicate`s with intent-hashed ids, so `D12`/`D13` fire on real rules. Actionable Map candidates (`rule`, `preference`, `hook`, `skill`, `workflow`, `config_patch`) and episode annotations (typed corrections, abandonment) become `source = tier1` friction events ranked alongside Tier-0 detections. Proposal ids hash the project scope, so identical patterns in unrelated repos never collide. Corrections are only counted on typed human turns that follow agent activity, reading the typed head of the message (pasted logs and tracebacks are ignored).

### Closed-Loop Intervention Evaluation & Retirement
Every applied proposal logs an `interventions` row (`opportunity_signature`, target metric, guardrail metric, baseline posterior, regime versions, and revert bundle). Subsequent scheduled runs evaluate `Opportunity × Exposure × Friction` via a beta-binomial posterior differenced against untreated task classes (plus opt-in 20% session-hash holdout / weekly switchback experiments):
- `EFFECTIVE` ($P(\text{gain}) \ge 0.80$, guardrail intact) $\rightarrow$ promote confidence (`candidate -> established -> proven`).
- `HARMFUL` (guardrail breach or $P(\text{worse}) \ge 0.80$) $\rightarrow$ immediate 1-command revert proposal (`4×` negative weight).
- Unused artifacts decay with a `90-day` half-life and archive automatically (retaining `SpanRef` provenance) whenever a harness's context-token budget is exceeded.

---

## 8. Phased Milestone Roadmap (`M0` – `M5`) & Release Gates

| Milestone | Scope (Vertical Slice) | Hard Definition-of-Done Gate |
|---|---|---|
| **M0 — Walking Skeleton & Frozen Contracts** | Zero-dep package, `AGENTS.md`/`CLAUDE.md`, CLI skeleton (`next`, `probe`, `doctor`, `import-export`, `report --tier0`, `verify`), Blackboard SQL `001`–`004`, frozen `ChatManifest` / `SpanRef` / `DispositionReceipt` / `DeliveryKey` schemas, 3 verified adapters (`Claude Code`, `Codex` JSONL+SQLite, `ChatGPT Export`), `JsonlBundleSink` + `MarkdownVaultSink`. | Fresh temp-home agent onboarding reaches `S4` Tier-0 report in `<60s` with `0` LLM calls; deterministic mock-LLM run resolves published claims byte-for-byte via `aitopsy show <span_ref>` with `UNACCOUNTED == 0`. |
| **M1 — Multi-OS Snapshot & Lineage Engine** | Cross-OS + Windows/WSL2 native SQLite snapshot helper, incremental watermarks, transport-first authorship + 5-session block-hash anti-echo, 3-identity wrapper/fork dedup (`T3`, `Cursor`, `OpenCode`, `Antigravity`, `Grok Build`, `Kilo/Cline`, `Claude/Grok Exports`), optional `cass` staging bridge. | Concurrent Windows WAL writer test loses `0` committed turns across WSL2 snapshot; T3-wrapped child turn counts once; quoted `<system-reminder>` stays human-authored; unknown schemas land in `DETECTED_UNSUPPORTED`. |
| **M2 — Accountable Map/Fold & Two-Tier Scheduler** | `bench --canary`, two-tier (`standard` + `long_context`) async OpenAI-compat/cloud/work-pull scheduler, `map.v1` + 8 deterministic submit validators (`tail_receipt`, specificity lint, lazy-tail reslicer), `R1` sequential Project Fold, 5% stratified false-negative audit. | Marathon fixture with needles planted in final 10% passes with `UNACCOUNTED == 0`; injected missing receipts, lazy tails, fabricated quotes, and mid-run `SIGKILL` recover cleanly without duplicate work. |
| **M3 — Cloud/Private Airlock & BYO-RAG Sinks** | Pre-egress `${API_KEY}` parameterizer + private-lane router, embedding/reranker drivers (`@512` offline rerank + parity check), `SQLiteSink`, `RAGFlowSink`, `LlamaIndexSink`, `Qdrant`/`PgVector`/`LanceDB` extras, `ExternalExecSink`/`ExternalHttpSink` ABI, transactional outbox resync. | `0` synthetic private canary bytes appear on captured cloud LLM or embedder wire traffic; simulated crash between remote sink write and local ACK converges to `1` logical document on `aitopsy sync --retry`. |
| **M4 — Skills, Workflows, Hooks & Closed-Loop Pillar 4** | `R3` raw `SpanRef` pullback compiler (`<= 20%` synthesized code cap), `D1`–`D16` detectors, `F1`–`F5` contrastive forensic passes, static HTML+JSON utilization report, `A1`–`A10` harness actuators + optional `cm` bridge, journaled `apply`/`revert`, `Inspect AI` sandbox replay, posterior loop evaluator + decay. | Seeded recurring workflow compiles into a passing portable `SKILL.md`; seeded `COVERED_BUT_VIOLATED` rule compiles into a hook passing positive/negative sandbox replay; mid-apply crash rolls back cleanly; post-apply user edit triggers 3-way conflict protection. |
| **M5 — Cross-Platform Qualification & Public v0.1** | Clean-clone onboarding matrix across Linux, macOS, Windows, and WSL2; `aitopsy-adapter-author` skill conformance kit; wheel/sdist OSS hygiene scanner (denylist + entropy/token/path/IP check on built artifacts); performance & cost benchmark receipts. | All CI matrices green; wheel and sdist pass zero-leak hygiene scan; reproducible end-to-end dogfood benchmark receipt published. |
