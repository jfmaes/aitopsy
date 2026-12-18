# ADR-0001: Deterministic Kernel Boundaries, Ecosystem Interop, and BYO-RAG Plugin Architecture

- **Status:** Accepted (6-Eyes Architecture Review: Claude Mythos 5.2, GPT-6.2 Astra, Gemini 4 Carbon)
- **Date:** 2026-12-10

## Context

Developers accumulate tens of gigabytes of high-value engineering, research, and operational history across heterogeneous AI tools (Claude Code, Codex, Cursor, Windsurf, Cline/Roo/Kilo, OpenCode, Antigravity, Grok, T3 Code, Aider, Zed, and cloud web apps like ChatGPT, Claude.ai, Grok, Gemini, Perplexity). Existing open-source tools solve isolated fragments—lexical session search (`cass`), single-store procedural bullets (`cm` / `cass_memory_system`), single-CLI future hooks (`claude-reflect`), or cloud-locked skill mining (`SpecStory`)—without providing an end-to-end, vendor-neutral, verifiable engine that distills **100%-accounted RAG knowledge, portable cross-harness skills, repeatable workflows/hooks, and personal AI utilization QoL upgrades**.

## Decisions

### 1. Deterministic Zero-Dependency Kernel + LLM as a Pure Cached Function
- The `aitopsy` base package targets Python 3.11+ using **only the standard library** so `git clone` -> `aitopsy probe --json` and `aitopsy report --tier0` succeed in seconds on a fresh macOS, Linux, Windows, or WSL2 machine with zero Docker or pip-compile cliff.
- The CLI owns all state transitions, WAL-safe SQLite snapshots, Blackboard leases, anchor verification, secret parameterization, and file mutations. Every LLM invocation is a pure, stateless, cached function `(input_hash, prompt_version, model_id) -> validated_json` with no tool-execution or direct DB write privileges during Map/Fold/Compile.

### 2. Agent-Driven Onboarding via `aitopsy next --json`
- Rather than building a fragile cross-platform GUI wizard, the user's own coding agent conducts conversational onboarding by looping on `aitopsy next --json` and recording user choices via `aitopsy answer`.
- **Value before configuration**: `S4_TIER0_REPORT` (pure SQL/AST/regex utilization diagnostics + initial config-level QoL proposals) runs *before* asking the user to configure an LLM backend or RAG sink.

### 3. Stateless Parallel Map + Chronological Project Fold + Raw `SpanRef` Pullback
- **Stateless Map**: Map requests (`<= 4` short chats per call, or intact single marathon episodes on verified long-context slots) do **not** read mutable scratchpad state, preserving full concurrency, deterministic caching, and auditability. Each unit emits **both** a `knowledge_verdict` (`SIGNAL | NO_SIGNAL`) and mandatory behavioral `episodes[]` (so abandoned debug spirals still feed Utilization Diagnostics without polluting RAG).
- **Sequential Project Fold (`R1`)**: A chronological per-project pass over lightweight candidate tuples emits append-only ID operations (`ADD_DECISION`, `SUPERSEDE`, `OPEN_MYSTERY`, `RESOLVE_MYSTERY`, `NOOP`) to build `project_scratchpad`.
- **Raw `SpanRef` Pullback (`R3`)**: Skills, hooks, workflows, and knowledge docs are compiled by pulling back **verbatim raw source turns/commands/diffs** referenced by `SpanRef`, eliminating summary-of-summaries degradation.

### 4. Complement Existing OSS Tools (`cass`, `cm`, `Inspect AI`), Never Hard-Lock to Them
- **`cass` (`coding_agent_session_search`)**: Used when present (or optionally bootstrapped) as a fast Rust indexing/lexical search accelerator over sanitized projections, while `aitopsy` maintains native snapshot-safe adapters for SQLite/Protobuf/export stores `cass` omits and computes the coverage denominator directly from frozen native inventories.
- **`cm` (`cass_memory_system`)**: Supported as an optional procedural-playbook & Trauma-Guard bridge for atomic rule lifecycle/decay, while `aitopsy` owns multi-file `SKILL.md` compilation, multi-agent workflow synthesis, BYO-RAG corpus delivery, and Utilization Pattern Recognition.
- **`Inspect AI`**: Used in optional `[eval]` extra for sandboxed counterfactual episode replay and skill trigger precision/recall gating.

### 5. Vendor-Neutral BYO-RAG Boundary & Strict OSS Sanitization
- `aitopsy` never hardcodes a mandatory vector database or proprietary knowledge engine. In-tree sinks cover `MarkdownVaultSink` (zero-dep default), `JsonlBundleSink`, `SQLiteSink`, `RAGFlowSink`, `LlamaIndexSink`, `QdrantSink`, `PgVectorSink`, and `LanceDBSink`.
- Out-of-tree or private RAG platforms connect strictly through `aitopsy.sinks.v1` Python entry points or the JSONL stdin/stdout `ExternalExecSink` / `ExternalHttpSink` ABI—requiring zero references, hostnames, or code inside the public `aitopsy` repository.
