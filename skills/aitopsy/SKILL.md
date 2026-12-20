---
name: aitopsy
description: Use aitopsy to recall prior coding sessions, verify test/build claims against real exit codes, query multi-harness transcript telemetry, and safely sync mirrors across machines without leaking private or client data.
---

# Aitopsy Agent Skill

Use `aitopsy` as your read-only flight recorder and cross-session memory across Claude Code,
Codex, Cursor, OpenCode, T3 Code, Antigravity, Gemini CLI, Grok Build, VS Code Chat, Aider,
and web exports.

## Privacy & Lane Rules (Non-Negotiable)

1. **Respect `open/` vs `hidden/`:** Never read `hidden/` or `private/` transcripts into a
   cloud-hosted model session, and never copy content from `hidden/` into `open/`, git
   commits, PRs, or external tools.
2. **Never point `aitopsy transcripts-mcp` at `hidden/`:** `transcripts-mcp` is strictly
   `open/`-only. Private-lane remote queries require an explicit `aitopsy server --lane private`
   on loopback or an exact-origin `[sync].private_endpoint`.
3. **Never print secrets or restricted paths:** Rely on `aitopsy` reason codes (`--explain`)
   rather than echoing excluded paths or raw credentials.
4. **Never mutate user files without explicit consent:** `aitopsy apply` is preview-only
   unless `--commit` is explicitly requested by the user.

## Core Workflows

### 1. Check Status & Setup
```bash
aitopsy status --json               # sub-second manifest + privacy check (--scan to probe live stores)
```
Shows `open/` vs `hidden/` mirror counts, active config origin, privacy warnings, sync backend,
and whether this skill is installed. For a brand-new machine (`aitopsy init` asks whether to
capture fast `prose`-only transcripts or `full` command/tool execution traces, and writes starter
`config.toml` and `hide.txt` without overwriting existing rules):
```bash
aitopsy init                        # interactive: choose prose (fast) or full traces
aitopsy transcripts --out ~/aitopsy-transcripts --explain --json
aitopsy transcripts --out ~/aitopsy-transcripts --detail full --json  # opt in to full tool I/O
```

### 2. Query & Audit Prior Conversations (CLI or MCP)
From the CLI (zero MCP setup needed, instant FTS5 over `telemetry.sqlite`):
```bash
aitopsy find "timeout" --out ~/aitopsy-transcripts --json
aitopsy find --errors --harness codex --out ~/aitopsy-transcripts --json
aitopsy find --summary --out ~/aitopsy-transcripts --json
aitopsy find --days --out ~/aitopsy-transcripts --json
aitopsy audit-mirror --out ~/aitopsy-transcripts --html ~/aitopsy-audit.html --json
```
When `aitopsy` MCP tools are available (`transcripts-mcp` or `aitopsy server` `/mcp`), prefer
them over grepping raw `~/.claude` or `~/.codex` files:

- `list_days(machine?, limit?)` — see recent active days across machines.
- `search_transcripts(query?, project?, harness?, machine?, date_from?, date_to?)` — locate
  relevant conversations and line-numbered snippets.
- `read_transcript(path, start_line?, num_lines?)` — inspect exact turns with line numbers.
- `query_events(query?, event_role?, invocation_kind?, tool_name?, skill_name?, mcp_server?, is_error?, date_from?, date_to?)` —
  slice reasoning traces, tool calls, failed commands (`is_error=true`), skills, MCP tools,
  and models.
- `summarize_telemetry(date_from?, date_to?, project?, harness?, machine?)` — get token,
  tool-error, skill, and daily activity rollups.
- `recall_transcripts(query, project?, project_only?, limit?, exclude_conv_ids?, exclude_session_ids?, explain?)` —
  fast ranked BM25 episodic recall with aggressive abstention and bounded snippets.

### 3. Verify Claims & Recall Real Lessons (Forensic Board)
Before repeating a fix or claiming tests pass, check verified fail -> change -> pass history:
```bash
# Find verified recoveries vs unresolved failures for the current workspace
aitopsy lessons "timeout" --workspace . --json
aitopsy lessons --workspace . --status unresolved --json

# Search distilled evidence-cited notes (read-only)
aitopsy search "migration" --workspace . --json

# Spot repeated friction and unverified passes (Tier-0, $0, zero LLM calls)
aitopsy report --tier0 --json
```

### 4. Multi-Machine Sync (`open` / `private` / S3 / Azure)
```bash
# Refresh local mirror (incremental per-chat cache when warm)
aitopsy transcripts --out ~/aitopsy-transcripts --json

# Wire zero-daemon Stop + automagic recall hooks into Claude, Codex, Antigravity, Cursor & Grok Build
aitopsy hook install --target all --out ~/aitopsy-transcripts --recall --json
aitopsy hook install --target all --out ~/aitopsy-transcripts --recall --commit --json
aitopsy hook status --json

# Fast direct-FTS5 episodic recall (local mirror or remote aitopsy server)
aitopsy recall "timeout in sync worker" --out ~/aitopsy-transcripts --explain --json

# Incremental upsert/withdraw change feed for external RAG consumers
aitopsy changes --out ~/aitopsy-transcripts --commit --json

# Push to central aitopsy server, S3, or Azure Blob (use --withdraw only to erase a removed machine)
aitopsy push --root ~/aitopsy-transcripts --lane open --json

# Pull other machines into a dedicated cache (never into your live mirror)
aitopsy pull --out ~/aitopsy-cache --lane open --json
```

## Quick Privacy Controls for Users

- **Hide one conversation:** Type `/private` anywhere in a user turn.
- **Hide a whole project/repo:** Create an empty `.aitopsy-private` file in the project root.
- **Hide a specific harness:** Add `private_sources = ["opencode"]` under `[transcripts]` in `config.toml`, or `harness: opencode` in `hide.txt`.
- **Tweak secret scrubbing (on by default):** Set `[transcripts] scrub_hidden = false` to preserve raw credentials/tokens in local-only `hidden/` transcripts while `open/` stays scrubbed, or skip specific rule IDs via `[privacy] disabled_rules = [...]` (editable rule table in `src/aitopsy/policy/secret_patterns.py`).
- **Hide by pattern or local model:** Add project globs or `model: ollama/*` lines to
  `~/aitopsy-transcripts/hide.txt`.
- **Audit why chats landed where they did:** Run `aitopsy transcripts --out ~/aitopsy-transcripts --explain --json`.
