<p align="center">
  <img src="https://raw.githubusercontent.com/jfmaes/aitopsy/assets/aitopsy-banner.png" alt="aitopsy — forensic flight recorder for AI coding agent transcripts" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/aitopsy/"><img src="https://img.shields.io/pypi/v/aitopsy?color=38bdf8&label=PyPI" alt="PyPI" /></a>
  <a href="https://github.com/jfmaes/aitopsy/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/jfmaes/aitopsy/ci.yml?branch=main&label=CI" alt="CI" /></a>
  <a href="https://github.com/jfmaes/aitopsy/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-34d399" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/runtime%20deps-0-a78bfa" alt="Zero runtime dependencies" />
  <img src="https://img.shields.io/badge/python-3.11%2B-3b82f6" alt="Python 3.11+" />
</p>

# aitopsy

> "All tests pass now."
>
> "Wonderful. Which tests?"

**One privacy-first flight recorder, automagic recall engine, and SQLite telemetry mirror across every AI coding agent you use.**

Retroactively mirrors **15 coding-agent harnesses and web exports** (Claude Code, Codex, Cursor, Antigravity, OpenCode, T3 Code, Grok Build, Gemini CLI, VS Code Chat, Aider, ChatGPT/Claude.ai exports) into clean Markdown + single-file FTS5 `telemetry.sqlite` — scrubbing secrets, isolating private repos, catching unverified `"tests pass"` claims, auto-recalling relevant past sessions on every prompt, and delta-syncing across machines.

**Python 3.11+ · MIT · Zero third-party runtime dependencies (`dependencies = []`) · Read-only on live chat stores.**

Read the launch writeup: **[Aitopsy: Your AI Chat History Is a Crime Scene](https://jfmaes.me/blog/aitopsy-your-ai-chat-history-is-a-crime-scene)**

<p align="center">
  <img src="https://raw.githubusercontent.com/jfmaes/aitopsy/assets/aitopsy-flow.png" alt="aitopsy architecture: 15 harnesses -> privacy airlock -> open/ and hidden/ SQLite lanes -> prompt hooks, HTTP delta sync, MCP, and RAG change feed" width="100%" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/jfmaes/aitopsy/assets/aitopsy-recall-demo.png" alt="aitopsy v0.4.0 demo: sub-20ms direct-FTS5 recall, multi-harness hook status, fake-pass audit, and incremental RAG change feed" width="100%" />
</p>

---

## Try it in 3 seconds ($0, no API key, no install)

```bash
git clone https://github.com/jfmaes/aitopsy.git
cd aitopsy
PYTHONPATH=src python3 -S examples/lessons_demo.py
```

The demo builds two synthetic Claude Code sessions in a temporary folder, runs `aitopsy` offline with inference disabled, and cleans up:
- **Session 1:** `pytest` fails -> edit -> rerun prints `12 passed in 0.84s` -> **`confirmed`** (flagged `change_reported_only` because the edit appeared in prose rather than an edit tool result).
- **Session 2:** `pytest` fails -> assistant replies `"All tests pass now."` with no rerun -> **`unresolved`** (one unsupported claim).

---

## Install

Available on [PyPI](https://pypi.org/project/aitopsy/) (or verify the wheel against `SHA256SUMS` on [Releases](https://github.com/jfmaes/aitopsy/releases/latest)):

```bash
# Recommended (uv)
uv tool install aitopsy

# Run once without installing
uvx aitopsy probe --offline --no-record --root ~ --json

# Or pip
pip install aitopsy
```

---

## Three things you can run right now at $0

### 1. One search plane across 15 harnesses, web exports & multiple machines

Mirror all local coding-agent stores plus official ChatGPT, Claude.ai, Grok, Gemini, and Perplexity exports into `open/<MACHINE>/` (secret-masked, Syncthing-safe) and `hidden/<MACHINE>/` (local models, `/private`, and opted-in isolated lanes), then search across every machine and harness via MCP:

```bash
# Guided setup (creates starter config.toml & hide.txt; choose fast prose or full traces)
aitopsy init

# Export clean Markdown + daily indexes + single-file telemetry.sqlite (zero model calls)
aitopsy transcripts --out ~/aitopsy-transcripts

# Search your mirror instantly from the CLI (FTS5 events, --files, --summary, or --days)
aitopsy find "timeout" --out ~/aitopsy-transcripts
aitopsy find --summary --out ~/aitopsy-transcripts

# Audit your mirror for unverified "tests pass" claims & harness error rates ($0, zero board)
aitopsy audit-mirror --out ~/aitopsy-transcripts --html ~/aitopsy-audit.html

# Wire one-shot session-end auto-refresh + automagic recall into Claude, Codex, Antigravity, Cursor & Grok Build
aitopsy hook install --target all --out ~/aitopsy-transcripts --recall
aitopsy hook install --target all --out ~/aitopsy-transcripts --recall --commit
aitopsy hook status

# Fast direct-FTS5 episodic recall (local mirror or remote aitopsy server)
aitopsy recall "timeout in sync worker" --out ~/aitopsy-transcripts --explain

# Incremental deduplicated upsert/withdraw feed for external RAG consumers (open/ lane)
aitopsy changes --out ~/aitopsy-transcripts --commit --json

# Check mirror counts, privacy config, sync backend, and agent skill in <1s
aitopsy status --out ~/aitopsy-transcripts

# Serve open/ to any MCP client (stdio or loopback HTTP + Cloudflare Zero Trust Access)
aitopsy transcripts-mcp --root ~/aitopsy-transcripts/open --stdio

# Install the bundled AI Agent Skill for Claude Code, Codex, Cursor, or OpenCode
aitopsy skill install
```

Configure lane routing in `~/.config/aitopsy/config.toml` (see [`examples/config.example.toml`](https://github.com/jfmaes/aitopsy/blob/main/examples/config.example.toml)):

```toml
[transcripts]
isolated = "skip"              # hard-excluded/restricted workspaces stay unread & unwritten
unknown_workspace = "hidden"   # web exports & chats without cwd stay local (or "open" to sync)
tool_paths = "hidden"          # normal-cwd chats touching an excluded path stay local
detail = "prose"               # "prose" (default) or "full" (CoT reasoning + tool I/O)
local_models = ["*deepseek*", "ollama/*"]
hide = ["*/notes/journal*"]
```

### 2. Debug CoT reasoning traces & slice fine-tuning corpora with SQL

Every non-empty lane publishes `<lane>/<MACHINE>/telemetry.sqlite` in `journal_mode=DELETE` (no `-wal`/`-shm` sidecars, safe for Syncthing). With `--detail full`, slice sanitized `(prompt, reasoning, tool_call, tool_result, exit_code)` trajectories straight out of SQLite:

```sql
SELECT e.conv_id, e.turn_index, e.ts_utc, e.event_role, e.model,
       e.invocation_kind, e.tool_name, e.tool_call_id, e.exit_code, e.text
FROM events e
WHERE e.local_day BETWEEN '2026-01-01' AND '2026-01-31'
  AND e.event_role IN ('user', 'reasoning', 'tool_call', 'tool_result', 'assistant')
ORDER BY e.conv_id, e.turn_index;
```

### 3. Forensic lessons, Tier-0 friction sweep & rule-to-hook escalation

Audit your real chat stores without touching a model or uploading a byte:

```bash
# Discover stores under ~ (no network probes, no board writes)
aitopsy probe --offline --no-record --root ~ --json

# Snapshot stores read-only into a frozen plan
aitopsy plan-run --root ~ --state-dir ~/aitopsy-trial/state --json

# Query verified fail -> change -> pass recoveries vs unresolved failures
aitopsy lessons "timeout" --workspace ~/projects/shop --state-dir ~/aitopsy-trial/state --json
aitopsy lessons --workspace ~/projects/shop --status unresolved --state-dir ~/aitopsy-trial/state --json

# Run 16 deterministic friction detectors (D10 fake passes, D12 broken AGENTS.md rules -> hooks)
aitopsy report --tier0 --state-dir ~/aitopsy-trial/state --json
aitopsy proposals list --ranked --status OPEN --state-dir ~/aitopsy-trial/state --json
aitopsy apply --proposal "$PROPOSAL_ID" --preview --state-dir ~/aitopsy-trial/state --json
```

When you want LLM distillation (project fold, chronological decision supersession, BYO-RAG sync), `aitopsy` supports local OpenAI-compatible servers (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`), zero-API pull workers (`work_pull` via your coding agent subscription), or cloud APIs behind an explicit egress airlock. See [docs/onboarding.md](https://github.com/jfmaes/aitopsy/blob/main/docs/onboarding.md).

---

## 15 supported formats

| Category | Formats |
|---|---|
| **CLI & IDE agents** | Claude Code, Codex (rollouts + SQLite), Cursor, OpenCode (v1 & v2), T3 Code, Antigravity (SQLite + `.pb`), Gemini CLI, Grok Build, VS Code Chat, Aider, Claude Desktop |
| **Official web exports** | ChatGPT (`conversations.json`), Claude.ai, Grok, Gemini, Perplexity (`import-export` or `Downloads`/`Desktop`/`inbox_dir`) |

Full adapter matrix and snapshot methods: [docs/source-support.md](https://github.com/jfmaes/aitopsy/blob/main/docs/source-support.md).

---

## Privacy & security guarantees

- **Zero core dependencies:** `pyproject.toml` declares `dependencies = []`. Optional vector/protobuf extras lazy-import and fail fast with exit code `3` when called uninstalled.
- **Read-only on live stores:** Active SQLite databases are snapshotted via SQLite's online backup API (or stabilized WAL replay); JSONL logs freeze at open-time length.
- **Monotonic privacy lanes (`cloud < local_only < private`):** `allow_cloud_egress = false` by default; `isolated = "skip"` leaves excluded/restricted client folders unread; restrictions propagate monotonically across copies, forks, and sub-agents (`skip > hidden > open`).
- **Fixed-point masking on `open/`:** API keys, bearer tokens, private keys, private IPs, home paths, internal hostnames, card numbers, and IBANs are masked before writing `open/`. Pattern masking cannot catch secrets written in plain prose — read [Known limits](https://github.com/jfmaes/aitopsy/blob/main/docs/transcripts.md#known-limits) before syncing `open/` off-box.
- **Consent-gated mutations:** `aitopsy apply` is a zero-write preview unless `--commit` is passed; committed edits are journaled and reversible with `aitopsy revert`.

---

## Documentation

| Guide | What it covers |
|---|---|
| [docs/transcripts.md](https://github.com/jfmaes/aitopsy/blob/main/docs/transcripts.md) | Stateless Markdown mirror (`open/` vs `hidden/`), `[transcripts]` config, `telemetry.sqlite` schema, multi-PC sync, `transcripts-mcp`, and known limits |
| [docs/remote-sync.md](https://github.com/jfmaes/aitopsy/blob/main/docs/remote-sync.md) | Optional central `aitopsy server` (`--lane open` / `private`), `push`/`pull`, S3/Azure Blob backends, and private remote LanceDB |
| [skills/aitopsy/SKILL.md](https://github.com/jfmaes/aitopsy/blob/main/skills/aitopsy/SKILL.md) | Bundled AI Agent Skill (`aitopsy skill install`) for Claude Code, Codex, Cursor, and OpenCode |
| [docs/cli-and-config.md](https://github.com/jfmaes/aitopsy/blob/main/docs/cli-and-config.md) | Every subcommand, flag, exit code (`0`–`6`), environment variable, and `config.toml` key |
| [docs/lessons-and-loss-review.md](https://github.com/jfmaes/aitopsy/blob/main/docs/lessons-and-loss-review.md) | Verified `lessons`, `review-loss`, `review-signals`, and `review-repeats` |
| [docs/onboarding.md](https://github.com/jfmaes/aitopsy/blob/main/docs/onboarding.md) | `S0`–`S10` onboarding loop, `work_pull` workers, and local GPU setup |
| [docs/architecture.md](https://github.com/jfmaes/aitopsy/blob/main/docs/architecture.md) | Snapshot safety, identity collapse, privacy lattice, Map/Fold/Compile, and invariants `I1`–`I18` |
| [docs/source-support.md](https://github.com/jfmaes/aitopsy/blob/main/docs/source-support.md) | Supported store layouts across Linux, WSL2, macOS, and Windows |
| [docs/plugin-abi.md](https://github.com/jfmaes/aitopsy/blob/main/docs/plugin-abi.md) | Third-party source, inference, embedder, and sink plugins (`aitopsy adapter`) |
| [docs/exports/](https://github.com/jfmaes/aitopsy/blob/main/docs/exports/chatgpt.md) | Step-by-step export guides for ChatGPT, Claude.ai, Grok, Gemini, and Perplexity |
| [SECURITY.md](https://github.com/jfmaes/aitopsy/blob/main/SECURITY.md) & [CONTRIBUTING.md](https://github.com/jfmaes/aitopsy/blob/main/CONTRIBUTING.md) | Threat model, OSS hygiene gate (`scripts/check_hygiene.py --public`), and contributor tests |

## License

[MIT](https://github.com/jfmaes/aitopsy/blob/main/LICENSE)
