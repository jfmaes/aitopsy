# Conversations as files

`aitopsy transcripts` writes each conversation as one Markdown file you can open, search
and sync yourself. It reads the chat stores directly. It does not open the board, call a
model or contact a service, and it is independent of `plan-run`, `run` and `sync`.

```bash
aitopsy transcripts --out ~/transcripts
aitopsy transcripts --out ~/transcripts --detail full --tz UTC --hide-list ~/hide.txt
aitopsy transcripts --out ~/transcripts --source claude_code --source codex
```

By default it scans all 15 built-in source adapters (`aider`, `antigravity`,
`chatgpt_export`, `claude_code`, `claude_desktop`, `claude_export`, `codex`, `cursor`,
`gemini_cli`, `generic_export`, `grok_build`, `grok_export`, `opencode`, `t3_code`,
`vscode_chat`). Repeat `--source NAME` to mirror only specific harnesses; unknown adapter
names fail before any file is modified, and a subset run replaces this machine's mirror
with only the selected adapters. `--tz UTC` and the default local time zone work on every
platform without extra packages (converting each timestamp with its historical local DST
offset); named IANA zones such as `Europe/Brussels` use the operating system's zoneinfo
database (or `tzdata` on Windows).

## Where a conversation goes

The rule is who has already read it. A conversation answered by a model that runs
elsewhere is **open**. A conversation answered by a model you run yourself, or one you
marked, is **hidden**. A conversation of an isolated workspace is **not written** by
default, kept in `hidden/` with `--isolated hidden` (or `[transcripts]` in `config.toml`),
or exported to `open/` only when you explicitly choose `open`. You can also split
workspace-less chats (`--unknown-workspace` / `unknown_workspace`) and incidental
tool-path touches (`--tool-paths` / `tool_paths`) from hard workspace exclusions.

| Outcome | Where | When |
|---|---|---|
| Not written | nowhere | Its category's policy is `skip` (default for excluded/restricted workspaces, `unknown_workspace`, and `tool_paths`) |
| Hidden | `DIR/hidden/MACHINE/` | Your own model answered it, you typed `/private`, its workspace has a `.aitopsy-private` file (in every `isolated` mode), `[transcripts].hide` or `hide.txt` names it, or its isolation category (`isolated`, `unknown_workspace`, `tool_paths`) is set to `hidden` |
| Open | `DIR/open/MACHINE/` | Everything else (plus any isolation category explicitly set to `open` when no hide rule matches), after secrets and identifiers were masked |

`open/` is the folder meant to be synced (`DIR/open` only) or served to a hosted agent.
`hidden/` is meant to stay on the machine. The command never syncs anything itself.

`hidden/` is a place, not a lock: any program that runs as you on this machine can read
it. Keeping it away from hosted agents means keeping it out of synced folders and out of
the folders those agents are pointed at.

### Isolated workspaces

A conversation is isolated when a workspace it names, at any point, matches
`[sources].exclude` or a restricted term (`[privacy].restricted_terms` and the built-in
floor) or is a worktree or a clone of such a workspace; when its project key matches a
restricted term; or when a tool call in it names an excluded or restricted path. Paths
are compared in every spelling of the same place (`D:\work`, `/mnt/d/work`, relative or
absolute, quoted or not, with or without spaces), and a relative path in a tool call is
resolved against the workspaces of the conversation. Naming a restricted term in conversation does not isolate it. A conversation
that names no workspace cannot be checked and is treated as isolated.

By default (`--isolated skip`) an isolated conversation is not written, and the stores and
session folders the rules cover are never read. With `--isolated hidden` it is kept below
`hidden/`, and the stores are found and read a second time without the exclusions: a
conversation that reads differently with and without them (it is new, or it gained a
message) is isolated too. With `--isolated open`, workspace-less chats (such as web
exports) and excluded/restricted workspaces are read and eligible for `open/` unless
matched by `model:`, `/private`, a `.aitopsy-private` file, or hide rules — use
`--isolated open` only when you intend to export those conversations into `open/` (and
`aitopsy push --lane open` then needs `--allow-isolated-open`).

To keep excluded/restricted client folders unread (`isolated = "skip"`) while still
retaining workspace-less web exports and ordinary sessions whose tool calls touched an
excluded path inside local `hidden/`, configure `[transcripts]` in `config.toml` (or pass
`--unknown-workspace hidden --tool-paths hidden` on the CLI):

```toml
[transcripts]
isolated = "skip"              # hard-excluded/restricted workspaces & folders stay unread/unwritten
unknown_workspace = "hidden"   # web exports & chats with no cwd stay in local hidden/
tool_paths = "hidden"          # normal-cwd chats that touched an excluded path stay in local hidden/
detail = "prose"
local_models = ["*deepseek*", "glm*", "ollama/*"]
hide = ["*/notes/journal*"]
```

When `unknown_workspace` or `tool_paths` is omitted, it inherits the effective `isolated`
mode. A missing workspace is local to that chat. A restricted project key or tool path
still counts when the workspace is missing. Actual restrictions propagate across copies,
forks and parent/subagent families using the strictest policy (`skip > hidden > open`).

To allow missing metadata while retaining restrictions on workspaces and tool paths,
set `isolated = "hidden"`, `unknown_workspace = "open"` and `unknown_model = "open"`.
A missing model can be local. Review this choice before enabling open sync.
Pushing an open category requires `--allow-isolated-open`.

`aitopsy status --json` shows counts by reason in `last_exports`. A `stale` flag
marks the previous counts during a refresh or after an interruption. If
`open_frozen` is true, the export was incomplete. Its open candidates were not
published. `pending_codex_gaps` counts interruptions eligible for review, and
`recovered_codex_gaps` counts approved gaps actually encountered.

Codex thread history can inherit a workspace from a rollout or state index in
the same profile with the exact same thread ID. Only a single, unambiguous
absolute workspace qualifies. The mirror applies the usual privacy checks
before publication, including relative tool paths and project markers.
Conflicting claims leave the workspace unknown. Shared replies, parent threads
and paths in message text never establish a workspace. The
`resolved_history_workspaces` count includes these matches across both lanes.
Codex compressed rollouts (`.jsonl.zst`) use Python 3.14+ or the optional
`aitopsy[zstd]` extra on earlier Python versions. The decoder streams each archive
with a 64 MiB window limit and a 4 GiB limit on expanded bytes. Codex tool results
can occupy up to 32 MiB per JSONL record. Other rows retain the 16 MiB limit.
A missing decoder,
damaged archive or exceeded limit makes the export incomplete.

The result reports these as counts by reason (`not_written`, `hidden`), never as names.

### Hidden

Each of these keeps a conversation in `hidden/`, and the result counts them (`hidden`):

- **A model you run yourself.** List its name under `[transcripts].local_models` in
  `config.toml` or in the hide list as `model: PATTERN` (shell wildcards, case ignored,
  matched against the whole name and against each part of `provider/model`). A
  conversation in which any reply came from a matching model is hidden. Without such
  rules every recorded model counts as running elsewhere.
- **No model on record.** In a store that can use local models, a conversation with a
  reply that names no model is hidden unless its effective isolation mode is `open`.
  Override this fallback with `unknown_model` or `--unknown-model {hidden,open}`.
  A known local model, a private source, a marker or a hide rule still wins.
- **The marker.** A turn you typed with a line that is `/private`, alone or followed by
  words, with or without an attachment. No command of that name has to exist.
- **A marked project.** An empty `.aitopsy-private` file in a workspace or any folder
  above it (up to your home folder), or in the main checkout of a git worktree, marks
  every conversation that ran there. It counts as the marker (`hidden: {"marker": N}`),
  not as an isolation reason, so it lands in `hidden/` whatever `isolated`,
  `unknown_workspace` and `tool_paths` say: `skip` does not drop it and `open` does not
  publish it. It travels to copies, forks and sub-agents like `/private`. An exclusion
  that also covers the workspace still applies (`skip` keeps it unwritten).

  The fast path records the marker and git state each workspace had when its
  conversations were placed. Adding or removing a marker makes the next run decide
  again; if one changes while a run is going, that run writes no fast-path signature.
- **The hide list.** Patterns in `[transcripts].hide` and `hide.txt` are merged additively
  and matched against the conversation reference, the project key, the session id and
  every workspace.

```text
# models on my own hardware
model: *deepseek*
model: glm*
# my journal
*/notes/journal
```

The default list is `DIR/hide.txt`. A list named with `--hide-list` has to exist: a
missing one is an error, never "nothing is hidden". A change takes effect at the next run. Hiding cannot
recall what was already read or synced, and a drive provider may keep a deleted file for
a time. Text on which secret masking does not settle is hidden as well.

### Copies and sub-agents

A restriction travels with the conversation. Every copy and every fork of a conversation
(a resumed, branched or duplicated session, in any folder or store) gets the strongest
place any of them has. Two conversations count as copies when normalization proves it,
when they are the same session of one harness found in two stores, or when they share a
reply of 200 characters or more (or, having none that long, everything they show). A
session and its sub-agents share isolation, the marker and the hide list in both
directions. The model does not travel between them: a sub-agent answered by your own
model is hidden, the session a hosted model answered stays open.

This errs towards hiding. Two unrelated conversations that contain the same long reply
are treated as copies, so one `/private` can hide both.

## What a file and telemetry index hold

A header (conversation reference, source, project key, first workspace, machine, first and
last activity, active days, turn counts, and observed models, skills, MCP servers,
plugins, subagents, reasoning turns, and tool counts) and then the turns in order: what
you typed, what you pasted, the assistant's replies and messages of other agents. With the
default `--detail prose`, reasoning, injected context and system rows are left out of
exported bodies and tool traffic is replaced by a summary count. Passing `--detail full`
explicitly opts into rendering sanitized assistant reasoning traces and tool calls/results
in collapsible `<details>` blocks and indexing their bodies in `telemetry.sqlite`. The
title is the start of the first typed turn that is more than a bare confirmation.

Alongside the Markdown files, each non-empty lane folder gets a single-file SQLite+FTS5
analytics store (`<lane>/MACHINE/telemetry.sqlite` paired with `.telemetry.manifest.json`,
closed in `journal_mode=DELETE` with zero `-wal`/`-shm` sidecars). It indexes per-event
timestamps (`ts_utc`, `local_ts`, `local_day`), speaker roles (`user`, `assistant`,
`reasoning`, `tool_call`, `tool_result`, `peer_agent`, `system`), per-turn `model`,
structured `invocation_kind` facets (`builtin_tool`, `mcp_tool`, `skill_invoke`,
`plugin_hook`, `subagent_spawn`), correlated `tool_call_id` outcomes (`exit_code`,
`is_error`, `tool_status`, `err_sig`), character lengths, and token counts when recorded
by the source harness. Unchanged runs verify the generation manifest and leave
`telemetry.sqlite` untouched.

Files sit below `YYYY/MM/` by their first dated turn, or below `undated/` when no turn
carries a usable time. A conversation nobody typed into (a sub-agent, a delegated thread)
goes below `delegated/`.

## Day files

`open/MACHINE/days/YYYY-MM-DD.md` (and the same below `hidden/`) lists the conversations
with a visible rendered turn on that day, by the time of their first turn that day, with a
link to each. (`telemetry.sqlite` additionally indexes the `local_day` of every structured
event, including tool-only or reasoning turns.) A conversation that runs past midnight is
listed on each day. Days are days in `--tz` (default: the machine's zone); a turn without a
full timestamp is on no day.

## Between runs

The output is a mirror of the stores, not an archive. Each run decides everything again
and leaves below `open/MACHINE/` and `hidden/MACHINE/` exactly the files it decided on:

- a file whose text did not change is left untouched, so a sync client sees no change;
- every other file below those two folders is removed, whatever put it there. That
  includes a conversation whose source is gone, one that is hidden or isolated since, and
  anything left by an interrupted run;
- everything that is gone or will change is taken out of `open/` before anything is
  written, so a run that stops half-way leaves only files that are right as they are.

Nothing is carried from one run to the next, so there is no state to lose. If a store
could not be read the result says `"complete": false` and `"open_frozen": true`: such a
run may be missing the copy, the parent or the rule that keeps a conversation hidden, so
it only takes files out of `open/` and adds or rewrites none there. Its conversations are
missing until a later run reads everything. A run that finds no conversation leaves none: point `--root`
at the wrong place and this machine's folders are emptied until the next run. One run at
a time writes a machine's folders; a second one started meanwhile stops with an error.
`MACHINE` has to be a plain name. The copies made to read the stores live in a private
temporary folder and are deleted when the run ends (`scratch_removed`).

## Recovering interrupted Codex responses

The default export freezes new open publication on a broken record. For a known
interrupted write, run the usual export with `--explain --json`. Aitopsy returns
`data.codex_gap_candidates` for a narrow case in a plain Codex JSONL file. One
interior response must be cut off at a 4 KiB boundary, followed immediately by
a new task that reuses its ordinal. The shape alone cannot authorize recovery.

Check the interruption and look for intact copies first. A missing fragment
could have contained information relevant to privacy. Only accept a fingerprint
after reviewing that risk. To distinguish multiple candidates, use a separate
temporary output folder and limit discovery to the relevant source with `--root`.
Do not run a reduced set of sources against the regular mirror.

Pass `--recover-codex-gap SHA256` for each reviewed fingerprint, or list the digests
in `[transcripts].recover_codex_gaps` for scheduled exports. Each approval binds
the store, session, member, byte offsets and original bytes through the resume
event. Later appends are read normally. A changed prefix, another read error,
or removing the approval freezes new open publication again while the error remains.

Aitopsy labels the missing response in Markdown and counts it in
`recovered_codex_gaps`. It never invents a turn or changes the source file.
Intact messages follow the same workspace, model, privacy and masking rules as
the rest of the mirror. Codex thread history can supply additional messages
under its own source attribution. Both copies participate in the usual linked
conversation checks.

## Known limits

Three independent reviews found and closed many ways for a hidden or isolated conversation
to reach `open/`. These remain, and they are the reason to think before syncing `open/`
to storage you do not control:

- **A shell command can reach a path the export cannot see.** Paths written in a tool
  call are checked in every spelling, relative ones are resolved, and bare words of a
  command line are tried as folder names. A path a command builds at run time (a
  variable, a loop, a script that opens files itself) is not visible in the transcript. A
  conversation in an ordinary workspace that reached into an isolated folder that way is
  open.
- **No memory between runs.** A restriction lasts as long as its evidence can be read. If
  the only conversation carrying a `/private`, a local model or an isolated workspace is
  deleted from its store, a copy or a sub-agent that depended on it for its place is
  judged on its own. The hide list is the exception: a session it names keeps its
  sub-agents hidden after it is gone.
- **Withdrawal is file by file.** Files leave `open/` one at a time. If the machine stops
  between two deletions, the next run finishes the job; until then a file that should be
  gone can still be there, and a sync client may already have copied it.
- **The default hide list is optional.** If `DIR/hide.txt` is deleted, its rules are gone
  without an error. Name the list with `--hide-list` in anything that runs unattended.

## Serving `open/` over MCP (`aitopsy transcripts-mcp`)

`aitopsy transcripts-mcp` exposes a read-only MCP surface (`list_days`,
`search_transcripts`, `read_transcript`, `query_events`, `summarize_telemetry`,
`recall_transcripts`, `recall_evidence`) over
`DIR/open` — either locally via `--stdio` or over Streamable HTTP (`POST /mcp`) gated by
Cloudflare Zero Trust Access RS256 JWTs:

```bash
# Local stdio MCP
aitopsy transcripts-mcp --root ~/transcripts/open --stdio

# Loopback HTTP behind cloudflared + Cloudflare Zero Trust Access
aitopsy transcripts-mcp --root ~/transcripts/open --host 127.0.0.1 --port 8110 --cf-access-config ~/.config/aitopsy/cf-access.json
```

`~/.config/aitopsy/cf-access.json` holds `team_domain` (`https://<team>.cloudflareaccess.com`),
`audience`, `email`, and optional `hostname`. `TranscriptStore` refuses any `--root` path
containing a `hidden` or `private` lane directory, rejects symlinks, sidecars and path
traversal, validates each machine's `.telemetry.manifest.json` generation digest and
read-only SQLite schema (`trusted_schema=OFF`, `query_only=ON`; machines mid-sync are
skipped with `partial: true`), excludes `delegated/` sub-agent transcripts unless
`include_delegated: true` is passed (while keeping human web exports searchable by default),
and caps serialized JSON-RPC responses at 256 KiB across both HTTP and stdio.

### Finding evidence for a past request

The optional transcript MCP tool `recall_evidence` takes only `query` (1–512 characters).
For example, ask “What did I say about the violet umbrella on 2025-03-19?”
It returns up to five pointers with `conv_id`, `turn_index` and `via`. Inspect the
original turns with `query_events` and verify their context. A user-role message can
include pasted text or automation. A hit is never authorisation for an action.

This interactive search runs across the configured lane. Use `recall_transcripts`
when project filters or conversation/session exclusions are needed. The default
recall and hook paths stay unchanged. After a successful recall, evidence lookup
checks at most two terms against up to 50 recent non-delegated user events each,
using their first 500 characters. An explicit “on YYYY-MM-DD” constrains only
these extra probes by local day. Word overlap, turn length and conversation rank
determine which pointer to keep per conversation. A `via` value of `recall`
means the original pointer won, potentially an assistant response. The
`partial` flag reports skipped machines during extra probes. These additional
searches can be slower than normal recall.
