# Local session readers: Grok Build and Claude Desktop

Two built-in adapters read local agent sessions that are not covered by the web exports
(`grok_export`, `claude_export`) or by Claude Code (`claude_code`). Both use only the
standard library, never contact a service and never run anything found in a session.

| Adapter id | Product | Store (below each profile root) | Schema id |
|---|---|---|---|
| `grok_build` | Grok Build CLI | `.grok/sessions` | `grok-chat-history-v1` |
| `claude_desktop` | Claude Desktop local agent sessions ("Cowork") | `<CFG>/Claude/local-agent-mode-sessions` | `local-agent-v1` |

`<CFG>` is `AppData/Roaming` on Windows, `Library/Application Support` on macOS and
`.config` on Linux. Every layout is tried below every profile root, including the
Windows profile seen from WSL2, so a Windows store appears as
`/mnt/<drive>/Users/<name>/AppData/Roaming/Claude/local-agent-mode-sessions`.

## What is read

Only these shapes are admitted. Everything else in the store is skipped without being
opened, and nothing below a skipped folder is listed.

**Grok Build**

```text
.grok/sessions/<group>/<session>/chat_history.jsonl   messages (frozen)
.grok/sessions/<group>/<session>/prompt_context.json  workspace only (see below)
.grok/sessions/<group>/<session>/summary.json         session times and parent only
```

`events.jsonl` (token telemetry) and any other file or folder are never opened.

**Claude Desktop**

```text
<account>/<workspace>/local_<id>/audit.jsonl                                   frozen
<account>/<workspace>/local_<id>/.claude/projects/<encoded cwd>/<uuid>.jsonl   frozen
<account>/<workspace>/local_<id>.json        cliSessionId, cwd, createdAt only
```

The names inside `local_<id>/` and `local_<id>/.claude/` are listed to find these logs.
Credentials, `.claude.json`, settings, tasks, todos, logs, uploads, outputs, subagent
transcripts and the separate `claude-code-sessions` area are never opened. The
`claude-code-sessions` area holds pointers and metadata only, so no message is ever
made from it.

Configured `[sources].exclude` patterns and `[privacy].restricted_terms` apply before a
folder is listed or a file is opened, exactly as for the other built-ins. A restricted
name is counted, never echoed. Links are never followed: a linked folder or log is
reported as an unreadable entry named `<path>: link_not_followed`.

## Snapshots and companion files

The companion JSON files also hold prompts, generated summaries and titles, settings and
environment details. Their raw bytes are never stored. Capturing their facts is
necessary because the logs do not record the workspace, and the snapshot must stay
closed and complete. Each snapshot is therefore a composite:

- The logs are frozen byte-for-byte by the kernel freezer. Partial trailing lines are
  cut. An unreadable log fails the whole snapshot. Unchanged logs are hardlinked from
  earlier snapshots.
- One metadata document, `.aitopsy-derived/session-metadata.json`, holds only
  allow-listed and type-checked values. Companions are read at snapshot time. Reads are
  bounded to 256 KiB, accept only regular files and never follow a link.

| Source | Kept | Dropped |
|---|---|---|
| `prompt_context.json` (object with `version` and `working_directory`) | absolute workspace path, `version` | every other key |
| `summary.json` | `created_at`, `updated_at`, `parent_session_id`, whether `agent_id` is present | the summary and every other key |
| `local_<id>.json` (its `sessionId` must name the folder) | `cliSessionId`, absolute `cwd`, `createdAt` | the generated title and every other key |

The composite's content address covers the logs and the document. A changed workspace
or parent is a new snapshot revision, exactly like a changed message, so an incremental
run never reuses a cursor computed under other metadata. A closed snapshot never changes
when the live companions do. The document also records each companion's read status
(`ok`, `missing`, `link_not_followed`, `oversized`, `invalid_json`, `unrecognized`,
`invalid_workspace`, ...). A missing or unusable companion removes only its metadata,
never the chat. The intermediate log-only snapshot next to the composite is the hardlink
source for the next freeze. It is never registered for the store.

## Chats and identities

- **Grok Build.** One session folder is one chat. Its native id is `<group>/<session>`,
  with the folder names exactly as written and case preserved. The same session id in
  two groups stays two chats.
- **Claude Desktop.** One CLI session of one local folder is one chat, with native id
  `<account>/<workspace>/local_<id>/<session id>`. Audit messages are grouped by
  `session_id` and joined with the nested `<session id>.jsonl`. Either log alone is
  enough. Audit messages without a session id, and damaged audit lines, join the session
  only when the folder holds exactly one. Otherwise they form the folder's `~unbound`
  chat.

Folder names never become a project. The project comes only from a trusted workspace
path:

- the Grok `working_directory`;
- the `cwd` recorded on the nested Claude Code lines;
- otherwise the sibling `cwd`, but only when its `cliSessionId` names this session or the
  folder holds a single session, and no native line records one.

Without such a path the chat stays in the store's private unknown compartment. The
recorded workspace is also what the restricted-workspace rules check during triage.

## Roles, visibility and trust

Grok `chat_history.jsonl` lines are read by their declared `type`:

- `system`: a non-quotable system record.
- `user`: a string or a list of `{"type": "text"}` blocks. Only visible text is kept, and
  private or unknown blocks never join it.
- `reasoning`: private reasoning, never quotable.
- `assistant`: the text record plus one `tool_call` record per `tool_calls` entry at
  `#L<n>/tool_calls/<i>`. Call arguments never read as prose.
- `tool_result`: tied to `tool_call_id`. Status is typed only: an integer `exit_code` or a
  boolean `is_error`. Success is never inferred, and a message carries a time only when
  its own line has one.

A line or message that declares itself hidden (a true hidden or thought flag, a private
channel or visibility) is one private record. A line without `type` is read from
structure only. A `user` role read that way is a guess and reaches review as at most
`human_pasted`. Any other line is counted as an unreadable row with a reason. A session
of only such lines is `UNPARSEABLE`, never an empty success.

Claude Desktop lines are decoded by the Claude Code transport decoder. Thinking, tool
arguments, system lines and unknown blocks stay private or typed. Audit `system`,
`status` and `result` records are never messages. Audit messages of a child
conversation (`parent_tool_use_id`) stay flagged as sidechain, so their prompts are a
peer agent's.

The two logs are merged conservatively:

- **Mirror.** An audit line and a native line with the same `uuid` (unique in the audit
  log, matched in order) whose records agree on role, kind, visible text, block
  boundaries, tool ids and visibility. The mirror is kept once, with the native records
  and locators. Its author is the more conservative of the two, so the desktop wrapper
  never raises a native message's trust, and downgrade flags from either side survive.
- **Divergence.** The same `uuid` with different visible content. Both copies are kept.
  The audit copy reaches review as at most `human_pasted`, and never above its native
  counterpart.
- **One-sided.** Messages found in only one log, and messages without a `uuid`, are kept.

Messages between two mirrors are ordered by their timestamps when all of them carry one.
Otherwise the audit messages keep their log order and the native ones follow.

Typed user input stays unverified, so the kernel's authorship rules still decide between
typed, pasted, harness and peer text. Some sessions are capped:

- A **delegated Grok sub-session** (a `parent_session_id`) is a peer agent's
  conversation. Its user-role lines are `peer_agent`, and they can never establish the
  user's instructions or biography.
- A **Grok session that names an `agent_id` but no parent** is uncertain. Its user lines
  reach private review as at most `human_pasted`. An `agent_id` alone never confirms
  human authorship.

## Limitations

- Message times exist only where a line carries one. Grok session times are kept as
  metadata (`session_created_at`, `session_updated_at`) and are never used as message
  times. Undated Grok chats therefore have no conversation time span.
- A delegated Grok sub-session is recognised only through `summary.json`. Without it, the
  kernel's text rules are the only guard.
- Claude Desktop subagent transcripts are not read. Subagent messages appear only where
  the audit log carries them, flagged as sidechain.
- A Claude Desktop mirror needs a matching `uuid`. Equal text without one is kept twice
  rather than guessed.
- Like every directory store, an unreadable log fails the store's snapshot. The previous
  snapshot and cursor are kept. Unreadable companions only remove their metadata.
- Shapes other than those above are not decoded. New Grok line types are counted as
  unreadable rows until a reader supports them.
