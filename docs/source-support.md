# Source support matrix

Paths are relative to the user's home (`<USER_HOME>`). On Linux, `<CFG>` is `~/.config`;
on macOS `~/Library/Application Support`; on Windows `%APPDATA%` (`AppData/Roaming`).
Every glob in `discovery/roots.py:ROOT_MATRIX` is tried under every OS layout.

Inside WSL2, `aitopsy probe` also scans the Windows profile. It is resolved in this
order:

1. `AITOPSY_WINDOWS_HOME` (a Windows or `/mnt/...` path);
2. the translated `USERPROFILE`, if that directory exists;
3. the `/mnt/<drive>/Users/<name>` profile matching `$USER`/`$LOGNAME`;
4. the only real profile, if exactly one exists.

`Public`, `Default`, and similar profiles are skipped. With `--root DIR`, the first
root replaces the profile home and discovery skips the automatic cross-mount scan.
`plan-run` still includes the export inbox under the chosen state directory.
Use a fresh `--state-dir`, a temporary `--config` and an explicit `--root` together
when testing with generated files.

## Native stores

| Adapter id | Product | Surface | Store locations | Snapshot method | Schema versions |
|---|---|---|---|---|---|
| `claude_code` | Claude Code | CLI | `.claude/projects`, `.claude/history.jsonl` | JSONL freeze (`*.jsonl`) | `jsonl-v1` |
| `codex` | OpenAI Codex CLI | CLI | `.codex/sessions`, `.codex/archived_sessions`, `.codex/history.jsonl`, `.codex/state*.sqlite`, `.codex/thread_history_*.sqlite` | JSONL freeze (`rollout-*.jsonl`) + SQLite online backup | `rollout-v2`, `rollout-legacy`, `state-threads`, `thread-history-v1`, `history-v1` |
| `t3_code` | T3 Code | Desktop | `.t3/userdata/statev2.sqlite`, `.t3/userdata/state.sqlite`, `.t3/state.sqlite` | SQLite online backup | `statev2-items`, `statev2`, `statev2-events`, `projection-v1`, `events-v1` |
| `opencode` | OpenCode | CLI | `.local/share/opencode/storage`, `.local/share/opencode/opencode.db` (plus `Library/Application Support/opencode/storage` on macOS and `AppData/Local/opencode/storage` on Windows) | JSON freeze (`session/`, `message/`, `part/`) / SQLite online backup | `json-v1`, `sqlite-v1`, `sqlite-v2` |
| `cursor` | Cursor | IDE | `<CFG>/Cursor/User/globalStorage/state.vscdb`, `<CFG>/Cursor/User/globalStorage/conversation-search.db`, `<CFG>/Cursor/User/workspaceStorage/*/state.vscdb` | SQLite online backup | `cursorDiskKV`, `ItemTable`, `search-index-derived` |
| `vscode_chat` | VS Code Chat (Copilot) | IDE | `<CFG>/{Code,Code - Insiders,VSCodium}/User/workspaceStorage/*/chatSessions/*.{json,jsonl}`, `.../User/globalStorage/emptyWindowChatSessions` | JSON / JSONL freeze | `session-json-v1` |
| `antigravity` | Antigravity | IDE | `.gemini/antigravity/brain`, `.gemini/antigravity/conversations` (`*.pb`), `.gemini/antigravity/conversations/*.db` | File freeze; trajectory `.db` via SQLite online backup; `.pb` needs the `[protobuf]` extra | `brain-v1`, `pb-wire-v1`, `trajectory-db-v1` |
| `gemini_cli` | Gemini CLI | CLI | `.gemini/tmp` (`*/chats/*.json`, `*/logs.json`, `*/checkpoint*.json`), `.gemini/history` | JSON freeze | `chats-v1`, `history-v1` |
| `aider` | Aider | CLI | `.aider.chat.history.md`, `.aider.input.history` (also a bounded walk, depth ≤ 4, of configured roots) | File freeze | `chat-md-v1`, `input-history-v1` |
| `grok_build` | Grok Build | CLI | `.grok/sessions/<group>/<session>/chat_history.jsonl` | JSONL freeze plus one allowlisted session-metadata file | `grok-chat-history-v1` |
| `claude_desktop` | Claude Desktop local agent sessions | Desktop | `<CFG>/Claude/local-agent-mode-sessions/<account>/<workspace>/local_<id>/audit.jsonl` and its nested `.claude/projects/*/*.jsonl` | JSONL freeze plus one allowlisted session-metadata file | `local-agent-v1` |

The two session readers read only the listed logs. A project comes only from a
recorded workspace, never from a folder name. Grok session times stay metadata, so an
undated Grok chat has no time span. Desktop subagent transcripts are not read. Unknown
Grok line types count as damaged rows until supported. These readers cover these two
layouts only. Other desktop tools are not supported by them. See
[local session readers](local-session-readers.md) for the trust rules and limits.

Stores are classified by `aitopsy probe` as:

- `READY`: the schema fingerprint matches a version with passing golden fixtures.
- `DETECTED_UNSUPPORTED`: the store was found, but its schema version is unknown or an
  optional extra is missing. It stays visible in the coverage denominator (see the
  [`aitopsy-adapter-author`](../skills/aitopsy-adapter-author/SKILL.md) skill).
- `LOCKED`: the store was found but is unreadable (permissions or an exclusive lock).
- `EMPTY`: the store was found with nothing to read.

Planned (on the roadmap, not yet decoded): other Claude Desktop surfaces, Windsurf,
Cline/Roo/Kilo, Zed, Continue, Ollama/OpenWebUI.

A changed decoder re-baselines every built-in store once. The scope digest of a
built-in store includes a digest of the source, snapshot and domain code, so an upgrade
re-reads unchanged chats instead of trusting digests made by older code. Unchanged
chats whose worker view is identical are not mapped again.

## Wave 5A coverage details

Adapters may declare typed `links()` edges (`lineage`, `fork`, `wrapper`, `resume`,
`prefix_of`, `derived_from`, `supersedes`). The kernel uses them to collapse one logical
session seen through several stores into a single canonical event stream (see
[architecture.md](architecture.md#authorship-and-identity-collapse)).

- **OpenCode, legacy and v2.** The JSON storage tree (`session/`, `message/`, `part/`)
  and `opencode.db` are both read. The database may hold the legacy tables
  (`session`, `message`, `part`) and/or the v2 tables (`session_v2`,
  `session_message`, `session_part`). Each native id is listed once, and v2 wins.
  Message types map `user` → `human_typed`, `assistant` → `assistant`, `synthetic` →
  `harness_injected`, `system` → `system`; `idle` and `model-switched` markers are
  skipped. `parent_id` / `parentID` become `derived_from` edges, and `fork_session_id`
  becomes a `fork` edge.
- **T3 Code.** Reads the `orchestration_v2_*` tables
  (`orchestration_v2_projection_turn_items`, `orchestration_v2_turn_item_positions`,
  `orchestration_v2_events`, and the `..._projection_{messages,threads,provider_sessions,subagents,provider_session_bindings,provider_threads,context_transfers}`
  tables), and falls back to the legacy `projection_thread_*` / `orchestration_events`
  tables. `links()` emits a typed `wrapper` edge from each T3 thread to the native
  provider session or thread it drives (from sessions, bindings, provider threads, and
  `providerSessionId` payloads), and `derived_from` edges for subagents and context
  transfers. Normalization then **collapses** each wrapper thread into the native Claude
  Code or Codex session, so a T3-driven session is mined once. A wrapper turn merges with
  the native turn only when they are proven equivalent. Formatting differences, a shorter
  mirror or a tag the wrapper adds to every turn still merge. An edited turn stays a
  separate turn.
- **Claude Code.** A message with several content blocks becomes one record per block
  (`#bN` locators), and each tool call and result keeps its own id. Text riding along
  with tool results is capped at `human_pasted`. Hidden or flagged messages stay hidden.
- **Codex spawn edges.** `state*.sqlite` `threads` rows produce `thread:<id>` → `<id>`
  wrapper edges. `attached_thread_parent_id` and `thread_spawn_edges(parent_thread_id,
  child_thread_id)` produce child → parent `derived_from` edges. In rollout
  `session_meta`, `parent_thread_id` becomes `derived_from` and `forked_from_id` becomes
  `fork`.
- **Codex thread history.** Codex moves a thread's items into
  `thread_history_*.sqlite` and removes its rollout file. Each thread is one chat under
  the thread id, read in `rollout_ordinal` order. A layout without every queried table
  and column is `DETECTED_UNSUPPORTED`. The database records neither where a thread ran
  nor how it was started, and another store can hold the same thread: a rollout file, a
  T3 Code thread that wraps it, the prompt log. It is read as the last resort:
  - **One owner per thread, for life.** `codex_thread_claims` holds one row per thread id
    (case-folded), written once and never changed. The owner is `other` as soon as any
    run sees a rollout chat of the thread in any Codex store, a `wrapper` link to it from
    another harness, or evidence the board already holds for it. No thread-history chat
    of such a thread is ever read. Otherwise the first thread-history chat that passes
    every check below becomes the owner, by its own conversation id: a second history
    database listing the thread never takes over. A chat is a rollout by where it was
    read from, whatever its id looks like. On a board older than this rule the wrapper
    links of every recorded snapshot are read once; until that worked, nothing is
    admitted for the first time. A store of another harness that the board holds
    evidence from without the snapshot that evidence was read from can never be read in
    full, so it keeps every first admission closed.
  - **A late arrival is blocked for good.** A rollout or wrapper chat that turns up for a
    thread a history chat owns is never read, whatever its bindings later say
    (`codex_thread_blocks`), also when the store no longer lists the chat and only its
    binding is left. Evidence the board already holds for it is withdrawn whole, or
    rewritten without it when the conversation has other sources; a rewrite that does not
    replace it is followed by the whole withdrawal. When it carried any withdrawal, the
    history owner is blocked with it, and so is the owner of every thread the chat is
    later found to wrap. The same holds for a withdrawal recorded on the chat after it
    was blocked: every run looks at the blocked chats again, and the threads a blocked
    chat was ever found to hold or wrap are kept (`codex_thread_wraps`), so the owner of
    each is blocked also when the binding is gone by then. A block this rule records as a
    precaution is taken over by a withdrawal of exactly the same range, so that
    withdrawal is never lost behind it. A chat that declares two destinations is a
    wrapper of several sessions and is withheld as a whole: what only it held is no
    longer available.
  - **Bindings that cannot be read stay outstanding.** A store of another harness whose
    wrapper links cannot be read is kept on record until they can: no thread is admitted
    for the first time, every run reads its links again, and while a history chat owns
    any thread the store is not read at all. Of what the board already holds from it,
    only a chat that repeats, word for word, a turn withdrawn from a history owner is
    closed: every turn it has is withdrawn, recorded as the range of its turns so that a
    later withdrawal of the whole chat is still recorded as its own. An owner that
    repeats a turn withdrawn from a chat of the store, or is about to record one, is
    blocked; a block this rule recorded on a chat never hides a withdrawal somebody else
    made on it. And no owner may gain a turn that a chat closed this way holds. This
    holds in every run while the store is outstanding, also one that does not stage it.
    A store that is not read for this reason still has its snapshot recorded: when its
    links can be read again, the links of every recorded snapshot are read first, so a
    binding that existed only while they could not be read is found even when the store
    no longer holds it. Until every recorded snapshot could be read, the store stays
    outstanding. Nothing else of the store is touched.
  - **A chat is read only with the whole picture.** Every known Codex store that still
    exists must be staged and every state index readable; the indexes must name exactly
    one workspace, not restricted, whatever the thread's title; and the board must not
    hold the chat under another project (recorded evidence is never moved). The first
    admission of a thread also needs every store of another harness that can wrap a
    thread, with no failed snapshot, link extraction or truncated discovery. Only what
    the run itself discovered excuses a store: one it found empty, or one of another
    harness it found unreadable and that the board never read anything from. A rollout's own workspace is not used, a command's
    own `cwd` is kept as `command_cwd` and never names a project, and a thread-history
    workspace never binds a `history.jsonl` chat.
  - **An island.** A chat that is read enters normalization alone, with no native id,
    session id or link, so no grouping, duplicate, prefix, fork or alias proof ties it to
    another conversation, in either direction.
  - **A prompt both the prompt log and the database hold is read once.**
    `codex_prompt_claims` gives a prompt of one session whose text is the same in both
    stores to the store that recorded it first (the history chat when both arrive
    together). The other store's copy is dropped before it is normalized. Two prompts
    are the same when their visible words are: request tags, injected context, blanks of
    any kind and number, case, compatibility forms and invisible format marks do not make
    a second prompt. Only a turn a user wrote is a prompt: an answer or a tool result
    with the words of a prompt takes nothing from the prompt log. The same comparison
    decides whether a wrapper and a history owner hold the same turn. Every prompt-log
    chat passes this rule,
    however it is grouped. On an older board, a prompt the log already recorded is found
    by its text as written, parameterized, or with request tags removed. A prompt is
    claimed only once the chat that brings it has its evidence on the board, and the
    claim is written with the run's freeze: a chat that could not be recorded owns no
    prompt, and a run that never froze leaves no claim. Two things hold whatever was
    frozen: while the board holds a prompt from the thread's history chat, the prompt
    log's copy is not read; and when a write that never froze is undone, the turns that
    had been withdrawn from it stay claimed for the history chat, so a prompt an operator
    withdrew there is never read from the prompt log instead.
  - **A withheld chat is evidence nowhere**: not in the projection, search, mapping,
    citations or pins. The run accounts for it as `EXCLUDED_USER` with one accounting
    segment, no lineage pointer and one of `withheld:missing_workspace`,
    `withheld:conflicting_workspace`, `withheld:restricted_workspace`,
    `withheld:moved_project`, `withheld:incomplete_information`,
    `withheld:competing_ownership`, `withheld:multi_session_conflict`. A worker view of
    such a segment is refused. A chat withheld after it was read keeps what was recorded;
    nothing new is read.
  - **A prompt is typed input only in a thread a person drives** (`cli`, `vscode`). A
    `subagent` thread's prompt is `peer_agent` and a headless `exec` run's is
    `harness_injected`; where rows disagree the more restrictive reading wins. With an
    origin that cannot be read it is `human_pasted`. Rollout sessions are read as before:
    their prompts are not reclassified by origin.
  - **A change of the facts is never missed.** `codex_thread_receipts` records how a
    run settled each chat (read, empty, withheld, failed), the fingerprint of the facts
    that decided it, the digest of its items and the digest of the conversation the
    board recorded for it then. There is one row per chat and run. It is written in the
    transaction that freezes the run, together with the dispositions of the withheld
    chats, and counts only while that run is frozen or later and neither abandoned nor
    failed. An
    incremental run first makes the ownership facts of its stores durable, also when it
    then has nothing else to do, and settles a chat again when its receipt is missing,
    when the verdict or the items differ, or when a receipt is not matched: the board
    must still record the very conversation the receipt was written for (none, for an
    empty or withheld chat), and for a `read` receipt the projection must hold its turns
    one by one at the board's revision, project and lane, each under the reference of
    its own turn and text. Such a chat is written again from its source, never reused.
  - **A write that never froze is undone.** Right before a thread-history chat is
    written, what the board and the projection record for it is kept
    (`codex_thread_undo`; the projected turns wait in the projection store and are
    dropped by the next run that reads sources), and the
    record is removed in the transaction that freezes the run. A record that is still
    there when another run starts belongs to a run that never froze: before anything is
    decided, the recorded state is put back on both sides, the frozen conversation with
    its project, events and projection, or nothing when nothing had been settled. A
    withdrawal made in the meantime is anchored again in the turns that come back; one
    that finds its turn nowhere withholds the conversation whole. A run that may still
    be running (planned, younger than a stale reservation) is left alone unless this run
    stages the same store.
  - **Recurrence is not shared.** A thread-history chat is no witness for the recurrence
    backstop, so a paragraph that recurs here never changes how a chat of another store
    is classified. The classes other stores establish still apply to it.
  - **Text is an allowlist.** A user message is its strings and its text blocks whose
    `text` is a string. Tool output is the same, read only below containers that declare
    nothing private. A block is text only when both its `type` and its `kind` are text
    labels or absent, and an item that declares itself hidden or reasoning, also by its
    `kind`, is a hidden record with no telemetry. Structured results, audio and image
    data never become text. A tool result that is a JSON document inside a string is read
    as the structure it encodes, however often it was encoded, so a private block cannot
    hide in an encoded string. This fails closed: a result string whose first visible
    character is `[`, `{` or `"` (whatever blanks, marks or other invisible characters
    precede it) must parse completely as a document at every layer, or nothing of that
    string is shown. A result that is prose and merely opens with a bracket or a quote,
    such as `[failed] build`, is therefore not shown either; its siblings and prose that
    opens with anything else are. An object that writes a key twice is closed like one
    that declares itself hidden, in an item and in an encoded result (a parser would keep
    the last value, so `"hidden": true` followed by `"hidden": false` would read as
    visible); an item that is such an object as a whole is unparseable. A visibility key
    with an unclear value closes its object too: `hidden` set to `1.0`, a list or an
    unknown word, `visible` set to anything but a plain yes, a `visibility` this reader
    has no word for. A `type` or `kind` that is no label at all makes a
    block unreadable. Reasoning is read as its own words only: a tool
    call inside it is never flattened. Tool arguments are never shown: a call is recorded
    by the tool's name. A shell command and its output, the plain stream the command
    wrote, are kept as they are. A file change, hook fragment or search result that is
    private, or calls itself anything but the few words this reader knows for it, is
    skipped on its own. An item whose type is
    unknown, or not a short plain label, is kept as a flagged record with no text.
  - **Known limits.** Two runs over the same thread-history store at the same time are
    not coordinated beyond the one-owner claim: the later one may undo what the earlier
    one has written and not yet frozen, and the next run settles the chat again. A
    process killed during a full run leaves its reservation planned; what it wrote for a
    thread-history chat is undone by the next run that stages the store, or by any run
    once the reservation is an hour old. Prose that follows visible words is never read
    as a document, so a tool that prints `Result: {...}` shows that text as it is. When
    the projected turns kept for an undo are gone (another projection file), the board
    rows are put back and the conversation is withdrawn whole; that withdrawal stays
    when the chat is read again later. While the board holds a prompt from a history
    chat's write that never froze, the prompt log's copy is not read; if that write is
    then undone and the history chat is never admitted again, the prompt is read from
    the log only when the log's chat is next read. A recorded snapshot that is gone or
    changed keeps its store outstanding for good: no thread is admitted for the first
    time until the snapshot is back.
- **VS Code `.json` and `.jsonl`.** Reads both full `chatSessions/*.json` documents and
  `chatSessions/*.jsonl` mutation journals. Journal operations are
  0 = initial value, 1 = set at key, 2 = push (with optional truncate), and 3 = delete.
  When both exist for one session, the journal wins. `state.vscdb` is never copied.
- **Antigravity.** Trajectory databases (`conversations/*.db`, tables `trajectory_meta`
  and `steps`) are decoded with the standard library: user-input steps → human,
  planner responses → assistant, other steps → system metadata, and
  `parent_references` → `derived_from`. Raw `.pb` conversation blobs require the
  `[protobuf]` extra. Without it the store is `DETECTED_UNSUPPORTED` with remediation
  `uv sync --extra protobuf`, and decoding fails with `missing_dependency` (exit `3`).
  The `brain/` Markdown/JSON artifacts are frozen as files. The transcript decoder
  streams compact records once and reads a clipped row from the full transcript
  only when event identity and type agree. The full row retains its own locator
  and byte range. A one-row offset can be recovered using stable event fields.
  Unresolved truncated prompts cannot count as typed statements. Lists of
  content blocks preserve the separation between reasoning and visible text.
  Prompt text cannot bind a workspace. Agent handoffs and
  generated artifacts cannot confirm a profile. Model thinking remains available
  for local accounting and is omitted from new extraction prompts.
- **Cursor.** Reads `composerData` / bubble records from `state.vscdb`. Subagent
  composers in `composerHeaders` (`isSubagent`) link to their parent composer. Cloud
  `remoteAgentHeaders` are listed as metadata-only chats. The
  `conversation-search.db` index (`conversations`, `conversation_fts`) is treated as a
  **derived** index: its rows link `search:<id>` → `composer:<id>` (`derived_from`),
  so message bodies are never ingested twice.
- **Snapshot isolation.** Snapshots use owner-only staging on POSIX, avoid
  following symlinks, and are placed atomically under a content-addressed id.
  Windows uses the state directory's inherited access control list. Choose a
  private directory there. Frozen files are marked read-only when supported. Adapters decode only that closed copy.

## WAL-safe snapshot guarantees

- Live SQLite stores are **never** copied file by file while committed pages sit in
  `-wal`. `aitopsy` calls `sqlite3.Connection.backup()` from a read-only (`mode=ro`)
  connection, falls back to a stable WAL co-copy replayed in a private directory, and
  only reads `immutable=1` when the WAL is verifiably empty. It then verifies
  `PRAGMA quick_check` on the closed copy.
- JSONL stores are frozen up to their size at open time and truncated to the last
  complete line, so an in-progress append never yields a torn record.
- Archives are unpacked with path-traversal, symlink, duplicate-member, per-member
  ratio, whole-archive ratio, member-count, and total-size bounds (zip-bomb safe:
  `max_members = 50_000`, `max_member_bytes = 8 GiB`, `max_total_bytes = 16 GiB`,
  `max_ratio = 200`).
- Snapshots are content-addressed and made read-only; adapters decode only snapshots.
- The blackboard itself must live on a local filesystem. `aitopsy doctor` fails when the
  state directory is on 9P/drvfs (WSL `/mnt/<drive>`), NFS, SMB/CIFS, or SSHFS.

## Web exports

| Provider | Adapter | Archive signature | Guide |
|---|---|---|---|
| ChatGPT | `chatgpt_export` | `conversations.json` + `chat.html` / `message_feedback.json` / `shared_conversations.json` | [exports/chatgpt.md](exports/chatgpt.md) |
| Claude.ai | `claude_export` | `conversations.json` + `users.json` / `projects.json` | [exports/claude.md](exports/claude.md) |
| Grok | `grok_export` | `prod-grok-backend.json` | [exports/grok.md](exports/grok.md) |
| Gemini Apps (Google Takeout) | `generic_export` with the `gemini-takeout-v1` decoder | `Gemini Apps/MyActivity.{json,html}` | [exports/gemini.md](exports/gemini.md) |
| Perplexity | `generic_export` with the `perplexity-export-v1` decoder | `perplexity` + `threads.json` | [exports/perplexity.md](exports/perplexity.md) |

- **ChatGPT.** Every root-to-leaf branch becomes its own chat. Non-current branches get
  the native id `<id>~<leaf>`. Messages on the `analysis` channel, visually hidden
  messages and `thoughts` content stay private.
- **Claude.ai.** Attachment `extracted_content` becomes a separate `human_pasted`
  record. Content blocks are split, and a tool call next to an empty text block is
  never read as prose.
- **Grok.** Structured messages are decoded block by block. Text blocks are visible,
  thinking blocks are private and tool blocks become typed call records.
- **Identity in ChatGPT, Claude.ai and Grok exports.** A declared conversation id is
  kept. A missing id becomes `anon-<sha16>` of the conversation's content. An id shared
  by different conversations becomes `<id>@<sha12>` on every claimant, and exact copies
  count once. A content-derived id changes when a later export adds turns, so that
  conversation appears as new once. Update any `--exclude` pattern that names an old id.
- **Numbered files.** A base file and its numbered parts (`conversations-1.json`, ...)
  are read as one group in natural order. A damaged member is reported as one
  unreadable row named by its path, and its readable neighbors are still ingested. A
  renamed plain JSON file is accepted when its first 64 KiB match the provider.
- **Gemini Takeout.** `MyActivity.json` items titled `Prompted …` become user turns and
  their `safeHtmlItem[].html` becomes the reply. Items are grouped into one chat per
  UTC day.
- **Perplexity.** Threads are keyed by `uuid` / `id` / `thread_id` / `threadId` /
  `slug` / `frontend_uuid`, and turns are read from `entries` / `messages` / `turns` /
  `queries`.
- **Other layouts.** An unrecognized layout is reported as `DETECTED_UNSUPPORTED`
  ("unsupported … export layout") and is never silently dropped.

Exports are **untrusted stores**: they cannot assert a workspace (each lands in its own
isolated `__unknown__:<store_id>` compartment), and they never join or link sessions
across stores.

Duplicate detection compares conversations within one normalization chunk of up to 250
conversations. It does not compare against unchanged chats in an incremental run or
across separate archive imports. A monthly re-export of the same history can therefore
be mapped again, and repeated material in two imports can count twice toward a
recurrence threshold.

Stage an export with `aitopsy import-export <archive> --json`. Re-importing the same
file is idempotent (`already_registered: true`), and the staging key derives from the
archive's SHA-256. Exports are also discovered at the top level of configured roots and
of `~/Downloads` and `~/Desktop`.

## Discovery scope, exclusions and bounds

`probe`, `plan-run` and incremental runs apply one filter, built from `[sources].exclude`,
path-like `--exclude` patterns and `[privacy].restricted_terms`, before anything is read.
An excluded or restricted path is never listed, sized, peeked, fingerprinted or frozen.
A store (a known store location, or one top-level entry of an export drop folder) must
also match an include allow-list when one is set. Files and folders below an admitted
store only have to pass the exclusions and restricted terms.

Paths are the boundary. Members inside an archive (ZIP or TAR) and rows inside a
database (SQLite, protobuf) have no filesystem path and are not path-filtered, so exclude
the archive or database file itself. Their workspace is only known after decoding, so
restricted terms reach them at triage (`T0e`), before any unit is mapped.

Drop folders are listed in name order. Names that no export can have are skipped first,
then refused entries, and only then are up to 500 candidates inspected. Candidates are
folders, archives and `.json` files, plus `.jsonl`, `.ndjson` and `.md` transcripts in
extra roots. Unpacked folders are inspected two levels deep, up to 20,000 entries and
2,000 export-relevant names, and at most 64 JSON files are peeked for a renamed export.
ZIP archives list their whole central directory and TAR archives stream up to 5,000
members. When a bound may have skipped a source, `probe` reports `truncated: true` with
a `discovery_truncated` issue naming the folder and the first uninspected position.
`plan-run` (`ingest.discovery_truncated`) and incremental runs (`issues`) carry the same
issue. Restricted entries are counted (`restricted`) and never named. `aitopsy transcripts`
reuses the same 15 adapters and `[sources].exclude` / `[privacy].restricted_terms` rules to
classify conversations as skipped (`--isolated skip`), `hidden/` (`--isolated hidden`), or
`open/` (see [transcripts.md](transcripts.md)).
