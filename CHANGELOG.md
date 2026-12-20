# Changelog

## 0.4.0 (2026-12-20)

Content-addressed HTTP delta sync, direct-FTS5 automagic episodic recall across harnesses,
and an incremental RAG consumer change feed — still with zero core runtime dependencies.

### Content-addressed HTTP delta sync & reliable offline retry
- Added `POST /v1/machines/<machine>/delta/plan` and `POST /v1/machines/<machine>/delta/commit/<base>/<gen>`
  on `aitopsy server`: negotiates per-file Markdown digests and per-conversation SQLite row digests
  so pushing after a new chat transfers only changed `.md` files and logical rows, reconstructing
  and verifying `telemetry.sqlite` + `events_fts` + `markdown_digest` atomically on the server.
- `AitopsyHttpBackend` automatically uses delta sync whenever the server holds a committed base
  generation, falling back cleanly to full upload on older `v0.3.x` servers or `409` conflicts.
- `aitopsy hook mirror --push` now persists `last_acked_generation` / `pending_generation` in
  `<cache_dir>/hook-sync-state.json` (`0600`) so failed offline pushes automatically retry on the
  next turn even when no new local conversations were written. Surfaced in `aitopsy status` and
  `aitopsy hook status`.

### Fast direct-FTS5 episodic recall & automagic prompt hooks
- New `aitopsy recall` CLI, `POST /v1/recall` server endpoint (with persistent validated
  `RecallDbPool` handle caching), and `recall_transcripts` MCP tool: ranks past conversations
  directly from `telemetry.sqlite` FTS5 (BM25 + project boost + recency + cross-machine dedup +
  aggressive abstention on trivial prompts + prompt-injection framing).
- Privacy-safe native session self-exclusion via non-reversible 16-hex `session_hashes` in
  exported Markdown frontmatter (`--exclude-session`), preventing live sessions from echoing
  themselves back.
- Fast early-dispatch `aitopsy hook recall` (~71 ms median vs ~530 ms full CLI) with fail-open
  harness safety and fail-closed `.aitopsy-private` workspace checks.
- `aitopsy hook install --recall` wires prompt/startup recall alongside Stop hooks for Claude
  Code (`UserPromptSubmit`), Codex (`UserPromptSubmit`), Antigravity (`PreInvocation`, gated on
  `invocationNum == 0`), and Cursor (`sessionStart`), with `aitopsy hook status` reporting all 5
  harnesses + sync acknowledgement state.

### Incremental RAG consumer change feed
- New `aitopsy changes` CLI and `GET /v1/changes?since=<cursor>` server endpoint emitting
  deduplicated `upsert` and `withdraw` records (with optional `--include-text` that never replays
  withdrawn content), so external RAG systems (like Ragnarok) own summaries and embeddings while
  `aitopsy` stays a lean, zero-dependency flight recorder.

## 0.3.3 (2026-12-20)

PyPI package listing polish and minor hook-installer hardening.

### Packaging & PyPI listing
- Added `authors`, `[project.urls]` (Homepage, Repository, Documentation, Changelog, Issues,
  Launch Post), and `Development Status :: 4 - Beta` classifier to `pyproject.toml`.
- Switched README banner URL to `raw.githubusercontent.com/jfmaes/aitopsy/assets/aitopsy-banner.png`
  (`image/png` content-type, compatible with PyPI's image proxy) while keeping `main` and release
  archives binary-free.
- Converted all relative README links to absolute GitHub URLs so every link resolves cleanly on
  PyPI as well as GitHub.

### Hook installer polish
- `_is_aitopsy_mirror_cmd` now also checks `ntpath.basename` so Windows-quoted paths
  (`"C:\Program Files\aitopsy\aitopsy.exe" hook mirror`) are recognized on POSIX hosts too.
- `hook uninstall --target grok` only increments `writes` when deleting the empty
  `aitopsy-mirror.json` file succeeds.

## 0.3.2 (2026-12-20)

First-class lifecycle hook support for Antigravity, Cursor, and Grok Build alongside Claude Code
and Codex, with harness-native stdout protocol compliance and Windows `cmd /c` quoting.

### Multi-harness hook installer
- `aitopsy hook install` / `uninstall` now supports `--target {claude,codex,antigravity,cursor,grok,all}`:
  - **Antigravity:** `~/.gemini/config/hooks.json` (named top-level `"aitopsy-mirror"` with flat
    `Stop` handler list and `--protocol=antigravity` emitting strict protojson `{"decision": ""}`).
  - **Cursor:** `~/.cursor/hooks.json` (`version: 1`, lowercase `hooks.stop`, `--protocol=cursor`
    emitting strict `{}`).
  - **Grok Build:** `~/.grok/hooks/aitopsy-mirror.json` (standalone grouped `hooks.Stop` file,
    cleanly deleted on uninstall when empty).
  - `--target all` auto-detects installed harness directories on disk instead of creating empty
    dotdirs for unused harnesses.
- `aitopsy hook mirror --protocol {default,antigravity,cursor}` emits exact harness-native Stop
  JSON on stdout when invoked by Antigravity or Cursor.
- Windows `cmd /c` double-quoting via `subprocess.list2cmdline` on native Windows hosts.

## 0.3.1 (2026-12-19)

This release adds cold-equivalent incremental transcript refresh, mirror-native crime-scene
auditing (`aitopsy audit-mirror`), zero-daemon `aitopsy hook mirror`, deterministic cross-chunk
batching, and server/MCP concurrency hardening.

### Incremental transcript mirror & deterministic batching
- Per-chat / per-batch incremental cache stored outside the mirror under
  `<cache_dir>/transcripts/<hash>.sqlite` (`0700`/`0600`, `journal_mode=DELETE`,
  `PRAGMA secure_delete=ON`): re-reads only changed stores/members (Codex & Claude Code member
  mode), always re-runs global `BackstopTracker`, cross-store copy/fork/worktree `_spread()`,
  markers, and `place()`, and updates `telemetry.sqlite` incrementally with `secure_delete=ON`
  so demoted/withdrawn open rows leave zero residual bytes.
- Deterministic shared batch planner across serial and parallel Pass 1: linked fork/copy
  components are never split across worker chunks (fixing cross-chunk fork privacy leakage).
- `BackstopTracker` now uses a deterministic 64-bit `blake2b` session hash instead of salted
  Python `hash()`, guaranteeing identical boilerplate detection across worker processes and
  restarts.

### Mirror-native audit, HTML report & zero-daemon hook installer
- `aitopsy audit-mirror [--html FILE]`: zero-LLM, read-only crime-scene audit directly over
  `telemetry.sqlite` reusing `DONE_CLAIM_RE` and `verification_gap` — outputs unverified
  completion claim references (zero raw excerpts/commands), per-harness and per-model
  reliability scorecards, daily activity/error trends, and optional self-contained zero-CDN
  HTML report (`--html FILE`, CSP-hardened, `0600` on `--lane hidden`).
- `aitopsy hook mirror`: zero-daemon one-shot session-end incremental refresh (`require_warm=True`,
  optional `--push` on generation change, optional `--detach`, `[transcripts].out` config key).
- `aitopsy hook install` / `uninstall`: preview-first, reversible installer that merges or
  removes `aitopsy hook mirror --detach` under `hooks.Stop` in Claude Code
  (`~/.claude/settings.json`) and/or Codex (`~/.codex/hooks.json`) without touching unrelated
  user hooks (`--commit` required to write).

### Remote server & MCP hardening
- `ServerLaneStore`: per-machine reader-writer lock (`pack_committed_generation` holds shared
  read lock against `withdraw_machine` / GC) and pointer `epoch` CAS returning HTTP `409 Conflict`
  if a withdrawal occurred while a `PUT` was in flight.
- `aitopsy server`: `BoundedSemaphore(2)` upload concurrency cap (`503` + `Retry-After`),
  chunked body read enforcing `max_upload_bytes`, and 60s handler timeout.
- `transcripts-mcp` & `/mcp`: 20s shared HTTP batch time budget passed through `TranscriptStore`
  and `telemetry.py` queries plus `BoundedSemaphore(4)` concurrency cap on heavy telemetry tools.

## 0.3.0 (2026-12-19)

This release adds multi-machine central sync (`server`/`push`/`pull`, S3, Azure Blob, and
private remote LanceDB), multi-core parallel streaming transcript export, faster secret/PII
scanning, end-user CLI polish (`init`, `status`, `find`, `skill`), and stricter privacy guards.
Standalone `aitopsy` remains zero-daemon and zero-dependency (`dependencies = []`).

### Central server & remote sync
- `aitopsy server --lane {open,private}`: single-lane stdlib HTTP sync + read-only `/mcp`
  server with `.aitopsy-lane` root locks, immutable `generations/<machine>/<gen>/` staging,
  atomic `pointers/<machine>.json` swaps, per-machine writer tokens (`[server.machine_tokens]`),
  IPv6 `--host ::1` binding, and physical erasure on withdrawal.
- `aitopsy push` / `aitopsy pull`: idempotent generation sync with fail-closed egress checks
  (exact-origin `[sync].private_endpoint` for `private`, `allow_cloud_egress` for cloud `open`),
  proxy/redirect refusal, `markdown_digest` verification, `.aitopsy-pull-cache` protection,
  and authenticated withdrawal propagation.
  - Safety guards: `push --machine X` now requires explicit `--withdraw` before erasing a
    machine absent locally, and `push --lane open` refuses while any isolation mode is set to
    `"open"` unless `--allow-isolated-open` is passed.
- Optional object-store backends: `aitopsy[s3]` (AWS S3, Cloudflare R2, Garage, RustFS) with
  path-style addressing + `before-send` exact-origin assertion, and `aitopsy[azure]` (Azure Blob
  Storage) with sanitized error reporting that strips query strings / SAS signatures.
- Private remote LanceDB: `s3://`, `az://`, and `https://` LanceDB sinks accept `private` lane
  notes when backed by loopback or an exact-origin `[sync].private_endpoint` match with
  `accept_private = true` (scheme-matched `storage_options` and environment proxy guard).

### Performance & streaming export
- Multi-process parallel Pass 1 / Pass 2 / Pass 3 transcript export (`[transcripts].workers`,
  sharded SQLite `ATTACH` merge, per-conversation spill slicing, `StreamingTelemetryWriter`,
  and `EXDEV`-safe atomic moves) + warm fast-path caching.
- Faster policy hotpaths: bounded memo + ASCII NFKC fast-path in `restricted.py`, Unicode-safe
  substring pre-gates in `secret_patterns.py`, streaming `codex` rollout reader, Antigravity
  `brain/` scratch pruning, and T3 Code SQLite `instr()` link filtering.
- Interactive `prose` vs `full` detail prompt in `aitopsy init` and unconfigured
  `aitopsy transcripts` (non-blocking under `--json` or non-TTY).

### Privacy controls & end-user UX
- `.aitopsy-private` workspace markers now route unconditionally to `hidden/` across all
  `isolated` modes (`skip`, `hidden`, `open`) and propagate across copies/forks.
- Mid-run marker/git state race fixed: fast-path signatures record the exact workspace state
  used during placement and skip writing when a post-run check differs.
- New config knobs: `[transcripts].private_sources`, `[transcripts].scrub_hidden`, and
  `[privacy].disabled_rules` (validated against `secret_patterns.py`).
- New CLI commands & UX: `aitopsy init` (symlink-safe, template-aware `--force`),
  `aitopsy status` (sub-second manifest dashboard with config-origin display, isolation-`open`
  warnings, and opt-in `--scan`), `aitopsy find` (instant local FTS5 event search, `--files`,
  `--summary`, `--days`), `aitopsy skill {show,install}` (bundled `skills/aitopsy/SKILL.md`),
  and grouped root `--help` with clean human-readable output.

## 0.2.0

This release adds local review commands, stricter claim checks and safer
delivery. The base package still uses only the Python standard library.

### New read-only commands

| Command | What it shows |
|---|---|
| `aitopsy search` | One project's delivered notes, reviewed canonical documents and raw chat turns, each with a citation. `--browse` lists current verified notes without a query, filtered by `--kind` or `--bucket`. `--list-projects --with-evidence` lists only the projects the reader can open. |
| `aitopsy lessons` | Observed sequences of a failing check, a change and a re-run of the same check. `--scan-offset` pages through very large projects. |
| `aitopsy review-loss` | What a frozen run did not deliver, with fixed counters, verified leads and review-only paraphrase leads. |
| `aitopsy review-repeats` | Exact user requests repeated in three or more independent conversations of one project. |
| `aitopsy review-signals` | Short visible observations of one project, one web archive or one store's unassigned chats, cited by the mapper or not. |
| `aitopsy show SPAN --run RUN --project KEY` | The exact text a run froze, even after the source changed. |
| `aitopsy transcripts-mcp --root DIR/open` | Read-only MCP server (`list_days`, `search_transcripts`, `read_transcript`, `query_events`, `summarize_telemetry`) over exported `open/` Markdown files and per-machine SQLite+FTS5 telemetry via `--stdio` or Cloudflare Access JWT HTTP. |

These commands never migrate the board, start a worker or contact a service (except
`transcripts-mcp` fetching Cloudflare's JWKS keys when serving HTTP).
`aitopsy carry-withdrawals` is the only new command that writes to the board: it previews
by default and records blocks only with `--commit` and an explicit `--state-dir`.
`aitopsy transcripts` writes a stateless `open/` + `hidden/` Markdown mirror and single-file
`telemetry.sqlite` index directly from the 15 source adapters without opening or mutating
the board (`--detail prose` keeps exported bodies to visible turns while indexing per-turn
timestamps, models, skills, MCP tools, plugins, subagents, errors and token usage;
`--detail full` also exports sanitized reasoning traces and tool I/O).
When transferring from 0.1.0, use the original state before migration.
Changed revisions can require the entire conversation to remain withheld.

On a new scan, a withdrawal follows its message when earlier turns move.
The original position stays protected for frozen runs. An edit or deletion
that prevents an exact match can withhold the full conversation. The scan
reports `withdrawal_moved` or `withdrawal_held_whole` when it adds blocks.

Withdrawing a shared message also hides its proven copies in other branches
of the same project. The branches keep their distinct endings. An unrelated
request made later can still count as an independent occurrence.
When a scan records a block on a refreshed copy it reports
`withdrawal_copied`. Pinned tool outcomes respect branch withdrawals.
Scanning only the branch that recorded the link retains the protection
on its unchanged peers. Appending a new ending keeps the link over the
shared opening for later withdrawals. When a broken link requires a
block on an unchanged copy, the scan reports `withdrawal_kept_on_copy`.
For Claude Code sessions imported in different plans, scan both sources
under this release to establish the common beginning from message IDs.
An earlier scan may lack the necessary keys.

Worker checks for one conversation now look for related withdrawals in
its project. The review commands reuse the withdrawal index when opening
several citations. A change to either database invalidates the saved proof.
Live and frozen readers protect verbatim repeats of a withdrawn message
in the same conversation. If a reader cannot verify the withdrawn
position, it can withhold the conversation until the next successful scan.
Raw search and citation readers also withhold a withdrawn excerpt inside
a larger message or nearby context. A separate sentence in the same
message can still open through its own citation.
Withdrawing a citation also withholds other notes quoting any part of
that passage. `suppress --dry-run` counts them in `overlapping_copies`.
The explicit withdrawal cancels unsent copies and queues retractions.
Use `sync --retry` to deliver the retractions.
New overviews check the quotation behind each bullet against withdrawals.
Verification still checks the original wording of a personal statement
when a later withdrawal prevents delivery.
Notes queued before a withdrawal are checked again before delivery.
If the evidence changes while sync is checking a note, sync checks again
before it claims the write. A withdrawal after that claim can require a
retraction.
Reports, briefings and local search also check whether a cited message
repeats withdrawn text in the earlier version that supported the note.
Lessons withhold a result that depends on a withdrawn change. This
includes a repeat of the original report after someone edited the source.
When checks fail together, the reader uses the files named by each
failure to associate edits and change reports with the right check.
A rerun whose exit status is hidden by a single output filter can
appear as `unverified`.

Imports can now retry when deleting or reordering messages changes their
positions. If a refresh stops between database writes, local search and
live citations withhold mismatched turns. A damaged or incomplete message
digest also prevents a live match. A new scan repairs the affected
conversation. A verified frozen citation still refers to its original run.
Workers defer that conversation until it can be verified again. Session
analysis drops withdrawn turns and the episodes and annotations that
depend on them.

Private local search can find a delivered note by the exact question that
preceded its cited reply, even when they share no keywords. The result marks
the association and keeps the original evidence tier. Note previews have room
for 420 characters after the label. Shortened previews flag the cut.

### Extraction and claim checks

- The checker distinguishes a report of what happened from a ban,
  permission or ability. It checks which action a ban covers and whether
  an instruction lost a prerequisite from a list.
- Exact rules such as “the limit must not be zero” remain readable when
  the evidence reader treats a written number as a value.
  The checker also compares written counts in shorter statements,
  including “filed once” and “filed twice”.
  It checks for a missing zero in a report and a missing count in a rule.
- Dates and actors stay with the action inside a description, including
  forms such as “the report we reviewed on Friday”. The check also
  recognizes a signed document as an object when the recipient moves.
  In “The builds we tested on Monday failed on Wednesday”, the failure
  still belongs to the builds on Wednesday.
- Short names have to match the cited words. The checker recognizes
  initials such as “QA” for “quality assurance” and “TTL” as an
  expiration duration. A matching number alone cannot justify a label.
  An exact excerpt that begins with an abbreviated heading can retain
  that heading after an attribution such as “guidance per QA”.
  In a rate such as “requests per IP”, the excerpt needs the numerator.
  The checker uses common meanings and definitions in the quoted text.
  Matching initials alone cannot turn “manual file archiving” into “MFA”.
  Shortening an organisation's name keeps the full name in the citation.
  Labels and filenames keep their spelling even without quotation marks.
  An instruction to display “SSO” on a button requires those letters.
- A list of conditions can include actions and states. The checker
  looks for missing requirements even when the last comma is absent.
  It also checks who signs or reviews which item and which action
  follows a reordered list.
  An exact conditional instruction can still be quoted when it mentions
  a possible success or failure.
  A summary that takes the condition from one rule and the action
  from a second rule can be rejected even when it quotes both rules.
- A restatement must preserve who acts and who receives the result, even
  when their job titles have several words. Checks also cover recurrence
  rates, time windows and the order of a task and its prerequisite.
  When instructions share a sentence, the check compares each action
  with the item it affects. “Renew the permit and cancel the membership”
  cannot justify a request to renew the membership.
- When one action covers several items, the English checks compare
  the amount and destination for each item. Lists joined by “respectively”
  carry an order. A shorter statement must keep the original pairing.
  A field and its value after a colon can describe a single object.
- The English action check now compares verbs across changes in tense
  and form. For example, “the exporter is retaining invoices” cannot
  support “the exporter purges invoices”.
  The check covers short statements and changes between active and
  passive voice. It checks the recipient when the object moves and
  distinguishes “no longer” or “not anymore” from both “never” and
  an ordinary negative that says nothing about earlier practice.
  These checks cover phrases such as “nightly test results”, where a
  noun can look like a verb. The reader also checks whether the person
  doing or receiving the work appears only in a different clause or
  sentence. When a phrase such as “for validation” moves to the other
  end of the sentence, the check still compares the action. A request
  to split a file cannot support a claim that asks to merge it.
  The check also covers a short phrase between the subject and verb
  and a command that leaves out an introductory purpose.
  Shortening a sentence can omit a recipient. It cannot turn that
  recipient into the sender. A clause describing what the recipient
  did is checked against that person’s own action. The checks also
  cover people with shared titles, statements about a report made to
  another person and a team name such as “finance and operations”.
  When a summary drops a recipient after a plural subject, the
  original sender still has to be the one who acted.
  The check also ties a sender to the topic of the message, even when
  the recipient sends a different message in the same sentence.
  It compares the main action when a summary leaves out a description
  in commas, parentheses or dashes, omits a relative clause or moves
  a qualifier ahead of a file path.
  A literal provenance label in an exact quotation keeps its original
  meaning and cannot confer a stronger verification tier.
- The support check now catches reversed conditions such as “only when
  retries are enabled” becoming “only when retries are disabled”.
  It checks the main instruction separately from the condition and
  takes account of joined settings, qualifiers and number words.
  Reopening a note also checks its conditions against the cited text.
- A typed correction to a setting can replace an older value even when
  its verb changes and the statement ends with a condition such as
  “when batching is active”. The correction keeps its own citation.
  A qualifier such as “for shard 3” can identify a measurement. For
  example, the set count and use count for that shard stay separate
  when both readings include the same condition. This includes a
  count during a named time range or a reading such as “at most 4”.
  A number at the end of a label or a range identifying a group of
  workers can also distinguish measurements. The check covers decimal
  ranges, units and locations following a numbered label.
- The English time checks distinguish “by Friday”, “on Friday” and “after
  Friday”. Restating the same instruction must also keep its deadline.
  A worker cannot supply a deadline from an unrelated clause. Fold treats
  a later correction to that timing as a change. Adding a day, clock time
  or period such as “this week” to an instruction keeps the new version.
  Two different dates can describe separate occasions.
- Rewording an instruction must preserve how often it repeats. A later
  instruction adding or removing a schedule can replace the earlier one.
  The checks distinguish “send the report weekly” from “send the weekly
  report”.
- A description such as “signed invoices” does not turn an instruction
  into a past event. Reports of past work also retain binding deadlines,
  time limits and schedules.
- A memory map checks its episode summaries and optional decisions
  together. It can leave out a conflicting bullet while keeping the
  separate supported note. [Retrying a failed compilation](docs/upgrading-existing-runs.md#retry-a-failed-memory-map)
  also retires obsolete, unsent map entries from the queue.
- A bracketed assertion must match the evidence, even before a verbatim
  quotation. Unknown task labels render as `work` in a memory map.
- A corrected setting can replace its earlier value when the wording changes
  from, for example, “configure” to “set”. After sync, summaries based on the
  old setting disappear from current results. A fresh `replay --refold`
  uses the original speakers when comparing the two statements.
- Long statements about different actions or measurements remain separate
  even when they share most of their words. For example, a run count and a
  set count can each have their own current value.
- Map prompt `map.v1/p15` lets a dense unit return more than five distinct
  findings. A worker can quote one whole visible sentence of 21 to 40 words and
  up to 420 characters when a shorter excerpt would drop a needed qualification.
- One shared support check compares every generated statement with its quoted
  evidence. It checks values, units, subjects, polarity, conditions,
  quantifiers, modality, outcomes and quoted option values. It also checks
  for changes to who acts, what they do, who receives the result and where a
  rule applies, including deployment environments, regions and recurring
  day restrictions. Actions are checked in passive sentences and after
  plural or collective subjects. A related word elsewhere in a sentence
  cannot justify changing its recipient. A supported paraphrase is labeled
  `chat_extract`.
- The support check keeps a negation, deadline or requirement with the
  action it describes. A later clause no longer changes “did not build
  or test” into a claim of success. Descriptions of the subject can
  include a separate action with its own actor and deadline.
- The reader checks which event a date belongs to in short descriptions
  such as “the draft approved on Thursday went live on Friday”. It also
  checks the separate times of actions that share a subject, as in
  “the flight departed on Monday and arrived on Tuesday”. For repeated
  actions it checks which stop, payment or other object each date belongs to.
- The checker distinguishes a reported action from permission, a requirement
  or a ban on that action. It also checks whether a summary reports a request,
  plan, attempt or refusal as a completed action.
- A condition naming several prerequisites keeps each one, even when
  the writer omits a comma before the instruction. A file path can
  identify a setting without changing the meaning of the main action.
- The same checks cover lists following “only after” and actions such
  as signing a build and verifying its contents. A summary can reorder
  a complete list when doing so preserves each requirement.
- The reader checks how many times a command should run and what a rate
  applies to. For example, “50 MB per user” and “50 MB” describe
  different limits. A unit or label cut out of its context cannot
  serve as a source heading.
- The reader checks both parts of a limit such as “five exports per
  workspace per week”. It also checks for missing items in a list of
  requirements and changes to a field's literal display name.
- Workers see long turns as exact parts and tool results with a typed status.
  Profile-like turns are withheld from every reader that is not explicitly
  private.
- Pull and direct workers drop invalid candidates when a valid one survives in
  the same unit. Migration 012 records text-free receipts for pruned candidates
  and withheld turns. After you explicitly trust a worker with private material,
  the next incremental run revisits conversations whose receipts recorded
  withheld turns.
- Names, residence, age, birth dates, family and personal contact details count
  as identity claims. Only the user's own complete typed statement can reach an
  explicitly private reader.
- A preference written in French, Spanish, Portuguese, German or Italian is
  promoted only when one typed turn states exactly that preference as one plain
  sentence.
- Withdrawn evidence is removed from worker input at planning, claim, submit,
  commit and audit time. A submission that saw evidence withdrawn during its
  lease returns `accepted: false` and its healthy units are reissued.

### Project knowledge

- Each fact is its own decision record. Fold checks meaningful changes before
  similarity on every path, including model proposals.
- Fold keeps a request or plan and a later account of the work separately
  searchable, including when the amount completed differs from the target.
- An older restatement, an unconfirmed assistant contradiction or a claim with
  unknown authorship stays in history without replacing current knowledge.
- A summary withdrawn when an underlying decision changes can no longer keep
  the old value current in a project report or raw search result.
- A clear typed denial of a founding role wins in both import orders. A later
  affirmation is held as `contested_role` for human review.
- A fix closes an open question only when the problem words match and the fix
  is not older than the problem.
- Evidence withdrawn after Map never reaches a Fold proposer. Its candidate is
  recorded with the reason `withdrawn_before_fold`.
- Migration 010 records a durable outcome for every active decision. Invariant
  `I17` checks those outcomes and `I18` checks that generated claims restate
  their evidence. Both apply to runs planned by this release.

### Delivery

- An ordinary replacement waits for its new copy before the old copy is
  withdrawn. Denials, privacy increases, suppressions and liveness withdrawals
  take effect immediately.
- New deliveries record a fingerprint of their destination. `sync` reports
  `owner_mismatch` when a route or `[sink]` now points elsewhere and `unrouted`
  when no route remains. Both keep the work queued and set `ok` to false.
- The Markdown vault journals every write in `.aitopsy/index.journal` and
  serializes writers with `.aitopsy/index.lock`. After an index loss, an
  unproven note blocks overwrites and withdrawals until a byte-identical
  re-delivery or a manual resolution.
- Search serves a delivered note only while its local copy matches the board's
  receipt. An edited copy is withheld and reported as `edited`.

### Proposals and reports

- Personal or untyped text never becomes a rule, skill or command proposal.
- The MCP briefing checks open questions against their original evidence and
  project. It skips an unsupported question or one that would need to be
  cut short. The compiler checks the operator's workspace restrictions before
  preparing a rule proposal.
- A proposal that touches withdrawn or restricted evidence is hidden from
  `proposals`, `apply`, both reports and the MCP briefing. An applied proposal
  can still be reverted.
- A skill gate lists checks that passed in at least two sessions. `D10` needs a
  passing result inside the claim's episode. `D12` treats only the home
  directory and user-level harness folders as global policy.
- `report --tier0` uses the same proposal grouping and visibility as a full run.
- Reports re-check every active decision and open question against its frozen
  evidence before rendering. Unsupported, hidden-only, mismatched, disputed,
  personal and unproven rows are withheld and counted by reason. Restricted
  workspaces from the current configuration are filtered from every branch and
  never scanned. Decisions carry their `tier`, and the HTML shows full
  statements.

### Sources

- New first-party readers for Grok Build session logs (`grok_build`) and Claude
  Desktop local agent sessions (`claude_desktop`). See
  [local session readers](docs/local-session-readers.md).
- Web exports keep declared conversation ids. A missing id becomes
  `anon-<digest>` and an id shared by different conversations becomes
  `<id>@<digest>`. Numbered export files are read as one group.
- Hidden messages, reasoning and structured Grok blocks keep their visibility.
  A Claude Code message with several blocks becomes several records.
- Discovery filters names before applying its caps and reports
  `discovery_truncated` when a limit may have skipped sources. Restricted paths
  are counted and never listed.
- Snapshots use manifest format `aitopsy.freeze.v2`. An unreadable file stops
  its store with `snapshot_incomplete`. A damaged cached snapshot raises
  `snapshot_damaged`. Antigravity Markdown documents keep their last sentence
  even when the file ends without a newline.
- Read-only commands open a sealed profile copy in SQLite immutable mode. A
  doubtful copy is refused with `read_refused` (exit `3`). Write commands
  refuse a sealed directory.

### Upgrade notes

Back up the state directory, configuration and every local knowledge store
together before the first write command. The next write applies migrations
010 through 017. Read-only commands never migrate. To roll back, restore the
whole backup set and use the matching earlier build.

- When an earlier release re-imported a changed transcript, some withdrawals
  could refer to the wrong message. Read-only search withholds the affected
  conversations. Migration 013 records these holds without changing earlier
  ranges or citations. Even an earlier append may require this precaution.
  See [carrying withdrawals](docs/carry-withdrawals.md).
- The normalizer version `norm.v7`, the new snapshot format and the decoder
  digest cause one full re-read of each selected store. Conversations whose
  worker view is unchanged are reused without new mapping. Re-read earlier
  Claude Code sessions before importing copies from a different folder.
  The new reader can use hashed message IDs to protect shared turns even
  if the original folder is later removed.
- Some web-export conversations receive a new id once and are mapped again.
  Update any `--exclude` pattern that names an old id.
- Cached `map.v1/p14` answers are not reused. Unfinished packs are asked again.
- Stricter checks can hold older notes at delivery. A hold leaves earlier
  remote copies in place.
- Envelopes queued before this release have no destination fingerprint and are
  counted as `owner_unverified`. Keep the original `[sink]` configured until
  their withdrawals clear. Never repoint a route that has pending work.
- Canonical documents synced before migration 011 need one
  `aitopsy federate-specs` refresh before search serves them.
- Builds up to 0.1.0 pinned a prompt seen in five or more sessions as
  `harness_injected`. Plan a new run while the sources are on disk to review
  those prompts with `review-repeats`.

See [Do I need to import my conversations again?](docs/upgrading-existing-runs.md)
for the read-only checks to run first.

### Known limits

- The support, personal-detail and preference checks match words and
  patterns. They can reject honest paraphrases and miss indirect wording. They
  cannot establish that a statement is true or that its meaning follows from
  the evidence.
- `UNACCOUNTED == 0` means every unit received a disposition. It does not
  measure how many useful facts were extracted.
- Duplicate detection works inside one normalization chunk. A re-export of the
  same history in a separate archive can be mapped again.
- Pins written before this release carry no typed tool status, so lessons and
  checks that depend on it read as unknown for older runs.
- A lesson records an observed order of events. It does not prove that the
  change caused the passing check.
- `scripts/usefulness_benchmark.py` measures generated sessions and a
  copy-only fixture worker. It says nothing about model quality on real
  history.
- Aitopsy does not watch files in the background. A schedule answer activates
  nothing on the host.

## 0.1.0

- Discover and snapshot supported chat stores, account for every segment in a
  frozen run, and preview local usage reports without a model.
- Extract cited notes and proposed workflows, audit source authorship and
  inspect individual evidence references. Review or retract earlier results.
- Read Antigravity transcript pairs in one pass per file. Match events before
  using expanded content and retain the correct file offsets.
- Require direct private evidence for detected personal-site and founding-role
  claims. Keep model thinking out of new mapping prompts and citations.
- Send curated documents to Markdown and SQLite. Use per-key delivery ordering,
  readback checks, and durable suppression records.
- Recover deliveries by key, including after a privacy upgrade. Hold purges
  when a canonical import is incomplete. Close test databases before Windows
  cleanup and preserve read-only shared snapshots.
- Ship a standard-library demo and release checker. Package builds exclude
  site-specific integrations and policy data.

### Upgrade notes for early users

Migration 009 adds evidence lookup indexes and updates suppression overlap
handling. Back up state before the next write command. Verification and claim
review can inspect an existing compatible board without applying migrations.
New normalization and prompt versions invalidate older caches during subsequent
processing. No automatic re-ingestion or remote deletion occurs.
