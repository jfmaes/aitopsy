# Architecture & security reference

This document walks through the `aitopsy` engine from discovery to closed-loop
improvement. It names the actual modules, constants, tables, and rule ids, so you can
read it next to the code. For the command surface see
[cli-and-config.md](cli-and-config.md). For extension points see
[plugin-abi.md](plugin-abi.md).

- [Design principles](#design-principles)
- [End-to-end pipeline](#end-to-end-pipeline)
- [Stage 0: discovery and snapshots](#stage-0-discovery-and-snapshots)
- [Authorship and identity collapse](#authorship-and-identity-collapse)
- [Privacy: parameterization, lanes, taint, airlock](#privacy-parameterization-lanes-taint-airlock)
- [The SQLite WAL blackboard](#the-sqlite-wal-blackboard)
- [Anti-lazy Map pipeline](#anti-lazy-map-pipeline)
- [Fold, Store-Diff, and Compile](#fold-store-diff-and-compile)
- [Delivery: fenced outbox and multi-route sinks](#delivery-fenced-outbox-and-multi-route-sinks)
- [Invariants I1–I18](#invariants-i1i18)
- [Utilization engine: D1–D16 → A1–A10](#utilization-engine-d1d16--a1a10)

---

## Design principles

1. **Deterministic kernel, LLM as a pure function.** The CLI owns all state, snapshots,
   leases, validation, redaction, and file edits. Every model call is an
   `InferenceRequest(input_hash, prompt_version, model_id, messages, response_schema,
   max_output_tokens, long_context)` whose `cache_key` is
   `f"{input_hash}:{prompt_version}:{model_id}"`. Responses are schema-validated and
   replayable. No worker opens the blackboard or touches user files.
2. **Zero-dependency base.** `src/aitopsy/` runs on the Python 3.11+ standard library.
   Third-party SDKs are lazy-imported inside adapters and declared as extras.
3. **A frozen coverage denominator.** Every discovered conversation and every half-open
   segment `[0,50), [50,100), …` is recorded in a ledger before inference, and must
   reach a terminal state (`UNACCOUNTED == 0`).
4. **Pointers through reduce, raw text at compile.** Map emits short claims plus
   immutable `SpanRef`s. Artifacts are compiled from verbatim pulled-back turns.
5. **Monotone privacy.** Lanes only ever move toward stricter; every egress passes an
   airlock.

## End-to-end pipeline

```text
 probe ─► discover stores (READY / DETECTED_UNSUPPORTED / LOCKED / EMPTY)
   │
 plan-run
   ├─ Stage-0 snapshot ............ sqlite backup + quick_check │ JSONL freeze │ archive unpack
   ├─ ingest ...................... authorship · secret/PII parameterization · lineage collapse
   ├─ projection .................. compartmented FTS5 (projection.sqlite)
   ├─ freeze_and_seed ............. chat_ledger + segment_ledger (denominator frozen)
   ├─ split_oversized ............. re-segment units larger than the preset's max_chars
   ├─ admit_plan .................. triage ranking · pilot · 15% headroom budget deferral
   └─ build_packs ................. ≤ 4 units per map.v1 pack, one lane/project per pack
   │
 run (backend) / work claim+submit (pull workers)
   ├─ Map ......................... validators C0–C9 · lazy-tail reslice
   ├─ audit ....................... 5% stratified FN audit · Wilson bound · escalation (≤ 3 rounds)
   └─ finalize_run
        ├─ Fold (R1) .............. chronological per-project decisions & mysteries
        ├─ Store-Diff ............. NOVEL / REINFORCES / REFINES / SUPERSEDES /
        │                           COVERED_BUT_VIOLATED / CONTRADICTS
        ├─ Compile (R3) ........... verbatim SpanRef pullback → artifacts → outbox
        ├─ Tier-0 + Tier-1 ........ D1–D16 friction → ranked A1–A10 proposals
        └─ verify level="all" ..... I1–I18 → COMPLETED | FAILED
   │
 sync ─► fenced outbox → route checks → sink + per-route embedder
 apply / revert ─► journaled patches → interventions → beta-binomial evaluator
```

`plan_run` (`pipeline/runner.py`) runs `create_run → ingest → freeze_and_seed →
split_oversized → admit_plan → build_packs` and returns status `FROZEN`. `execute_run`
loops at most `MAX_ROUNDS = 3` rounds of Map then audit (later rounds build
`map_escalated` packs with `priority_boost = 1000 × round`), and then calls
`finalize_run`. Without an in-process backend the run ends as `TIER0_ONLY`,
`TIER0_COMPLETE`, or (for `work_pull`) `AWAITING_WORKERS`.

**Board-free transcript mirror (`transcripts` / `transcripts-mcp`).** Alongside the
board-backed forensic pipeline above, `aitopsy transcripts` runs Stage-0 discovery,
read-only temporary snapshots, normalization, and PII/secret sanitization directly into a
stateless `<out>/open/<MACHINE>/` and `<out>/hidden/<MACHINE>/` Markdown tree without
creating or migrating `blackboard.sqlite`. `aitopsy transcripts-mcp` serves `<out>/open`
read-only over stdio or Streamable HTTP gated by a separate Cloudflare Access JSON file
(`~/.config/aitopsy/cf-access.json`). See [transcripts.md](transcripts.md).

---

## Stage 0: discovery and snapshots

### Discovery

`discovery/roots.py:ROOT_MATRIX` maps every built-in adapter to home-relative globs on
Linux, macOS, and Windows. Inside WSL2 the Windows profile is added as an extra root
(`AITOPSY_WINDOWS_HOME` → translated `USERPROFILE` → `/mnt/<drive>/Users/<name>`
matching `$USER` → the only profile). `--root` makes discovery hermetic: the first root
acts as the profile home, and there is no cross-mount scan. Adapters `fingerprint()`
each candidate. Unknown schema versions are reported as `DETECTED_UNSUPPORTED`, never
dropped. See [source-support.md](source-support.md).

### Snapshot methods

`SnapshotMethod` is one of `sqlite_backup`, `file_copy`, `archive_member`,
`windows_helper` (reserved; refused on hosts without it), or `immutable_read`. Adapters
pick by suffix: `.sqlite`, `.sqlite3`, `.db`, and `.vscdb` use SQLite backup; `.zip`,
`.tgz`, `.tar.gz`, and `.tar` use archive unpack; everything else uses a file freeze.

**Permissions.** `snapshot/_common.py` creates every staging directory with
`PRIVATE_DIR_MODE = 0o700` and every file with `PRIVATE_FILE_MODE = 0o600`, never
following symlinks. `place()` moves the hardened tree into its content-addressed name
with `os.replace`, and `make_read_only` then removes owner write. Snapshot ids are
`"snap-" + sha256(f"{store_id}\0{digest}")[:20]`. Each snapshot directory holds a
`manifest.json` (`aitopsy.freeze.v2`, the older `aitopsy.freeze.v1`, or
`aitopsy.archive.v1`) and a `files/` tree. The manifest format is part of the content
address, so a v1 snapshot is never adopted as the location of a newly verified one. A
snapshot directory that already exists under the same id is checked before reuse. A
damaged one raises `SnapshotDamagedError` (`snapshot_damaged`, exit `4`) and is left
untouched.

**SQLite (`snapshot/sqlite_backup.py`).** A live database is never copied file by file.
Strategies are tried in order:

1. `readonly_backup`: open `file:<db>?mode=ro` (URI) and call
   `sqlite3.Connection.backup()`. A WAL database that is verifiably frozen (no or empty
   `-wal`/`-journal`) is read with `immutable=1` instead, so no sidecar files are
   created.
2. `wal_cocopy`: copy `db` and `-wal` into a fresh private subdirectory until both
   signatures are stable (up to 5 attempts), replay the WAL in the private copy, and
   back that up.
3. `immutable_read`: lock-free read, refused when a non-empty `-wal` exists.

Retries back off `min(0.05 × 2^attempt, 1.0)` s. Final failure raises `AccessError`
with status `LOCKED`. The result is set to `journal_mode = DELETE` (one closed file),
must pass `PRAGMA quick_check` exactly (`["ok"]`, otherwise `VerificationError`), and
records a schema watermark.

**JSONL / line files (`snapshot/jsonl_freeze.py`).** Each file is copied up to its
`fstat` size at open time. By default, `.jsonl`, `.ndjson`, `.md`, `.txt`, `.history`
and suffix-less files are append logs. A trailing partial line is truncated
and reported as `partial_tail_bytes`. The Antigravity reader treats its Markdown
artifacts as complete documents, so a final sentence needs no trailing newline.
An observed change during a document copy makes the snapshot incomplete. Aider
Markdown histories remain append logs. The limits are
`DEFAULT_MAX_FILES = 200_000` and `DEFAULT_MAX_BYTES = 64 GiB` (`PolicyBlockedError`
beyond). Symlinked source directories are refused, and the walk skips symlinks, FIFOs,
sockets and devices.

Size and modification time only nominate a cached copy for hard-link reuse. Reuse also
needs proof for the cached copy (its recorded inode, length and time, or its hash for v1
entries) and for the source. The source proof is an unchanged POSIX change time on a
Linux file system whose change time user space cannot set back, for a file not modified
within 2 s of the previous freeze. Otherwise the bytes must match the recorded SHA-256.
Native Windows, WSL `/mnt/<drive>`, macOS and network mounts always compare bytes. Each v2
manifest entry records how it was proven (`copy`, `change_time` or `content`).

An admitted file that cannot be read, or a folder that cannot be listed, raises
`SnapshotIncompleteError` (`snapshot_incomplete`, exit `3`) with a count, errno reasons
and up to five examples. Nothing is placed for that store, and its cursor stays as it
was. An incremental run reports the store as an issue and continues with the others,
unless the store was named explicitly.

**Archives (`snapshot/archive_unpack.py`).** `UnpackLimits`: `max_members = 50_000`,
`max_member_bytes = 8 GiB`, `max_total_bytes = 16 GiB`, `max_ratio = 200.0` (applied
above a `ratio_floor_bytes = 1 MiB`, per zip member and for the whole archive).
`safe_member_name` rejects empty or NUL names, absolute and drive-letter paths, and any
`..` component, and every resolved path must stay inside `files/`. Symlink, hardlink,
special, and duplicate members are rejected. Streams count actual bytes
(`size_mismatch`, `total_too_large`), and files open with `"xb"`.

**Blackboard placement.** `paths.wal_unsafe_reason` and `aitopsy doctor` refuse a state
directory on `9p`, `drvfs`, `nfs`, `nfs4`, `cifs`, `smbfs`, `smb3`, or `fuse.sshfs`, or
under a WSL `/mnt/<drive>` mount.

---

## Authorship and identity collapse

### Transport-first `AuthorKind`

Every turn gets an `AuthorKind`: `human_typed`, `human_pasted`, `harness_injected`,
`assistant`, `tool_call`, `tool_result`, `peer_agent`, or `system`. It also gets a
`TrustTier`: `TRUSTED_USER`, `PEER_AGENT`, `UNTRUSTED_TOOL_OR_WEB`, or `SYSTEM_INJECTED`.
`evidence/authorship.py` trusts **transport metadata before text**:

1. An explicit adapter `author_kind`.
2. Meta flags (`is_meta`, `isMeta`, `hook_event`, `injected`, `isCompactSummary`) or a
   harness source (`hook`, `harness`, `system_reminder`, `command_output`, `injected`,
   `compaction`, `meta`) → `harness_injected`.
3. Sidechain / delegation / peer-thread markers, or a peer source → `peer_agent`.
4. Paste markers or sources → `human_pasted`. Keyboard/composer sources → typed or
   pasted by the paste heuristic.
5. The role map. Unknown roles fall back to `system`.
6. For remaining user text: peer banners and delegation envelopes → `peer_agent`.
   Injected spans (`<system-reminder>`, `<user-prompt-submit-hook>`,
   `<task-notification>`, `<local-command-stdout>`, `<command-name>`,
   `<environment_context>`, auto-loaded `AGENTS.md`/`CLAUDE.md`/`SKILL.md`/`GEMINI.md`
   blocks, hook lines) are stripped. Text that is only injected → `harness_injected`.
   Otherwise the paste heuristic decides (`PASTE_MIN_CHARS = 1500`,
   `PASTE_MIN_LINES = 25`, or a log-like share ≥ 0.5).

A cross-session backstop (`evidence/backstop.py`) looks at blocks of at least 40
characters that recur in `BACKSTOP_MIN_SESSIONS = 5` sessions. Such a block is re-tagged
as injected only if it ever appeared inside a mixed message or next to an automation
signal, such as tags, instruction files, hooks, peer markers, slash commands, hidden
transport or personal data. A block that only ever appeared on its own stays visible as
`human_pasted`. Explicit typed attestation still wins. This catches echoed instruction
files that no adapter flagged without hiding a request the user repeated by hand.
Recurrence is counted as each chat is read, and chats processed in an earlier chunk are
re-read when a block's class changes. An incremental run sees only changed chats, so a
block that is boilerplate across the whole history may stay below the threshold there.

### Three-tier identity: `Occurrence → CanonicalEvent → Episode`

| Tier | Identity | Purpose |
|---|---|---|
| `Occurrence` | `sha256(snapshot_id \0 conv_id \0 locator)[:24]`; `object_hash = sha256(text)` | One physical sighting of a turn in one snapshot. |
| `CanonicalEvent` | `sha256(session_key \0 bucket \0 text_key \0 nth)[:24]`, with `text_key = sha256(normalized lowercase text)[:32]` | The same logical turn, seen in a desktop wrapper, a CLI JSONL, and an export, collapsed into one event. The primary occurrence is chosen by `STORE_PRECEDENCE`: native CLIs (`claude_code`, `codex`, `opencode`) → IDE/desktop stores → T3 Code → official exports → `generic_export`. |
| `Episode` | `sha256(conv_id \0 start \0 end)[:24]` | A task-level span (new-task / resolved / abandoned cues, a 30-minute idle gap), with outcome `resolved`, `partial`, `abandoned`, or `unknown`. |

`session_key` is the adapter's `link_key`, else the provider session id, else the
delegation id, else the conversation id. Untrusted stores (`*_export`) never join or
link across stores.

Copies of one turn merge only when they are proven equivalent
(`evidence/lineage_turns.py`). Author class, visibility, case-sensitive text (only
whitespace and Unicode form are normalized), the command of a tool call and the typed
status (exit code, `is_error`, `truncated`, `tool_status`) must agree. A reused native
message id never merges different content. A merged human turn takes the least trusted
label of its copies. Wrapper drift merges only when it is formatting, a shorter mirror of
at least 16 characters, or a short tag the wrapper adds to every turn. Event ids keep
the formula above unless a group is split, and split groups get distinct deterministic
ids. Typed status maps onto fixed categories (`succeeded`, `completed`, `failed`,
`cancelled`, `timeout`, `incomplete`, `other`) in `evidence/status.py`. The word "done"
never reads as a success.

### Adapter `links()` and typed edges

Adapters may return typed links `{src_native_id, dst_native_id, kind, evidence}`. Edge
kinds (the `edges` table) are `lineage`, `fork`, `wrapper`, `resume`, `prefix_of`,
`derived_from`, and `supersedes`. `evidence/lineage_links.py:plan_sessions` unions
shared provider/delegation ids and trusted `wrapper` links, so a T3 Code thread folds
into the native Claude Code or Codex session it wraps. It refuses any union that would
mix two named project compartments. Every other kind becomes a graph edge (Codex
`thread_spawn_edges` → `derived_from`, Codex/OpenCode forks → `fork`, Cursor subagent
composers → `derived_from`, and so on).

Conversation-level duplicates need proof, never similarity
(`evidence/lineage_proof.py`). Each turn is fingerprinted by author kind, message kind,
case-sensitive text and material status (exit code with `0` distinct from absent,
`is_error`, `truncated`, `hidden`). Within one compartment, lane and trust class, an
identical sequence lands in `EXCLUDED_DUPLICATE_LINEAGE` (edge `lineage`) and a strict
prefix re-snapshot in `EXCLUDED_DUPLICATE_PREFIX` (edge `prefix_of`): counted, but mined
once. Trusted unknown provenance may be proven a copy of a trusted named session, never
the reverse. Forks, interior edits and changed roles, trust, lanes, negations, code case
or tool outcomes are always kept. A kept fork records its copied leading turns
(`metadata_json.lineage = {of, shared_turns}` plus a `fork` edge) so consumers can avoid
counting the copy as independent support. Proofs are hash-indexed, never pairwise.
Untrusted export timestamps never reorder an export's own structure. A fully timed native
session is ordered by UTC instant, fractions of a second included, and keeps each source
timestamp string. Untimed or invalid timestamps keep the original order, so a tool result
recorded in the same second as its call still follows it.

**Run evidence pins.** A run freezes the exact turns it used in a digest-checked pin, so
`show --run`, `replay` and later reviews read what the run read. Pins written by 0.2.0
also carry an allowlisted typed status per tool turn (`exit_code`, `is_error`,
`truncated`, `hidden`, `tool_status`) and a `call_turn` reference to the matching call,
never the command text itself. Status is recorded only while the board's events are at
the pinned revision. Older pins carry no status, so their checks read as unknown. Pins are
written in batches, the content first and the board's references afterwards, so a crash
leaves at most an unreferenced version.

### Compartment keys

`evidence/provenance.py` derives each conversation's project compartment from trusted
workspace paths (`cwd`, `workspace`, `workspace_root`, `project_root`).
`normalize_workspace_path` decodes `file://`, maps `C:\x` → `/mnt/c/x`, case-folds drive
mounts, and normalizes the path. Then:

```python
f"{slug}-{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:8]}"   # <basename>-<hash8>
f"{UNKNOWN_PROJECT}:{conv.store_id or conv.snapshot_id}"            # __unknown__:<store_id>
```

Exports cannot assert a workspace, so they land in their store's isolated `__unknown__`
compartment. Unrelated conversations of one export stay separate facts with no links
between them.

When one provider session id is claimed by two named projects, each project gets its
own conversation. The project holding the native session keeps the bare id and the other
gets `<id>~<digest>`. A conversation the board already holds evidence for stays in the
project it was recorded under. The same session seen later under another workspace gets
its own stable derived id, and moving back returns to the original id. Evidence
withdrawals carry over to the derived id. If a write would still move a conversation
between projects, the run stops with `identity.rebinding_refused` (exit `6`) before
anything is overwritten. A conversation that once held evidence and later reads as empty
or unparseable keeps its recorded evidence and adds a `recorded_evidence_kept` issue.

---

## Privacy: parameterization, lanes, taint, airlock

### Secret and PII parameterization

`policy/secrets.py` replaces credentials **irreversibly** with placeholders:
`${API_KEY}`, `${BEARER_TOKEN}`, `${DB_PASSWORD}`, `${PRIVATE_KEY}`, `${PASSWORD}`,
`<PRIVATE_IP>`, `<USER_HOME>`, and `<HOST>`. Rules include `pem_private_key`,
`putty_private_key`, `connection_string_password`, `bearer_header`, `jwt`, `github_token`,
`github_pat`, `aws_access_key_id`, `aws_secret_access_key`, `gcp_api_key`,
`azure_account_key`, `openai_style_key`, `slack_token`, `slack_webhook`, `stripe_key`,
`assignment_secret`, `private_ipv4`, `posix_home_path`, and `windows_home_path`. With
`parameterize_hosts`, the `private_hostname` rule also maps `.local`, `.lan`,
`.internal`, `.corp`, `.intranet`, and `.home.arpa` hosts to `<HOST>`. `policy/pii.py`
adds `<EMAIL>`, `<PHONE>`, `<NATIONAL_ID>`, `<CARD_NUMBER>` (Luhn-validated), and
`<IBAN>` (mod-97). Overlaps resolve by priority, then length, and secret rules win over
PII.

`redaction_events` stores only `rule_id`, `secret_kind`, `placeholder`, and
`value_hash = sha256(b"aitopsy-redaction-v1\x00" + value)`, never the value. Scans are
bounded (`MAX_SCAN_CHARS = 16 MiB`, `MAX_RAW_MATCHES = 200_000`). Exceeding a bound
fails closed (`scan.input_too_large`, exit `6`).

### Polarity-aware injection guard

`policy/injection.py` stops tool output, web pages, harness text, peer agents, and
pastes from being promoted into actionable claims. Guarded kinds are `preference`,
`policy`, `rule`, `guardrail`, `hook`, `skill`, `workflow`, `config_patch`,
`prompt_template`, and `memory_map`. A guarded claim is promoted only if one
`TRUSTED_USER` (typed) clause corroborates it on three counts:

- content-word overlap ≥ `CORROBORATION_THRESHOLD = 0.6`;
- the clause is a directive;
- it has the **same polarity**, where polarity is the parity of negation cues such as
  *no, not, never, don't, without, disable, avoid, forbid, skip*.

So *"never use `--no-verify`"* can never corroborate *"always use `--no-verify`"*.
Verdicts are `ALLOW`, or `BLOCK` with rule `injection.no_evidence` or
`injection.uncorroborated_directive`. Validator `C8_injection` applies this to every
Map candidate.

### The monotone `PrivacyLane` lattice

```text
CLOUD (rank 0)  <  LOCAL_ONLY (rank 1)  <  PRIVATE (rank 2)
lane.allows(destination)  ⇔  destination.rank >= lane.rank
```

A unit's effective lane (`pipeline/delivery.py:effective_lane`) is
`PrivacyLane.strictest(...)` over:

- the folded input floor lane;
- every resolved span lane;
- every validated candidate `recommended_lane`;
- the `privacy.bucket_floors` floor of the dominant bucket.

None of these inputs can lower the result. A model that labels a secret as
`general_dev`/`cloud` cannot override a stricter source or bucket floor. Unknown
buckets floor at `private`, and unknown lane strings are read as `private`.

### Fail-closed taint labels

`policy/taint.py:TaintLabel(lane, project_id)` travels with every payload. Unknown
provenance is pinned to `PRIVATE` in an `__unknown__` compartment. `join` refuses to mix
two named compartments (`taint.compartment_mix`). `flow_violation` reports
`taint.lane_downgrade`, `taint.unknown_provenance`, or `taint.compartment_cross`.

**Embedders** go through `embedding.embed_texts`, which fails closed:

- a missing or non-`TaintLabel` label raises `embedder.label_required`;
- the embedder lane is checked through `egress_gate(..., require_label=True)`;
- an embedder that does not accept `label=` may only be used on the `private` lane
  (`embedder.label_unsupported`).

### The airlock and `http_guard`

`policy/airlock.py:Airlock.check` scans every leaf of an outbound payload, including
keys, numbers, and nested containers (depth ≤ 32, ≤ 200,000 leaves). It blocks, in
order, on `airlock.cloud_disabled`, a taint violation, `airlock.scanner_error`,
`airlock.canary`, `airlock.residual_secret`, and `airlock.scan_bounds`. A pass yields an
`EgressReceipt`. Before it, the outer `egress_gate` rejects unparseable cloud
destinations (`airlock.bad_destination`) and origins outside a non-empty
`cloud_allowlist` (`airlock.host_not_allowlisted`).

`inference/http_guard.py` is shared by every HTTP backend, embedder, and sink:

- `parse_origin` refuses whitespace, backslashes, NUL, non-http(s) schemes, userinfo
  or `@`, empty hosts, and invalid ports.
- Allowlist entries match on **parsed origin** (scheme, host, port) plus a path prefix
  on a segment boundary. Bare hosts match the host or a subdomain on a label boundary.
- `NoRedirectHandler` turns every 3xx into an error (`http.redirect_refused`), so an
  allowed origin can never bounce data elsewhere.
- Loopback (`localhost`, `ip6-localhost`, loopback IPs) bypasses environment proxies.

An endpoint's lane comes from `endpoint_lane`: unparseable → `cloud` (fail closed);
matches `privacy.private_backend` → `private`; loopback → `local_only`; anything else →
`cloud`.

### Compartment-isolated FTS5 projection

`evidence/projection.py` writes `projection.sqlite` (`0700` directory, `0600` file)
containing `projection_turns(event_id, conv_id, turn_index, author_kind, span_ref,
project_id, privacy_lane, source_revision, policy_version, text)` and the external-content
virtual table `projection_fts USING fts5(text, content='projection_turns',
tokenize='unicode61')`, kept in sync by triggers. Only sanitized text is projected:
every column is rescanned and a residual hit raises `PolicyBlockedError`. Searches are
scoped to `privacy_lane = 'cloud' OR project_id = ?` and then re-checked, and
`__unknown__:<store>` rows are readable only from the `private` lane.
`resolve_span_single_compartment` (behind `aitopsy show`) refuses ambiguous
(`projection.compartment_ambiguous`) or conflicting (`projection.compartment_conflict`)
compartments.

---

## The SQLite WAL blackboard

`board/connection.py` opens `blackboard.sqlite` with `journal_mode = WAL`,
`synchronous = NORMAL`, `foreign_keys = ON`, and `busy_timeout = 5000`. Mutations use
`BEGIN IMMEDIATE`. `board/migrate.py` applies numbered migrations from
`board/sql/NNN_name.sql` (contiguous from `001`), each in its own transaction with
foreign keys switched off around table rebuilds and `PRAGMA foreign_key_check` required
to be empty before commit. Applied migrations are checksummed in `schema_migrations`;
editing one that is already applied is an `InvariantError`.

| Migration | Tables |
|---|---|
| `001_evidence` | `source_stores` (status `READY`/`DETECTED_UNSUPPORTED`/`LOCKED`/`EMPTY`), `snapshots` (method, digest, `quick_check_ok`, watermark), `snapshot_manifests`, `conversations` (project, branch, parent, `privacy_lane`), `events` (`author_kind`, `trust_tier`, `text_hash`), `occurrences`, `episodes`, `edges`, `redaction_events` |
| `002_coverage` | `objects` (content-addressed, inline body or external path), `runs`, `chat_ledger`, `segment_ledger` (`knowledge_verdict` `SIGNAL`/`NO_SIGNAL`), `work_packs` (fenced leases), `false_neg_audit` (`SAMPLED`/`AUDITED_CLEAN`/`AUDITED_MISS`) |
| `003_artifacts` | `project_folds` (op log), `decision_records` (`ACTIVE`/`SUPERSEDED`), `open_mysteries` (`OPEN`/`RESOLVED`), `candidates`, `artifacts` (`knowledge_doc`, `skill`, `workflow`, `hook`, `rule`, `prompt_template`, `memory_map`, `config_patch`; status `DRAFT`/`VERIFIED`/`PUBLISHED`/`RETRACTED`/`ARCHIVED`; `synthesized_code_share`), `artifact_evidence`, `sink_outbox`, `sink_receipts`, `sync_cursors` |
| `004_utilization_loop` | `friction_events` (`D1`–`D16`), `utilization_proposals` (`A1`–`A10`; `OPEN`/`ACCEPTED`/`REJECTED`/`APPLIED`/`REVERTED`/`SUPERSEDED`), `interventions` (`PROPOSED`/`SHADOW_ACTIVE`/`CANARY`/`PROMOTED`/`REGRESSED`/`REVERTED`/`RETIRED`; beta posteriors), `intervention_observations`, `telemetry_metrics`, `onboarding_state` (singleton `S0`–`S10`) |
| `005_wave5_routing_budgets_meta` | Rebuilds `chat_ledger`/`segment_ledger` to admit `EXCLUDED_BUDGET_DEFERRED`. Adds segment `char_count`, `pinned_lane`, `pinned_project`, `source_rev`; candidate `recommended_lane`, `bucket`, `sensitivity_reason`; artifact `bucket`, `project_key`; outbox `route_id`, `claim_token`; pack `est_tokens`; run `tokens_spent`, `cost_spent_usd`; conversation `harness`, `model`; event `meta_json`. Creates `episode_annotations`. |
| `006_wave8_thinking_gists_watchdog` | Adds candidate rationales, episode summaries, buckets and watchdog events. |
| `007_wave9_gaps` | Adds run evidence pins, liveness checks, retractions, source membership, incremental deltas and feedback. |
| `008_suppressions_and_canonical_docs` | Adds target tombstones, evidence ranges, the active decision view and canonical document receipts. |
| `009_evidence_overlap_and_lookup` | Any overlapping citation hides the decision. Indexes improve Fold, candidate and evidence lookups. |
| `010_decision_outcomes` | Adds `decision_outcomes` (one durable outcome per active decision, checked by `I17`), `outbox_successors` (which withdrawal waits for which replacement) and an index on `decision_records(superseded_by)`. |
| `011_canonical_scope_and_owner` | Adds nullable `project_key`, `workspace`, `route_id`, `sink_kind`, `destination`, `destination_fp` and `content_hash` columns to `canonical_docs`, plus an index. No backfill. Rows synced earlier are served after one `federate-specs` refresh. |
| `012_map_omission_receipts` | Adds text-free Map submit receipts, pruned-candidate omissions and per-turn omissions (see [map-receipts.md](map-receipts.md)). |
| `013_withdrawal_upgrade_holds` | Adds whole-conversation holds when an older scan may have displaced withdrawn messages, then indexes `run_evidence_pins` by conversation and revision. |
| `014_pruned_evidence_privacy` | Records restrictions on located excerpts in `evidence_restrictions` and links urgent withdrawals to the run that required them in `outbox_privacy_retracts`. See [Map receipts](map-receipts.md). |
| `015_codex_thread_history` | Adds the Codex thread ownership tables: `codex_thread_claims` (one immutable owner per thread id), `codex_thread_blocks` (chats never read again), `codex_prompt_claims` (one store per prompt both the prompt log and the thread-history database hold), `codex_thread_receipts` (how each chat was last settled) and `codex_thread_state`. Text-free. See [source support](source-support.md). |
| `016_codex_thread_undo` | Adds `codex_thread_undo`: what the board recorded for a thread-history chat right before a run replaces it, kept until that run freezes; a row left by a run that never froze is put back before the next run decides anything. |
| `017_codex_thread_wraps` | Adds `codex_thread_wraps`: every thread a blocked chat was found to hold or wrap, so that a withdrawal recorded on the blocked chat later reaches the thread-history owner of each of them. |

Migrations 010 to 012 only add tables, columns and indexes. Migration 013 checks
withdrawals in the same writer transaction as the index change. It keeps all
existing rows. Migration 014 adds two tables and their indexes. Earlier submissions did
not record the requested restrictions separately, so the migration cannot
recover them. Migration 015 adds five empty tables, three triggers and one index. The earlier
migrations and their checksums are unchanged.
Write commands apply pending migrations.
Read-only commands (`doctor`, `verify`, `replay`, `search`, `show`, `lessons` and the
review commands) open older boards in place without migrating them.

### Ledger states

Non-terminal: `PENDING`, `LEASED`, `RETRY_PENDING`. Terminal: `MAPPED_SIGNAL`,
`MAPPED_NO_SIGNAL`, `EXCLUDED_DUPLICATE_LINEAGE`, `EXCLUDED_DUPLICATE_PREFIX`,
`EXCLUDED_USER`, `EXCLUDED_PRIVATE_DEFERRED`, `EXCLUDED_BUDGET_DEFERRED`,
`EXCLUDED_EMPTY`, `UNPARSEABLE`, `QUARANTINED`. Only three terminal states may re-queue
to `PENDING`:

- `MAPPED_NO_SIGNAL`, on a false-negative audit miss;
- `QUARANTINED`, on release;
- `EXCLUDED_BUDGET_DEFERRED`, on re-admission with a larger budget or `--preset deep`.

`EXCLUDED_PRIVATE_DEFERRED` (a private lane with no `private_backend`, or an airlock
refusal) is final for the run.

The worker checks the projected conversation against the event ledger before
use. A missing, extra, changed or relabelled row defers the conversation
with `airlock: projection_mismatch`, even when the revision is unchanged.
That check also covers withdrawn passages used to detect repeated text
in a different segment. The reader can reuse the comparison within an
unchanged pair of committed snapshots. Inside a caller's transaction it
checks again because a rollback can invalidate a previously successful
comparison.

### Fenced work leases

`board/jobs.py:claim` sweeps expired leases and picks the next `PENDING` pack by
`priority DESC, created_at, pack_id`. It increments `fence` and `attempts`, and mints
`lease_token = sha256(f"{pack_id}:{fence}:{worker}")[:32]` with a TTL of
`DEFAULT_LEASE_TTL_S = 900`. Release, defer, and submit are compare-and-swap on
`state = 'LEASED' AND lease_token = ? AND (fence IS NULL OR fence = ?)`, so a stale
worker can never overwrite a newer lease (`LeaseError`, exit `5`). Re-submitting an
identical payload hash is an idempotent no-op. After `DEFAULT_MAX_ATTEMPTS = 3`, units
go to `QUARANTINED`. Transient backend errors (timeouts, 408/425/429/5xx) refund the
attempt and back off `min(8.0, 0.5 × 2^(streak−1))` s. 20 backend errors abort the
round.

### Fenced transactional outbox

See [Delivery](#delivery-fenced-outbox-and-multi-route-sinks).

---

## Anti-lazy Map pipeline

### Map warnings and stops

Direct runs with at least 64 packs select 32 initial packs (G1). The sample
follows each original segment through any retry pack. G2 checks rolling windows
and cumulative results. High quarantine rates (above 12% for G1, 20% for a
rolling window or 8% cumulatively after 100 outcomes) produce warnings.
Concentrated kinds, low entropy and fewer than three buckets also produce
warnings when there are enough candidates. These are investigation prompts.
The kernel records the measurements in `watchdog_events` and accepts a
`WARNED` gate when resuming.

A window with quarantines and no successful mappings stops the run. The same
applies when one repeated validation check, exhausted backend failure or
expired lease accounts for a strict majority of mapped and quarantined units
combined. A repeated check must appear on an earlier retry and on the terminal
receipt. A unit counts once per check. A validated `MAPPED_NO_SIGNAL` is a
successful mapping. Finalization checks for these failures even on small runs
and pull-worker runs that skip the direct backend's windows. Those runs also
report category warnings at completion.

The existing privacy, citation, abnormal signal-rate and duplicate boilerplate
checks remain in force. Only verified work can be published. See the
[retry contract](map-receipts.md#mixed-submissions-and-the-retry-contract).

### Global signal triage

`pipeline/triage.py` scores every unit without a model:

```text
score = 1.0 + 0.02·turns + 3.0·corrections + 2.0·errors + 2.0·git_rule + 0.5·min(commands, 10)
```

Units are ordered by score (descending), then `conv_id`, then segment. Triage only
**orders** work; it never drops a unit. `third_of(turn)` splits each unit into
positional thirds, which the lazy-tail check uses.

### Budget engine

`pipeline/pack_builder.py` presets (`PackPreset(name, max_units, max_chars, audit_rate)`):

| Preset | Max units / pack | Max chars / pack | FN audit rate | Default token cap |
|---|---|---|---|---|
| `fast` | 4 | 48,000 | 5% | 250,000 tokens for metered modes (`work_pull`, `cloud`) when no budget is set |
| `balanced` | 4 | 80,000 | 5% | none (bounded by `max_tokens_per_run` / `budget_usd`) |
| `deep` | 4 | 140,000 | 10% | none |

`pipeline/budget.py` estimates `chars // 4` input tokens of the rendered worker input
plus `600` output tokens per unit, plus `700` prompt-overhead tokens per pack
(`CHARS_PER_TOKEN = 4`). The estimate is approximate. Planning renders each unit for the
configured reader (`estimates.reader` is `private` or `ordinary`), and every claim
renders and estimates the pack again for the worker that claims it. A pack that no
longer fits after a change of worker trust is deferred visibly, and a downgraded reader
gets a pack rendered without the private turns. `admit_plan` ranks claimable units by triage score.
With `--pilot` it keeps the top `ceil(pilot_fraction × n)` (default 3%). It admits
units until `int(max_tokens × (1 − 0.15)) − spent`, keeping **15% headroom** in reserve
for escalations and retries. Every unit that does not fit is visibly deferred as
`EXCLUDED_BUDGET_DEFERRED` (reason `budget: over max_tokens_per_run (15% headroom
reserved)`), never silently skipped. At run time `admit_pack` and the metered backend
refuse to overspend (`BudgetExceededError`, exit `6`). Pull workers report `usage`
in their submission, falling back to the pack estimate.

### Packs

Each pack holds at most 4 units of **one** compartment (`lane`, `project_key`), so
lanes and projects never mix in a prompt. Pack ids are
`"pk_" + sha256(run_id:kind:units:generation)[:20]`. Kinds are `map`, `map_tail`
(lazy-tail reslice, priority `10_000`), and `map_escalated` (audit escalation). Each unit
carries a **tail-receipt challenge**: a seeded turn
(`seed = sha256(f"{pack_id}:{unit_id}")[:16]`) drawn from the final 15% of the unit's
characters (`TAIL_FRACTION = 0.15`). The worker must quote that turn's first
`RECEIPT_WORDS = 8` words exactly. The worker sees the turn index and seed, never the
expected words. A long turn is rendered as several exact parts; the receipt echoes its
first part, the row the payload marks `is_tail_challenge`. Worker input, tool `status`,
reader privacy and omission receipts are described in [map-receipts.md](map-receipts.md).

### Validators `C0`–`C10`

`pipeline/validators.py` checks every `map.v1` submission. It has 8 core anti-lazy
gates (`C1`–`C8`), plus schema, classification and evidence checks.

| Gate | Rule |
|---|---|
| `C0_schema` | `schema == "map.v1"`, a matching `pack_id`, well-typed dispositions and candidates. |
| `C1_bijection` | `dispositions[]` covers the leased units exactly 1:1, with no extras or duplicates. A worker may only answer `MAPPED_SIGNAL`/`SIGNAL` or `MAPPED_NO_SIGNAL`/`NO_SIGNAL`. |
| `C2_tail_receipt` | `tail_receipt.turn` equals the challenge turn, and `first_words` equals its first 8 words (normalized). |
| `C3_quote` | A `SIGNAL` unit has at least one candidate. Each quote comes from one visible, quotable part of one turn (never across two parts). The usual range is 8–20 words. Complete typed self-reports and short typed corrections allow 3–40 words and at most 300 characters. One whole visible sentence of 21–40 words and at most 420 characters is accepted when the claim repeats it byte for byte, it carries a technical anchor and it keeps a qualification a shorter excerpt would cut (`pipeline/whole_sentence.py`, refusal codes `quote.whole.*`). This exception never covers questions, drafts, list items, commands, code, tool output or personal details. The locator prefers the most trusted single turn and, inside one visible turn, an exact literal occurrence over a case-insensitive or formatting-tolerant match. The kernel resolves the original bytes at the part's own offset and re-mints the `SpanRef`. |
| `C4_specificity` | Known `kind`. Claim of 1–40 words, no filler, and at least one literal anchor (path, command, identifier) that occurs in the cited turn (`preference` is exempt from the anchor rule). |
| `C5_lazy_tail` | **Not a rejection: a reslice.** If all candidates sit in the first third, the unit has ≥ 9 turns (at least 3 human/assistant), and the last third still shows errors or corrections, the unit's tail is re-queued as a `map_tail` pack. A later `NO_SIGNAL` on the tail keeps earlier signal (`preserved_signal`). |
| `C6_gist` | `NO_SIGNAL` units give ≥ 2 distinct `gist_terms`, at least 2 of which are in the unit's top-20 TF-IDF terms, so "nothing here" must still prove the unit was read. |
| `C7_episodes` | `episodes[]` is required, outcomes are valid, and spans are clamped to the unit. With ≥ 2 human turns, episodes must cover ≥ 80% of them. |
| `C8_injection` | Guarded claim kinds must pass the polarity-aware injection guard. |
| `C9_classification` | `recommended_lane` ∈ `cloud`/`local_only`/`private`; `bucket` ∈ the configured buckets. |
| `C10_grounding` | Detected profile claims require an explicitly private reader and a complete, verbatim first-person statement from one typed turn. Generated hosts must be grounded in the citation. |

Pull workers and direct backends prune alike: an invalid candidate (`C3`, `C4`, `C8`,
`C10`) is dropped when a valid sibling survives, and every pruned candidate is counted in
the reply and in `map_candidate_omissions`. Each remaining violation releases the lease with reason `validator: <ids>` (`RETRY_PENDING`, or
`QUARANTINED` after 3 attempts), invalidates the cached response, and raises
`VerificationError` (exit `4`).

### 5% stratified false-negative audit

`pipeline/audit.py` samples `MAPPED_NO_SIGNAL` segments at
`max(preset.audit_rate, onboarding.audit_rate)`. Strata are `f"{store_id}|{length}"`
(`short` ≤ 20 turns, `medium` ≤ 100, `long`), and at least one sample is drawn per
stratum, ordered by a seed-stable hash. A judge (the backend, or the Stage-0 heuristic)
marks each sample `AUDITED_CLEAN` or `AUDITED_MISS`. A miss re-queues the segment to
`PENDING`. For each stratum the Wilson upper bound (`z = 1.96`) of the miss rate is
computed:

```text
p = m/n;  ub = (p + z²/2n + z·sqrt(p(1−p)/n + z²/4n²)) / (1 + z²/n)
```

Strata with `ub > 0.10` are re-sampled at `rate × 4` and their misses re-mapped as
`map_escalated` packs, for up to 3 rounds.

---

## Fold, Store-Diff, and Compile

### `R1`: chronological Project Fold

`pipeline/fold.py` folds candidates per project (`UNKNOWN_PROJECT` for none) in
timestamp order into an append-only `project_folds` log. The op kinds are
`ADD_DECISION`, `SUPERSEDE`, `OPEN_MYSTERY`, `RESOLVE_MYSTERY`, and `NOOP`. Each fact is
its own decision record. A legacy multi-bullet record is compared bullet by bullet, and
an update rewrites only its own line.

- **Statement comparison.** `pipeline/fold_semantics.py` sorts a pair into the same
  fact, an update or distinct facts. Changed numbers, units, signs, comparison operators,
  outcomes, direction words, quoted values, polarity, certainty, swapped roles and
  changed quantifiers or modal words make an update. A different setting, file or
  case-sensitive identifier is a distinct fact. A dropped or added alternative,
  condition or limitation keeps both statements current. Meaningful changes are checked
  before similarity on every path. `pipeline/fold_index.py` finds related decisions
  through their word sets with exact bounds and no cut-off, so the result matches a full
  scan.
- **Authority guards.** Stricter-lane evidence gets its own decision. Unknown-provenance
  chats relate only within one conversation. An older restatement imported late is kept
  as history (`stale_restatement`). An assistant-only claim cannot replace an
  instruction the user typed (`unconfirmed_contradiction`). A claim whose authorship
  cannot be read from the citing run's frozen evidence cannot replace a typed decision
  (`unclassified_authority`). Replacement cues such as "instead of" supersede only when
  they name the replaced subject.
- **Founding roles.** `pipeline/fold_roles.py` parses plain founding-role declarations.
  A typed denial retires every affirmation it clearly covers, in either import order. An
  affirmation that a current denial covers stays in history, and a newer one is held as
  `contested_role` for human review. Uncertain relations become `contested_role` and
  retire nothing.
- **Open questions.** `pipeline/fold_mysteries.py` lets a fix close a mystery only when
  the problem words match beyond shared paths or anchors, the fix is not older than the
  problem and the best match is unique. "Not fixed by" or "resolved by itself" never
  count. A fix that binds to nothing becomes a decision.
- **Withdrawn evidence.** `pipeline/fold_withheld.py` re-reads the board before every
  request. A candidate whose evidence was withdrawn after Map is recorded as one `NOOP`
  with reason `withdrawn_before_fold` and never reaches a proposer. A withdrawal that
  lands during a model call discards that answer and its cached copy. `replay --refold`
  reuses the run's recorded withdrawals. Its temporary board restores the
  original speaker of each cited turn for the selected run and earlier
  decisions. It checks rewritten sources through the read-only projection.
  A newer assistant suggestion cannot displace a user's instruction merely
  because the replay lacked authorship data.
- **LLM proposals (`fold.v1`).** `fold_checks.check_op` validates them strictly: known
  kinds, candidate ids drawn from the input, `span_refs` a subset of the op's own
  candidates' refs, live targets, and every candidate covered exactly once. A model
  cannot drop a candidate with an empty `NOOP`, merge conflicting facts or compartments,
  or reword a statement in a way that changes a literal, anchor, polarity or order. A
  proposed `ADD_DECISION` must match what the deterministic folder decides. A proposal is
  applied only if the fold sequence has not moved. Anything invalid falls back to the
  deterministic folder.
- **Citation-drop protection.** `enrich` overrides every applied op, whatever proposed
  it: `span_refs` becomes the **union** of the op's refs and every contributing
  candidate's `span_ref`, and `floor_lane` becomes the strictest of every candidate's
  source lane and `recommended_lane`. An LLM that drops a citation therefore cannot
  drop the lane that citation carried.

Personal self-reports take a deterministic path. Fold requests omit them from
both candidates and prior context. Exact repeats may add supporting references.
Technical notes must keep every generated domain grounded in the cited material. A
resolved mystery's answer also becomes a decision, so the cause and the fix stay
retrievable with their own evidence.

### Store-Diff and `COVERED_BUT_VIOLATED`

`pipeline/store_diff.py` compares each claim against prior artifacts, active decisions,
and your instruction files (`AGENTS.md`, `CLAUDE.md`, ...), scoring
`2 × anchor_overlap + jaccard`. The comparison is advisory. It explains and proposes, and
it never vetoes an active decision. It compares only live, delivered items of the same
project and never marks a changed value or polarity as a duplicate. An instruction file
governs only the workspace it sits in. Only the home directory and user-level harness
folders count as global policy, and a rule file in another checkout never becomes a
proposed edit for the current project.

| Verdict | Condition |
|---|---|
| `NOVEL` | No overlapping store item. |
| `CONTRADICTS` / `SUPERSEDES` | Opposite negation polarity with anchor overlap (`CONTRADICTS` against an instruction file). |
| `COVERED_BUT_VIOLATED` | Highly similar to an **instruction**, and the claim carries a correction or a violation cue. The rule exists, but agents keep breaking it. |
| `REINFORCES` | Highly similar to existing knowledge. |
| `SUPERSEDES` | A supersede cue against non-instruction knowledge. |
| `REFINES` | Anything else related. |

`COVERED_BUT_VIOLATED` claims become `D12` friction events (`RULE_VIOLATION`, rung
`emphasized_rule`), and an `A2` patch is previewed that re-states the rule as
`IMPORTANT: …`. Independently, the corpus `D12` detector matches rule predicates from
`AGENTS.md`/`CLAUDE.md` against the commands that were actually run. Once a rule is
broken ≥ 3 times across ≥ 2 sessions, it climbs the escalation ladder
`prose_rule → emphasized_rule → checklist_skill → advisory_post_hook →
blocking_pre_hook`: 3 hits give a checklist skill (`A4`), and more hits give an advisory
and then a blocking hook (`A5`). Instead of repeating prose that is already ignored, the
rule becomes a deterministic, tested check.

### `R3`: verbatim `SpanRef` pullback compile

A `SpanRef` is `conv_id:turn_start-turn_end#char_start-char_end@hash8`. Turns are
inclusive, the char range is half-open over the turns joined with `\n`, and `hash8` is
the first 8 hex digits of the SHA-256 of the referenced text. `pipeline/compile.py`
compiles each `ACTIVE` decision minted by this run, skipping decisions whose candidates
are all `REINFORCES`/`COVERED_BUT_VIOLATED`:

1. Resolve every `SpanRef` through the projection and verify its hash. If nothing
   resolves, the decision counts as `unverified` and is not compiled.
2. Build the body: title, statement, and `## Evidence (verbatim pullback)` with the raw
   text.
3. Rescan for residual secrets/PII (`blocked_secret`).
4. Compute the effective lane. A `private` artifact with no private backend or opted-in
   private destination is held (`held_private`) and never enqueued. A note takes the
   strictest bucket floor and lane of every claim whose excerpt overlaps its own, and its
   kind, bucket and rationale come only from its own claims.
5. Grade the statement against its evidence with the shared support check. A paraphrase
   is stamped `chat_extract`, and an unsupported statement or rationale is held. Memory-map
   bullets keep decision and episode statements of up to 420 characters whole and leave
   out longer ones instead of cutting them.
6. Write an immutable `delivery.v1` envelope and enqueue it per route. Record the
   decision's outcome in `decision_outcomes` (`DELIVERABLE`, `HELD`, `SUPPRESSED` or
   `RETAINED`).
7. Withdraw superseded copies. An ordinary update waits (`WAIT`) until its replacement
   commits at the same destination. A denial, a stricter lane, a suppression, a liveness
   retraction or a secret block withdraws at once (`IMMEDIATE`). If the replacement is
   held for quality, the old copy stays live as `RETAINED`. A memory map that repeats a
   replaced value is withdrawn with that value's copy.

Artifacts record `synthesized_code_share`, and invariant `I4` enforces
`MAX_SYNTHESIZED_CODE_SHARE = 0.20`.

---

## Delivery: fenced outbox and multi-route sinks

`board/outbox.py` keeps one row per logical delivery:

- **Key.** `idempotency_key` is the SHA-256 of `[sink_id, (route_id,) artifact_id, op,
  payload_hash]`, and enqueue is `INSERT OR IGNORE`.
- **States.** `PENDING → IN_FLIGHT → COMMITTED | FAILED_RETRYABLE`, plus
  `FAILED_RETRYABLE → IN_FLIGHT` and `COMMITTED → RETRACTED`.
- **Claim fencing.** A claim mints `claim_token = secrets.token_hex(16)`, and every
  transition is compare-and-swap on that token.
- **Backoff and recovery.** Backoff is `min(3600, 30 × 2^(attempts−1))` s.
  `--retry` recovers stale `IN_FLIGHT` claims (older than 600 s).

The serial and parallel paths in `sinks/sync_engine.py` share the same checks
before a delivery. For each row the engine follows these steps.

1. Check the route. Load the envelope pinned to `payload_hash` and run `check_route`
   (a block leaves the row untouched).
2. Skip superseded rows. For an upsert, verify the cited evidence again before
   claiming the row. A withdrawn message in the current or pinned conversation
   can block a queued item that passed the initial checks. An unverifiable
   withdrawal or a repeat of withdrawn text yields `grounding.suppressed`.
3. Before claiming an upsert that would send content, check that the board
   and projection still match the versions reviewed in step 2. Run this
   check inside the board's write transaction. If a withdrawal arrived
   before the claim, review the item again on the updated view. Continued
   changes block the item. Commit the claim before contacting a destination.
4. Read the destination first. If `lookup()` finds the same `content_hash` and `verify()`
   passes, commit as `reconciled` without rewriting.
5. Otherwise `upsert()`, then `verify()`.

A withdrawal that commits after the claim can require a retraction.
The claim check cannot recall an in-flight request.

A crash between the remote write and the local acknowledgement therefore converges to
exactly one logical document. Delivery keys are
`["aitopsy.delivery.v2", sink, route_id, artifact]` (v1 without a route), and remote ids
are `"aitopsy-" + key[:32]`.

**Routes.** `sinks/routing.py:select_route_for_doc` picks the **first** `[[sink.routes]]`
entry that meets all three conditions:

- its buckets include the artifact's bucket;
- its lanes contain a lane the artifact's `TaintLabel` allows;
- its `options.projects` (if set) contains the artifact's compartment.

Delivery review recomputes a note's lane from today's bucket floors and from the claims
that share its words. A stricter floor, or a bucket removed from the configuration (an
unknown bucket floors at `private`), holds an older note and its pending delivery. The
same current floors apply to raw evidence in search and `show`.

`check_route` checks writes and their readbacks. Retractions use only the original
opaque key and route. A later increase in privacy therefore cannot strand an older
copy by blocking its removal. The write policy can
block with `route.bucket_not_eligible`, `sink.lane_not_accepted`,
`taint.compartment_cross`, or `embedder.lane_downgrade`. Cloud destinations also pass the
full airlock. Each route builds its own sink and embedder, and a route never inherits
`[inference].endpoint`. Rows that no route admits are reported as `unrouted` and are
never delivered.

**Sink lanes derive from the destination.**

- Local file sinks (`markdown_vault`, `jsonl_bundle`, `sqlite`, `llamaindex`) are
  `local_only` + `private`.
- Network sinks are `cloud` for any non-loopback address. On loopback they are
  `local_only`, plus `private` only with `accept_private = true`.
- `options.lanes` may narrow these lanes, but never widen them.

**Destination ownership (`sinks/ownership.py`).** Each new envelope stores `owner_fp`, a
digest of the sink family, the resolved path or the address and space, and any configured
collection, table, dataset, exec command, bridge URL, DSN variable name or plugin name. It
stores no path and never reaches the sink's document. Where a credential variable points
and a plugin's internal mappings stay outside the digest. A retract reuses its upsert's payload, so it inherits the
owner. Sync refuses an item whose sink id or destination changed (`owner_mismatch`) and
counts items with no configured route (`unrouted`). Both keep the item queued and make the
sync report `ok: false`. Envelopes written before this check are processed with the
earlier matching and counted as `owner_unverified`.

**Markdown vault (`sinks/markdown_vault.py`, `sinks/vault_index.py`).** The sink
overwrites or deletes a file only when its index proves it wrote exactly those bytes, or
when the file already holds exactly the bytes it would write. An edited note is never
overwritten. The new version goes to `*.incoming.md` and the receipt is `REJECTED`
(`user_edit_conflict`). Links, junctions and unsafe paths are never written through.
Every change is first written to a checksummed journal, `.aitopsy/index.journal`, and
writers take an OS lock on `.aitopsy/index.lock`. A restart replays the journal and
settles half-finished operations against the files on disk. Reads never take the lock.
If `index.json` disappears, the next write scans for generated notes and registers each
one as unproven. An unproven note is adopted when a re-delivery renders byte-identical.
Otherwise it gets a sidecar (`ownership_unproven`) and blocks withdrawals until it is
resolved. Search serves a recovered note after checking its current content against the
board, even without its original file hash. The sink still cannot overwrite it without
proof of ownership.

---

## Invariants I1–I18

`pipeline/verify.py` recomputes everything independently and never mutates state.
`aitopsy verify --level quick` checks `I1`, `I2`, and `I12`. `--level all` checks all
18. `finalize_run` runs `all` before marking a run `COMPLETED`.

| Id | Invariant |
|---|---|
| `I1` | `UNACCOUNTED == 0` and the chat and segment ledgers are consistent. |
| `I2` | Manifest bijection: every `DONE` pack is fully dispositioned. |
| `I3` | Candidate `SpanRef`s resolve and contain their quotes. |
| `I4` | Artifacts trace to verified pullback evidence, with `synthesized_code_share ≤ 0.20`. |
| `I5` | The false-negative audit was sampled and completed. |
| `I6` | Outbox idempotency keys recompute, lanes match their artifacts, no private artifact without a private backend, and no upsert of an unverified artifact. |
| `I7` | Zero raw secrets or PII in artifacts and candidates. |
| `I8` | Supersession is acyclic. |
| `I9` | Project fold sequences are contiguous. |
| `I10` | Artifacts and proposals conform to `artifact.v1` / `proposal.v1`. |
| `I11` | Episodes lie within their conversation's bounds. |
| `I12` | No expired leases. |
| `I13` | Object-store digests verify and the projection is complete. |
| `I14` | Candidate evidence excludes system, harness and tool-call sources. New plans require a single visible turn and exclude reasoning. Rationales pass residual checks. |
| `I15` | Strict directive candidates have typed user context and the watchdog did not halt. |
| `I16` | Each eligible group in a new plan has a verified or published map for its run, project, bucket, period and lane, or a documented exemption. Historical receipts retain project-level verification. |
| `I17` | Every active decision of a run planned with `outcome_policy = decision-outcomes.v1` has a durable outcome. Its statement matches its fold op, and a delivered artifact still matches its decision, kind, bucket and the lane of the words it shares. |
| `I18` | For runs planned with `evidence_policy = claim-support.v1`, every generated claim and kept rationale restates its frozen evidence at an honest tier. |

These invariants check extraction integrity. Use [claim review](claim-review.md)
to examine possible factual errors. Historical runs are checked against their
frozen evidence, even if a newer trust policy would decline to publish them. Runs
planned before 0.2.0 carry neither policy marker, so `I17` and `I18` do not apply to
them. Re-verifying a 0.2.0 run applies the current support rules, so a stricter rule can
report a claim that passed when it was mapped.

---

## Utilization engine: D1–D16 → A1–A10

### Tier-0 detectors (deterministic, $0, no LLM)

`pipeline/tier0.py:run_tier0_report` builds sessions from conversations, skipping
duplicate-lineage, duplicate-prefix, and user-excluded chats. It extracts features and
runs `utilization/detectors.py:run_detectors`. Single-session detectors are `D4`–`D11`;
cross-session (corpus) detectors are `D1`–`D3` and `D12`–`D15`; `D16` runs last.

| Detector | Detects | Default actuator |
|---|---|---|
| `D1` | Permission friction: ≥ 20 approval prompts for read-only command families at ≥ 95% approval | `A1` |
| `D2` | Manual prompt macro: the same prompt ≥ 5 times across ≥ 3 sessions | `A3` |
| `D3` | Exploration tax: re-discovering the same paths early in sessions, or "no such file" errors | `A8` |
| `D4` | Context starvation: an under-specified first prompt followed by misread-intent / wrong-environment corrections | `A4` (`A10` for environment guessing) |
| `D5` | Context bloat: corrections rise after compaction, or injected-text share ≥ 50% | `A7` |
| `D6` | Premature edits: editing before any read/search, followed by corrections | `A9` |
| `D7` | Ceremony without gain: ≥ 4 subagents on trivial or abandoned work | `A9` |
| `D8` | Frontier model on trivial work | `A6` |
| `D9` | Under-powered model/effort on refactor/bugfix/feature work with repair loops or false-done | `A6` |
| `D10` | False-done: a completion claim with no passing check result inside its episode, or one refuted later. Calls and results pair by typed id, and a pass needs a typed status. | `A5` |
| `D11` | Tool-failure loops: the same failing command ≥ 3 times | `A3` |
| `D12` | Covered-but-violated: an instruction-file rule broken ≥ 3 times across ≥ 2 sessions | `A5` (`A2` at prose/emphasized rungs, `A4` at the checklist rung) |
| `D13` | Dead rules: rule text injected in ≥ 3 sessions but never relevant | `A2` (retire) |
| `D14` | Abandonment clusters by task class | `A10` |
| `D15` | Cross-harness handoff tax: large pastes or handoff phrasing when switching harness | `A8` |
| `D16` | Friction-matched unused features: a feature that solves a detector that has fired, but is never used | per feature hint |

### Tier-1 semantic bridge

`utilization/tier1_bridge.py:fuse_tier1_events` feeds Map output back into the same
detector ids. Candidate kinds map as follows: `rule`/`preference` → `D4`/`A2`; `hook` →
`D12`/`A5`; `skill` → `D2`/`A4`; `workflow` → `D6`/`A9`; `config_patch` → `D1`/`A1`.
Episode-annotation corrections map as follows: `FALSE_DONE` → `D10`,
`WRONG_ENV_ASSUMPTION`/`MISREAD_INTENT` → `D4`, `SCOPE_CREEP` → `D6`, `STYLE_VIOLATION`
→ `D14`, `RULE_VIOLATION` → `D12`, `TOOL_MISUSE` → `D11`, `HALLUCINATED_API` → `D9`.
An abandoned episode adds a `D14` event. Tier-1 events are tagged `source: tier1`.

### Proposals

Every finding becomes a `Proposal` with these fields:

- `proposal_id`: `pr-` + 12 hex characters;
- `detector`, `actuator`;
- an `opportunity_predicate`;
- a preregistered `target_metric` and `guardrail_metric`;
- the always-loaded `context_token_cost`;
- up to 5 `SpanRef`s of evidence;
- a `rank_score = value × (1 − 1/(1+sessions)) − intrusion_cost`.

A proposal with a blank predicate or metric is rejected. Personal text and text the
user did not type never become a rule, skill, command or title
(`utilization/eligibility.py`). `utilization/proposal_guard.py` hides a proposal whose
evidence touches withdrawn or restricted material, including every member of its group,
the checks a skill gate cites and the evidence a cached patch was compiled from. The
guard covers `proposals`, `apply`, `compact`, both reports and the MCP briefing. An
applied proposal is never changed and `revert` still works. A skill gate lists checks
that passed in at least two independent sessions, with the command, expected outcome and
an evidence span. The preview cites the tool result of each observed check and keeps a
separate internal reference to its call, so withdrawing either part hides the proposal.
A check proves a pass only when its result is complete, typed and paired with a unique
call. A rerun that started before the failure was recorded cannot establish a fix by
itself, and unknown or reused typed ids prove nothing. Without an observed check the gate
says so.

### Actuators (`actuators/compiler_registry.py`)

Compilers are pure: they produce a patch set and never write. Targets must be relative
paths inside the chosen root.

| Actuator | Output | Default target |
|---|---|---|
| `A1` | Permission allowlist union (`permissions.allow` += `Bash(<family>:*)`) | `.claude/settings.json` |
| `A2` | Managed `repo-rules` block: add, emphasize (`IMPORTANT:`), or retire rules (≤ 150 managed lines) | `AGENTS.md` |
| `A3` | Slash command / recovery skill | `skills/<name>/SKILL.md` |
| `A4` | `SKILL.md` / prompt template with a mandatory verification gate and provenance (needs ≥ 3 distinct episodes) | `skills/<name>/SKILL.md` |
| `A5` | Stdlib stop-time / pre-tool / post-edit verification hook **plus a paired unittest**. It compiles only for `COVERED_BUT_VIOLATED` evidence whose block/allow examples pass a self-check. | `hooks/aitopsy_<id>.py` |
| `A6` | Routing / effort defaults per task class | `.claude/settings.json` |
| `A7` | Session-split nudge (`split_after_turns`), optional MCP server disablement | `.claude/settings.json` |
| `A8` | Managed repo memory map | `AGENTS.md` |
| `A9` | Plan-first workflow gate | `AGENTS.md` |
| `A10` | Habit card (≤ 2 active; the oldest retires) | `HABITS.md` |

Managed blocks are fenced by `<!-- aitopsy:begin {id} -->` / `<!-- aitopsy:end {id} -->`.
JSON patches that change nothing semantically keep the original bytes.

### Transactional `apply` / `revert`

`actuators/apply_engine.py`:

- **Preview.** For every patch, `preview()` checks that a CREATE target does not exist,
  that MODIFY/DELETE targets still hash to the proposal's `base_hash` (catching edits
  made since), that the unified diff applies strictly, and that the result reproduces
  `new_hash`. Preview never writes (`writes: 0`).
- **Commit.** Any conflict aborts with `patch_conflict`. Original bytes are stored as
  `objects/<sha256>` in a fresh journal (`ap-<UTC timestamp>-<8 hex>`, created
  exclusively) and re-verified. Each file is written atomically (`mkstemp` in the same
  directory, `fsync`, `os.replace`). Any failure restores already-written files in
  reverse order (`rolled_back`). The CLI keeps journals under
  `<state_dir>/journal/<journal_id>` and writes `cli_meta.json` **before** any board
  mutation. If the board update fails, the files are restored.
- **Revert.** Revert verifies every backup blob first. It restores in reverse order and
  **skips files the user has edited since** (current hash ≠ `new_hash`) unless
  `--force` is given; skipped files leave the journal `partially_reverted`. Files the
  apply created are deleted.
- **Line endings.** The engine diffs raw bytes and splits on `\n` only, so `\r` is
  preserved byte for byte and hashes match exactly. The rules patcher edits pure-CRLF
  files in LF and converts them back to CRLF. Mixed-ending files receive LF-only
  insertions.

### Beta-binomial closed loop

A committed proposal opens an intervention `iv-<journal_id>` in `SHADOW_ACTIVE`, with
`revert_bundle_hash = <journal_id>`. `board/interventions.py` keeps conjugate
`Beta(α, β)` posteriors (prior `Beta(1, 1)`) for the `treated` and `baseline` arms.
Every observation updates `α += successes`, `β += failures` and records
`guardrail_ok`. `prob_greater` computes the exact closed-form `P(p_treated > p_baseline)`.
Verdicts (`utilization/evaluator.py`):

- `HARMFUL`: any guardrail breach, or `P(worse) ≥ harmful_threshold` (0.80).
- `EFFECTIVE`: `P(gain) ≥ effective_threshold` (0.80).
- `INCONCLUSIVE`: otherwise.

The evaluator's `LoopPolicy` (built-in defaults: `min_observations = 10`,
`canary_min_p_gain = 0.50`, `regression_threshold = 0.10`) moves interventions
`SHADOW_ACTIVE → CANARY → PROMOTED`.
A `HARMFUL` verdict, or a rate drop greater than 10%, moves an active intervention to
`REGRESSED` and **recommends** rollback. Reverting is never automatic; it stays a
consented `aitopsy revert`. Labels default to `observational` and become `causal` only
under an explicit holdout.
