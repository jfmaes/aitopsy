# Carry withdrawals into a rebuilt profile

`aitopsy carry-withdrawals` keeps what an owner withdrew in an older profile out of a fresh
collection built from the original chats. It reads the older profile's explicit
suppressions, links them to the same chats in a fresh planned profile and records the
matching blocks there. It runs locally on the standard library only: no model, network,
worker, sink, sync, purge, patch or provisioning.

## Order of use

**If you used 0.1.0, keep an untouched copy of the old state.** Use that
copy as `OLD` before migrating it. Earlier versions could replace a chat's
events while leaving a withdrawal at its original positions. An insertion
could then move the withdrawn message to another position.

Run it in a fresh, private `work_pull` profile, after planning and before any work claim:

```bash
aitopsy plan-run --root DIR --state-dir NEW --config NEW.toml --json           # no worker yet
aitopsy carry-withdrawals --from-state OLD --state-dir NEW --config NEW.toml --json   # preview
aitopsy carry-withdrawals --from-state OLD --state-dir NEW --config NEW.toml --commit --json
aitopsy carry-withdrawals --from-state OLD --state-dir NEW --config NEW.toml --json   # additions 0
```

Check the source inventory first. A plan can account for every imported conversation
even if a whole source was unavailable. Look at `ingest.issues` and
`ingest.discovery_truncated`. For example, a busy SQLite store can report
`snapshot_failed` and leave earlier withdrawals unmatched. Wait for a consistent
backup that includes committed journal changes, then plan and preview again.
Copying just the main file while a writer is active can lose recent messages.

Review every nonzero `absent`, `ambiguous` and `unresolved` counter
(their sum is `review`) before the first `aitopsy work claim`. Packs are built at plan time,
and a withdrawal that was not recorded cannot protect a chat. If the scope changes, plan a
fresh profile with the wider scope and carry again. A second `plan-run` in the same profile
before any claim is fine. Carry again afterwards so the new conversations are covered.

`--commit` requires an explicit `--state-dir`: a default location or `AITOPSY_STATE_DIR`
is never written. A preview may use the current CLI context, but it never creates, migrates
or modifies anything there, including the board's `-wal`/`-shm` sidecars and the cache.

## What it reads

Only `OLD/blackboard.sqlite`. Never the older profile's objects, projection, cache,
configuration or any other file, and nothing is attached, migrated, copied or written.

Before SQLite opens the file, a preflight requires a regular file with a complete SQLite
header (a truncated or partial copy is refused) and refuses `-wal` content or a hot
`-journal`. The file is then opened as `file:...?mode=ro&immutable=1` with
`PRAGMA query_only = ON`, `PRAGMA trusted_schema = OFF` and `PRAGMA cell_size_check = ON`:
no lock, no sidecar, and it works on a sealed read-only mount. Because an immutable reader
would silently ignore uncheckpointed WAL frames, such a board is refused instead
(`carry_source_pending`). To use it, copy `blackboard.sqlite` and its `-wal` into an empty
scratch directory, open the copy once read-write to checkpoint it (for example
`PRAGMA wal_checkpoint(TRUNCATE)`), and pass that directory. Never checkpoint the original.
The file's identity, size and modification time must be unchanged after the read.

These are the only statements run on the older board (`SOURCE_SQL` in
`aitopsy.board.carry_source`; ID lists are passed as one JSON array parameter):

| Purpose | Statement |
| --- | --- |
| Feature detection | `SELECT name, type FROM sqlite_master WHERE name IN (SELECT value FROM json_each(?))` |
| Feature detection | `SELECT name FROM pragma_table_info(?)` |
| Evidence blocks | `SELECT conv_id, turn_start, turn_end, reason FROM evidence_suppressions` |
| Tombstones | `SELECT target_kind, target_id, evidence_digest, reason FROM artifact_suppressions` |
| Withdrawn decisions | `SELECT decision_id, span_refs_json FROM decision_records WHERE decision_id IN (...)` |
| Withdrawn artifacts | `SELECT artifact_id, span_ref FROM artifact_evidence WHERE verified = 1 AND artifact_id IN (...)` |
| Identity | `SELECT conv_id, store_id, native_id FROM conversations WHERE conv_id IN (...)` |
| Identity (since 007) | `SELECT conv_id, store_id, native_hash FROM source_chat_members WHERE conv_id IN (...)` |
| Identity | `SELECT store_id, adapter_id FROM source_stores WHERE store_id IN (...)` |
| Earlier pins (before 013) | `SELECT DISTINCT p.conv_id FROM run_evidence_pins p LEFT JOIN conversations c ON c.conv_id = p.conv_id WHERE p.conv_id IN (...) AND p.source_revision IS NOT c.snapshot_id` |
| Earlier segments (before 013) | `SELECT DISTINCT s.conv_id FROM segment_ledger s LEFT JOIN conversations c ON c.conv_id = s.conv_id WHERE s.conv_id IN (...) AND s.source_rev IS NOT NULL AND s.source_rev IS NOT c.snapshot_id` |
| Turn anchors | `SELECT conv_id, turn_index, text_hash FROM events WHERE conv_id IN (...)` |

Rows are fetched only for the conversations, decisions and artifacts the suppression rows
name, and turn hashes only for conversations with a withdrawn range. A native chat id is
hashed (SHA-256, as `source_chat_members.native_hash` stores it) as soon as it is read. No
statement, title, label, body, payload, project, cohort, path, metadata or text column is
selected. There is no option to run other SQL. Liveness retractions and retracted artifacts
without a tombstone are not owner withdrawals and are not read. Boards from schema 008
onward are supported, including 009 boards written by 0.1.0. Older boards are refused.

On these older boards the two revision comparisons return only conversation
IDs that have a range to protect. When a recorded revision differs from the
current one, the command withholds the linked chat in full. It also does this
if the board lacks the columns needed for the comparison. Those cases appear
in `ranges_unanchored` and `ranges_withheld`. Even a simple append can cause
this result. A source revision can cover several chats.

The comparison detects earlier profiles by their tables and the index
`ix_run_evidence_pins_revision`. That covers 0.1.0 and pre-release builds
through schema 012. New read-only search and citation checks apply the
uncertain holds in memory. An in-place upgrade records the whole-chat holds
in migration 013 with cohort `upgrade-withdrawals:conservative`. Existing
whole blocks, narrower ranges and evidence stay intact. The upgrade
considers explicit ranges, withdrawn decisions and verified evidence of
withdrawn individual notes. A withdrawn summary can still have other valid
citations. A transfer into a new profile handles the summary more strictly.
If you transfer from a backup, account for any withdrawals made since that
backup before running a worker.

## What it writes

With `--commit`, only `evidence_suppressions` rows in the target, through
`aitopsy.board.suppressions.record_evidence` inside one `BEGIN IMMEDIATE` transaction:
every row or none. Re-running is a no-op. Rows keep the older row's reason (when several
older rows land on one block, the alphabetically first reason) and use the fixed cohort
`carry-withdrawals`, or `carry-withdrawals:conservative` for blocks that withhold a whole
conversation rather than guess. Older cohort labels, ids and digests are
never copied. Decisions, artifacts and their tombstones are not copied either: a withdrawn
decision or artifact is carried as blocks over its verified evidence, so the new profile
never holds orphan records that could satisfy a check for something it does not have.

The target must be a fresh planned collection of this build:

* its applied migrations equal this build's migrations (never migrated here);
* at least one run, every run `PLANNED` or `FROZEN`, with nothing spent;
* every work pack `PENDING` and never leased or attempted; no ledger row leased, mapped,
  retried or quarantined;
* no candidates, decisions, folds, artifacts, decision or artifact tombstones, outbox,
  receipts, sync cursors, outcomes, map receipts, episode annotations, audits, liveness
  rows, proposals, friction events, interventions, feedback, canonical documents,
  incremental deltas or chat memberships.

The target may not be the older board under any alias (path, symlink, hard link) and may
not live inside the older state directory.

## What happens when you scan the same profile again

The regular planner and incremental scan keep the original position of a
withdrawn turn blocked. Older runs can still cite that position. Before
replacing a conversation's events, the importer also records the existing
turn digests in memory. It checks both the rendered text and the source
digest. A rendering change alone need not hide the rest of the conversation.

If the exact text moved, the scan adds a block at its new position. If the
context cannot distinguish several copies, the block covers all of them.
The ingest issue is `withdrawal_moved` and the cohort is
`refresh-withdrawals`. When the old message was edited, split or removed
and cannot be matched, the scan withholds the whole conversation. It reports
`withdrawal_held_whole` with cohort `refresh-withdrawals:conservative`.
The original reason stays attached. Both changes apply to the conversation
across runs, so a different message that occupies either protected position
may also be unavailable. A normal append leaves earlier positions unchanged.

These rules cover explicit ranges and the evidence of withdrawn decisions
and individual notes. Withdrawing one summary keeps that summary out of use.
Its other citations can still support independent claims. Transferring a
summary withdrawal into another profile uses the stricter rule below.

## When a message repeats in one conversation

A repeated message can contain the very text you withdrew at another
position. When you suppress a turn range, live and frozen readers also
withhold messages in that conversation whose complete text matches a turn
in the range. This applies even when a different speaker repeated the
message. For a withdrawn citation the reader can recognize the same
excerpt in a repeated message.

The reader checks the recorded message against the projection. If the
withdrawn position has an unreadable or inconsistent digest, the reader
can withhold that conversation until you rescan its source. A run with an
intact pin can also identify repeats within the earlier version. A run
without a pin requires proof that the live message still matches the
recorded event.

The same check applies before a queued note is delivered. A report, a
briefing or a search result can also disappear if its citation came from
an earlier version that repeated a withdrawn message. Even if the latest
version no longer contains that repeat, the earlier evidence still matters.
A reader can hide a copy already delivered to another system. To request
removal, use `suppress` on the original evidence in the profile that sent
it, then run `sync --retry`. Check the destination and its receipts.
Repeating the request after recovering a missing projection can identify
additional copies from older frozen messages. Transferring a withdrawal
into a new profile leaves the earlier profile and its destinations alone.

An overlapping note can remain in the decision history even after
the withdrawal removes it from results. If a later chat repeats the
statement verbatim, Fold can count it as already known and leave it
hidden. A new value or corrected instruction can still form a new
decision with its own evidence. Inspect the newer conversation directly
when the current notes omit a restatement you remember.

This comparison works on complete messages. A quotation embedded in a
longer reply or a paraphrase can escape the comparison. Worker prompts
have an additional screen for copied passages. A separate conversation
needs its own evidence of a shared history, as described below.

## When conversations share a beginning

A chat branch can repeat the very message the owner withdrew. Within a
project, the readers and workers check copied turns in both directions.
Withdrawing a shared message on a child can also hide it on the parent and
other children. The branches keep their separate endings. Withdrawing one
entire conversation can therefore hide part of another conversation.

The check uses recorded links and matching message histories. It compares
speakers, exact text digests and recorded instants. An identical request at
a different time in another conversation can still count independently.
If a recorded link has become unreliable, the affected part can be withheld
until the evidence is consistent. These extra protections are computed when
reading the board, so transfer counts alone cannot tell you how many turns a
reader can open.

An export may record each branch as a separate conversation. Even without
an explicit link, a matching prefix that reaches the first timestamped
turn can identify shared evidence. Identical undated openings alone are
insufficient. For native sources, the check requires evidence of a shared
history. Independent sessions can contain the same prompt.

For Claude Code sessions imported in separate plans, the first scan under
`norm.v6` records a hash of each usable provider message ID and block
position. It keeps the raw ID out of event metadata. Matching IDs,
speakers, text and source digests, timestamps and project are needed to
establish the common opening. The link reason is `native message copy`.
Each ending remains separate. This does not link an excerpt inserted in
the middle of a different conversation or a transcript without stable IDs.

If you are upgrading, scan the original folder while you still have it.
An earlier board has no message keys until the source is read again. After
that scan, a withdrawal on the shared portion applies in both directions
even when you later scan only the new folder.

If a later scan replaces a conversation with a proven copy in it, the
importer records the block at the matching position with cohort
`refresh-withdrawals:copy` and reports `withdrawal_copied`. A message
that disappears from that copy does not cause a whole-chat block there.
The original withdrawal remains in force. Pinned tool outcomes also
respect a withdrawal on the other branch. A result cannot refer back
to a withdrawn call.

For example, suppose a parent chat and a branch begin with the same
withdrawn question. You then import only the branch. If you appended to
it, the importer can keep the existing link over the proven opening.
A later withdrawal on either side still reaches that shared question.

An insertion or edit can break the link. If the unchanged parent would
lose a previously proven block, the importer records the affected turns
on the parent in the same transaction. If multiple withdrawals cover the
same range, it records the earliest time and the first reason in alphabetical
order. The original withdrawals remain in place. The issue is
`withdrawal_kept_on_copy` and the cohort is
`refresh-withdrawals:peer`. A citation can protect a whole turn on that
copy. Other branches reached through the same links receive the same
check. Only an established match can create a permanent block this way.
Once an edit or insertion breaks the proof, a new withdrawal cannot
rely on that link. If you have evidence for a later withdrawal on
another copy, include that copy explicitly.

The transfer itself reads explicit records from the earlier board.
If the older conversation is absent in the target, a surviving branch
alone may not establish the link. Inspect the absent and unresolved
counts before starting work. A block applied during an import or upgrade
does not recall earlier requests or delete copies already sent to a
destination. Review and reconcile those copies separately.

## How chats are matched

The command links a conversation by its exact id, the id without a `~<12 hex>` workspace
suffix or a native chat id hash within one adapter. It checks the source ids that the
planner recorded when joining sessions. Different roots and stores can therefore match.
The same words in an unrelated conversation never establish identity.

For Codex and Claude Code, a UUID can identify both a transcript and a prompt history
entry. Codex also stores a thread index entry for that UUID. The command checks those
exact forms within each adapter, using only hashes derived in the new profile. A match
to an index entry can protect a withdrawal even when the transcript is gone. It cannot
recover the missing transcript. Child session ids and unqualified names stay separate.

* A whole-conversation block becomes a whole block on the linked conversation.
* A turn range, and every verified SpanRef of a withdrawn decision or artifact, is anchored
  by exact event hashes: the same hashes at the same indices; else the only exact
  occurrence (moved text); else the occurrence selected by the smallest unique exact
  context; else every exact occurrence in that chat (`ranges_repeated`).
* If a covered older turn has no hash, or its text has no exact occurrence in a linked chat
  (edited, split or resegmented), that chat is withheld whole (`ranges_withheld`, a
  conservative block) rather than guessed.
* An older conversation linked to more than one target conversation is `ambiguous`: its
  whole blocks become conservative blocks on each of them.
* Withdrawn memory maps are carried like other artifacts, as blocks over all of their
  verified citations. This is broader than the older profile, which blocked only the exact
  map digest, because a digest cannot be carried to new identities.

## Output

`--json` prints the standard envelope. `data` holds exactly the keys below
(`$defs/carryWithdrawals` in `schemas/v1/cli.json`): `schema`
(`aitopsy.carry-withdrawals.v1`), `dry_run`, `commit`, integer counters, `review` and a
fixed `next` text. It never prints an id, reference, name, path, policy, term, raw error or
input.

| Group | Counters |
| --- | --- |
| `source` | `evidence_blocks`, `whole_blocks`, `range_blocks` (usable older evidence rows); `tombstones`, `decision_tombstones`, `artifact_tombstones`, `map_tombstones`; `tombstone_refs` (usable SpanRefs); `conversations` (distinct older conversations named) |
| `matched` | `conversations` (linked), `whole_blocks`, `ranges` (linked ranges and refs) = `ranges_exact` + `ranges_withheld`, `ranges_moved` and `ranges_repeated` (subsets of exact), `ranges_unanchored` (subset of withheld where a hash was missing or an earlier revision made it unreliable), `tombstones` (every ref linked) |
| `absent` | `conversations`, `whole_blocks`, `ranges`, `tombstones` with no linked target conversation (outside the planned scope, gone at the source, or an identity change) |
| `ambiguous` | `conversations` linked to more than one target conversation |
| `unresolved` | `tombstones_without_refs` (of which `digest_only`), `tombstones_partial` (some refs linked), `unusable_refs`, `unusable_rows` (malformed older rows, skipped) |
| `target` | `conversations`, `whole_blocks`, `range_blocks`, `conservative_blocks`, `planned`, `existing` (already recorded), `additions` (`planned - existing`), `added` (recorded by this commit) |

`review` = `absent.conversations` + `ambiguous.conversations` + all `unresolved` counters
except `digest_only`. The second preview after a commit must show `additions` 0.

Errors use the envelope with one of these codes, a fixed message and empty `details`:

| Code | Exit | Meaning |
| --- | --- | --- |
| `carry_source_missing` | 2 | `--from-state` is not a directory holding `blackboard.sqlite` |
| `carry_source_unsupported` | 2 | no suppression tables or columns (before 008, or not an aitopsy board) |
| `carry_source_unreadable` | 4 | not a complete, readable SQLite file |
| `carry_source_pending` | 4 | uncheckpointed `-wal` content or a hot journal |
| `carry_source_changed` | 5 | the older board changed during the read |
| `carry_source_unsafe` | 6 | the board or a sidecar is not a regular file |
| `carry_source_too_large` | 6 | more than 5,000,000 rows to read in one pass |
| `carry_target_missing` | 2 | no target board: plan a fresh profile first |
| `carry_target_unsupported` | 2 | the target was not planned by this build |
| `carry_target_unreadable` | 4 | the target is not a complete, readable SQLite file |
| `carry_target_busy` | 5 | the target is in use or holds uncheckpointed changes |
| `carry_target_unsafe` | 6 | the target board or a sidecar is not a regular file |
| `carry_target_not_fresh` | 6 | work was claimed, mapped, delivered, applied, reported or curated |
| `carry_same_board` | 2 | the target is the older board, or lies inside the older state |
| `carry_commit_needs_state_dir` | 2 | `--commit` without an explicit `--state-dir` |
| `carry_failed` | 1 | unexpected failure; the transaction was rolled back |

Argument parsing and `--config` loading happen in the CLI spine before this command runs
and keep its `usage_error`/`config_error` envelopes.

## Limits

* Withdrawals are recorded only for conversations the target holds at commit time. An
  absent chat that enters the profile later is not protected: rebuild with the wider scope.
* Chats that one build merged and another keeps apart link only through a recorded
  identity (`source_chat_members` or the canonical native id). Lineage or similarity is
  never used, so such a split can show as `absent`.
* Adapters whose native id is a relative path can collide across roots. Such links show as
  `ambiguous`, and the affected chats are blocked conservatively.
* A tombstone whose evidence is gone (`tombstones_without_refs`, `digest_only`) cannot be
  carried. Review it before any claim.
* The command does not change ledgers, packs, decisions, artifacts, outbox rows or files,
  and it does not retract anything delivered elsewhere.
