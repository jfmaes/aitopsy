# Do I need to import my conversations again?

Usually you can start with the local history you already have. Keep your original exports, source files and existing state until you have checked what the new build can read. A release upgrade alone does not run an import, send anything to a model or change previously delivered copies.

**Rebuilding a profile with withdrawals from 0.1.0?** Keep the pre-upgrade
state intact and [carry the withdrawals](carry-withdrawals.md) from it before
starting any worker. A comparison with earlier frozen versions detects when
changed conversations may have moved a withdrawn message. Read-only search
withholds a conversation if the older positions are uncertain. The first
write records those holds in migration 013. Check the original backup if an
entire conversation has become unavailable after an earlier append.

If an import was interrupted, live `show` can return `evidence.unverified`
with exit code 4. Search and MCP also withhold messages whose event or text
no longer agrees with the board. Rerun the import with the same roots.
Use a full `plan-run` if an earlier build marked the chat unreadable and an
incremental scan skipped it. Keep the two databases together when restoring
a backup. Replacing just one can make messages unavailable until the next scan.

For branches of a Claude Code session saved under different roots, include
the original root in a scan under this version before retiring that folder.
The first scan recomputes message identities from the provider's recorded
IDs. See [shared beginnings](carry-withdrawals.md#when-conversations-share-a-beginning)
for the limits of this check.

If any projected message disagrees with its event, worker claims defer
the affected conversation with `airlock: projection_mismatch`. Repair the
source and plan another run. Other conversations in the same pack can be
issued again. Session analysis can still use individually verified turns,
but drops episodes and annotations that include a withdrawn or unverified
message.

## Decide how much work you need

| What you want | First step | When to go back to the source |
| --- | --- | --- |
| Find an existing answer | Search the project and reopen its citation. | If the record is absent or no longer has support you can verify. |
| Inspect a previous extraction | Check the run's coverage, replay and loss report. | If a needed turn was missing from the frozen evidence, truncated or unreadable. |
| Find a repeated request or a failure followed by a fix | Review the frozen history locally. | Older evidence may lack typed tool outcomes. Use the original transcript to establish those outcomes. |
| See new conversations or edits | Review the prior source selection and run an incremental check. | Local logs must still be readable. An online conversation added after a web export needs a newer export. |
| Correct an unsupported statement | Check visible evidence and current authority before any new extraction. | If the only citation points to hidden reasoning, find a separate visible source or obtain a fresh human confirmation. |
| Pick up a change in what a worker should extract | Review examples and the affected project first. | A previously completed, unchanged conversation can be reused. To deliberately reinterpret it, make a new scoped plan. |

A stronger check can hold old notes. A hold can mean that the wording goes beyond the citation, that a source is unavailable or that a rule protects the source. It does not establish how many notes are false. A hold also cannot recall a copy another system already received.

## Inspect the old state locally

Use your existing configuration and state directory. Substitute a real run ID for `RUN`. These commands inspect the run without starting a worker or migrating an older board.

```sh
aitopsy doctor --json
aitopsy verify --level all --run RUN --json
aitopsy replay --verify --run RUN --json
aitopsy review-loss --run RUN --limit 0 --json
```

A clean coverage check means that every unit received a disposition. Deferred, unreadable and quarantined inputs still need a decision. A clean replay means that the recorded results can be checked against the stored evidence. Neither measures the fraction of all useful facts recovered.

Use `review-loss --limit 20` only in an authorized local session to see a sample and next steps. A verified lead points to a visible statement in the same frozen unit that repeats the held note word for word. A paraphrase lead is marked `review_only` and needs your judgment. Reopen that evidence using the reported `show` command. The reader still checks project, lane and withdrawals. A matching sentence demonstrates that someone said it. It cannot establish the truth of their statement. Older runs without omission receipts cannot count individual pruned candidates or elided characters. Treat unavailable counts as unknown.

For a supported local store, try the new reader directly.

```sh
aitopsy search --list-projects
aitopsy search "import timeout" --project PROJECT_KEY
aitopsy lessons --project PROJECT_KEY --run RUN
```

Old project links for canonical files may require a separate `federate-specs` refresh. This is independent of transcript extraction. See [scoped search](scoped-search.md) and [lessons and loss review](lessons-and-loss-review.md).

## Prepare for writes

Stop all processes using the state directory and make a consistent backup of the complete state, configuration and any separate local knowledge stores. Keep the matching previous build. Check the result of `doctor` before proceeding. A write command can apply migrations. Restoring an older build requires restoring its matching state as a set. Existing remote copies need their own reconciliation.

### Retry a failed memory map

If `I18` flagged a conflict between two outcomes in a memory map, first
check the run status and its remaining work. For a failed run with all
worker submissions complete and no delivery attempts, you can retry the
same plan on a separate local copy. Use the same state and configuration
for all three commands. Check the configured model and routing settings
first. A run with unfinished work can still start a worker.

```sh
aitopsy run --plan RUN --json
aitopsy verify --level all --run RUN --json
aitopsy replay --verify --run RUN --json
```

Check for `COMPLETED`, all invariants passing and zero unaccounted
units before any sync. If the retry leaves a decision out of an unsent
map, the superseded queue entry stays available for replay. Only the
replacement can be sent. A retry cannot recall an earlier delivery or
repair missing evidence.

### Import new material

Check the worker mode, budget, destination, privacy settings and input selection before running an incremental import. A configured inference backend can start model calls. The selected scope comes from prior planning. Without a recorded scope, discovery may include your home and, under WSL, the Windows profile. The state's export inbox participates too. Use an existing selected store ID to narrow the incremental check where appropriate.

```sh
aitopsy run --incremental --store STORE_ID --json
```

The first scan after an upgrade may read and normalize the entire selected store to establish a new baseline. For example, the new snapshot format, a decoder change or a new worker's permissions can invalidate an old cursor. This can take time and disk space even if no extraction is needed.

- When `bootstrap` is true, `added` can include files or conversations that were already present in the old baseline. Do not treat it as a billable workload.
- `proven_unchanged` counts covered conversations that the new baseline could reuse. `frozen_chats` counts the conversations selected for the new run. Check disposition counts for actual pending work. One chat may have several segments.
- `NO_CHANGES` means no new work was planned. Inspect any reported source issues. It does not repair earlier omissions.
- `AWAITING_WORKERS` means work is staged. Complete the [worker loop](cli-and-config.md) before verifying and syncing that run. Delivery is a separate action.

If you start a fresh profile instead of upgrading the old one, carry your earlier withdrawals into it before any worker claims a pack. See [carrying withdrawals](carry-withdrawals.md). Older builds recorded some frequently repeated requests as harness text and treated them as injected. A fresh plan reads them again under the current rules, so `review-repeats` can list them.

To deliberately revisit unchanged history, select the smallest relevant source tree and create a fresh plan with explicit `--root` and `--budget` values. Planning copies snapshots. The budget limits estimated inference work and cannot cap source reads. Preserve the previous settings and confirm what future incremental checks will scan. For a comparison that must not affect current state, use a separate empty state directory, an isolated configuration, explicit source directories and a local test destination. Never connect that comparison to an existing downstream store.

When the only problem is an old attribution label, inspect `aitopsy re-envelope --dry-run --run RUN`. Restamping can update a supported note's provenance. It cannot replace missing evidence or rescue a false assertion. Review any actual writes, withdrawals and delivery separately.

## Check the result

Compare the same project queries before and after the change. Include a correction, a failure followed by a verified fix and a question whose answer should be withheld. Reopen the result's exact citation. Confirm the latest value and check that the former answer is no longer presented as current. Keep the old state until you can account for changes in coverage, pending work and delivered copies.
