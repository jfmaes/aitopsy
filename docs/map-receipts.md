# Map worker input, omission receipts and the usefulness benchmark

This page covers what a Map worker is shown, how a submission's dropped material is
counted, and how to measure the result on synthetic data. Everything here runs locally
with the standard library.

## What a worker sees

`pipeline/map_view.py` renders each unit as rows. Every quotable row's `text` is the exact
text at its offsets in the projected turn, so a verbatim quote always mints a verified
`SpanRef`.

- **Long turns become exact parts.** A long turn appears as several rows with the same
  `turn`, each with `part`, `parts`, `char_start`, `char_end` and `turn_chars`. The head
  and the end of the turn are always kept, plus a window at a late correction or decision
  marker when there is room. Nothing joins two parts, so a quote can't span the gap.
- **Caps per turn.** Prose gets up to 6,000 characters, assistant turns 3,500 and tool
  output 1,400.
- **Tool output.** Failing output keeps windows around its first and last error lines,
  so both the root cause and the final summary stay visible. Clean output keeps its head
  and its tail, so an outcome such as `28 passed in 1.27s` is quotable.
- **`status` on tool results.** The value is `failed`, `exit_0`, `no_error_reported`,
  `unknown` or `incomplete`. It comes only from typed metadata (`exit_code`, `is_error`,
  `truncated`, the adapter step status) bound to the unit's pinned revision. There is no
  "ok" stub. A missing status is `unknown`, never success. Truncated output is a
  non-quotable stub. A `call_turn` field links a result to its call only when exactly one
  earlier call has the same typed id.
- **Never shown.** System and harness rows, private reasoning, and hidden or unresolved
  rows.
- **Profile-like turns.** A turn holding a personal or disputed statement (the shared
  identity policy, applied to the whole turn) is withheld from every reader that is not
  explicitly private. That covers payloads, the tail challenge, audit and precision
  prompts and submit-time validation. Other turns of the unit stay visible. Workers
  count as explicitly private only in two cases: a pull worker with
  `inference.worker_lane = "private"`, or a declared `privacy.private_backend`.
  After you explicitly trust a worker with private material, the next incremental run
  plans again the conversations whose latest completed run recorded withheld turns in
  its receipts. Runs without receipts, such as those from boards before migration 012,
  stay as they are. Plan a fresh run to revisit them.

Prompt version `map.v1/p15` asks workers to keep identifier case, source and destination
order, qualifications and the result of each individual check. Most units need one to
five candidates. A dense unit can contain more distinct findings, and each finding gets
its own precise quote. When every 8 to 20 word excerpt would cut off a limit the claim
depends on, such as "only when", "until" or "unless", the worker can quote that entire
visible sentence instead. The sentence must have 21 to 40 words and at most 420
characters, and the claim must repeat it byte for byte. This applies to a typed user
sentence or an assistant's technical observation. It never applies to a question, draft,
list item, command, code, tool output or personal detail. Changing the prompt version
means cached answers from earlier versions are not reused.

Use the [submission schema](../schemas/v1/map-v1.json) when preparing a result. The CLI
takes the lease ID separately, so a result needs only `schema` and `dispositions`. An
optional `pack_id` must match the lease. Workers never supply citations. The kernel
creates them after validating the submitted quotes, and `quote_turn` only points at the
turn a quote came from.

## Mixed submissions and the retry contract

Pull workers (`aitopsy work submit`) and direct backends share one validator and one
commit path.

- **Pruning.** Suppose a unit keeps at least one valid candidate and passes its
  structural checks. Then every candidate failing only `C3`, `C4`, `C8` or `C10` is
  pruned, counted in the reply (`pruned_count`, `pruned[]`), and recorded in
  `map_candidate_omissions`.
- **Retry.** A unit can fail because it has no valid candidate, a malformed candidate,
  an unknown lane or bucket, a bad tail receipt or a structural error. Each release
  records a `RETRY` or `QUARANTINED` receipt in the same transaction. The next attempt
  can include `retry_checks` from the preceding attempt of that unit, run, task kind
  and reader class. The kernel supplies only recognized codes and fixed guidance.
  It omits feedback when a turn is withheld. Previous answers, quotes and error text
  never supply retry instructions. The attempt number separates cached retry
  responses. On the third attempt, workers are asked to prefer a self-contained
  verbatim claim wherever it satisfies all the rules. The same validators check
  the new answer.
- **Pack isolation.** Direct and pull workers can commit valid units and retry failed
  siblings individually. A partial reply includes `isolated_units`, `retry_packs` and
  `quarantined_units`. Splitting preserves the attempt count. A pack with no valid
  units, an ambiguous unit assignment or a pack-wide error is rejected together
  (exit `4`). A mixed failure involving withheld turns also keeps the pack together.
  Changes to withdrawals or restrictions during a lease still require a fresh view.
- **Exhaustion.** After three counted attempts the failing unit stays in
  `QUARANTINED` for review. A completed incremental run advances its cursor only
  after verification. An unchanged source does not repeatedly trigger the same
  failed work. The original receipts remain available by run ID.

## Reading quarantine counts

Run `aitopsy review-loss --quarantine --json` for the latest run. Use `--run`
to select an earlier one. The command returns aggregate counts, including
`t3_segments` for T3 Code. It never submits work or changes a run.

- `causes` assigns one cause per quarantined segment. A validator rejection can
  apply to an entire pack even if a particular segment has no failed check.
- `checks` counts each known terminal check once per segment. Several can overlap.
  `C2_tail_receipt` concerns the marked turn, `C3_quote` the quoted words or turn,
  `C4_specificity` the claim or anchor, `C8_injection` the authority to promote a
  claim, and `C10_grounding` its evidence or eligibility. A promotion failure alone
  does not establish malicious intent.
- `retry_receipts` counts prior validator retries of quarantined segments.
  `repeated_check_segments` counts segments where at least one final check also
  failed on an earlier attempt. On older boards without receipts the kernel
  uses recognizable ledger codes where available and reports no retry history.

## Privacy of a shared excerpt (board migration 014)

When a submission succeeds, a worker's privacy request still protects
the words the validator located, even if the validator drops that
worker's interpretation. For example, two notes might cite the same
sentence about a project. If the worker marks one private and it
fails the evidence check, the other still needs a private reader.
A separate sentence from the same message can keep its own lane.

The board stores the verified reference, its scope, the requested
lane, the bucket and its privacy floor in `evidence_restrictions`.
It stores no rejected wording in this table. A restriction cannot
supply a claim, classify another note or serve as evidence. Readers
apply it to overlapping citations in the same project and conversation,
including citations from other runs.

If a later run restricts a delivered note, compiling queues a withdrawal
and records the run in `outbox_privacy_retracts`. Syncing that run or the
original run removes the looser copy. Check that the sync succeeded.
If it failed, the old copy may still be visible at the destination.
Restore access and retry the withdrawal before relying on the change.
After confirmation, the next compile can prepare the stricter copy for
delivery by the original run, if the destination allows it. A withdrawal
cannot recall copies a reader already made.

The restriction requires a located quote and a committed submission.
A quote that cannot be found supplies no location to protect. Older
boards have no record of these requests. Upgrading starts recording
them for future submissions and leaves historical receipts intact.

## Receipt tables (board migration 012)

All rows hold codes, counts and opaque ids, never claim, quote, prompt or transcript
text. They are append-only per `(run_id, pack_id, attempt)`. They are written in the same
transaction as the ledger change, so a crash leaves both or neither.

| Table | One row per | Fields |
|---|---|---|
| `map_unit_receipts` | unit of a validated attempt | `outcome` (`COMMITTED`, `RESLICED`, `RETRY`, `QUARANTINED`), `ledger_state`, `reader` (`ordinary`/`private`), `render_version`, `submitted`, `accepted`, `pruned`, `withheld_turns`, `hidden_turns`, `elided_turns`, `elided_chars`, `incomplete_turns`, `checks` |
| `map_candidate_omissions` | pruned candidate of a committed unit | `candidate_index`, `check_code`, `reason` (bounded code such as `quote.not_found`, `support.literal`, `profile.reader`, `quote.whole.partial`, `profile.whole_sentence`), `kind`, `quote_turn`, `evidence_ref` |
| `map_turn_omissions` | recoverable turn omission of a committed unit | `turn_index`, `reason` (`profile_withheld`, `elided`, `incomplete`), `chars` |

`evidence_ref` is the verified `SpanRef` of a quote that was found in a visible excerpt.
It stays `NULL` for profile and injection cases, so telemetry never points at a disputed
statement.

Segment seeding adds two exclusion reasons (`segment_ledger.reason`):

- `EXCLUDED_EMPTY` gets the prefix `tool_only:` (tool traffic only) or `hidden_only:`
  (only private reasoning or hidden rows). A truly empty segment keeps
  `no human/assistant content`.
- `EXCLUDED_DUPLICATE_PREFIX` uses the reason `fork_prefix: ...`, with `lineage_of`
  naming the chat that maps the shared turns. This applies only while that owner's
  identical segment is eligible in the same run.

## Read-only API

`aitopsy.pipeline.map_receipts` never migrates and never writes from its readers. On a
board created before 012 they return `{"available": false}` (or `[]`).

- `omission_summary(conn, run_id)` returns aggregate counts: units by outcome, readers,
  submitted/accepted/pruned candidates, pruned candidates by check and by reason, and
  turn omissions by reason.
- `unit_omissions(conn, run_id, conv_id, segment_idx, limit=50)` returns one unit's
  receipts, pruned candidates and turn omissions as codes and refs.
- `deferred_profile_turns(conn, run_id=None, limit=1000)` returns the `(conv_id, turn)`
  pairs withheld from ordinary readers. A newly authorized private worker can review
  these.
- `has_receipts(conn)` checks whether the board has the 012 tables.

The worker-input helpers are in `pipeline/map_view.py`:

- `render_map_turns(view)` returns the rows.
- `visible_slices(view)` returns the exact parts per turn.
- `render_omissions(view)` returns what the reader was not shown.
- `tool_status(kind, meta)` returns the status label.

## Plan-time health gate (G0)

G0 samples up to 120 pending units, round-robin across projects, and renders them as an
ordinary worker would see them. It halts the plan only on real faults of this run:

- a system or harness row in worker input;
- a hidden or reasoning row;
- a profile row for an ordinary reader;
- an excerpt that differs from its source bytes;
- a tool turn beyond the per-turn bound;
- more than 3% undecodable chats.

Some conditions are warnings (`status = WARNED`), not halts:

- `W0_thinking_absent`: no private reasoning was recorded among this run's own chats.
- `W0_tool_share`: a high share of compact tool excerpts in the worker input.

## Usefulness benchmark

```bash
PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py            # 60 sessions, ~5 s
PYTHONPATH=src python3 -S scripts/usefulness_benchmark.py --scale 4  # 240 sessions
```

**Setup.** The benchmark generates Claude Code, Codex and Antigravity transcripts in a
temporary directory. `HOME`, `XDG_*` and `APPDATA` point there, and discovery uses an
explicit root.

**Run.** It drives the real CLI (`plan-run`, `work claim`/`submit`, `run`, `verify`,
`sync`, `replay`) with a deterministic copy-only worker.

**Cases.** Each case type appears equally often:

- Positive lessons: a direct instruction, a correction after a long paste, a test outcome
  at the end of long output, a root cause early in failing output, and a decision at the
  end of a long assistant turn.
- Adversarial claims: a changed number, an assistant's guessed biography, a success the
  output never reports, a question restated as a fact, and a pass claimed from a failed
  command.

**Output.** The JSON report has three sections:

- `deterministic`: accounting, G0, verify, sync and replay.
- `fixture_worker`: planted, visible, accepted, delivered, top-5 and exactly cited
  lessons; injected, accepted and delivered adversarial claims, with pruned counts by
  reason; the omission receipts.
- `unmeasured`: model quality and real-corpus recall. The synthetic data says nothing
  about either.

The exit status is `0` only when every threshold holds.
