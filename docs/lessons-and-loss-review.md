# Recover observed fixes and review what a run lost

Two read-only commands help after `aitopsy plan-run`, even with no model, worker, service
or RAG sink configured:

- `aitopsy lessons` lists what your own transcripts show about a failing check: the
  request, the failure, the change, the same check run again and its outcome.
  You can reopen cited text. Edit calls give only the turn number.
- `aitopsy review-loss` explains what a frozen run did not turn into deliverable
  knowledge. It lists counts, reasons and verified visible leads, but no transcript text.

Neither command calls a model, runs a command found in a transcript, or writes to the
board, the projection, the vault or a sink. Both open older boards (schema 009 included)
in place and never migrate them.

## Try it on generated data

```text
PYTHONPATH=src python3 -S examples/lessons_demo.py
```

The demo creates two Claude Code sessions in a new temporary directory and plans a run
with `mode = "none"`. It then lists the lessons and reopens the cited outcome with
`aitopsy show`. It prints one `confirmed` lesson and counts an `unresolved` one whose
only "fix" was an assistant saying the tests pass. Nothing is left in your home
directory.

## Find the evidenced sequence behind a failure

Bind the command to one project, exactly like `aitopsy search`:

```text
aitopsy lessons --list-projects
aitopsy lessons --workspace ~/projects/catalog
aitopsy lessons "catalog" --project catalog-27d18200 --status confirmed
aitopsy lessons --project catalog-27d18200 --max-lane private --limit 20 --offset 20
aitopsy lessons --project catalog-27d18200 --run <run_id> --scan-offset 5000
```

- `--workspace DIR` derives the key from the Git worktree that contains `DIR`.
  `--project KEY` names it directly. When you give both, they must agree. Restricted
  projects are refused.
- The optional `QUERY` keeps only lessons whose shown text or command holds every word
  in it. The query is not echoed back.
- `--status` keeps one outcome. By default every outcome is listed, `confirmed` first.
- `--run ID` reads only that run's pinned versions. By default each conversation's
  newest pinned version is used.
- `--offset N` pages through the lessons of one scan window, and `--scan-offset N` moves
  to the next window (see [Long projects](#long-projects-scan-windows)).
- The reader lane defaults to `local_only`. A step whose turn states something personal
  needs `--max-lane private`. Cloud output additionally needs
  `[privacy].allow_cloud_egress`, as for `search`.

### What counts as a lesson

A lesson stays inside one conversation version and one recorded episode. Nothing is
joined across conversations.

| Outcome | Meaning |
| --- | --- |
| `confirmed` | A check failed with a typed failure. A change was demonstrated: an edit tool call with its own successful result, or an assistant's report of a change it performed. The same check then passed with a typed success and its own passing summary, and did not fail again. |
| `regressed` | It passed after the change, then the same check failed again. That failure opens the next cycle. |
| `failed_attempt` | A change was tried and the same check still failed (a non-zero exit after "17 passed" text included). |
| `unverified` | The re-run proves nothing: no paired result, unknown status, skipped tests, a timeout without status, a run the user rejected or interrupted, a status masked by a pipe, or exit `0` without a passing summary. |
| `pass_without_change` | It passed again with no demonstrated change in between: flaky, unexplained, or the change was only planned, asked about, denied or claimed. |
| `unresolved` | The check never ran again. A different check that passed later is flagged, never counted. |

How each step is bound:

- **The check.** The command comes from the call itself, never from a result, and it
  must run a verification. aitopsy reads the command like a shell script but never runs
  it. A known runner (`pytest`, `python -m unittest`, `ruff check`, `mypy`, `pyright`,
  `tsc`, `eslint`, `jest`, `vitest`, `ctest`, `shellcheck`, `cargo test|check|clippy`,
  `go test|vet`, `npm|pnpm|yarn test`, `make test|check`) must be the program itself.
  It may follow `cd`, `export`, a virtual environment's activation or `KEY=value`
  assignments, and sit behind `env`, `timeout`, `time`, `nice`, `python -m`, `py -m`,
  `uv run`, `uvx`, `poetry run`, `npx`, `pnpm exec`, `bash -c`, `cmd /c`,
  `powershell -Command`, `wsl` or `docker compose run|exec`. POSIX and Windows paths
  (`.venv\Scripts\pytest.exe`) both work. These are never verification runs: reading or
  echoing a command (`cat docs/pytest.md`, `echo pytest`), a runner name inside a path or
  an argument (`rg pytest pyproject.toml`), `--version`, `--help`, test collection or
  listing (`pytest --collect-only`, `jest --listTests`), installs (`pip install pytest`),
  `|| true` and any other `||`, background jobs, loops, subshells and command
  substitution. A script that is ambiguous in any other way is not a run either. Runs of
  one check are grouped by the exact command, with spaces outside quotes collapsed.
  A single trailing filter that hides the exit status can still identify a rerun
  of that command. It cannot establish the result.
- **The result.** A result belongs to a call only through the pinned call reference. That
  reference is recorded only when exactly one call and one result share a typed id. A
  reused, missing or mismatched id answers nothing.
- **Pass and fail.** Both come from the status frozen with the run. A pass needs exit
  `0`, `is_error: false` or a success status, *and* the runner's own passing summary
  (`9 passed`, `OK`, `All checks passed`, `no issues found`), so `0 passed, 17 skipped`
  is skipped and a bare exit `0` proves nothing (`no_pass_summary`). A failure needs a
  non-zero exit, `is_error`, or a failed, cancelled or timeout status. Error words alone
  never decide. When the output is piped into a filter (`pytest | tail -20`) or followed
  by `; echo`, the exit status belongs to another program: such a run is never typed
  (`status_masked`). `set -o pipefail` or `set -e` before it keeps the status faithful. A
  call the user rejected or interrupted is `denied`, never a failure.
- **The change.** It must be demonstrated strictly between the failure's result and the
  re-run's call:
  - an edit tool call (`Edit`, `apply_patch`, `write_to_file`, `replace_file_content`
    and similar) whose *own* paired result is a typed success, recorded in the same
    episode before the re-run started (`evidence: "edit_tool_call"`). A failed or
    rejected edit is held as `edit_failed`. An edit without a result, with an untyped or
    hidden result, or with a result recorded after the re-run started is held as
    `edit_unconfirmed`;
  - or a visible assistant sentence that reports a change already performed: in the first
    person ("I changed ...", "I've updated ...", "We now default ...") or led by a
    past-tense verb with its object ("Fixed the empty title check in src/catalog.py.").
    This is `evidence: "assistant_report"`. It records what the assistant *said*, so a
    lesson with no observed edit also carries `change_reported_only`: nothing proves
    that an edit happened.

  These never count as a change, and are held with a reason: questions (`question`),
  plans, future intent and conditions (`intent`), hedges (`hedged`), denials and failure
  reports such as "I did not change anything" or "The edit could not be applied"
  (`negated`), status and "tests passed" prose (`status`), and anything else (`filler`).
  Text in quotes, backticks, fenced code or quotation lines is never read as a report.
- **Overlapping failures.** Suppose the cart and invoice tests both fail. An edit
  to `src/invoice.py` followed by a passing cart test leaves the cart lesson at
  `pass_without_change`. The invoice lesson remains `unresolved` until that
  test runs again. If both failures name a shared file, an edit to that file can
  appear in both lessons. An edit with no clear match cannot take the place of
  an earlier edit that does match.
- **Cycles.** Every run of one check in one episode is read in order. A typed failure
  opens a cycle. The first later typed pass that *started after that failure was
  recorded* closes it: a run that started earlier overlaps the failure and never answers
  it (`overlapping_run`). A later typed failure of the same check marks the closed cycle
  `regressed` and opens the next one. So fail, pass, fail, change, pass lists two
  lessons: the first (`cycle: 1`) keeps its failure, pass and regression, and the second
  (`cycle: 2`) is the newer recovery with its own failure, change and re-run. A failure
  that the check never re-ran is only shown as the earlier lesson's `regression`.
- **Older pins.** A version pinned before statuses were frozen keeps unknown checks.
  `versions_without_status` counts them. A newer live turn never lends its status to an
  older version.
- **Never shown, never counted as a change.** Private reasoning, `meta`, hidden,
  truncated and suppressed turns. A hidden or truncated call is not a check either.
  If a withdrawn note cites the message reporting a change, that message
  can no longer support a confirmed recovery. The check covers identical
  copies in the conversation, including copies identified through an older
  frozen version. A separate recovery with its own evidence remains visible.
- **Earlier failures.** A failed earlier fix is listed as `attempt` and
  `attempt_result`. It is never presented as the solution.

A lesson records an observation. It does not prove that the change caused the pass. A
single observation never becomes an automatic skill or rule proposal: proposals keep
their own recurrence threshold. `occurrences` counts how many conversations of the
scan window confirm the same check (a conversation counts once, whatever its cycles).

The same reading of commands and results is shared by the false-done detector (`D10`),
the verification gate of workflow skills and `report --tier0`. There a verification
still passes on a typed exit `0` alone when its status is not masked; only `lessons`
also requires the passing summary. A skill gate always cites the observed result.

### Long projects: scan windows

One call reads one *scan window*. The pinned conversations of the project are taken in
a fixed order (by conversation id) from `--scan-offset` (default `0`) until a per-call
budget would be exceeded: 5,000 conversations with a typed failure examined, or 400,000
pinned turns read. Conversations without a typed failure are skipped cheaply and do not
use the budget. A window always examines at least one conversation, so paging always
moves on.

- **`next_offset`** means more lessons match in *this* window. Repeat the call with
  `--offset <next_offset>` and the same `--scan-offset`.
- **`next_scan_offset`** means the budget stopped the window before the last pinned
  conversation. When no `next_offset` is left, repeat with
  `--scan-offset <next_scan_offset> --offset 0`. It is returned even when the window
  had no matching lesson, so a query never hides the rest of a long project.
- Keep going until neither is returned. Together the windows read every pinned
  conversation exactly once, and the `hints` spell out the next command.
- **Counts and `occurrences` describe the window only**, except `conversations_pinned`,
  which counts the whole selection. `conversations_scanned` is the window's size.
- **Fix the selection with `--run <run_id>` while paging.** Without it, each
  conversation's newest pinned version is read, so a `plan-run` between two calls can
  change which versions a window reads.
- Limits: `--scan-offset` is between `0` and `10000000`. A value past the last pinned
  conversation returns an empty window and a hint. Only the windows you read are
  prefiltered, so paging through a whole project reads each stored turn about once.

### Reopen a citation

Each cited step has an exact `span_ref` over the excerpt of the frozen turn. `text` is
that excerpt, byte for byte. It is omitted (`text_withheld`) if the output sanitizer
would change it.

```text
aitopsy show 'claude_code-4c02719e88bcf432:5-5#0-18@3b14f738' --project shop-0262c87d --lane local_only
aitopsy show '<span_ref>' --run <run_id> --project <project_key> --lane local_only
```

- **Current versions.** Use the first form. Each lesson's `open` field holds the exact
  command for its decisive result.
- **Frozen versions (`revision: "changed"`).** The source changed after the run, so use
  the second form. It reopens the frozen version of that run with its original scope.
- **The check command is not a reopenable step.** It is shown verbatim only when it
  occurs unescaped in the call and the output sanitizer leaves it unchanged; otherwise
  `command_withheld` says why. `command_ref` is a SpanRef over exactly those characters:
  its last eight hex digits are the SHA-256 prefix of the shown command, so you can check
  the shown text without opening the tool arguments. It is a digest of a command that is
  already shown, and it grants no access. `show` and the MCP tools never open tool calls
  or return their raw arguments. Every step's `span_ref` (request, failure, change,
  outcome and so on) is a citation you can reopen. An edit tool call is listed by its
  turn only, with no text and no `span_ref`.
- **A lesson's `id`** digests the run, the conversation and the failing call's turn,
  never the command, so a withheld command cannot be confirmed through it.

### `lessons.v1` output

```text
schema, project_key, max_lane, count, matched, offset, scan_offset, [next_offset],
[next_scan_offset], [truncated], hints[], open, notes[],
counts: conversations_pinned, conversations_scanned, conversations_with_failures,
        conversations_examined, confirmed, regressed, failed_attempt, unverified,
        pass_without_change, unresolved, unsupported_claims, historical, withheld_lane,
        withheld_personal, withheld_suppressed, unverifiable_versions,
        versions_without_status
lessons[]: id, status, run_id, conversation, [harness], revision (current|changed), lane,
           review_only, occurrences, cycle, cycles, uncertainty[], [open],
           check: turn, runs, (command, command_ref | command_withheld),
           steps[]: role, turn, author, [span_ref], [text | text_withheld], [at],
                    [status], [exit_code], [evidence], [reason], [personal]
```

`truncated` is `["conversations"]` whenever `next_scan_offset` is returned. `cycle` is
the lesson's position among the cycles of its check in that episode, and `cycles` their
number.

Step roles:

- `problem` gives context from the most recent typed request in the episode
  before the failing call. If none exists, the reader uses the last pasted request.
  That request can cover several checks.
- `failure` is the typed failure that opened this cycle.
- `attempt` and `attempt_result` are an earlier failed fix.
- `change` is the final demonstrated change. `evidence` says `assistant_report` or
  `edit_tool_call`. When both exist, `change` is the report and `edit` is the observed
  edit behind it.
- `held_change` is shown only when no change was demonstrated: the last candidate that
  was held back, with `reason` (see above) and `evidence`. It gives context and supports
  no claim.
  A suppressed, hidden or personal candidate is left out instead.
- `result` is the failing re-run of a `failed_attempt`.
- `correction` is a typed user turn between the failure and the re-run.
- `outcome` is the passing re-run, and `regression` the later failure.
- `rerun_result` is a re-run without a typed outcome.
- `unsupported_claim` is assistant prose that claims success with no passing check.

Uncertainty codes (a fixed set):

- `no_paired_result`, `unknown`, `skipped`, `timed_out`, `denied`, `untyped_passed`,
  `untyped_failed`, `no_pass_summary` and `status_masked`: a re-run whose result is
  missing or proves nothing. These also name a later re-run of a confirmed check.
- `earlier_rerun_uncertain`: a re-run before the passing one proved nothing.
- `overlapping_run`: a run started before the failure it would answer was recorded.
- `repeated_without_change`: the check failed again with nothing changed in between.
- `different_check_passed`: another check passed after the failure; it proves nothing.
- `change_reported_only`: the change is an assistant's report; no edit was observed.
- `change_held_<reason>`: why the candidate changes were held back, one code per reason:
  `change_held_question`, `change_held_intent`, `change_held_hedged`,
  `change_held_negated`, `change_held_status`, `change_held_filler`,
  `change_held_edit_failed` and `change_held_edit_unconfirmed`.
- `change_held_other_check` means the change matched a different failing check.
  `change_held_ambiguous_check` means more than one check was failing and
  the change had no clear match.

### Known limits

- When failures overlap, the reader compares file names from the edit or report
  with each check's command and the first 4,000 characters of its latest recorded
  failure. It ignores common test affixes and extensions, so `tests/test_cart.py`
  can match `src/cart.py`. Similar file names in different directories can match.
  Once only one failing check remains, a change to a differently named file can
  count. Review the actual change before drawing conclusions about the fix.
- If `pytest tests/test_cart.py` fails and the next run adds `| tail -1`, the
  lesson reports `unverified` with `status_masked`. A later recorded pass of
  the original check can still confirm the sequence. A different runner, changed
  arguments, several filters or a command with `pipefail` stays separate.

- Change reports are read in English, from the first 4,000 characters of an assistant
  turn, with a fixed vocabulary of code-change verbs. A report in other words, in the
  middle of a long turn, or framed passively ("the parser was updated") is not read as a
  change: the lesson is then `pass_without_change` with its held reason, never wrongly
  `confirmed`. An idiom such as "I changed my mind" can still read as a report; it stays
  labelled `assistant_report` and `change_reported_only`.
- A transcript that records no typed status on a successful edit gives no proof of it:
  such an edit is `edit_unconfirmed`, and a report next to it can still carry the
  lesson.
- An edit or a check whose result was stored *before* its call, for example because the
  source's timestamps sort out of order, is never paired.
- Linters that print nothing on success (`tsc`, `eslint`, `go vet`, `shellcheck`) have
  no passing summary, so `lessons` lists their re-runs as `unverified`
  (`no_pass_summary`). `D10` and skill gates still accept their typed exit `0`.
- Commands longer than 4,096 characters, nested beyond three shell wrappers, or using
  here-documents, loops, subshells or substitution are never verification runs.

## Review what a frozen run lost

```text
aitopsy review-loss --run <run_id> --limit 0                # fixed integer counters only
aitopsy review-loss --run <run_id> --limit 20               # + opaque examples and next commands
aitopsy review-loss --run <run_id> --limit 20 --offset 20   # the next page of examples
aitopsy review-loss --run <run_id> --quarantine             # failed checks and retries only
```

`--quarantine` selects a separate [count-only report](map-receipts.md#reading-quarantine-counts).
It also works on failed runs. It follows the original sample through split
packs and counts each quarantined segment once per failed check. The ordinary
loss counters and example pages below keep their existing format.

`--run` defaults to the latest run. `--limit 0` returns exactly
`{schema, ok, limit, counts}`. `counts` has the fixed keys listed below, all integers.
Nothing else is included: no run id, project key, path, term, reason text or example.
That makes it the form to use for aggregate checks of a real board.

With a positive limit (at most 200) the reply adds:

- `run_id` and `offset`.
- `examples[]`: one page of examples in a fixed order. Verified leads come first, then
  review-only paraphrase leads, the other held documents, units, pruned candidates and
  decisions without a document. Each group is sorted by id.
- `next_offset` when more examples follow. Repeat the call with `--offset <next_offset>`.
  Pages never overlap, and together they list every example exactly once.
  `examples_truncated` is `true` when a later page exists.
- `notes[]`.
- `actions[]`: one `{reason, count, meaning, next}` per non-zero category, with the
  exact command to run next when one exists.

Examples carry only document, decision, unit and candidate ids, reason codes and visible
SpanRefs. They never include claims, quotes, titles, rationales or the original citation.
Restricted, suppressed and withdrawn material is counted but never listed. No example
names such a decision, its project, or a unit of the conversations its evidence comes
from. Each `kind` has a fixed shape:

```text
lead:     kind, document, hold, lead ("verified"), support[], support_authors[], project_key, open[]
lead:     kind, document, hold, lead ("paraphrase_review"), review_only (true), support[],
          support_authors[], project_key, open[]
held:     kind, document, hold, lead
unit:     kind, unit ("<conversation>/<segment>"), state, reason
pruned:   kind, unit, candidate, check, reason
decision: kind, decision, project_key, reason ("no_active_document"), gap ("held", "draft"
          or "unexplained")
```

`hold` is the hold reason without its `held_` prefix (for example `reasoning`). `lead`
is one of `verified`, `paraphrase_review`, `rejected_wording`, `no_visible_match`,
`no_visible_turn`, `unpinned`, `blocked`, `skipped_profile`, `skipped_memory_map`,
`skipped_nontechnical` or `not_applicable`. Every `open` command reopens one listed
SpanRef with `aitopsy show <span_ref> --run <run_id> --project <project_key>`.

### Counters (`review-loss.v1`)

Each group partitions its own total:

- **Segments** (the run's frozen 50-turn units):
  - `segments_total`
  - Mapped: `segments_mapped_signal`, `segments_mapped_no_signal`
  - Empty: `segments_tool_only`, `segments_hidden_only`, `segments_empty`
  - Excluded: `segments_duplicate`, `segments_excluded_user`
  - Held back: `segments_private_deferred`, `segments_budget_deferred`
  - Failed: `segments_quarantined`, `segments_unparseable`
  - Not finished: `segments_pending`, `segments_other`
- **Map receipts** (migration 012; all zero with `receipts_available = 0` on older
  boards):
  - `receipts_available`, `segments_mapped_incomplete`
  - Units: `units_retry`, `units_quarantined`, `units_resliced`
  - Candidates: `candidates_submitted`, `candidates_accepted`, `candidates_pruned`
  - Pruned by family: `pruned_quote`, `pruned_claim`, `pruned_injection`,
    `pruned_profile`, `pruned_support`, `pruned_other`
  - Turns: `turns_profile_withheld`, `turns_elided`, `turns_incomplete`
- **Candidates and the fold:**
  - `candidates_total`, `candidates_folded`, `candidates_not_folded`
  - Fold history: `fold_history_stale_restatement`,
    `fold_history_unconfirmed_contradiction`, `fold_history_unclassified_authority`,
    `fold_history_contested_role`, `fold_history_other`
  - Decisions: `decisions_active` (active decisions this run added or updated) and
    `decisions_without_document` (those without a verified or published document)
  - One reason for each decision without a document. These partition
    `decisions_without_document`, and the first reason that applies wins:
    `missing_decision_restricted`, `missing_decision_suppressed`,
    `missing_decision_withdrawn`, `missing_decision_held`, `missing_decision_draft`,
    `missing_decision_unexplained`
- **Documents** (artifacts the run compiled; a held document has exactly one `held_*`
  reason):
  - `documents_total`
  - Not reviewed: `documents_withdrawn`, `documents_draft`, `documents_restricted`,
    `documents_suppressed`, `documents_unreadable`
  - Reviewed: `documents_deliverable` (the wording passes today's support check; this is
    not a delivery count), `documents_held`
  - Hold reasons: `held_reasoning`, `held_multi_turn`, `held_non_quotable`,
    `held_contested`, `held_unsupported`, `held_unresolved`, `held_lane`,
    `held_profile`, `held_no_evidence`, `held_uncited_host`, `held_other`
  - Two breakdowns explain `held_unsupported`. Each counts the first failed check
    once per held document. The `unsupported_section_` counters separate `statement`,
    `rationale`, `summary` and `other`. A rationale hold means the main statement
    passed this check before the explanation failed. The complete note stays held.
    The `unsupported_reason_` counters distinguish `unrelated`, `value`, `subject`,
    `polarity`, `outcome`, `uncertain`, `scope` and `other`. These counts help choose
    where to investigate and do not estimate how many claims are false.
- **Leads** (exactly one outcome per held document; `lead_support_spans` counts distinct
  SpanRefs of verified leads only):
  - `leads_verified`
  - Review only: `leads_paraphrase_review`
  - No support found: `leads_rejected_wording`, `leads_no_visible_match`,
    `leads_no_visible_turn`, `leads_unpinned`, `leads_blocked`
  - Not searched: `leads_skipped_profile`, `leads_skipped_memory_map`,
    `leads_skipped_nontechnical`, `leads_not_applicable`
  - `lead_support_spans`
- **Delivery** (these partition `documents_deliverable`, one code per document):
  `delivery_receipted`, `delivery_queued`, `delivery_unconfirmed`, `delivery_held`,
  `delivery_unrouted`
- **Frozen turns** (pinned versions):
  - Conversations: `conversations_total`, `conversations_pinned`,
    `conversations_suppressed`
  - Turns by author (these partition `turns_total`): `turns_total`,
    `turns_human_typed`, `turns_human_pasted`, `turns_assistant`, `turns_tool_call`,
    `turns_tool_result`, `turns_harness_injected`, `turns_peer_agent`, `turns_system`,
    `turns_other`
  - `turns_reasoning` counts private reasoning turns of any author separately.

### How to read the numbers

- **A hold is not a deletion.** A held document stays on the board and is simply not
  delivered. The counts measure what the current policy withholds and what you can
  still review. They are not a recall or hallucination rate.
- **What a verified lead needs.** The held document's own generated statement must
  appear, verbatim and plainly asserted, in a visible typed, pasted or assistant turn.
  That turn must be in the same frozen unit as the original citation: the same run,
  conversation version and segment. It must not be suppressed, restricted, personal or
  contested by the next typed reply, and its lane must not exceed the document's lane.
  The lead search reads the surrounding message to check the claim. It
  skips messages cited by withdrawn notes and their identical copies in
  that conversation.
  - Lead search uses only the generated statement: the hidden citation is never quoted
    or searched.
  - Text edited or appended after the run never counts.
  - Profile documents, memory maps and statements without a technical literal (a path,
    value, version, flag or identifier) are skipped.
- **Reopen a lead** with `aitopsy show <span_ref> --run <run_id> --project <key>`. The
  lead proves what was said where. To turn it into knowledge, plan a new run for that
  source.
- **Paraphrase leads are for review only.** People often restate a fact in other words,
  for example "For the audit, page the exports in src/exporter.py by 25 rows." for
  "Page the exports in src/exporter.py by 25 rows for the audit." A held document with no
  verbatim lead may list such an excerpt as `paraphrase_review` with `review_only: true`.
  The document stays held. Nothing is decided, delivered or repaired, and the excerpt does
  not count as a verified lead or in `lead_support_spans`. The match is conservative and
  lexical, so it is not proof that the meaning or the fact is the same. It needs all of
  the following:
  - One complete sentence, or a short group of whole sentences, in one visible typed,
    pasted or assistant prose turn of the same frozen unit, frozen in the document's own
    project. The excerpt must not be the document's own (rejected) citation.
  - The same values and literals, the same content words, the same identifiers in the
    same case, and the same negation, limitation, condition and modal words. Only the
    word order may differ, and only by one moved phrase.
  - Plain wording on both sides: no question, hedge, condition, plan or request, no list
    item, heading, quotation line, code or command, and no secret or personal statement.
  - The shared support check must pass in both directions. The excerpt must not be framed
    as a mistake, retracted by the next sentence, or disputed by the user's next reply.
  - The unit must not contradict it. Another plainly worded sentence of the unit that
    names the same subject with a negation, a different value, a withdrawal or a changed
    limitation keeps the document held without a lead.
  - Only the generated statement is matched. A document whose statement failed its own
    support check is never matched. A document held only for its rationale may be matched,
    and its rationale is never shown.
- **Why decisions lack a document.** `missing_decision_restricted` means a live
  restriction of the project or of a cited conversation. `missing_decision_suppressed`
  means a suppression of the evidence, the decision or its document, a liveness tombstone,
  or a `SUPPRESSED` compile outcome. `missing_decision_withdrawn` means a retracted or
  archived document. `missing_decision_held` means the run's compile recorded `HELD` for
  that decision and project (schema 010 and later; always zero on older boards).
  `missing_decision_draft` means only a draft exists. `missing_decision_unexplained` means
  that no reason was recorded, usually for older runs. Nothing is inferred from missing
  data. The first three are intentional and are never listed. A decision whose document
  exists but fails today's support check is not counted here: its document is counted
  under `documents_held`.
- **Passing the support check is not delivery.** `documents_deliverable` only says that a
  document's wording passes today's support check. `delivery_*` says what the board
  proves about the delivery of the document's current version. It reads the latest
  outbox operation of each destination, never an older one, and it never contacts a sink:
  - `delivery_receipted`: a committed write of the current version and body, with a
    committed receipt for that version, at the destination its route names today.
  - `delivery_queued`: a write of the current version waits for a route that is still
    configured. Run `aitopsy sync --run <run_id>`.
  - `delivery_unconfirmed`: a committed write without that proof. The receipt may be
    missing or asynchronous, belong to another version, or belong to a destination the
    route no longer names. A queued write of another version, or one whose envelope
    cannot be read, also counts here.
  - `delivery_held`: the run's compile held the delivery (a guard, no route, or a private
    document without a private destination). A private document without a project, or a
    memory map that no route accepts, also counts when it has no outbox row at all.
  - `delivery_unrouted`: anything else. Nothing was queued, every destination was
    withdrawn or retired, or a write waits for a route that no longer exists.

  A receipt is proof recorded on the board. It does not show that the document is still
  present at the sink or that a search finds it. Missing proof never counts as delivered.
- **Repeated instructions.** The cross-session backstop is not recorded per turn. Its
  repeated instructions are counted under `turns_harness_injected` (boilerplate) or
  `turns_human_pasted` (repeated standalone prompts). Their text is never recovered. To
  keep an instruction you still want, restate it once in a new session or put it in a
  project file, so it is captured as a fresh, intentional confirmation.
- **Cost.**
  - Every document is reviewed once, and each held document reads only its own frozen
    unit, one conversation version at a time.
  - Turn and candidate counts are SQL aggregates.
  - A paraphrase is searched only in turns that share enough words with the statement,
    and each turn is analysed once per conversation.
  - The latest outbox operation of each destination comes from one query per run.
  - Later pages read units, pruned candidates and decisions only as far as the page
    needs.
  - In a synthetic benchmark on a RAM disk, 1,100 documents took about 1.3 s.

## When another component is needed

Turning a lead or a lesson into delivered knowledge or a proposal still needs a run with
a worker (`aitopsy next` explains the options) and, for delivery, `aitopsy sync`. Neither
command here can do that, and neither can make a single lesson an automatic proposal.
