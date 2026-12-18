# Onboarding: the `S0` → `S10` state machine

`aitopsy` onboards users through a deterministic state machine persisted in the
blackboard (`onboarding_state`). Humans can drive it directly; coding agents drive it
through the bundled [`aitopsy-onboard`](../skills/aitopsy-onboard/SKILL.md) skill.

```text
aitopsy next --json                 # where am I, what is blocking, what to run
aitopsy answer <question_id> <value> --json
```

`next` returns:

| Field | Meaning |
|---|---|
| `state` | Current state (`S0_BOOTSTRAP` … `S10_CONTINUOUS`). |
| `next_step` | One-line description of the goal of this state. |
| `command_hint` | Exact command that produces the evidence for the open question. |
| `worker_steps` | With `inference_mode = work_pull`: the ordered pull-worker commands for this state (pilot, full run, sync). Empty otherwise. |
| `blocking_question` | `{id, prompt, options, prefixes, free_text, multi, required, answer_hint}` or `null`. |
| `repair` | `{state, question_id, reason}` when an earlier choice must be revisited first, else `null`. |
| `optional_questions` | Non-blocking questions you may answer in this state (e.g. `buckets`). |
| `options` | Allowed literal values for the open question. |
| `gate_blocked` | Why the exit gate is closed even though all questions are answered, or `null`. |
| `skipped` | `true` when this state does not apply (pilot/full run with `inference_mode = none`). |
| `auto_advanced` | States passed automatically by this call (complete + gate open). |
| `progress` | `{index, total, percent, completed_states}`. |
| `facts` | Board summary: stores by status, runs, latest run, open proposals, outbox backlog, inbox items. |
| `answers` / `answers_from_config` | Saved answers, and explicit `[inference]` choices found in `config.toml` that count as answers. |
| `board_upgrade` | Set when this call applied pending blackboard migrations (see *Upgrades*). |

`answer` validates the value, applies side effects, records it, and advances only when
every required question of the state is complete **and** the state's exit gate passes.
`next` performs the same check, so a state whose questions were answered earlier and
whose gate has since opened (e.g. `plan-run` finished) advances on the next `next`:
the machine never deadlocks with `blocking_question: null`. Questions from the current
or an *earlier* state may be (re-)answered at any time; questions from a later state,
and invalid values, exit `2` with the expected options in `error.details`. Answers that
change configuration are merged into `config.toml` (validated before writing) and
echoed under `effects.config_updates`.

## States

| State | Questions (values) | Exit gate |
|---|---|---|
| `S0_BOOTSTRAP` | `bootstrap_ack` (`yes`/`no`) | `aitopsy doctor` has no failing check (WAL-safe state dir, schema, SQLite). |
| `S1_DISCOVER` | `inventory_confirm` (`confirm`, `add_root:<dir>`, `exclude:<glob>`) | `confirm`. `add_root`/`exclude` update `[sources]` and keep you in `S1`. |
| `S2_EXPORT_WIZARD` | `web_exports` (comma list of `chatgpt,claude,grok,gemini,perplexity`, or `none`) | Non-blocking. Creates `<state_dir>/inbox`; late archives arrive via `import-export`. |
| `S3_INGEST` | `ingest_done` (`yes`/`skip`) | `yes` requires at least one planned run (`aitopsy plan-run`). |
| `S4_TIER0_REPORT` | `tier0_reviewed` (`yes`/`no`) | `yes`. The Tier-0 report makes zero LLM calls. |
| `S5_COMPUTE_PLAN` | `inference_mode` (`none`, `cloud`, `work_pull`, `cli_driver`, `openai_compat:<url>`); `worker_lane` (`local_only`, `private`, `cloud`; required for `work_pull`); `cli_worker` (an allowlisted command, or `<runner>:<model>`; required for `cli_driver`); `privacy_lane` (`local_only`, `private`, `cloud`); `run_preset` (`fast`, `balanced`, `deep`); optional `buckets` (`default`, or `a,b,c` with `bucket=lane` floors) | Required questions answered, and the chosen worker can receive work (see below). `privacy_lane cloud` also sets `allow_cloud_egress = true`. |
| `S6_RAG_SINK` | `sink_kind` (any `[sink].kind`, or `plugin:<entry point>`), `sink_destination` (path/URL or `default`) | Both answered. |
| `S7_PILOT` | `pilot_approve` (`yes`/`no`) | `yes`. The hint re-plans with the `S5` choices (`plan-run --preset <run_preset>`) and runs the pilot. Skipped when `inference_mode = none`. |
| `S8_FULL_RUN` | `full_run_verified` (`yes`/`no`) | Start a fresh plan after the pilot for every worker type. The latest run has no pilot deferrals and `UNACCOUNTED == 0`. Skipped when `inference_mode = none` (Tier-0 only). |
| `S9_PROMOTE` | `promote_done` (`yes`/`no`) | `yes`. |
| `S10_CONTINUOUS` | `schedule_cadence` (`nightly`, `weekly`, `off`) | Terminal: `complete = true`. |

## Choosing a worker you actually trust

The worker's lane is the most sensitive data it may receive, so it is always an
explicit answer and never derived from `privacy_lane`: a local command can still
forward text to a remote model.

| You choose | Means | Needs |
|---|---|---|
| `worker_lane local_only` | The process running `aitopsy work claim` keeps text on this machine (for example a local model). It never receives private units. | Nothing else. |
| `worker_lane private` | The same, and you also trust it with private chats (personal or secret buckets, or `privacy_lane private`). | Only choose this when the worker runs entirely on this machine. |
| `worker_lane cloud` | A hosted model, such as a coding-agent subscription. It receives parameterized cloud-lane units only. | `privacy_lane cloud`, which records your cloud-egress consent. |
| `cli_worker <hosted CLI>` | The listed hosted CLIs send prompts to their provider (cloud lane). | `privacy_lane cloud`. |
| `cli_worker <runner>:<model>` | An on-machine runner (local only, never private). | A model name. |

`S5` (and, for older setups, `S6`–`S8`) stays blocked with a `repair` while the choice
could never release a unit: a cloud worker without cloud-egress consent, or a worker
less trusted than the default lane (`privacy_lane private` with a `local_only` worker).
The `repair.reason` names the exact `aitopsy answer` commands that fix it.

Extraction and delivery are separate permissions. An explicitly private pull worker
may map private chats; the resulting `PRIVATE` artifacts are still held unless the
destination is an opted-in local private sink (the built-in SQLite sink with
`accept_private = true`) or `[privacy].private_backend` is configured.

## Pull workers (`work_pull`): the complete loop

`worker_steps` lists the exact commands. For the pilot (`S7`) and the full run (`S8`):

```text
aitopsy plan-run --preset <run_preset> --json          # data.plan_id is <plan_id>
aitopsy run --plan <plan_id> [--pilot] --json          # status AWAITING_WORKERS
repeat until data.lease is null:
  aitopsy work claim --run <plan_id> --out <tmp_dir>/<n>.json --json
  # one FRESH subagent per pack file: answer per map.v1, write <n>.result.json, then
  aitopsy work submit <lease_id> <tmp_dir>/<n>.result.json --json
  # or, if it gives up: aitopsy work release <lease_id> --json
aitopsy run --plan <plan_id> --json                    # finalize: fold, compile, verify
#   AWAITING_WORKERS again means the audit re-queued units: claim/submit, finalize again
aitopsy verify --run <plan_id> --level all --json
```

The full run starts from a fresh `plan-run`: after a completed pilot, `run --resume`
runs an incremental delta that does not re-admit the pilot's deferred remainder.
After `S8`, `aitopsy sync --json` delivers the verified knowledge to the configured
sink (`S9`).

Never relay pack prompts through the parent agent's context: every claimed pack would
stay in the parent transcript and each later turn re-reads all of them (`O(N^2)`
tokens). The subagent reads the pack file itself, submits, and exits; the parent only
sees the compact lease line and the submit receipt. Delete the pack and result files
after submitting.

## Value before configuration

`S0`–`S4` need no model, no API key, and no RAG backend: discovery, snapshots, and the
Tier-0 utilization report are pure standard-library code. Inference and sinks are only
chosen in `S5`–`S6`, after the user has seen concrete findings.

After `S3`, the planned history can already be reviewed without a worker. These
commands are read-only and never migrate the board.

```bash
aitopsy lessons --list-projects --json
aitopsy lessons --project <project_key> --json
aitopsy search "<words>" --project <project_key> --json
aitopsy review-loss --limit 0 --json
```

`lessons` lists observed failure, change and re-run sequences with citations. Search
returns raw typed turns as `unreviewed` leads until a run delivers notes. Every listed
citation reopens with `aitopsy show`. A lesson records an observed order of events and
proves no cause. After `S8`, `search` also returns delivered notes, and
`review-loss --run <plan_id>` explains what the run did not deliver. Show the user these
results before asking for any provider or destination.

## Consent and safety

- `aitopsy apply` is a dry-run preview unless `--commit` is passed; previews never write
  target files (a proposal without a stored patch is compiled and its patch stored first).
- Each commit is journaled under `<state_dir>/journal/<journal_id>`; `aitopsy revert
  <journal_id>` restores the original bytes and skips files the user edited since.
- Completing onboarding records a cadence. It never enables a background job.
  Choosing `off` leaves existing host jobs unchanged. `aitopsy schedule install`
  writes files into `<state_dir>/schedules` and returns `activation_commands`.
  The operator decides whether to enable the job. See
  [when new conversations appear](cli-and-config.md#when-new-conversations-appear)
  for worker, verification and delivery steps.

## Upgrades and read-only diagnostics

`aitopsy doctor` and `aitopsy probe --no-record` never create the blackboard and never
apply migrations; on an existing board they open it read-only (SQLite may leave an
empty `-wal`/`-shm` lock-file pair; the database file is unchanged). `doctor` reports
the schema in `board.migrations` (`board.state`):

| State | Status | Meaning and next step |
|---|---|---|
| `missing` | pass | No board yet; the first write command (`aitopsy next`, `plan-run`) creates it. |
| `current` | pass | Every packaged migration is applied. |
| `outdated` | warn | An older build created it; `pending` lists the migrations. Back up the state directory (no aitopsy process running), then run a write command. |
| `uninitialized` | warn | An empty file; the first write command initializes it. |
| `newer` | fail | A newer build migrated it. Use that build or restore a backup. |
| `checksum_mismatch` | fail | An applied migration differs from this build's. Reinstall the matching build or restore a backup. |
| `broken` / `foreign` / `unreadable` | fail | Damaged, not an aitopsy board, or not readable. Restore or fix the state directory. |

`aitopsy next` and `answer` are write commands: they apply pending migrations and say
so in `board_upgrade`, and they refuse to open a `newer`, `checksum_mismatch`,
`broken` or `foreign` board (exit `4`). Run `aitopsy doctor --json` first after an
upgrade.

## Troubleshooting

Run `aitopsy doctor --json`. Each check has `status` (`pass`/`warn`/`fail`) and a
`remediation`. Use `--strict` to turn failing checks into exit code `4`.
