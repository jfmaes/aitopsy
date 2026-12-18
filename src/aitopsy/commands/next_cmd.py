"""``aitopsy next`` / ``aitopsy answer``: the deterministic S0..S10 onboarding driver.

Each state owns an ordered list of questions (:mod:`aitopsy.commands.onboarding_steps`).
``next`` returns the first open required question of the current state plus the exact
CLI command that produces the evidence for it. ``answer`` validates a value, applies
its side effects (config updates, inbox creation), and records it.

Both commands *auto-advance*: whenever every required question of the current state
is answered and its exit gate passes, the machine moves on (repeatedly), so it can
never deadlock with ``blocking_question: null``. With ``inference_mode = none`` the
pilot/full-run states are skipped and onboarding completes after Tier-0.

Pull workers never get an implied trust level. ``S5``..``S8`` stay blocked while the
chosen worker could never receive work -- a ``cloud`` worker without cloud egress
consent, or a worker less trusted than the default privacy lane -- and a setup saved
by an older build that skipped a now-required question is asked again (``repair``).
Explicit ``[inference]`` choices already present in ``config.toml`` count as answers.
"""

from __future__ import annotations

import argparse
import dataclasses
import sqlite3
import tomllib
from typing import TYPE_CHECKING, Any

from aitopsy.board import jobs, ledger
from aitopsy.commands._common import board, latest_run_id, scalar_count, update_config
from aitopsy.commands.onboarding_steps import (
    STEPS,
    Question,
    Step,
    command_hint,
    earlier_pending,
    find_question,
    normalize_value,
    optional_open,
    pending,
    pull_mode,
    question_view,
    skipped,
    worker_steps,
)
from aitopsy.commands.probe_doctor import BoardStatus, doctor_report, inspect_board
from aitopsy.config import LANES, ONBOARDING_STATES, AitopsyConfig, load_config
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import InvariantError
from aitopsy.inference.cli_worker import ALLOWED_CLI_BINARIES
from aitopsy.policy.taint import lane_of

if TYPE_CHECKING:  # pragma: no cover
    from aitopsy.cli import CommandContext

# States in which the pull worker's actual trust decides whether any unit can run.
WORKER_STATES = ("S5_COMPUTE_PLAN", "S6_RAG_SINK", "S7_PILOT", "S8_FULL_RUN")
# Boards a write command must not touch: a newer build's schema, edited history, gaps or
# damage, or a database that is not a blackboard at all.
UNSAFE_BOARDS = frozenset({"newer", "checksum_mismatch", "broken", "foreign"})


@dataclasses.dataclass(frozen=True, slots=True)
class _View:
    """Saved answers plus explicit ``[inference]`` choices found in ``config.toml``."""

    config: AitopsyConfig
    answers: dict[str, Any]
    from_config: dict[str, str]


def _raw_inference(ctx: CommandContext) -> dict[str, Any]:
    path = ctx.paths.config_file
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    table = data.get("inference")
    return table if isinstance(table, dict) else {}


def _view(ctx: CommandContext, config: AitopsyConfig, answers: dict[str, Any]) -> _View:
    raw = _raw_inference(ctx)
    derived: dict[str, str] = {}
    lane = raw.get("worker_lane")
    if "worker_lane" not in answers and isinstance(lane, str) and lane in LANES:
        derived["worker_lane"] = lane  # explicitly written, never the dataclass default
    worker, model = raw.get("worker"), raw.get("model")
    profile = ALLOWED_CLI_BINARIES.get(worker.strip().lower()) if isinstance(worker, str) else None
    if "cli_worker" not in answers and profile is not None:
        if not profile.needs_model:
            derived["cli_worker"] = profile.binary
        elif isinstance(model, str) and model.strip():
            derived["cli_worker"] = f"{profile.binary}:{model.strip()}"
    return _View(config, {**answers, **derived}, derived)


def _cmd(qid: str, value: str) -> str:
    return f"`aitopsy answer {qid} {value} --json`"


def worker_problem(config: AitopsyConfig, answers: dict[str, Any]) -> tuple[str, str] | None:
    """``(question_id, reason)`` when the configured pull worker could never receive work."""
    mode = config.inference.mode
    if mode == "work_pull" and "worker_lane" in answers:
        lane, qid, who = lane_of(config.inference.worker_lane), "worker_lane", "the pull worker"
        local = f"{_cmd('worker_lane', 'local_only')} / {_cmd('worker_lane', 'private')}"
    elif mode == "cli_driver" and "cli_worker" in answers:
        name = (config.inference.worker or "").strip().lower()
        profile = ALLOWED_CLI_BINARIES.get(name)
        if profile is None:
            return "cli_worker", ("[inference].worker is not an allowlisted CLI worker; answer "
                                  "`cli_worker` to pick one")
        if profile.needs_model and not (config.inference.model or "").strip():
            return "cli_worker", (f"`{name}` needs a model: answer "
                                  f"{_cmd('cli_worker', name + ':<model>')}")
        lane, qid, who = profile.lane, "cli_worker", f"`{name}`"
        local = "an on-machine `cli_worker` runner"
    else:
        return None
    if lane is PrivacyLane.CLOUD and not config.privacy.allow_cloud_egress:
        return qid, (f"{who} is cloud-lane (text leaves this machine for a hosted model), but "
                     "cloud egress consent is off, so `aitopsy work claim`/`run` would release "
                     f"nothing. Answer {_cmd('privacy_lane', 'cloud')} to consent, or choose "
                     f"{local} for a worker that runs entirely on this machine")
    default = lane_of(config.privacy.default_lane)
    if not default.allows(lane):
        return qid, (f"privacy_lane {default.value} labels every chat {default.value} or "
                     f"stricter, but {who} may only receive {lane.value} units, so no unit "
                     f"could ever be processed. Choose a worker trusted with {default.value} "
                     f"text (only if it runs entirely on this machine), or a less strict "
                     f"`privacy_lane`")
    return None


def _side_effects(ctx: CommandContext, qid: str, value: str) -> dict[str, Any]:
    """Apply config/inbox effects of one answer; return a description of what changed."""
    cfg = ctx.config
    updates: dict[str, dict[str, Any]] = {}
    effects: dict[str, Any] = {}
    if qid == "inventory_confirm" and value.startswith("add_root:"):
        updates["sources"] = {"roots": [*cfg.sources.roots, value.split(":", 1)[1]]}
    elif qid == "inventory_confirm" and value.startswith("exclude:"):
        updates["sources"] = {"exclude": [*cfg.sources.exclude, value.split(":", 1)[1]]}
    elif qid == "web_exports":
        inbox = ctx.paths.state_dir / "inbox"
        inbox.mkdir(parents=True, exist_ok=True)
        chosen = [] if value == "none" else value.split(",")
        effects["inbox_dir"] = str(inbox)
        effects["export_guides"] = [f"docs/exports/{p}.md" for p in chosen]
    elif qid == "inference_mode":
        mode, _, endpoint = value.partition(":")
        updates["inference"] = {"mode": mode, **({"endpoint": endpoint} if endpoint else {})}
    elif qid == "worker_lane":
        updates["inference"] = {"worker_lane": value}
    elif qid == "cli_worker":
        binary, _, model = value.partition(":")
        updates["inference"] = {"worker": binary, **({"model": model} if model else {})}
    elif qid == "buckets" and value != "default":
        names, floors = [], dict(cfg.privacy.bucket_floors)
        for item in value.split(","):
            name, _, lane = item.partition("=")
            names.append(name)
            if lane:
                floors[name] = lane
        updates["privacy"] = {"buckets": list(dict.fromkeys(names)), "bucket_floors": floors}
    elif qid == "privacy_lane":
        updates["privacy"] = {"default_lane": value, "allow_cloud_egress": value == "cloud"}
    elif qid == "sink_kind":
        kind, _, plugin = value.partition(":")
        updates["sink"] = {"kind": kind, **({"plugin": plugin} if plugin else {})}
    elif qid == "sink_destination" and value != "default":
        updates["sink"] = {"destination": value}
    if updates:
        update_config(ctx.paths.config_file, updates)
        effects["config_file"] = str(ctx.paths.config_file)
        effects["config_updates"] = updates
    return effects


def _gate(
    ctx: CommandContext, conn: sqlite3.Connection, state: str, view: _View
) -> str | None:
    """Return a human reason the exit gate is closed, or ``None`` when it passes."""
    answers = view.answers
    if skipped(state, answers):
        return None
    if state == "S0_BOOTSTRAP":
        report = doctor_report(ctx)
        if report["status"] == "fail":
            failing = [c["id"] for c in report["checks"] if c["status"] == "fail"]
            return f"doctor has failing checks: {', '.join(failing)}"
    if state in WORKER_STATES:
        problem = worker_problem(view.config, answers)
        if problem is not None:
            return problem[1]
    ingest_claimed = state == "S3_INGEST" and answers.get("ingest_done") == "yes"
    if ingest_claimed and not scalar_count(conn, "SELECT COUNT(*) FROM runs"):
        return "no run has been planned yet; run `aitopsy plan-run` first"
    if state == "S8_FULL_RUN":
        run_id = latest_run_id(conn)
        if run_id is None:
            return "no run exists; run `aitopsy run` and `aitopsy verify --level all`"
        report = ledger.accounting(conn, run_id)
        if not report.ok:
            return f"run {run_id} has UNACCOUNTED={report.unaccounted}"
        if conn.execute(
            "SELECT 1 FROM segment_ledger WHERE run_id = ? AND state = "
            "'EXCLUDED_BUDGET_DEFERRED' AND reason LIKE 'pilot:%' LIMIT 1", (run_id,)
        ).fetchone():
            return "the pilot deferred part of the input. Start a fresh plan for the full run"
    return None


def _facts(ctx: CommandContext, conn: sqlite3.Connection) -> dict[str, Any]:
    stores = {
        str(r["status"]): int(r["n"])
        for r in conn.execute("SELECT status, COUNT(*) AS n FROM source_stores GROUP BY status")
    }
    inbox = ctx.paths.state_dir / "inbox"
    return {
        "stores": stores,
        "runs": scalar_count(conn, "SELECT COUNT(*) FROM runs"),
        "latest_run": latest_run_id(conn),
        "open_proposals": scalar_count(
            conn, "SELECT COUNT(*) FROM utilization_proposals WHERE status = 'OPEN'"
        ),
        "outbox_pending": scalar_count(
            conn, "SELECT COUNT(*) FROM sink_outbox WHERE state IN ('PENDING', 'FAILED_RETRYABLE')"
        ),
        "inbox_items": len(list(inbox.iterdir())) if inbox.is_dir() else 0,
    }


def _repair(state: str, view: _View) -> dict[str, Any] | None:
    """The earliest owed question of an earlier state, or a worker that cannot run."""
    owed = earlier_pending(state, view.answers)
    if owed:
        origin, question = owed[0]
        return {"state": origin, "question_id": question.qid,
                "reason": f"{origin} now requires `{question.qid}` (an earlier setup skipped it)"}
    if state in WORKER_STATES and not skipped(state, view.answers):
        problem = worker_problem(view.config, view.answers)
        if problem is not None:
            return {"state": "S5_COMPUTE_PLAN", "question_id": problem[0], "reason": problem[1]}
    return None


def _advance(
    ctx: CommandContext, conn: sqlite3.Connection, row: dict[str, Any], note: str,
    config: AitopsyConfig,
) -> tuple[dict[str, Any], list[str]]:
    """Move forward while the current state is complete and its gate passes."""
    moved: list[str] = []
    while row["state"] != ONBOARDING_STATES[-1]:
        state, view = row["state"], _view(ctx, config, row["answers"])
        if pending(state, view.answers) or earlier_pending(state, view.answers):
            break
        if _gate(ctx, conn, state, view) is not None:
            break
        target = ONBOARDING_STATES[ONBOARDING_STATES.index(state) + 1]
        reason = "skipped: inference_mode=none" if skipped(state, view.answers) else note
        row = jobs.onboarding_set_state(conn, target, note=reason)
        moved.append(target)
    return row, moved


def _describe(
    ctx: CommandContext, conn: sqlite3.Connection, row: dict[str, Any], config: AitopsyConfig
) -> dict:
    state = row["state"]
    step = STEPS[state]
    view = _view(ctx, config, row["answers"])
    answers = view.answers
    open_required = pending(state, answers)
    # An owed earlier choice outranks this state's own questions; within S5 itself the
    # unanswered questions come first (a pending privacy_lane may still resolve it).
    choosing = state == "S5_COMPUTE_PLAN" and bool(open_required)
    repair = None if choosing else _repair(state, view)
    index = ONBOARDING_STATES.index(state)
    total = len(ONBOARDING_STATES)
    complete = state == ONBOARDING_STATES[-1] and not open_required
    question = open_required[0] if open_required else None
    if repair is not None:
        question = find_question(state, repair["question_id"])
    gate = None
    if repair is not None:
        gate = repair["reason"]
    elif not open_required or state == "S8_FULL_RUN":
        gate = _gate(ctx, conn, state, view)
    if complete:
        next_step = (
            "Onboarding complete. You chose manual runs. Existing host jobs are unchanged."
            if answers.get("schedule_cadence") == "off"
            else "Onboarding complete. Use the suggested command to generate schedule files. "
                 "Host activation is separate."
        )
        if pull_mode(answers):
            next_step += " A pull worker must process new packs before finalization and sync."
    elif repair is not None:
        next_step = f"Revisit `{repair['question_id']}`: {repair['reason']}"
    elif question is None and gate is not None:
        next_step = f"Waiting on evidence: {gate}. Run `{command_hint(state, answers)}`."
    else:
        next_step = step.next_step
    return {
        "state": state,
        "next_step": next_step,
        "blocking_question": question_view(question) if question else None,
        "optional_questions": [question_view(q) for q in optional_open(state, answers)],
        "options": list(question.options) if question else [],
        "command_hint": command_hint(state, answers),
        "worker_steps": worker_steps(state, answers),
        "gate_blocked": gate,
        "repair": repair,
        "skipped": skipped(state, answers),
        "complete": complete,
        "progress": {
            "index": index,
            "total": total,
            "percent": round(100 * (index + (1 if complete else 0)) / total, 1),
            "completed_states": list(ONBOARDING_STATES[:index]),
        },
        "facts": _facts(ctx, conn),
        "answers": row["answers"],
        "answers_from_config": view.from_config,
    }


def _guard_board(ctx: CommandContext) -> BoardStatus:
    """Refuse to open (and so migrate) a board this build must not write."""
    status = inspect_board(ctx.paths.board_path)
    if status.state in UNSAFE_BOARDS:
        raise InvariantError(
            f"onboarding will not open this blackboard: {status.message()}",
            details={"board": status.to_dict(),
                     "remediation": status.remediation(str(ctx.paths.state_dir))},
        )
    return status


def _board_note(before: BoardStatus) -> dict[str, Any] | None:
    if before.state != "outdated":
        return None
    return {"migrated_from": before.version, "migrated_to": before.expected,
            "applied": list(before.pending),
            "note": "this write command applied pending blackboard migrations"}


def run_next(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    before = _guard_board(ctx)
    with board(ctx) as conn:
        row = jobs.onboarding_get(conn, initial=ctx.config.onboarding.initial_state)
        row, moved = _advance(ctx, conn, row, "auto-advance: state complete and gate passed",
                              ctx.config)
        result = _describe(ctx, conn, row, ctx.config)
    result["auto_advanced"] = moved
    result["board_upgrade"] = _board_note(before)
    return result


def run_answer(args: argparse.Namespace, ctx: CommandContext) -> dict[str, Any]:
    before = _guard_board(ctx)
    with board(ctx) as conn:
        row = jobs.onboarding_get(conn, initial=ctx.config.onboarding.initial_state)
        state = row["state"]
        question = find_question(state, args.question_id)
        value = normalize_value(question, args.value)
        effects = _side_effects(ctx, question.qid, value)
        config = load_config(ctx.paths.config_file) if "config_updates" in effects else ctx.config
        after = dataclasses.replace(ctx, config=config)
        row = jobs.onboarding_record_answer(conn, question.qid, value)
        row, moved = _advance(after, conn, row, f"{question.qid}={value}", config)
        result = _describe(after, conn, row, config)
    result.update(
        {
            "recorded": {"question_id": question.qid, "value": value},
            "advanced": bool(moved),
            "auto_advanced": moved,
            "previous_state": state,
            "effects": effects,
            "board_upgrade": _board_note(before),
        }
    )
    return result


__all__ = [
    "STEPS",
    "UNSAFE_BOARDS",
    "WORKER_STATES",
    "Question",
    "Step",
    "normalize_value",
    "run_answer",
    "run_next",
    "worker_problem",
]
