"""Declarative S0..S10 onboarding steps: questions, validation, and command hints.

Questions may be *conditional* (``when``: only active when an earlier answer matches)
or *optional* (``required=False``: listed under ``optional_questions``, recorded and
applied, never blocking). Command hints are templated with earlier answers so ``S7``
re-plans with the ``S5`` compute and privacy choices before the pilot.

Worker trust is always an explicit choice, never a default: ``work_pull`` requires
``worker_lane`` (what the process that runs ``aitopsy work claim`` may receive) and
``cli_driver`` requires ``cli_worker`` (which allowlisted command runs, and therefore
its fixed lane: hosted CLIs are ``cloud``, a local model runner is ``local_only``).
Neither choice is inferred from ``privacy_lane``: a local command can still forward
text to a remote model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aitopsy.config import LANES, ONBOARDING_STATES, SinkConfig
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import UsageError
from aitopsy.inference.cli_worker import ALLOWED_CLI_BINARIES

YES_NO = ("yes", "no")
WEB_PROVIDERS = ("chatgpt", "claude", "grok", "gemini", "perplexity")
PULL_MODES = ("work_pull", "cli_driver")
WORKER_LANES = ("local_only", "private", "cloud")
# Allowlisted CLI workers: plain names, or ``<name>:<model>`` for runners that need a model.
CLI_WORKERS = tuple(sorted(n for n, p in ALLOWED_CLI_BINARIES.items() if not p.needs_model))
CLI_MODEL_PREFIXES = tuple(
    sorted(f"{n}:" for n, p in ALLOWED_CLI_BINARIES.items() if p.needs_model)
)


def _cli_choices(lane: PrivacyLane) -> str:
    return ", ".join(
        f"{name}:<model>" if profile.needs_model else name
        for name, profile in sorted(ALLOWED_CLI_BINARIES.items()) if profile.lane is lane
    ) or "none"


WORKER_LANE_PROMPT = (
    "Who runs `aitopsy work claim`, and what may it receive? 'local_only': a worker that "
    "processes text entirely on this machine (local model); never receives private units. "
    "'private': the same, and you also trust it with private chats (personal/secret "
    "buckets). 'cloud': a hosted model such as a coding-agent subscription; it receives "
    "only cloud-lane units and needs cloud egress consent (privacy_lane cloud). There is "
    "no default: a local command can still forward text to a remote model."
)
CLI_WORKER_PROMPT = (
    "Which allowlisted command should process packs? Hosted CLIs send text to their "
    f"provider (cloud lane, needs privacy_lane cloud): {_cli_choices(PrivacyLane.CLOUD)}. "
    f"On-machine runners (local_only lane, never private): "
    f"{_cli_choices(PrivacyLane.LOCAL_ONLY)}."
)
_BUCKET_ITEM_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}(=(" + "|".join(LANES) + r"))?$")
# Model names reach a fixed argv (never a shell); still refuse anything flag-like.
_CLI_ALTERNATIVES = [re.escape(name) for name in CLI_WORKERS] + [
    re.escape(prefix) + r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}" for prefix in CLI_MODEL_PREFIXES
]
_CLI_WORKER_RE = re.compile(r"^(?:" + "|".join(_CLI_ALTERNATIVES) + r")$")


@dataclass(frozen=True, slots=True)
class Question:
    qid: str
    prompt: str
    options: tuple[str, ...]
    advance: tuple[str, ...] | None = None  # values that complete it (None: any valid value)
    prefixes: tuple[str, ...] = ()  # accepted "prefix:<free text>" forms
    free_text: bool = False
    multi: bool = False  # comma-separated subset of options
    required: bool = True  # optional questions never block advancement
    when: tuple[str, tuple[str, ...]] | None = None  # (question_id, values) activation rule
    item_pattern: re.Pattern[str] | None = None  # free multi lists: per-item validation
    pattern: re.Pattern[str] | None = None  # single values: whole-value validation

    def active(self, answers: Mapping[str, Any]) -> bool:
        if self.when is None:
            return True
        qid, values = self.when
        return str(answers.get(qid, "")).partition(":")[0] in values


@dataclass(frozen=True, slots=True)
class Step:
    next_step: str
    command_hint: str
    questions: tuple[Question, ...]


STEPS: dict[str, Step] = {
    "S0_BOOTSTRAP": Step(
        "Check the environment (Python 3.11+, WAL-safe state dir, migrations).",
        "aitopsy doctor --json",
        (Question("bootstrap_ack", "Doctor reports no failing checks. Continue?", YES_NO,
                  advance=("yes",)),),
    ),
    "S1_DISCOVER": Step(
        "Discover local AI chat stores and confirm which ones to include.",
        "aitopsy probe --json",
        (Question("inventory_confirm", "Confirm the discovered inventory, or add roots/excludes.",
                  ("confirm",), advance=("confirm",), prefixes=("add_root:", "exclude:")),),
    ),
    "S2_EXPORT_WIZARD": Step(
        "Pick web apps to export from; drop archives into the inbox (non-blocking).",
        "aitopsy import-export <archive> --json",
        (Question("web_exports", "Which web apps do you use? (comma list or 'none')",
                  (*WEB_PROVIDERS, "none"), multi=True),),
    ),
    "S3_INGEST": Step(
        "Snapshot sources and freeze the coverage denominator (zero-LLM Tier-0 ingest).",
        "aitopsy plan-run --preset fast --json",
        (Question("ingest_done", "Has `plan-run` frozen a denominator? ('skip' if no sources)",
                  ("yes", "skip"), advance=("yes", "skip")),),
    ),
    "S4_TIER0_REPORT": Step(
        "Review the zero-LLM Tier-0 utilization report and first QoL proposals.",
        "aitopsy report --tier0 --json",
        (Question("tier0_reviewed", "Have you reviewed the Tier-0 findings?", YES_NO,
                  advance=("yes",)),),
    ),
    "S5_COMPUTE_PLAN": Step(
        "Choose inference backend, privacy posture, and budget preset ('none' = Tier-0 only).",
        "aitopsy bench --canary --json",
        (
            Question("inference_mode", "Inference backend? ('none' finishes after Tier-0)",
                     ("none", "cloud", "work_pull", "cli_driver"), prefixes=("openai_compat:",)),
            Question("worker_lane", WORKER_LANE_PROMPT, WORKER_LANES,
                     when=("inference_mode", ("work_pull",))),
            Question("cli_worker", CLI_WORKER_PROMPT, CLI_WORKERS, prefixes=CLI_MODEL_PREFIXES,
                     when=("inference_mode", ("cli_driver",)), pattern=_CLI_WORKER_RE),
            Question("privacy_lane", "Default privacy lane for derived knowledge?",
                     ("local_only", "private", "cloud")),
            Question("run_preset", "Run preset?", ("fast", "balanced", "deep")),
            Question("buckets", "Sensitivity buckets ('default' or a,b,c / bucket=lane floors)",
                     ("default",), multi=True, free_text=True, required=False,
                     item_pattern=_BUCKET_ITEM_RE),
        ),
    ),
    "S6_RAG_SINK": Step(
        "Choose where verified knowledge is delivered (BYO-RAG sink).",
        "aitopsy doctor --json",
        (
            Question("sink_kind", "Knowledge sink?",
                     tuple(k for k in SinkConfig.CHOICES["kind"] if k != "plugin"),
                     prefixes=("plugin:",)),
            Question("sink_destination", "Sink destination path/URL ('default' keeps it unset)",
                     ("default",), free_text=True),
        ),
    ),
    "S7_PILOT": Step(
        "Re-plan with the S5 choices, run a ~3% stratified pilot, and review sample outputs.",
        "aitopsy plan-run --preset {run_preset} --json && aitopsy run --pilot --json",
        (Question("pilot_approve", "Approve the full run based on the pilot?", YES_NO,
                  advance=("yes",)),),
    ),
    "S8_FULL_RUN": Step(
        "Start a fresh plan for the full input, then verify UNACCOUNTED == 0.",
        "aitopsy plan-run --preset {run_preset} --json && aitopsy run --plan <plan_id> --json "
        "&& aitopsy verify --run <plan_id> --level all --json",
        (Question("full_run_verified", "Did `verify --level all` pass?", YES_NO,
                  advance=("yes",)),),
    ),
    "S9_PROMOTE": Step(
        "Triage ranked proposals (preview, then consented commit) and sync the corpus.",
        "aitopsy proposals list --ranked --json",
        (Question("promote_done", "Top proposals triaged and corpus synced?", YES_NO,
                  advance=("yes",)),),
    ),
    "S10_CONTINUOUS": Step(
        "Choose a cadence for incremental runs. Host activation is a separate step.",
        "aitopsy schedule status --json",
        (Question("schedule_cadence", "How often should aitopsy run?",
                  ("nightly", "weekly", "off")),),
    ),
}  # fmt: skip

# With ``inference_mode = none`` there is no Tier-1 Map: pilot and full run are skipped.
TIER0_ONLY_SKIPS = frozenset({"S7_PILOT", "S8_FULL_RUN"})


def tier0_only(answers: Mapping[str, Any]) -> bool:
    return answers.get("inference_mode") == "none"


def skipped(state: str, answers: Mapping[str, Any]) -> bool:
    return state in TIER0_ONLY_SKIPS and tier0_only(answers)


# A completed pilot run makes `run --resume` an incremental delta that never re-admits the
# pilot's deferred remainder, so the pull-worker full run starts from a fresh plan.
PULL_HINTS: dict[str, str] = {
    "S8_FULL_RUN": "aitopsy plan-run --preset {run_preset} --json && "
                   "aitopsy run --plan <plan_id> --json",
}
_CLAIM = "aitopsy work claim --run <plan_id> --out <tmp_dir>/<n>.json --json"
_LOOP = [
    f"{_CLAIM}  # repeat until data.lease is null; one fresh subagent per pack file",
    "aitopsy work submit <lease_id> <tmp_dir>/<n>.result.json --json  "
    "# or: aitopsy work release <lease_id> --json",
    "aitopsy run --plan <plan_id> --json  # finalize; status AWAITING_WORKERS means "
    "audit re-queued units: claim/submit again, then finalize again",
    "aitopsy verify --run <plan_id> --level all --json",
]
WORKER_STEPS: dict[str, list[str]] = {
    "S7_PILOT": [
        "aitopsy plan-run --preset {run_preset} --json  # data.plan_id is <plan_id>",
        "aitopsy run --plan <plan_id> --pilot --json  # status AWAITING_WORKERS",
        *_LOOP,
    ],
    "S8_FULL_RUN": [
        "aitopsy plan-run --preset {run_preset} --json  # new <plan_id>; re-admits the "
        "pilot remainder",
        "aitopsy run --plan <plan_id> --json  # status AWAITING_WORKERS",
        *_LOOP,
    ],
    "S9_PROMOTE": [
        "aitopsy sync --json  # deliver verified knowledge to the configured sink",
        "aitopsy proposals list --ranked --json",
    ],
}


def pull_mode(answers: Mapping[str, Any]) -> bool:
    return str(answers.get("inference_mode", "")).partition(":")[0] == "work_pull"


def command_hint(state: str, answers: Mapping[str, Any]) -> str:
    cadence = answers.get("schedule_cadence")
    if state == "S10_CONTINUOUS" and cadence in ("weekly", "nightly"):
        return f"aitopsy schedule install --cadence {cadence} --json"
    values = {"run_preset": answers.get("run_preset") or "balanced"}
    template = PULL_HINTS.get(state) if pull_mode(answers) else None
    return (template or STEPS[state].command_hint).format(**values)


def worker_steps(state: str, answers: Mapping[str, Any]) -> list[str]:
    """Ordered pull-worker commands for ``state`` (empty unless ``work_pull``)."""
    if not pull_mode(answers) or skipped(state, answers):
        return []
    values = {"run_preset": answers.get("run_preset") or "balanced"}
    return [step.format(**values) for step in WORKER_STEPS.get(state, [])]


def find_question(state: str, qid: str) -> Question:
    """``qid`` from the current state or any earlier one (earlier answers are revisable)."""
    upto = ONBOARDING_STATES[: ONBOARDING_STATES.index(state) + 1]
    for name in reversed(upto):
        for q in STEPS[name].questions:
            if q.qid == qid:
                return q
    raise UsageError(
        f"question {qid!r} does not belong to onboarding state {state}",
        details={"state": state, "expected": [q.qid for q in STEPS[state].questions]},
    )


def _multi(q: Question, value: str) -> str | None:
    parts = [p.strip().lower() for p in value.split(",") if p.strip()]
    if not parts:
        return None
    if q.item_pattern is not None:
        if parts == ["default"] or all(q.item_pattern.match(p) for p in parts):
            return ",".join(dict.fromkeys(parts))
        return None
    bad = [p for p in parts if p not in q.options]
    if not bad and ("none" not in parts or parts == ["none"]):
        return ",".join(dict.fromkeys(parts))
    return None


def normalize_value(q: Question, raw: str) -> str:
    value = raw.strip()
    if q.multi:
        normalized = _multi(q, value)
        if normalized is not None:
            return normalized
    else:
        prefixed = any(value.startswith(p) and len(value) > len(p) for p in q.prefixes)
        accepted = value in q.options or (q.free_text and bool(value)) or prefixed
        if accepted and (q.pattern is None or q.pattern.match(value)):
            return value
    raise UsageError(
        f"invalid value {raw!r} for {q.qid}",
        details={"question_id": q.qid, "options": list(q.options), "prefixes": list(q.prefixes)},
    )


def completed(q: Question, answers: Mapping[str, Any]) -> bool:
    if q.qid not in answers:
        return False
    return q.advance is None or answers[q.qid] in q.advance


def pending(state: str, answers: Mapping[str, Any]) -> list[Question]:
    """Required, active, unanswered questions blocking ``state`` (none when skipped)."""
    if skipped(state, answers):
        return []
    return [
        q for q in STEPS[state].questions
        if q.required and q.active(answers) and not completed(q, answers)
    ]  # fmt: skip


def earlier_pending(state: str, answers: Mapping[str, Any]) -> list[tuple[str, Question]]:
    """``(state, question)`` still owed by states *before* ``state``.

    A setup saved by an older build may have passed a state whose question is now
    required (e.g. ``worker_lane`` for ``work_pull``); such a question blocks again.
    """
    out: list[tuple[str, Question]] = []
    for name in ONBOARDING_STATES[: ONBOARDING_STATES.index(state)]:
        out.extend((name, q) for q in pending(name, answers))
    return out


def optional_open(state: str, answers: Mapping[str, Any]) -> list[Question]:
    return [
        q for q in STEPS[state].questions
        if not q.required and q.active(answers) and q.qid not in answers
    ]  # fmt: skip


def question_view(q: Question) -> dict[str, Any]:
    return {
        "id": q.qid,
        "prompt": q.prompt,
        "options": list(q.options),
        "prefixes": list(q.prefixes),
        "free_text": q.free_text,
        "multi": q.multi,
        "required": q.required,
        "answer_hint": f"aitopsy answer {q.qid} <value> --json",
    }


__all__ = [
    "CLI_MODEL_PREFIXES",
    "CLI_WORKERS",
    "PULL_HINTS",
    "STEPS",
    "TIER0_ONLY_SKIPS",
    "WORKER_LANES",
    "WORKER_STEPS",
    "Question",
    "Step",
    "command_hint",
    "completed",
    "earlier_pending",
    "find_question",
    "normalize_value",
    "optional_open",
    "pending",
    "pull_mode",
    "question_view",
    "skipped",
    "tier0_only",
    "worker_steps",
]
