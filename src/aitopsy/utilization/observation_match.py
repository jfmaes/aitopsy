"""``observational.v1``: preregistered per-session opportunity matching for interventions.

A proposal freezes an *observation spec* derived from its contributing friction
pattern (never transcript text: commands, paths and typed-human prompts are kept
only as SHA-256 signatures of their normalized form). :func:`match_session` decides,
for one completed session, whether it is an eligible opportunity and in which arm:

* ``baseline``: completed sessions ending strictly before ``activated_at`` within
  the prior ``window_days`` (default 30);
* ``treated``: completed sessions starting strictly after ``activated_at`` (and
  ending while the regime is still active).

Sessions with missing or naive timestamps, straddling the activation instant, with
an incomplete observation window, or an unknown terminal outcome are excluded.
Opportunity predicates are matched independently of the friction endpoint
(normalized command / path / prompt signatures, rule relevance predicates, model and
task-class equality); prose is never executed and quiet sessions that show no
opportunity are never counted. The endpoint is the recurrence of *this* detector
pattern in the session (``recurred`` -> a failure trial). Reasons are fixed codes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import posixpath
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from aitopsy.utilization.features import normalize_command, normalize_prompt

SCHEMA = "observational.v1"
WINDOW_DAYS = 30
KEY_FIELDS = ("rule_id", "family", "prompt", "command", "path", "feature", "cluster", "model")
SUPPORTED_FIELDS = frozenset({"command", "path", "prompt", "rule_id", "model"})
TERMINAL_OUTCOMES = frozenset({"resolved", "partial", "abandoned"})
_EVENT_PREDICATES = ("commands", "paths", "prompt_signatures", "rule_paths", "rule_commands")
REASONS = frozenset({
    "unmeasurable", "unscoped", "time_missing", "time_ambiguous", "time_invalid",
    "outside_window", "straddles_activation", "window_incomplete", "regime_inactive",
    "outcome_unknown", "project_mismatch", "model_mismatch", "task_class_mismatch",
    "no_opportunity", "recurred", "no_recurrence",
})  # fmt: skip


@dataclass(frozen=True, slots=True)
class SessionObservation:
    """One Bernoulli trial: ``recurred`` is a failure, otherwise a success."""

    conv_id: str
    arm: str
    recurred: bool
    reason: str

    @property
    def successes(self) -> int:
        return 0 if self.recurred else 1

    @property
    def failures(self) -> int:
        return 1 if self.recurred else 0


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_path(path: str) -> str:
    text = str(path).strip().replace("\\", "/")
    return posixpath.normpath(text) if text else ""


def payload_pattern(payload: Mapping[str, Any]) -> str:
    """The friction pattern key (``field=value``) shared with proposal ranking."""
    for name in KEY_FIELDS:
        if name in payload:
            return f"{name}={payload[name]}"
    return f"kind={payload.get('kind', '')}"


def pattern_hash(detector_id: str, pattern: str) -> str:
    return sha(f"{detector_id}|{pattern}")


def _sig(field: str, value: Any) -> str:
    if field == "command":
        return sha(normalize_command(str(value)))
    if field == "path":
        return sha(norm_path(str(value)))
    return sha(normalize_prompt(str(value)))


def _str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Iterable):
        return [str(v) for v in value if isinstance(v, str) and v.strip()]
    return []


def build_observation_spec(
    detector_id: str,
    pattern: str,
    payloads: Sequence[Mapping[str, Any]],
    task_classes: Sequence[str | None] = (),
    *,
    project_key: str | None = None,
) -> dict[str, Any]:
    """Preregistered ``observational.v1`` spec for one ranked friction pattern."""
    field, _, value = pattern.partition("=")
    predicates: dict[str, Any] = {}
    reason: str | None = None
    if field not in SUPPORTED_FIELDS:
        reason = "unsupported_predicate"
    elif field == "command":
        predicates["commands"] = [_sig("command", value)]
    elif field == "path":
        predicates["paths"] = [_sig("path", value)]
    elif field == "prompt":
        predicates["prompt_signatures"] = [_sig("prompt", value)]
    elif field == "model":
        predicates["model"] = value
    else:  # rule_id: needs declared relevance predicates (paths / command prefixes)
        rule_paths = sorted(
            {norm_path(p) for pl in payloads for p in _str_list(pl.get("rule_paths"))}
        )
        rule_cmds = sorted(
            {normalize_command(c) for pl in payloads for c in _str_list(pl.get("rule_commands"))}
        )
        if rule_paths:
            predicates["rule_paths"] = rule_paths
        if rule_cmds:
            predicates["rule_commands"] = rule_cmds
        if not rule_paths and not rule_cmds:
            reason = "unsupported_predicate"
    classes = {t for t in task_classes}
    if len(classes) == 1 and None not in classes:
        predicates["task_class"] = next(iter(classes))
    return {
        "schema": SCHEMA,
        "detector_id": detector_id,
        "pattern_field": field,
        "pattern_hash": pattern_hash(detector_id, pattern),
        "endpoint": "pattern_recurrence",
        "measurable": reason is None,
        "reason": reason,
        "predicates": predicates,
        "project_key": project_key,
        "window_days": WINDOW_DAYS,
    }


def spec_status(spec: Any) -> str | None:
    """``None`` when ``spec`` is usable, else a fixed reason code."""
    if not isinstance(spec, Mapping) or spec.get("schema") != SCHEMA:
        return "unmeasurable"
    if not spec.get("measurable") or not isinstance(spec.get("predicates"), Mapping):
        return "unmeasurable"
    if not isinstance(spec.get("pattern_hash"), str):
        return "unmeasurable"
    if not isinstance(spec.get("project_key"), str) or not spec["project_key"]:
        return "unscoped"
    return None


def parse_ts(value: Any) -> tuple[datetime | None, str | None]:
    """Timezone-aware instant, or ``(None, reason)`` for missing/naive/invalid values."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None, "time_ambiguous"
    else:
        return None, "time_missing"
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None, "time_ambiguous"
    return dt, None


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _event_parts(event: Any) -> tuple[str, str, list[dict[str, Any]]]:
    author = _get(event, "author") or _get(event, "author_kind") or ""
    author = str(getattr(author, "value", author))
    blocks = _get(event, "blocks")
    if blocks:
        metas = [dict(_get(b, "meta") or {}) for b in blocks]
        text = "\n".join(str(_get(b, "text") or "") for b in blocks)
    else:
        metas = [dict(_get(event, "meta") or {})]
        text = str(_get(event, "text") or "")
    return author, text, metas


def opportunity(predicates: Mapping[str, Any], events: Iterable[Any]) -> bool:
    """Any event-level predicate matched (commands, paths, prompts, rule relevance)."""
    cmds = set(_str_list(predicates.get("commands")))
    paths = set(_str_list(predicates.get("paths")))
    prompts = set(_str_list(predicates.get("prompt_signatures")))
    rule_paths = _str_list(predicates.get("rule_paths"))
    rule_cmds = _str_list(predicates.get("rule_commands"))
    for event in events:
        author, text, metas = _event_parts(event)
        if prompts and author == "human_typed" and _sig("prompt", text) in prompts:
            return True
        for meta in metas:
            cmd = meta.get("command")
            if isinstance(cmd, str) and cmd.strip():
                ncmd = normalize_command(cmd)
                if sha(ncmd) in cmds:
                    return True
                if any(ncmd == rc or ncmd.startswith(rc + " ") for rc in rule_cmds):
                    return True
            path = meta.get("path")
            if isinstance(path, str) and path.strip():
                npath = norm_path(path)
                if sha(npath) in paths:
                    return True
                if any(fnmatch.fnmatchcase(npath, pat) for pat in rule_paths):
                    return True
    return False


def _arm(
    spec: Mapping[str, Any],
    session: Any,
    activated: datetime,
    started: datetime,
    ended: datetime,
) -> tuple[str | None, str | None]:
    window = timedelta(days=int(spec.get("window_days") or WINDOW_DAYS))
    if ended < activated:
        if ended < activated - window:
            return None, "outside_window"
        return "baseline", None
    if started > activated:
        regime_end, err = parse_ts(_get(session, "regime_ended_at"))
        if regime_end is not None and ended > regime_end:
            return None, "regime_inactive"
        if err == "time_ambiguous":
            return None, "time_ambiguous"
        return "treated", None
    return None, "straddles_activation"


def explain_session(
    spec: Any,
    session: Any,
    *,
    activated_at: Any,
    started_at: Any,
    ended_at: Any,
    events: Iterable[Any],
) -> tuple[SessionObservation | None, str]:
    """``(observation, reason)``; ``observation is None`` means the session is ineligible."""
    bad = spec_status(spec)
    if bad is not None:
        return None, bad
    stamps = []
    for value in (activated_at, started_at, ended_at):
        dt, err = parse_ts(value)
        if dt is None:
            return None, err or "time_missing"
        stamps.append(dt)
    activated, started, ended = stamps
    if ended < started:
        return None, "time_invalid"
    arm, why = _arm(spec, session, activated, started, ended)
    if arm is None:
        return None, why or "straddles_activation"
    until, err = parse_ts(_get(session, "observed_until"))
    if err == "time_ambiguous" or (until is not None and ended > until):
        return None, "window_incomplete"
    if str(_get(session, "outcome") or "unknown") not in TERMINAL_OUTCOMES:
        return None, "outcome_unknown"
    if _get(session, "project_key") != spec["project_key"]:
        return None, "project_mismatch"
    preds = spec["predicates"]
    if preds.get("model") is not None and _get(session, "model") != preds["model"]:
        return None, "model_mismatch"
    if preds.get("task_class") is not None and _get(session, "task_class") != preds["task_class"]:
        return None, "task_class_mismatch"
    has_event_pred = any(preds.get(k) for k in _EVENT_PREDICATES)
    if has_event_pred and not opportunity(preds, events):
        return None, "no_opportunity"
    if not has_event_pred and preds.get("model") is None:
        return None, "unmeasurable"
    patterns = set(_str_list(_get(session, "friction_patterns")))
    recurred = spec["pattern_hash"] in patterns
    reason = "recurred" if recurred else "no_recurrence"
    return SessionObservation(str(_get(session, "conv_id")), arm, recurred, reason), reason


def match_session(
    spec: Any,
    session: Any,
    *,
    activated_at: Any,
    started_at: Any,
    ended_at: Any,
    events: Iterable[Any],
) -> SessionObservation | None:
    """Eligible ``observational.v1`` trial for ``session`` or ``None`` (see module doc)."""
    return explain_session(
        spec,
        session,
        activated_at=activated_at,
        started_at=started_at,
        ended_at=ended_at,
        events=events,
    )[0]


__all__ = [
    "KEY_FIELDS",
    "REASONS",
    "SCHEMA",
    "WINDOW_DAYS",
    "SessionObservation",
    "build_observation_spec",
    "explain_session",
    "match_session",
    "norm_path",
    "opportunity",
    "parse_ts",
    "pattern_hash",
    "payload_pattern",
    "spec_status",
]
