"""Per-actuator compiler registry: any ranked proposal (``A1``-``A10``) -> ``PatchSet``.

``compile_proposal`` dispatches on the proposal's actuator:

==========  ==============================================  =======================
A2          rules (managed ``AGENTS.md`` block)             :func:`patch_rules`
A3 / A4     ``SKILL.md`` (``>= 3`` distinct episodes gate)   :func:`compile_skill`
A5          stdlib hook + paired replay test                :func:`compile_hook`
A1, A6-A10  JSON config / Markdown managed blocks           :mod:`config_patcher`
==========  ==============================================  =======================

Every target is read from disk as exact bytes (CRLF preserved) relative to
``target_root``, so ``base_hash`` always matches what the apply engine re-hashes.
``spec`` overrides any derived field (rules, skill, hook, families, routing...).
Compilers stay pure: nothing here writes to disk.

Workflow skills (``D2``) are built only from each contributing event's *own* grounded text
(its claim, typed prompt or commands), never from text another conversation contributed:
a step is listed when independent sessions repeat it, and the verification gate lists the
checks the sessions actually ran and passed (:class:`~aitopsy.actuators.skill_compiler.
VerificationCheck`, reviewable commands only). Without an observed check the gate says so
in prose; no generic "run the tests" line is ever presented as a runnable command.
Personal evidence (:mod:`aitopsy.utilization.eligibility`) never reaches a skill or a rule.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.actuators import config_patcher as cfgp
from aitopsy.actuators.diffing import CompiledPatch
from aitopsy.actuators.hook_compiler import (
    HookSpec,
    compile_d16_hook,
    compile_hook,
    coverage_from_events,
)
from aitopsy.actuators.rules_patcher import (
    RuleBlock,
    patch_rules,
    read_target_text,
    stable_rule_id,
)
from aitopsy.actuators.skill_compiler import (
    SkillExample,
    SkillSpec,
    VerificationCheck,
    compile_skill,
)
from aitopsy.domain.change import PatchSet
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent, Proposal
from aitopsy.errors import UsageError
from aitopsy.policy.pii import sanitize
from aitopsy.utilization.eligibility import ineligible_reason, reviewable_command, support_conv

A, D = ActuatorId, DetectorId
DEFAULT_TARGETS: dict[ActuatorId, str] = {
    A.A1: ".claude/settings.json", A.A2: "AGENTS.md", A.A6: ".claude/settings.json",
    A.A7: ".claude/settings.json", A.A8: "AGENTS.md", A.A9: "AGENTS.md", A.A10: "HABITS.md",
}  # fmt: skip
DEFAULT_GATE_STEPS = (
    "Restate the goal and the acceptance criteria before touching files.",
    "List the files you intend to change and why.",
    "Run the project's verification command and quote its result before claiming done.",
)
MANUAL_GATE = (
    "No verification command was observed passing in the cited sessions: confirm the "
    "outcome with the project's own checks before reporting completion."
)
MIN_STEP_SUPPORT = 2  # independent sessions that must repeat a step or a check
_TEXT_KEYS = ("rule_text", "claim", "text", "prompt", "intent")


@dataclass(frozen=True, slots=True)
class ProposalView:
    proposal_id: str
    detector: DetectorId
    actuator: ActuatorId
    title: str
    opportunity_predicate: str = ""


def proposal_view(proposal: Proposal | Mapping[str, Any]) -> ProposalView:
    if isinstance(proposal, Proposal):
        return ProposalView(
            proposal.proposal_id, proposal.detector, proposal.actuator, proposal.title,
            proposal.opportunity_predicate,
        )  # fmt: skip
    det = proposal.get("detector_id") or proposal.get("detector")
    act = proposal.get("actuator_id") or proposal.get("actuator")
    try:
        return ProposalView(
            str(proposal["proposal_id"]), DetectorId(str(det)), ActuatorId(str(act)),
            str(proposal.get("title") or ""), str(proposal.get("opportunity_predicate") or ""),
        )  # fmt: skip
    except (KeyError, ValueError) as exc:
        raise UsageError(f"proposal is missing a valid id/detector/actuator: {exc}") from exc


def _texts(events: Sequence[FrictionEvent]) -> list[str]:
    out: list[str] = []
    for event in events:
        for key in _TEXT_KEYS:
            value = event.payload.get(key)
            if isinstance(value, str) and value.strip():
                out.append(" ".join(value.split()))
                break
    return list(dict.fromkeys(out))


def _values(events: Sequence[FrictionEvent], key: str) -> list[str]:
    raw = (e.payload.get(key) for e in events)
    return list(dict.fromkeys(str(v) for v in raw if isinstance(v, str | int) and str(v)))


def _slug(text: str, *, sep: str = "-", limit: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", sep, text.lower()).strip(sep)[:limit].strip(sep)
    return slug if len(slug) >= 3 else f"aitopsy{sep}{slug or 'item'}"


def _current(root: Path, target: str) -> str | None:
    rel = Path(target)
    if rel.is_absolute() or ".." in rel.parts:
        raise UsageError(f"compile target must stay inside the root: {target!r}")
    return read_target_text(root / rel)


@dataclass(frozen=True, slots=True)
class _Job:
    view: ProposalView
    events: tuple[FrictionEvent, ...]
    root: Path
    spec: Mapping[str, Any]

    def target(self) -> str:
        return str(self.spec.get("target") or DEFAULT_TARGETS.get(self.view.actuator, "AGENTS.md"))


def _san(text: str) -> str:
    return sanitize(text, hosts=True).text


def _list_values(events: Sequence[FrictionEvent], key: str) -> list[str]:
    out: list[str] = []
    for event in events:
        val = event.payload.get(key)
        if isinstance(val, list | tuple):
            out.extend(str(v) for v in val if isinstance(v, str | int) and str(v).strip())
        elif isinstance(val, str) and val.strip():
            out.append(val)
    return list(dict.fromkeys(out))


def _rules(job: _Job) -> CompiledPatch:
    target = job.target()
    current = _current(job.root, target)
    if job.view.detector is D.D13:  # dead rules: retire, never add
        retire = list(job.spec.get("retire") or _values(job.events, "rule_id"))
        result = patch_rules(target, current, [], proposal_id=job.view.proposal_id, retire=retire)
        return result.compiled
    texts = [_san(str(t)) for t in job.spec.get("rules") or _texts(_eligible(job.events))]
    if not texts:  # personal or boilerplate evidence never becomes an instruction
        raise UsageError(f"proposal {job.view.proposal_id} carries no rule text to compile")
    emphasize = any(e.payload.get("escalation") == "emphasized_rule" for e in job.events)
    spans = tuple(dict.fromkeys(e.span_ref for e in job.events if e.span_ref))[:5]
    blocks = []
    for text in texts[:10]:
        line = text if not emphasize or text.startswith("IMPORTANT") else f"IMPORTANT: {text}"
        blocks.append(RuleBlock(stable_rule_id(text), (line[:300],), 1.0, spans))
    return patch_rules(target, current, blocks, proposal_id=job.view.proposal_id).compiled


def _own_text(event: FrictionEvent) -> str:
    for key in ("claim", "prompt", "intent", "text"):
        value = event.payload.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _eligible(events: Sequence[FrictionEvent]) -> list[FrictionEvent]:
    """Events whose own text may feed a skill (personal/boilerplate evidence never does)."""
    return [e for e in events
            if ineligible_reason(_own_text(e), bucket=e.payload.get("bucket")) is None]


def _supported(items: Iterable[tuple[str, str]]) -> list[tuple[str, int]]:
    """``(text, independent sessions)`` best-supported first (first casing kept)."""
    first: dict[str, str] = {}
    convs: dict[str, set[str]] = {}
    for conv, text in items:
        key = text.casefold()
        first.setdefault(key, text)
        convs.setdefault(key, set()).add(conv)
    order = list(first)
    return sorted(((first[k], len(convs[k])) for k in order),
                  key=lambda t: (-t[1], order.index(t[0].casefold())))


def _workflow_steps(events: Sequence[FrictionEvent]) -> list[str]:
    """Steps repeated by independent sessions: own claims/prompts, then own commands."""
    texts = _supported(
        (support_conv(e.payload, e.conv_id), _san(_own_text(e))) for e in events if _own_text(e)
    )
    commands = _supported(
        (support_conv(e.payload, e.conv_id), cmd) for e in events
        for raw in (e.payload.get("own_steps") or ()) if isinstance(raw, str)
        for cmd in [reviewable_command(raw)] if cmd
    )
    steps = [t for t, n in texts if n >= MIN_STEP_SUPPORT]
    steps += [f"Run `{c}`." for c, n in commands if n >= MIN_STEP_SUPPORT]
    return list(dict.fromkeys(steps)) or [t for t, _n in texts][:3]


def _observed_checks(events: Sequence[FrictionEvent]) -> tuple[VerificationCheck, ...]:
    """Checks that passed in >= ``MIN_STEP_SUPPORT`` independent sessions (review only)."""
    seen: dict[str, tuple[set[str], SpanRef | None]] = {}
    for event in events:
        for item in event.payload.get("verified_commands") or ():
            if not isinstance(item, dict) or item.get("status") != "passed":
                continue
            command = reviewable_command(str(item.get("command") or ""))
            if command is None:
                continue
            try:
                span = SpanRef.parse(str(item["span_ref"])) if item.get("span_ref") else None
            except Exception:  # a malformed evidence ref only drops the citation
                span = None
            convs, cited = seen.setdefault(command, (set(), span))
            convs.add(support_conv(event.payload, event.conv_id))
            if cited is None and span is not None:
                seen[command] = (convs, span)
    need = min(MIN_STEP_SUPPORT, len({support_conv(e.payload, e.conv_id) for e in events}))
    return tuple(
        VerificationCheck(cmd, "exit 0 with every test passing", len(convs), span)
        for cmd, (convs, span) in sorted(seen.items())
        if len(convs) >= max(1, need)
    )[:3]


def _resolution(event: FrictionEvent) -> str:
    checks = [str(i.get("command")) for i in event.payload.get("verified_commands") or ()
              if isinstance(i, dict) and i.get("status") == "passed" and i.get("command")]
    if checks:
        return f"Observed passing: `{checks[0]}`."
    return "No passing check was observed in this episode."


def _skill(job: _Job) -> CompiledPatch:
    del_key = "delete_target"
    del_t = str(job.spec.get(del_key) or next(iter(_values(job.events, del_key)), ""))
    if del_t:
        return cfgp.delete_skill_patch(
            del_t, _current(job.root, del_t),
            proposal_id=job.view.proposal_id, actuator=job.view.actuator,
        )  # fmt: skip
    given = job.spec.get("skill")
    is_merge = bool(job.spec.get("merge_skills") or any(
        e.payload.get("action") == "MERGE" or e.payload.get("merge_skills") for e in job.events
    ))
    if isinstance(given, SkillSpec):
        spec = SkillSpec(
            name=given.name, description=_san(given.description),
            triggers=tuple(_san(t) for t in given.triggers),
            steps=tuple(_san(s) for s in given.steps),
            verification=tuple(_san(v) for v in given.verification),
            examples=tuple(
                SkillExample(ex.episode_id, ex.span_ref, _san(ex.situation), _san(ex.resolution))
                for ex in given.examples
            ),
            task_class=given.task_class, checks=given.checks,
            manual_gate=_san(given.manual_gate) if given.manual_gate else "",
        )
    else:
        overrides = dict(given or {})
        events = _eligible(job.events)
        if job.events and not events:
            raise UsageError(f"proposal {job.view.proposal_id} has no eligible evidence")
        workflow = job.view.detector is D.D2 and not is_merge
        if workflow:
            step_pool = _workflow_steps(events)
            texts = step_pool[:1] or [_san(job.view.title)]
        else:
            texts = [_san(t) for t in (_texts(events) or [job.view.title])]
            step_pool = list(dict.fromkeys([
                *(_san(s) for s in _list_values(events, "steps")),
                *(_san(c) for c in _values(events, "command")),
                *texts,
            ]))
        trig_pool = list(dict.fromkeys(_san(t) for t in _list_values(events, "triggers")))
        examples = tuple(
            SkillExample(
                e.episode_id or f"{e.conv_id}:{e.span_ref.format()}", e.span_ref,
                _san(_own_text(e) or (_texts([e]) or [job.view.title])[0]),
                _san(str(e.payload.get("resolution") or (
                    _resolution(e) if workflow else e.payload.get("command")
                    or "No verified outcome was recorded for this episode."))),
            )
            for e in events if e.span_ref is not None
        )
        raw_name = str(
            overrides.get("name") or next(iter(_values(events, "skill_name")), "") or texts[0]
        )
        raw_desc = str(
            overrides.get("description")
            or next(iter(_values(events, "description")), "") or texts[0]
        )
        verif = tuple(_san(str(v)) for v in (overrides.get("verification") or ()))
        checks = () if verif else _observed_checks(events)
        trigs = tuple(_san(str(t)) for t in (overrides.get("triggers") or trig_pool or texts))[:3]
        spec = SkillSpec(
            name=_slug(raw_name) if overrides.get("name") is None else raw_name,
            description=_san(raw_desc)[:200], triggers=trigs,
            steps=tuple(_san(str(s)) for s in (overrides.get("steps") or step_pool))[:8],
            verification=verif, examples=tuple(overrides.get("examples") or examples),
            task_class=overrides.get("task_class")
            or next((e.task_class for e in events if e.task_class), None),
            checks=checks, manual_gate="" if (verif or checks) else MANUAL_GATE,
        )
    skills_dir = str(job.spec.get("skills_dir") or "skills")
    current = _current(job.root, f"{skills_dir}/{spec.name}/SKILL.md")
    actuator = A.A3 if job.view.actuator is A.A3 else A.A4
    return compile_skill(
        spec, proposal_id=job.view.proposal_id, skills_dir=skills_dir, current_text=current,
        min_episodes=1 if (is_merge or job.view.detector is D.D16) else 3, actuator=actuator,
    ).compiled


def _hook(job: _Job) -> CompiledPatch:
    given = job.spec.get("hook")
    if isinstance(given, HookSpec):
        spec = given
    else:
        fields = dict(given or {})
        if job.view.detector is D.D16:
            return compile_d16_hook(
                fields, job.events, job.spec,
                proposal_id=job.view.proposal_id, actuator=job.view.actuator,
            )  # fmt: skip
        rule_id = str(fields.get("rule_id") or next(iter(_values(job.events, "rule_id")), ""))
        pattern = str(fields.get("pattern") or next(iter(_values(job.events, "pattern")), ""))
        if not rule_id or not pattern:
            raise UsageError(f"proposal {job.view.proposal_id} has no rule/pattern for a hook")
        blocks = tuple(fields.get("block_examples") or job.spec.get("block_examples") or ())
        if not blocks:
            raise UsageError("hook compilation needs block examples (resolved evidence text)")
        spec = HookSpec(
            hook_id=str(fields.get("hook_id") or _slug(rule_id, sep="_", limit=60)),
            rule_id=rule_id, event=str(fields.get("event") or "pre_tool"), pattern=pattern,
            message=str(fields.get("message") or f"Blocked by rule {rule_id}."),
            allow_examples=tuple(fields.get("allow_examples") or ("echo aitopsy-allow-probe",)),
            block_examples=blocks, predicate=str(fields.get("predicate") or "forbid"),
            mode=str(fields.get("mode") or "block"),
        )
    coverage, violations, sessions = coverage_from_events(job.events, spec.rule_id)
    return compile_hook(
        spec, proposal_id=job.view.proposal_id,
        coverage=str(job.spec.get("coverage") or coverage),
        violations=int(job.spec.get("violations") or violations),
        sessions=int(job.spec.get("sessions") or sessions),
        hooks_dir=str(job.spec.get("hooks_dir") or "hooks"),
        actuator=A.A7 if job.view.actuator is A.A7 else A.A5,
    ).compiled


def _allowlist(job: _Job) -> CompiledPatch:
    fams = list(job.spec.get("families") or _values(job.events, "family")
                or _list_values(job.events, "families"))
    if not fams and job.view.detector is D.D16:
        fams = ["git status", "ls"]
    if not fams:
        raise UsageError(f"proposal {job.view.proposal_id} names no command family to allow")
    target = job.target()
    return cfgp.permission_allowlist_patch(
        target, _current(job.root, target), fams, proposal_id=job.view.proposal_id
    )


def _routing(job: _Job) -> CompiledPatch:
    routing = job.spec.get("routing")
    if not routing:
        tier = ("small", "low") if job.view.detector is D.D8 else ("frontier", "high")
        classes = _values(job.events, "task_class") or [
            e.task_class for e in job.events if e.task_class
        ] or ["general"]  # fmt: skip
        routing = {c: {"model": tier[0], "effort": tier[1]} for c in classes}
    target = job.target()
    return cfgp.routing_defaults_patch(
        target, _current(job.root, target), routing, proposal_id=job.view.proposal_id
    )


def _context(job: _Job) -> CompiledPatch:
    target = str(
        job.spec.get("target")
        or job.spec.get("mcp_target")
        or job.spec.get("plugin_target")
        or next(iter(_values(job.events, "mcp_target")), "")
        or next(iter(_values(job.events, "plugin_target")), "")
        or job.target()
    )
    disable = tuple(
        job.spec.get("disable_mcp_servers") or _list_values(job.events, "disable_mcp_servers")
    )
    plugins = tuple(job.spec.get("disable_plugins") or _list_values(job.events, "disable_plugins"))
    split_raw = job.spec.get("split_after_turns")
    split = int(split_raw) if split_raw is not None else (None if (disable or plugins) else 60)
    return cfgp.context_hygiene_patch(
        target, _current(job.root, target), proposal_id=job.view.proposal_id,
        split_after_turns=split, disable_mcp_servers=disable, disable_plugins=plugins,
    )


def _memory_map(job: _Job) -> CompiledPatch:
    all_paths = _values(job.events, "path") or _list_values(job.events, "paths")
    raw_paths = all_paths or _values(job.events, "missing")
    entries = job.spec.get("entries") or [
        (p, "frequently re-read at session start") for p in raw_paths
    ]
    if not entries and job.view.detector is D.D16:
        entries = [("AGENTS.md", "document repo structure and verify commands")]
    if not entries:
        raise UsageError(f"proposal {job.view.proposal_id} names no files for the memory map")
    target = job.target()
    cleaned = [(_san(str(e[0])), _san(str(e[1]))) for e in entries]
    return cfgp.memory_map_patch(
        target, _current(job.root, target), cleaned,
        proposal_id=job.view.proposal_id,
    )  # fmt: skip


def _workflow(job: _Job) -> CompiledPatch:
    raw = job.spec.get("task_class") or next(
        (e.task_class for e in job.events if e.task_class), "general"
    )
    task_class = re.sub(r"[^a-z_]+", "_", str(raw).lower()).strip("_")[:32] or "general"
    task_class = task_class if len(task_class) >= 2 else "general"
    target = job.target()
    raw_steps = job.spec.get("steps") or _texts(_eligible(job.events)) or DEFAULT_GATE_STEPS
    steps = [_san(str(s)) for s in raw_steps if str(s).strip()] or list(DEFAULT_GATE_STEPS)
    return cfgp.workflow_gate_patch(
        target, _current(job.root, target), task_class, steps, proposal_id=job.view.proposal_id,
    )  # fmt: skip


def _habit(job: _Job) -> CompiledPatch:
    text = _san(str(job.spec.get("text") or next(iter(_texts(_eligible(job.events))), "")
                    or job.view.title))
    target = job.target()
    card = re.sub(r"[^A-Za-z0-9_.:-]", "-", job.view.proposal_id)[:64]
    return cfgp.habit_card_patch(
        target, _current(job.root, target), card, text, proposal_id=job.view.proposal_id
    )


COMPILERS: dict[ActuatorId, Callable[[_Job], CompiledPatch]] = {
    A.A1: _allowlist, A.A2: _rules, A.A3: _skill, A.A4: _skill, A.A5: _hook, A.A6: _routing,
    A.A7: _context, A.A8: _memory_map, A.A9: _workflow, A.A10: _habit,
}  # fmt: skip


def compile_proposal(
    proposal: Proposal | Mapping[str, Any],
    *,
    evidence: Iterable[FrictionEvent] = (),
    target_root: str | Path | None = None,
    spec: Mapping[str, Any] | None = None,
) -> CompiledPatch:
    """Compile one proposal into a :class:`CompiledPatch` against the current target bytes."""
    view = proposal_view(proposal)
    spec = dict(spec or {})
    # A7 with an explicit hook spec compiles a session-split nudge hook, not a config value.
    compiler = _hook if view.actuator is A.A7 and spec.get("hook") else COMPILERS[view.actuator]
    root = Path(target_root).expanduser() if target_root is not None else Path.cwd()
    return compiler(_Job(view, tuple(evidence), root, spec))


def compile_proposal_patch(
    proposal: Proposal | Mapping[str, Any],
    *,
    evidence: Iterable[FrictionEvent] = (),
    target_root: str | Path | None = None,
    spec: Mapping[str, Any] | None = None,
) -> PatchSet:
    """``compile_proposal(...).patch_set`` (empty ``patches`` means already applied)."""
    return compile_proposal(
        proposal, evidence=evidence, target_root=target_root, spec=spec
    ).patch_set


__all__ = [
    "COMPILERS", "DEFAULT_TARGETS", "ProposalView", "compile_proposal",
    "compile_proposal_patch", "proposal_view",
]
