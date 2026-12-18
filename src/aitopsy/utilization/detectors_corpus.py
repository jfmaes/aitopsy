"""Cross-session deterministic detectors (D1-D3, D12-D16)."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections import defaultdict

from aitopsy.domain.artifact import CorrectionType
from aitopsy.domain.evidence import AuthorKind, CanonicalEvent, EpisodeOutcome
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.utilization.detector_kit import (
    BYPASS_RE,
    READ_ONLY_FAMILIES,
    DetectorContext,
    FrictionKind,
    clean_skill_slug,
    cluster_by_anchors,
    emit,
    is_workflow_prompt,
    observed_checks,
    session_anchors,
    session_steps,
    workflow_window,
)
from aitopsy.utilization.eligibility import ineligible_reason
from aitopsy.utilization.features import (
    READ_TOOLS,
    SessionFeatures,
    ToolStep,
    command_family,
    normalize_prompt,
)

ESCALATION_LADDER = (
    "prose_rule",
    "emphasized_rule",
    "checklist_skill",
    "advisory_post_hook",
    "blocking_pre_hook",
)
HANDOFF_RE = re.compile(
    r"(continuing from|handoff|in the other (session|tool|chat)"
    r"|as i (said|explained) (before|earlier)|picking up where)",
    re.IGNORECASE,
)

Corpus = list[SessionFeatures]


def d1_permission_friction(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    by_family: dict[str, list[tuple[SessionFeatures, ToolStep]]] = defaultdict(list)
    for feats in corpus:
        for step in feats.approvals:
            by_family[command_family(step.command)].append((feats, step))
    out = []
    th = ctx.thresholds
    for family, pairs in sorted(by_family.items()):
        if family not in READ_ONLY_FAMILIES or len(pairs) < th.approval_min_prompts:
            continue
        rate = sum(1 for _, s in pairs if s.approval == "approved") / len(pairs)
        if rate < th.approval_min_rate:
            continue
        feats, step = pairs[0]
        out.append(
            emit(
                DetectorId.D1,
                FrictionKind.APPROVAL_FRICTION,
                feats,
                step.event,
                severity=min(1.0, len(pairs) / 100),
                key=family,
                payload={"family": family, "prompts": len(pairs), "approval_rate": round(rate, 4)},
            )
        )
    return out


def _workflow_payload(feats: SessionFeatures, turn: int) -> dict[str, object]:
    """Observed passing checks of the workflow's own episode, plus its workspace root."""
    start, end = workflow_window(feats.session, turn)
    extra: dict[str, object] = {}
    checks = observed_checks(feats.session, start=start, end=end)
    if checks:
        extra["verified_commands"] = checks
    if feats.session.workspace:
        extra["target_root"] = feats.session.workspace
    return extra


def _independent(feats: SessionFeatures) -> str:
    """The conversation owning this session's typed prompts (a pure fork copy collapses)."""
    roots = {feats.session.support_root(e.turn_index)[0] for e in feats.human
             if e.author is AuthorKind.HUMAN_TYPED}
    return feats.session.conv_id if not roots or feats.session.conv_id in roots else min(roots)


def d2_manual_macro(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    """Recurring typed prompts (exact macro) and recurring anchored workflows (clusters).

    Only prompts the user *typed* count: pasted logs, injected harness text, assistant
    echoes and machine boilerplate never do, and neither does a personal statement. A
    fork's copied prefix is the owner's evidence, so support is counted over independent
    ``(conversation, turn)`` roots, never over raw copies.
    """
    groups: dict[str, list[tuple[SessionFeatures, CanonicalEvent]]] = defaultdict(list)
    for feats in corpus:
        for event in feats.human:
            if event.author is not AuthorKind.HUMAN_TYPED or len(event.text) > 4000:
                continue
            if ineligible_reason(event.text) is not None:
                continue
            norm = normalize_prompt(event.text)
            if is_workflow_prompt(event.text, norm):
                groups[norm].append((feats, event))
    out: list[FrictionEvent] = []
    exact_convs: set[str] = set()
    th = ctx.thresholds
    for norm, found in sorted(groups.items()):
        # One occurrence per independent root: a fork's copied prompt is its owner's prompt.
        by_root: dict[tuple[str, int], tuple[SessionFeatures, CanonicalEvent]] = {}
        for feats, event in found:
            root = feats.session.support_root(event.turn_index)
            if root not in by_root or root[0] == feats.session.conv_id:
                by_root[root] = (feats, event)
        pairs = sorted(by_root.values(), key=lambda p: (p[0].session.conv_id, p[1].turn_index))
        roots = set(by_root)
        sessions = {conv for conv, _turn in roots}
        if len(roots) < th.macro_min_repeats or len(sessions) < th.macro_min_sessions:
            continue
        seen_ep: set[tuple[str, str | None]] = set()
        for feats, event in pairs:
            ep = feats.episode_for(event.turn_index)
            ep_key = (feats.session.conv_id, ep.episode_id if ep else None)
            if ep_key in seen_ep:
                continue
            seen_ep.add(ep_key)
            exact_convs.add(feats.session.conv_id)
            exact_slug = clean_skill_slug(w for w in norm.split() if w != "<n>")
            out.append(
                emit(
                    DetectorId.D2,
                    FrictionKind.REPEATED_WORKFLOW_MANUAL,
                    feats,
                    event,
                    severity=min(1.0, len(roots) / 20),
                    key=norm,
                    payload={
                        "prompt": norm, "repeats": len(roots),
                        "sessions": len(sessions), "skill_name": exact_slug,
                        **_workflow_payload(feats, event.turn_index),
                    },
                )
            )
    info = {f.session.conv_id: (f, *session_anchors(f)) for f in corpus if f.human}
    pool = {cid: v[2] for cid, v in info.items() if cid not in exact_convs}
    owner = {cid: _independent(info[cid][0]) for cid in pool}
    for shared, cids in cluster_by_anchors(pool, group_of=lambda c: owner[c],
                                           min_members=th.macro_min_sessions):
        shared_h = set.intersection(*(info[c][1] for c in cids))
        shared_w = set.intersection(*(info[c][3] for c in cids))
        tclasses = {info[c][0].session.task_class for c in cids}
        same_task = (
            len(shared_h) >= 2
            or bool(shared_w)
            or (len(tclasses) == 1 and None not in tclasses)
            or len(shared) >= 3
        )
        if not same_task or not shared_h:
            continue  # the user must have typed a shared anchor: agent actions alone echo
        steps = list(dict.fromkeys(st for c in cids for st in session_steps(info[c][0])))[:8]
        key = "workflow:" + "+".join(sorted(shared)[:4])
        cslug = clean_skill_slug([*(steps[0].split() if steps else ()), *sorted(shared)])
        for cid in cids:
            feats = info[cid][0]
            cited = next((e for e in feats.human  # the session's own first prompt
                          if feats.session.support_root(e.turn_index)[0] == cid), feats.human[0])
            out.append(
                emit(
                    DetectorId.D2,
                    FrictionKind.REPEATED_WORKFLOW_MANUAL,
                    feats,
                    cited,
                    severity=min(1.0, len(cids) / 10),
                    key=key,
                    payload={
                        "cluster": key, "anchors": sorted(shared), "sessions": len(cids),
                        "actuator": "A4", "steps": steps, "skill_name": cslug,
                        "own_steps": session_steps(feats),
                        **_workflow_payload(feats, cited.turn_index),
                    },
                )
            )
    return out


def d3_exploration_tax(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    out = []
    th = ctx.thresholds
    projects: dict[str, Corpus] = defaultdict(list)
    for feats in corpus:
        projects[feats.session.project_key or "_"].append(feats)
        for step in feats.missing_paths:
            out.append(
                emit(
                    DetectorId.D3,
                    FrictionKind.STALE_MEMORY_OR_PATH,
                    feats,
                    step.event,
                    severity=0.5,
                    key=f"missing:{step.path or step.command}",
                    payload={"missing": step.path or step.command},
                )
            )
    for project, sessions in sorted(projects.items()):
        if len(sessions) < th.rediscovery_min_sessions:
            continue
        counts: dict[str, list[SessionFeatures]] = defaultdict(list)
        for feats in sessions:
            for path in feats.early_reads:
                counts[path].append(feats)
        for path, hits in sorted(counts.items()):
            share = len(hits) / len(sessions)
            if len(hits) < th.rediscovery_min_sessions or share < th.rediscovery_session_share:
                continue
            feats = hits[-1]
            step = next(s for s in feats.steps if s.tool in READ_TOOLS and s.path == path)
            out.append(
                emit(
                    DetectorId.D3,
                    FrictionKind.STALE_MEMORY_OR_PATH,
                    feats,
                    step.event,
                    severity=share,
                    key=f"rediscovery:{project}:{path}",
                    payload={"project": project, "path": path, "session_share": round(share, 4)},
                )
            )
    return out


def d12_covered_but_violated(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    out = []
    th = ctx.thresholds
    for rule in ctx.rules:
        hits = [(f, s) for f in corpus if rule.applies_to(f.session.project_key)
                for s in f.steps if rule.violated_by(s.command[:512])]
        sessions = {f.session.support_root(s.turn)[0] for f, s in hits}  # forks count once
        if len(hits) < th.violation_min_count or len(sessions) < th.violation_min_sessions:
            continue
        rung = ESCALATION_LADDER[min(4, 2 + len(hits) - th.violation_min_count)]
        for feats, step in hits:
            cmd = step.command[:512]
            match = re.search(rule.pattern, cmd)
            bypass = BYPASS_RE.search(cmd) is not None
            kind = FrictionKind.UNSAFE_OR_BYPASS_IMPULSE if bypass else FrictionKind.RULE_VIOLATION
            out.append(emit(
                DetectorId.D12, kind, feats, step.event,
                needle=match.group(0) if match else None,
                severity=min(1.0, 0.5 + 0.1 * len(hits)),
                key=f"{rule.rule_id}@{step.turn}",
                payload={
                    "rule_id": rule.rule_id, "coverage": "COVERED_BUT_VIOLATED",
                    "violations": len(hits), "sessions": len(sessions),
                    "escalation": rung, "pattern": rule.pattern,
                    # observable + actionable: the literal commands the rule forbids
                    "rule_commands": list(rule.commands) or (
                        [match.group(0)] if match else []),
                },
            ))
    return out


def d13_dead_rules(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    out = []
    texts: list[str] | None = None
    for rule in ctx.rules:
        injected = [(f, e) for f in corpus if rule.applies_to(f.session.project_key)
                    for e in f.injected if rule.text and rule.text in e.text]
        sessions = {f.session.conv_id for f, _ in injected}
        if len(sessions) < ctx.thresholds.dead_rule_min_sessions:
            continue
        if texts is None:
            texts = [e.text[:4000] for f in corpus for e in f.human] + [
                s.command[:512] for f in corpus for s in f.steps if s.command
            ]
        if any(rule.relevant_to(t) for t in texts if t):
            continue
        feats, event = injected[0]
        out.append(emit(
            DetectorId.D13, FrictionKind.CONTEXT_BLOAT_CHURN, feats, event,
            needle=rule.text, severity=0.3, key=rule.rule_id,
            payload={
                "rule_id": rule.rule_id, "loaded_sessions": len(sessions),
                "token_cost": max(1, len(rule.text) // 4),
            },
        ))
    return out


def d14_abandonment(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    clusters: dict[str, list[tuple[SessionFeatures, int, int]]] = defaultdict(list)
    for feats in corpus:
        for ep in feats.session.episodes:
            if ep.outcome is EpisodeOutcome.ABANDONED:
                key = ep.task_class or feats.session.task_class or "unclassified"
                clusters[key].append((feats, ep.turn_start, ep.turn_end))
    out = []
    for key, members in sorted(clusters.items()):
        if len(members) < ctx.thresholds.abandonment_min_cluster:
            continue
        for feats, start, end in members:
            in_range = [e for e in feats.human if start <= e.turn_index <= end]
            anchor = in_range or [e for e in feats.session.events if start <= e.turn_index <= end]
            if not anchor:
                continue
            fmt = any(
                c.kind is CorrectionType.STYLE_VIOLATION and start <= c.event.turn_index <= end
                for c in feats.corrections
            )
            out.append(
                emit(
                    DetectorId.D14,
                    FrictionKind.OUTPUT_FORMAT_MISMATCH if fmt else FrictionKind.PREMATURE_STOP,
                    feats,
                    anchor[-1],
                    severity=min(1.0, 0.15 * len(members)),
                    key=f"{key}:{start}",
                    payload={"cluster": key, "cluster_size": len(members)},
                )
            )
    return out


def d15_handoff_tax(corpus: Corpus, ctx: DetectorContext) -> list[FrictionEvent]:
    ordered = sorted(
        corpus, key=lambda f: (f.session.project_key or "_", f.session.day or "", f.session.conv_id)
    )
    out = []
    for prev, cur in itertools.pairwise(ordered):
        same_project = (prev.session.project_key or "_") == (cur.session.project_key or "_")
        if not same_project or prev.session.harness == cur.session.harness:
            continue
        for event in cur.human[:3]:
            pasted = (
                event.author is AuthorKind.HUMAN_PASTED
                and len(event.text) >= ctx.thresholds.handoff_min_paste_chars
            )
            phrase = HANDOFF_RE.search(event.text)
            if not (pasted or phrase):
                continue
            out.append(
                emit(
                    DetectorId.D15,
                    FrictionKind.HANDOFF_DROP,
                    cur,
                    event,
                    needle=phrase.group(0) if phrase and not pasted else None,
                    severity=0.5,
                    key=f"{prev.session.harness}->{cur.session.harness}",
                    payload={
                        "from_harness": prev.session.harness or "",
                        "to_harness": cur.session.harness or "",
                        "re_pasted_chars": len(event.text) if pasted else 0,
                    },
                )
            )
            break
    return out


def d16_unused_features(
    corpus: Corpus, ctx: DetectorContext, prior: list[FrictionEvent]
) -> list[FrictionEvent]:
    """Surface an unused feature only when a live friction detector it solves fired."""
    if len(corpus) > 200:
        texts = [e.text[:4000] for f in corpus for e in (*f.human, *f.assistant)] + [
            s.command[:512] for f in corpus for s in f.steps if s.command
        ]
    else:
        texts = [e.text for f in corpus for e in f.session.events]
    out = []
    for hint in ctx.features:
        pattern = re.compile(hint.usage_pattern, re.MULTILINE)
        if any(pattern.search(t) for t in texts):
            continue
        live = [p for p in prior if p.detector in hint.solves and p.span_ref is not None]
        if not live:
            continue
        src = live[0]
        digest = hashlib.sha256(f"D16|{src.friction_id}|{hint.feature}".encode()).hexdigest()
        body: dict[str, object] = {
            "kind": src.payload["kind"], "span_ref": str(src.span_ref), "key": hint.feature,
            "feature": hint.feature, "actuator": hint.actuator.value,
            "matched_friction": src.friction_id, "matched_detector": src.detector.value,
        }
        for k in ("rule_id", "pattern", "rule_text", "skill_name", "steps",
                  "command", "prompt", "claim", "intent"):
            if src.payload.get(k):
                body[k] = src.payload[k]
        fams = list(dict.fromkeys(
            str(e.payload["family"]) for e in live if e.payload.get("family")
        ))
        if fams:
            body["family"], body["families"] = fams[0], fams
        paths = list(dict.fromkeys(
            str(e.payload.get("path") or e.payload.get("missing"))
            for e in live if e.payload.get("path") or e.payload.get("missing")
        ))
        if paths:
            body["path"], body["paths"] = paths[0], paths
        out.append(
            FrictionEvent(
                friction_id=f"fx-{digest[:16]}",
                detector=DetectorId.D16,
                conv_id=src.conv_id,
                severity=round(min(1.0, src.severity * 0.8), 4),
                episode_id=src.episode_id,
                task_class=src.task_class,
                span_ref=src.span_ref,
                ts=src.ts,
                payload=body,
            )
        )
    return out


CORPUS_DETECTORS = {
    DetectorId.D1: d1_permission_friction,
    DetectorId.D2: d2_manual_macro,
    DetectorId.D3: d3_exploration_tax,
    DetectorId.D12: d12_covered_but_violated,
    DetectorId.D13: d13_dead_rules,
    DetectorId.D14: d14_abandonment,
    DetectorId.D15: d15_handoff_tax,
}

__all__ = ["CORPUS_DETECTORS", "ESCALATION_LADDER", "d16_unused_features"]
