"""Zero-LLM customization hygiene auditor: skills, MCP servers, plugins (MERGE/KILL/OPTIMIZE)."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from aitopsy.actuators.diffing import estimate_tokens
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.utilization import ActuatorId, DetectorId, FrictionEvent
from aitopsy.policy.injection import content_words
from aitopsy.policy.pii import sanitize
from aitopsy.utilization.detector_kit import FrictionKind, canonical_anchors
from aitopsy.utilization.features import Session, SessionFeatures, cite, extract_features

SKILL_GLOBS = (".claude/skills/*/SKILL.md", ".agents/skills/*/SKILL.md", "skills/*/SKILL.md")
MCP_FILES = (".mcp.json", ".claude.json", ".claude/settings.json", "opencode.json")
PLUGIN_FILES = (".claude/settings.json", ".claude.json", "opencode.json")
MAX_CUSTOM_BYTES = 256_000
OPTIMIZE_TOKENS, KILL_MCP_SESSIONS, KILL_SKILL_SESSIONS = 120, 3, 5
_FM_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ACTION_ORDER = {"MERGE": 0, "KILL": 1, "OPTIMIZE": 2, "KEEP": 3}
_HUMAN_OR_ASST = frozenset({AuthorKind.HUMAN_TYPED, AuthorKind.HUMAN_PASTED, AuthorKind.ASSISTANT})


def _expanded_roots(roots: Iterable[str | Path]) -> list[Path]:
    out, seen = [], set()
    for raw in roots:
        base = Path(raw).expanduser()
        extra = (
            [base.parent.parent] if base.name == "projects" and base.parent.name == ".claude"
            else []
        )
        for path in (base, *extra):
            if path.is_dir() and (res := path.resolve()) not in seen:
                seen.add(res)
                out.append(path)
    return out


def _read_text(path: Path) -> str | None:
    try:
        if not (path.is_file() and path.stat().st_size <= MAX_CUSTOM_BYTES):
            return None
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def _iter_json(roots: list[Path], rels: tuple[str, ...]) -> Iterator[tuple[Path, str, Path, dict]]:
    seen: set[Path] = set()
    for root in roots:
        for rel in rels:
            path = root / rel
            if not path.is_file() or (res := path.resolve()) in seen:
                continue
            if (raw := _read_text(path)) is None:
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if isinstance(data, dict):
                seen.add(res)
                yield root, rel, path, data


def _parse_skill(text: str, fallback: str) -> tuple[Any, ...]:
    match = _FM_RE.match(text)
    fm, body = (match.group(1), text[match.end() :]) if match else ("", text)
    name_m = re.search(r"(?m)^name:\s*(.+)$", fm)
    name = (name_m.group(1).strip().strip("\"'") if name_m else "") or fallback
    desc_m = re.search(r"(?m)^description:\s*(?:[|>]-?\s*\n((?:[ \t]+.*\n?)+)|(.+))$", fm)
    raw_d = (desc_m.group(1) or desc_m.group(2) or "") if desc_m else ""
    desc = " ".join(raw_d.split()).strip("\"'")
    triggers, steps, sec = [], [], ""
    clean = _COMMENT_RE.sub("", body)
    for raw in clean.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            low = line.lower()
            sec = ("t" if "when to use" in low or "trigger" in low
                   else "s" if "procedure" in low or "steps" in low or "workflow" in low else "")
        elif sec and not line.startswith("```"):
            item = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", line).strip()
            if item:
                (triggers if sec == "t" else steps).append(item[:160])
    if not steps:
        steps = [
            " ".join(re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", ln).split())[:160]
            for ln in clean.splitlines() if ln.strip() and not ln.strip().startswith(("#", "```"))
        ][:6]
    return (name, desc, estimate_tokens(fm) if fm else 0,
            tuple(dict.fromkeys(triggers))[:4], tuple(dict.fromkeys(steps))[:6])


def _skill_usage(name: str, dname: str, rel: str, corpus: list[SessionFeatures]) -> tuple[int, int]:
    slash = re.compile(rf"(?:^|\s)/{re.escape(name)}(?=$|[\s.,:;!?])", re.IGNORECASE)
    nl, dl = name.lower(), dname.lower()
    targets = {f"{name}/SKILL.md", f"{dname}/SKILL.md", rel}
    inv, active = 0, set()
    for feats in corpus:
        hits = sum(
            1 for s in feats.steps
            if any((s.path or "").endswith(t) or t in (s.path or "") for t in targets)
            or (s.tool == "skill" and nl in (s.command or s.event.text).lower())
        ) + sum(
            1 for ev in feats.session.events if ev.author in _HUMAN_OR_ASST
            and (nl in (tl := ev.text.lower()) or dl in tl)
            and (
                slash.search(ev.text)
                or ("SKILL.md" in ev.text and (name in ev.text or dname in ev.text))
            )
        )
        if hits:
            inv += hits
            active.add(feats.session.conv_id)
    return inv, len(active)


def _discover_skills(roots: list[Path], corpus: list[SessionFeatures]) -> list[dict[str, Any]]:
    home, seen, found = Path.home().resolve(), set(), []
    for root in roots:
        scope = "user" if root.resolve() == home else "workspace"
        for glob in SKILL_GLOBS:
            for path in sorted(root.glob(glob)):
                if (res := path.resolve()) in seen or (text := _read_text(path)) is None:
                    continue
                seen.add(res)
                name, desc, tok, trigs, steps = _parse_skill(text, path.parent.name)
                clean = _COMMENT_RE.sub("", text)
                inv, act = _skill_usage(
                    name, path.parent.name, path.relative_to(root).as_posix(), corpus
                )
                found.append({
                    "name": name, "path": str(path), "scope": scope, "always_loaded_tokens": tok,
                    "invocations": inv, "active_sessions": act, "_root": str(root), "_desc": desc,
                    "_rel_path": path.relative_to(root).as_posix(),
                    "_triggers": trigs, "_steps": steps,
                    "_words": content_words(clean), "_anchors": canonical_anchors(clean),
                })
    return sorted(found, key=lambda s: (s["name"], s["path"]))


def _discover_mcps(roots: list[Path], corpus: list[SessionFeatures]) -> list[dict[str, Any]]:
    home, found = Path.home().resolve(), []
    for root, rel, path, data in _iter_json(roots, MCP_FILES):
        base_scope = "user" if root.resolve() == home else "workspace"
        dis = {str(x) for x in (data.get("disabledMcpjsonServers") or ()) if isinstance(x, str)}
        tables = [data[k] for k in ("mcpServers", "mcp") if isinstance(data.get(k), dict)]
        if isinstance(projs := data.get("projects"), dict):
            tables += [
                projs[pk]["mcpServers"] for pk in (str(root), str(root.resolve()))
                if isinstance(projs.get(pk), dict) and isinstance(projs[pk].get("mcpServers"), dict)
            ]
        seen_srv: set[str] = set()
        for table in tables:
            for srv, cfg in sorted(table.items()):
                if not isinstance(srv, str) or not isinstance(cfg, dict) or srv in seen_srv:
                    continue
                seen_srv.add(srv)
                alt = re.sub(r"[^a-z0-9]+", "_", srv.lower()).strip("_")
                names = "|".join(re.escape(n) for n in dict.fromkeys((srv, alt)) if n)
                pat = re.compile(rf"\bmcp(?:__|:)(?:{names})(?:__|:|\b)", re.IGNORECASE)
                calls, active = 0, set()
                for f in corpus:
                    hits = sum(
                        1 for s in f.steps
                        if ("mcp" in s.tool.lower() and pat.search(s.tool))
                        or ("mcp" in s.command.lower() and pat.search(s.command))
                        or ("mcp" in s.event.text.lower() and pat.search(s.event.text))
                    ) + sum(
                        1 for ev in f.assistant if "mcp" in ev.text.lower() and pat.search(ev.text)
                    )
                    if hits:
                        calls += hits
                        active.add(f.session.conv_id)
                disabled = bool(cfg.get("disabled")) or cfg.get("enabled") is False or srv in dis
                found.append({
                    "name": srv, "config_path": str(path), "disabled": disabled,
                    "scope": "user" if rel == ".claude.json" else base_scope,
                    "tool_calls": calls, "active_sessions": len(active),
                    "_rel_target": rel, "_root": str(root),
                })
    return sorted(found, key=lambda m: (m["name"], m["config_path"]))


def _discover_plugins(roots: list[Path], corpus: list[SessionFeatures]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for root, _rel, path, data in _iter_json(roots, PLUGIN_FILES):
        seen: set[str] = set()
        for key in ("enabledPlugins", "plugins", "plugin"):
            raw, pairs = data.get(key), []
            if isinstance(raw, dict):
                pairs = [(str(k), bool(v.get("enabled", True) if isinstance(v, dict) else v))
                         for k, v in sorted(raw.items())]
            elif isinstance(raw, list):
                pairs = [
                    (x.strip(), True) if isinstance(x, str)
                    else (x["name"], bool(x.get("enabled", True)))
                    for x in raw if (isinstance(x, str) and x.strip())
                    or (isinstance(x, dict) and isinstance(x.get("name"), str))
                ]
            for name, enabled in pairs:
                if name in seen:
                    continue
                seen.add(name)
                short = name.split("@", 1)[0]
                sl = short.lower()
                terms = "|".join(re.escape(t) for t in dict.fromkeys((name, short)) if len(t) >= 2)
                pat = re.compile(rf"(?<!\w)/?(?:{terms})(?=$|[\s.,:;!?)\]])", re.IGNORECASE)
                mentions = sum(
                    1 for f in corpus for ev in f.session.events
                    if ev.author not in (AuthorKind.HARNESS_INJECTED, AuthorKind.SYSTEM)
                    and len(short) >= 2 and sl in ev.text.lower() and pat.search(ev.text)
                )
                found.append({"name": name, "config_path": str(path), "enabled": enabled,
                              "mentions": mentions, "_rel_target": _rel, "_root": str(root)})
    return sorted(found, key=lambda p: (p["name"], p["config_path"]))


def _recommendations(
    skills: list[dict[str, Any]], mcps: list[dict[str, Any]],
    plugins: list[dict[str, Any]], n_sess: int,
) -> list[dict[str, Any]]:
    recs, merged = [], set()

    def add(action: str, ttype: str, targets: list[str], reason: str, saved: int) -> None:
        recs.append({"action": action, "target_type": ttype, "targets": targets,
                     "reason": reason, "estimated_tokens_saved": saved})

    for a, b in itertools.combinations(skills, 2):
        wa, wb = a["_words"], b["_words"]
        sim = len(wa & wb) / len(wa | wb) if wa and wb else 0.0
        shared_a = a["_anchors"] & b["_anchors"]
        if sim >= 0.35 or (len(shared_a) >= 2 and sim >= 0.25):
            merged.update((a["name"], b["name"]))
            add("MERGE", "skill", sorted([a["name"], b["name"]]),
                f"overlapping skills (jaccard={sim:.2f}, shared_anchors={len(shared_a)})",
                min(a["always_loaded_tokens"], b["always_loaded_tokens"]))
    for sk in skills:
        tok = sk["always_loaded_tokens"]
        if tok > OPTIMIZE_TOKENS:
            add("OPTIMIZE", "skill", [sk["name"]],
                f"frontmatter is {tok} tokens (> {OPTIMIZE_TOKENS})", max(1, tok - 80))
        elif sk["invocations"] == 0 and n_sess >= KILL_SKILL_SESSIONS and sk["name"] not in merged:
            add("KILL", "skill", [sk["name"]], f"0 invocations across {n_sess} sessions", tok)
        elif sk["invocations"] > 0 and sk["name"] not in merged:
            add("KEEP", "skill", [sk["name"]], f"active ({sk['invocations']} invocation(s))", 0)
    for ttype, items, ck, label, saved in (
        ("mcp", [m for m in mcps if not m["disabled"]], "tool_calls", "tool call(s)", 500),
        ("plugin", [p for p in plugins if p["enabled"]], "mentions", "mention(s)", 200),
    ):
        for it in items:
            if it[ck] == 0 and n_sess >= KILL_MCP_SESSIONS:
                add("KILL", ttype, [it["name"]], f"0 {label} across {n_sess} sessions", saved)
            elif it[ck] > 0:
                add("KEEP", ttype, [it["name"]], f"active ({it[ck]} {label})", 0)
    recs.sort(key=lambda r: (_ACTION_ORDER[r["action"]], -r["estimated_tokens_saved"],
                             r["target_type"], tuple(r["targets"])))
    return recs


def _run_audit(roots: Iterable[str | Path], sessions: Sequence[Session | SessionFeatures]):
    exp = _expanded_roots(roots)
    corpus = [s if isinstance(s, SessionFeatures) else extract_features(s) for s in sessions]
    skills, mcps, plugins = (
        _discover_skills(exp, corpus), _discover_mcps(exp, corpus), _discover_plugins(exp, corpus)
    )
    return skills, mcps, plugins, _recommendations(skills, mcps, plugins, len(corpus))


def audit_customizations(
    roots: Iterable[str | Path], sessions: Sequence[Session | SessionFeatures]
) -> dict[str, Any]:
    """Inventory workspace/user skills, MCP servers, and plugins and score hygiene."""
    skills, mcps, plugins, recs = _run_audit(roots, sessions)
    return {
        key: [{k: v for k, v in d.items() if not k.startswith("_")} for d in items]
        for key, items in (("skills", skills), ("mcp_servers", mcps), ("plugins", plugins))
    } | {"recommendations": recs}


def _event_extra(
    rec: dict[str, Any], by_s: dict[str, dict[str, Any]],
    by_m: dict[str, dict[str, Any]], by_p: dict[str, dict[str, Any]],
) -> tuple[str, float, dict[str, Any]]:
    action, ttype, targets = rec["action"], rec["target_type"], rec["targets"]
    if action == "KILL" and ttype == "mcp":
        srv = by_m[targets[0]]
        return f"unused_mcp:{srv['name']}", 0.7, {
            "actuator": ActuatorId.A7.value, "disable_mcp_servers": [srv["name"]],
            "mcp_target": srv["_rel_target"], "target_root": srv["_root"],
            "claim": f"Disable unused MCP server `{srv['name']}` ({rec['reason']})."}
    if action == "MERGE" and ttype == "skill":
        sa, sb = by_s[targets[0]], by_s[targets[1]]
        mname = re.sub(r"[^a-z0-9]+", "-", f"{sa['name']}-merged").strip("-")[:48]
        raw_desc = sa["_desc"] or sb["_desc"] or f"Merged {sa['name']} and {sb['name']}"
        trigs = [sanitize(x).text for x in (*sa["_triggers"], *sb["_triggers"]) if x.strip()]
        steps = [sanitize(x).text for x in (*sa["_steps"], *sb["_steps"]) if x.strip()]
        return f"merge_skills:{sa['name']}+{sb['name']}", 0.65, {
            "actuator": ActuatorId.A4.value, "merge_skills": [sa["name"], sb["name"]],
            "skill_name": mname, "target_root": sa["_root"],
            "description": sanitize(raw_desc).text[:180],
            "triggers": list(dict.fromkeys(trigs))[:4] or [f"Merge {sa['name']}/{sb['name']}"],
            "steps": list(dict.fromkeys(steps))[:8] or [f"Run {sa['name']}/{sb['name']}."],
            "claim": f"Merge overlapping skills `{sa['name']}` and `{sb['name']}`."}
    if ttype == "skill":
        sk = by_s[targets[0]]
        if action == "KILL":
            return f"unused_skill:{sk['name']}", 0.5, {
                "actuator": ActuatorId.A4.value, "action": "KILL",
                "skill_name": sk["name"], "delete_target": sk["_rel_path"],
                "target_root": sk["_root"],
                "claim": f"Retire unused skill `{sk['name']}` ({rec['reason']})."}
        return f"optimize_skill:{sk['name']}", 0.5, {
            "actuator": ActuatorId.A2.value, "skill_name": sk["name"],
            "target_root": sk["_root"],
            "claim": f"Trim `{sk['name']}` description under 120 tokens ({rec['reason']})."}
    plg = by_p[targets[0]]
    return f"unused_plugin:{plg['name']}", 0.55, {
        "actuator": ActuatorId.A7.value, "disable_plugins": [plg["name"]],
        "plugin_target": plg["_rel_target"], "plugin_name": plg["name"],
        "target_root": plg["_root"],
        "claim": f"Disable unused plugin `{plg['name']}` ({rec['reason']})."}


def customization_events(
    roots: Iterable[str | Path], sessions: Sequence[Session | SessionFeatures]
) -> list[FrictionEvent]:
    """Emit actionable customization hygiene ``FrictionEvent``s anchored to earliest session."""
    raw = [s.session if isinstance(s, SessionFeatures) else s for s in sessions]
    anchor = next(((s, cite(min(s.events, key=lambda e: e.turn_index)))
                   for s in sorted(raw, key=lambda s: (s.day or "", s.conv_id)) if s.events), None)
    if anchor is None:
        return []
    sess, span = anchor
    ev0 = min(sess.events, key=lambda e: e.turn_index)
    skills, mcps, plugins, recs = _run_audit(roots, sessions)
    by_s = {s["name"]: s for s in skills}
    by_m, by_p = {m["name"]: m for m in mcps}, {p["name"]: p for p in plugins}
    ep = next((e for e in sess.episodes if e.turn_start <= span.turn_start <= e.turn_end), None)
    events: list[FrictionEvent] = []
    for rec in [r for r in recs if r["action"] != "KEEP"]:
        feat, sev, extra = _event_extra(rec, by_s, by_m, by_p)
        digest = hashlib.sha256(f"custom|{feat}|{span.format()}".encode()).hexdigest()[:16]
        user_level = str(extra.get("target_root") or "") == str(Path.home())
        body = {"source": "customization", "kind": FrictionKind.CONTEXT_BLOAT_CHURN.value,
                "span_ref": span.format(), "feature": feat, "action": rec["action"],
                "target_type": rec["target_type"], "corpus_sessions": len(raw),
                **({"scope": "global"} if user_level else
                   ({"project_key": sess.project_key} if sess.project_key else {})),
                **extra}
        events.append(FrictionEvent(
            f"fx-{digest}", DetectorId.D16, sess.conv_id, sev, ep.episode_id if ep else None,
            (ep.task_class if ep else None) or sess.task_class, span, ev0.ts, body,
        ))
    return events


__all__ = ["audit_customizations", "customization_events"]
