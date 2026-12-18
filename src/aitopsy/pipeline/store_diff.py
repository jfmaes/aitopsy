"""Store-diff: classify each new claim against what the user's stores already hold.

The comparison is *advisory*: Project Fold decides what is current, and compile never
skips an active decision because something similar exists (a similarity veto could erase
a replacement). Verdicts explain a claim, feed ``COVERED_BUT_VIOLATED`` violation
proposals and are kept in each decision's outcome detail.

Items are scoped to the candidate's own compartment. Prior-run ``artifacts`` count only
while live and deliverable (``VERIFIED``/``PUBLISHED`` with a delivery that was not
cancelled), prior-run decisions only while active, both only within the same named project
(never across projects or unknown-provenance stores). Instruction files (``AGENTS.md``,
``CLAUDE.md``, ``SKILL.md``) apply only where their applicability is demonstrable:

* a root that *is* a recorded project's workspace (its path-derived project key, or the
  workspace its conversations recorded) applies to exactly that project;
* the home directory and the user-level harness directories directly under it
  (``~/.claude``, ``~/.codex``, ``~/.gemini``, ``~/.agents``) are the user's global policy;
* any other root -- an unknown directory, an unrelated repository, a parent directory of a
  workspace -- applies to nobody. It is never promoted to global policy, even when no
  conversation belongs to it: a conservative ``NOVEL`` beats a rule patch aimed at the
  wrong directory.

Only the fixed instruction globs directly under each given root are read (no upward or
recursive filesystem walk). Instruction item ids carry a digest of their file's path, so two
same-named files in different workspaces never share a rule id or a patch preview. A claim
that changes a value, outcome or polarity of an item is never ``REINFORCES``. Verdicts:

``NOVEL``                 nothing comparable exists
``REINFORCES``            an equivalent item exists (no new artifact needed)
``REFINES``               same anchors, materially different wording (update/extend)
``SUPERSEDES``            newer claim replaces a stored decision/artifact
``COVERED_BUT_VIOLATED``  an instruction already says this, yet the user had to correct it
``CONTRADICTS``           the claim negates a standing user instruction (needs review)
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from aitopsy.board.liveness_store import active_source
from aitopsy.board.objects import ObjectStore
from aitopsy.pipeline.fold import SUPERSEDE_RE
from aitopsy.pipeline.fold_semantics import signature
from aitopsy.pipeline.validators import claim_anchors, norm
from aitopsy.policy.injection import content_words
from aitopsy.policy.pii import sanitize
from aitopsy.policy.taint import UNKNOWN_PROJECT, is_unknown_compartment
from aitopsy.utilization.rule_sources import (
    GLOBAL_RULES,
    USER_HARNESS_DIRS,
    instruction_root_scope,
    recorded_workspaces,
    root_scopes,
)

MAX_INSTRUCTION_BYTES = 256_000
INSTRUCTION_GLOBS = (
    "AGENTS.md",
    "CLAUDE.md",
    ".claude/CLAUDE.md",
    ".codex/AGENTS.md",
    ".gemini/GEMINI.md",
    ".claude/skills/*/SKILL.md",
    ".agents/skills/*/SKILL.md",
)
NEGATION_RE = re.compile(r"(?i)\b(never|don'?t|do not|not|no longer|avoid|without|stop)\b")
VIOLATION_RE = re.compile(
    r"(?i)\b(again|i (?:already )?told you|as i said|keep(?:s)? forgetting)\b"
)


class DiffVerdict(StrEnum):
    NOVEL = "NOVEL"
    REINFORCES = "REINFORCES"
    REFINES = "REFINES"
    SUPERSEDES = "SUPERSEDES"
    COVERED_BUT_VIOLATED = "COVERED_BUT_VIOLATED"
    CONTRADICTS = "CONTRADICTS"


GLOBAL_SCOPE = "*"


@dataclass(frozen=True, slots=True)
class StoreItem:
    item_id: str
    source: str  # artifact | decision | instruction
    text: str
    path: str | None = None
    scope: str | None = None  # project key, GLOBAL_SCOPE, or None (unscoped legacy item)


def instruction_paths(roots: Iterable[str | Path]) -> list[Path]:
    return [path for path, _scope in scoped_instruction_paths(roots)]


def _root_scope(base: Path) -> str | None:
    """``GLOBAL_SCOPE`` for the home / user-level harness dirs, else the root's project key.

    The same applicability rule governs Tier-0 rule predicates
    (:func:`aitopsy.utilization.rule_sources.instruction_root_scope`).
    """
    where = instruction_root_scope(base)
    return GLOBAL_SCOPE if where == GLOBAL_RULES else where


def scoped_instruction_paths(roots: Iterable[str | Path]) -> list[tuple[Path, str | None]]:
    """``(instruction file, scope)``: the workspace root's project key or ``GLOBAL_SCOPE``."""
    found: dict[str, tuple[Path, str | None]] = {}
    for root in roots:
        base = Path(root)
        scope = _root_scope(base)
        for pattern in INSTRUCTION_GLOBS:
            try:
                for path in sorted(base.glob(pattern)):
                    if path.is_file():
                        found.setdefault(str(path), (path, scope))
            except OSError:
                continue
    return list(found.values())


def _instruction_items(path: Path, scope: str | None = None) -> list[StoreItem]:
    try:
        if path.stat().st_size > MAX_INSTRUCTION_BYTES:
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    items = []
    tag = instruction_tag(path)
    for idx, block in enumerate(re.split(r"\n\s*\n|\n(?=\s*[-*] )", text)):
        line = " ".join(block.split())
        if len(line) >= 12:
            items.append(StoreItem(f"{path.name}@{tag}#{idx}", "instruction",
                                   sanitize(line).text, str(path), scope))
    return items


def instruction_tag(path: Path) -> str:
    """Short digest of an instruction file's resolved path (scopes ids to one file)."""
    try:
        where = str(path.resolve())
    except (OSError, RuntimeError):
        where = str(path)
    return hashlib.sha256(where.encode("utf-8")).hexdigest()[:8]


def load_store(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    objects: ObjectStore | None = None,
    paths: Sequence[Path | tuple[Path, str | None]] = (),
) -> list[StoreItem]:
    """Live, deliverable prior-run items of the run's own projects plus instruction blocks."""
    items: list[StoreItem] = []
    store = objects or ObjectStore(conn)
    projects = sorted({str(r[0]) for r in conn.execute(
        "SELECT DISTINCT project_key FROM candidates WHERE run_id = ? AND project_key IS NOT NULL",
        (run_id,))})
    for start in range(0, len(projects), 400):
        _load_project_items(conn, store, run_id, projects[start:start + 400], items)
    for entry in paths:
        path, scope = entry if isinstance(entry, tuple) else (entry, None)
        items.extend(_instruction_items(path, scope))
    return items


def _load_project_items(conn: sqlite3.Connection, store: ObjectStore, run_id: str,
                        projects: list[str], items: list[StoreItem]) -> None:
    marks = ",".join("?" * len(projects))
    for row in conn.execute(
        "SELECT a.artifact_id, a.title, a.body_hash, a.project_key FROM artifacts a "
        f"WHERE a.project_key IN ({marks}) AND a.status IN ('VERIFIED', 'PUBLISHED') "
        "AND COALESCE(a.run_id, '') <> ? "
        "AND EXISTS (SELECT 1 FROM sink_outbox o WHERE o.artifact_id = a.artifact_id "
        "AND o.op = 'UPSERT' AND o.state <> 'RETRACTED') ORDER BY a.artifact_id",
        (*projects, run_id),
    ):
        try:
            body = store.get_text(row["body_hash"])
        except Exception:  # an unreadable body only weakens the comparison
            body = ""
        text = _artifact_statement(body) or row["title"]
        items.append(StoreItem(row["artifact_id"], "artifact", text, None,
                               row["project_key"]))
    mine = {
        r[0]
        for r in conn.execute(
            "SELECT new_id FROM project_folds WHERE run_id = ? AND new_id IS NOT NULL", (run_id,)
        )
    }
    for row in conn.execute(
        f"SELECT decision_id, statement, project_key FROM {active_source(conn)} "
        f"WHERE status = 'ACTIVE' AND project_key IN ({marks}) ORDER BY decision_id",
        projects,
    ):
        if row["decision_id"] not in mine:
            items.append(StoreItem(row["decision_id"], "decision", row["statement"], None,
                                   row["project_key"]))


def _artifact_statement(body: str) -> str:
    """The statement paragraph of a compiled body (between the H1/stamp and the first H2)."""
    lines = body.splitlines()
    out: list[str] = []
    started = False
    for line in lines:
        if line.startswith("# ") and not started:
            started = True
            continue
        if not started:
            continue
        if line.startswith("## "):
            break
        if line.startswith("[") and line.rstrip().endswith("]") and not out:
            continue  # the provenance stamp
        out.append(line)
    return "\n".join(out).strip()


def _in_scope(item: StoreItem, project: str | None) -> bool:
    if item.source == "instruction":
        return item.scope == GLOBAL_SCOPE or (project is not None and item.scope == project)
    if item.scope is None or project is None or is_unknown_compartment(project):
        return False  # unknown provenance never borrows another conversation's knowledge
    return item.scope == project


def _anchors(text: str) -> frozenset[str]:
    return frozenset(norm(a.strip("`")) for a in claim_anchors(text, ()))


def _conflicts(claim: str, text: str) -> bool:
    """The claim states a value, outcome or polarity the stored item does not."""
    a, b = signature(claim), signature(text)
    return a.polarity != b.polarity or not set(a.values) <= set(b.values)


def _classify_sigs(
    claim: str,
    sigs: Sequence[tuple[StoreItem, frozenset[str], frozenset[str]]],
    cand_indices: Iterable[int],
    *,
    correction: str | None = None,
    project: str | None = None,
    scoped: bool = False,
) -> dict[str, Any]:
    anchors = _anchors(claim)
    wa = content_words(claim)
    best: tuple[float, StoreItem | None, int, float] = (0.0, None, 0, 0.0)
    for idx in cand_indices:
        item, item_anchors, wb = sigs[idx]
        if scoped and not _in_scope(item, project):
            continue
        overlap = len(anchors & item_anchors) if anchors else 0
        union = len(wa | wb) if (wa and wb) else 0
        sim = (len(wa & wb) / union) if union else 0.0
        score = overlap * 2 + sim
        if score > best[0]:
            best = (score, item, overlap, sim)
    score, item, overlap, sim = best
    if item is None or (overlap == 0 and sim < 0.25):
        return {"verdict": DiffVerdict.NOVEL.value, "target": None, "score": round(score, 4)}
    instruction = item.source == "instruction"
    negated = bool(NEGATION_RE.search(claim)) != bool(NEGATION_RE.search(item.text))
    similar = sim >= 0.6 or (overlap and sim >= 0.45)
    if (negated and overlap) or (similar and _conflicts(claim, item.text)):
        verdict = DiffVerdict.CONTRADICTS if instruction else DiffVerdict.SUPERSEDES
    elif similar:
        violated = correction is not None or VIOLATION_RE.search(claim) is not None
        verdict = (
            DiffVerdict.COVERED_BUT_VIOLATED
            if violated and instruction
            else DiffVerdict.REINFORCES
        )
    elif SUPERSEDE_RE.search(claim) and not instruction:
        verdict = DiffVerdict.SUPERSEDES
    else:
        verdict = DiffVerdict.REFINES
    return {
        "verdict": verdict.value,
        "target": item.item_id,
        "target_source": item.source,
        "target_path": item.path,
        "score": round(score, 4),
    }


def classify_claim(
    claim: str, items: Sequence[StoreItem], *, correction: str | None = None
) -> dict[str, Any]:
    """Return ``{verdict, target, score}`` for one claim against the store."""
    sigs = [(it, _anchors(it.text), content_words(it.text)) for it in items]
    return _classify_sigs(claim, sigs, range(len(sigs)), correction=correction)


def run_store_diff(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    objects: ObjectStore | None = None,
    roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Classify every candidate of ``run_id``; returns ``{verdicts, counts, store_items}``."""
    known = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT project_key FROM conversations WHERE project_key IS NOT NULL")}
    recorded = recorded_workspaces(conn)
    # Only demonstrably applicable files: the user's global policy or an exact recorded
    # workspace. An unknown directory or unrelated repository applies to nobody.
    scoped: list[tuple[Path, str | None]] = []
    for root in roots:
        where = root_scopes(Path(root), known, recorded)
        for path, _scope in scoped_instruction_paths([root]):
            for scope in ([GLOBAL_SCOPE] if where is None else sorted(where)):
                if (path, scope) not in scoped:
                    scoped.append((path, scope))
    items = load_store(conn, run_id, objects=objects, paths=scoped)
    sigs = [(it, _anchors(it.text), content_words(it.text)) for it in items]
    by_anchor: dict[str, list[int]] = defaultdict(list)
    by_word: dict[str, list[int]] = defaultdict(list)
    if len(sigs) > 200:
        for idx, (_it, i_anc, i_words) in enumerate(sigs):
            for a in i_anc:
                by_anchor[a].append(idx)
            for w in i_words:
                by_word[w].append(idx)
    verdicts: dict[str, dict[str, Any]] = {}
    for row in conn.execute(
        "SELECT candidate_id, claim, correction, kind, span_ref, conv_id, "
        "COALESCE(project_key, ?) AS project FROM candidates WHERE run_id = ? "
        "ORDER BY candidate_id",
        (UNKNOWN_PROJECT, run_id),
    ):
        if len(sigs) <= 200:
            hits: Iterable[int] = range(len(sigs))
        else:
            c_anc, c_words = _anchors(row["claim"]), content_words(row["claim"])
            hit_set = {idx for a in c_anc for idx in by_anchor.get(a, ())}
            w_counts: Counter[int] = Counter()
            for w in c_words:
                w_counts.update(by_word.get(w, ()))
            n_c = len(c_words)
            for idx, common in w_counts.items():
                if 5 * common >= n_c + len(sigs[idx][2]):
                    hit_set.add(idx)
            hits = sorted(hit_set) if hit_set else ()
        result = _classify_sigs(row["claim"], sigs, hits, correction=row["correction"],
                                project=row["project"], scoped=True)
        verdicts[row["candidate_id"]] = {
            **result, "claim": row["claim"], "kind": row["kind"], "span_ref": row["span_ref"],
            "conv_id": row["conv_id"],
        }
    counts = Counter(v["verdict"] for v in verdicts.values())
    return {"verdicts": verdicts, "counts": dict(sorted(counts.items())),
            "store_items": len(items)}


def plan_roots(conn: sqlite3.Connection, run_id: str) -> list[str]:
    row = conn.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return []
    return [str(r) for r in json.loads(row[0] or "{}").get("roots") or []]


__all__ = [
    "GLOBAL_SCOPE",
    "USER_HARNESS_DIRS",
    "DiffVerdict",
    "StoreItem",
    "classify_claim",
    "instruction_paths",
    "instruction_tag",
    "load_store",
    "plan_roots",
    "run_store_diff",
    "scoped_instruction_paths",
]
