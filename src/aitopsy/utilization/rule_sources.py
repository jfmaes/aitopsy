"""Deterministic ``RulePredicate`` extraction from workspace instruction files and rule artifacts.

Only rules with a *mechanical* violation predicate become predicates: a bullet that
forbids a backticked command (``Never run `git push --force` ``) or replaces one with
another (``Use `uv run pytest` instead of `pytest` ``). Positive-only prose has no
deterministic predicate and is skipped, so ``D12`` never fires on guesses.

A backticked span only counts as a *command* when it has executable structure: a
lower-case program token followed by arguments/flags (``git push --force``), a known
executable (``rm``, ``sudo``, ``curl`` ...), or a single program token introduced by an
execution verb (``never invoke `orsub` ``). Names, paths and labels in prose (``never send
`SECRET_PROJECT` content``, ``do not edit `config.toml` ``) are never commands.

Rule ids are content hashes of the normalized rule *intent* (never a block index), so
editing an unrelated line or reordering a file keeps every id stable. Managed
``- [id] text`` entries keep their explicit id.

Applicability (with a board connection): the home directory and its user-level harness
directories (``~/.claude``, ``~/.codex``, ``~/.gemini``, ``~/.agents``) govern every
session; a root that *is* a recorded project's workspace -- its path-derived project key,
or the workspace its conversations recorded (``workspace_dir`` / ``cwd``) -- governs only
those projects' sessions (``RulePredicate.scope``); any other root -- an unknown directory,
a parent directory, an unrelated repository -- governs nobody, so its rules never become
another project's policy. Only the fixed instruction files directly under each root are
read. Pure calls without a board keep the legacy unscoped behaviour.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from aitopsy.evidence.provenance import normalize_workspace_path, project_key_for_path
from aitopsy.utilization.detector_kit import RulePredicate

RULE_FILES = ("AGENTS.md", "CLAUDE.md", ".claude/CLAUDE.md")
MAX_RULE_FILE_BYTES = 512 * 1024
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?P<text>\S.*?)\s*$")
_MANAGED_RE = re.compile(r"^\[(?P<id>[A-Za-z0-9_.:-]{1,64})\]\s+(?P<text>\S.*)$")
_CODE_RE = re.compile(r"`([^`\n]{2,120})`")
_NEG_RE = re.compile(
    r"\b(never|do not|don'?t|must not|mustn'?t|should not|shouldn'?t|avoid|forbidden|prohibited"
    r"|no longer)\b",
    re.I,
)
_INSTEAD_RE = re.compile(
    r"`(?P<good>[^`\n]+)`[^`\n]{0,40}?\b(?:instead of|rather than|over|not)\b[^`\n]{0,20}?"
    r"`(?P<bad>[^`\n]+)`",
    re.I,
)


_PROGRAM_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
_FLAG_RE = re.compile(r"^-{1,2}[A-Za-z0-9]")
_EXEC_VERB_RE = re.compile(
    r"(?i)\b(?:run|runs|running|invoke|invoking|execute|executing|call|calling|use|using|"
    r"type|launch|start|spawn|exec|pipe(?:\s+(?:to|into))?)\s*$"
)
KNOWN_EXECUTABLES = frozenset({
    "git", "rm", "sudo", "curl", "wget", "pip", "pip3", "npm", "npx", "pnpm", "yarn", "uv",
    "uvx", "python", "python3", "pytest", "ruff", "docker", "kubectl", "helm", "terraform",
    "make", "cargo", "go", "ssh", "scp", "rsync", "chmod", "chown", "dd", "mkfs", "kill",
    "pkill", "systemctl", "brew", "apt", "apt-get", "dnf", "yum", "psql", "mysql", "redis-cli",
    "gh", "az", "aws", "gcloud", "node", "deno", "bun", "bash", "sh", "zsh", "powershell",
})


def is_executable(code: str, prefix: str = "") -> bool:
    """True when a backticked ``code`` span reads as a runnable command line."""
    tokens = code.split()
    if len(tokens) == 1 and re.fullmatch(r"-{1,2}[a-z0-9][a-z0-9-]*", tokens[0]):
        return True  # a forbidden CLI flag (``--no-verify``) is a mechanical predicate
    if not tokens or not _PROGRAM_RE.match(tokens[0]):
        return False
    if tokens[0] in KNOWN_EXECUTABLES:
        return True
    if len(tokens) >= 2:
        return any(_FLAG_RE.match(tok) for tok in tokens[1:]) or bool(
            re.fullmatch(r"[a-z][a-z0-9_-]*", tokens[1]))
    return bool(_EXEC_VERB_RE.search(prefix))


def normalize_intent(text: str) -> str:
    return " ".join(re.sub(r"[^\w`./:-]+", " ", text.lower()).split())


def rule_id_for(text: str, prefix: str = "ws") -> str:
    """Stable id derived from the rule's normalized intent (not its position)."""
    digest = hashlib.sha256(normalize_intent(text).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{digest}"


def command_pattern(code: str) -> str:
    """Whitespace-tolerant, boundary-anchored regex for one literal command."""
    tokens = code.split()
    body = r"\s+".join(re.escape(t) for t in tokens)
    lead = r"(?<![\w-])" if tokens and re.match(r"[\w-]", tokens[0]) else ""
    tail = r"(?![\w-])" if tokens and re.search(r"[\w-]$", tokens[-1]) else ""
    return f"{lead}{body}{tail}"


def _relevance(codes: list[str]) -> str:
    families = []
    for code in codes:
        tokens = code.split()[:2]
        families.append(r"\s+".join(re.escape(t) for t in tokens))
    return "(?:" + "|".join(dict.fromkeys(families)) + ")"


def _forbidden(line: str) -> tuple[list[str], str]:
    """Return (forbidden literal commands, regex prefix excluding the sanctioned form)."""
    swap = _INSTEAD_RE.search(line)
    if swap:
        good, bad = " ".join(swap["good"].split()), " ".join(swap["bad"].split())
        if not (is_executable(good) and is_executable(bad, "use")):
            return [], ""
        idx = good.find(bad)
        guard = f"(?<!{re.escape(good[:idx])})" if idx > 0 else ""
        return [bad], guard
    neg = _NEG_RE.search(line)
    if neg is None:
        return [], ""
    after = [
        m.group(1).strip() for m in _CODE_RE.finditer(line)
        if m.start() > neg.start() and is_executable(m.group(1).strip(), line[: m.start()])
    ]
    return [c for c in after if c], ""


def predicates_from_text(text: str, *, prefix: str = "ws") -> list[RulePredicate]:
    """Extract deterministic rule predicates from Markdown instruction text."""
    out: list[RulePredicate] = []
    fenced = False
    for raw in text.splitlines():
        if raw.lstrip().startswith("```"):
            fenced = not fenced
            continue
        bullet = _BULLET_RE.match(raw)
        if fenced or bullet is None:
            continue
        body = bullet["text"]
        managed = _MANAGED_RE.match(body)
        rule_text = managed["text"].strip() if managed else body
        codes, guard = _forbidden(rule_text)
        if not codes:
            continue
        pattern = guard + "(?:" + "|".join(command_pattern(c) for c in codes) + ")"
        try:
            re.compile(pattern)
        except re.error:  # pragma: no cover - escaped literals always compile
            continue
        rule_id = managed["id"] if managed else rule_id_for(rule_text, prefix)
        out.append(RulePredicate(rule_id, rule_text, pattern, _relevance(codes), tuple(codes)))
    return out


def _read_text(path: Path) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > MAX_RULE_FILE_BYTES:
            return None
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


GLOBAL_RULES = "*"
USER_HARNESS_DIRS = (".claude", ".codex", ".gemini", ".agents")


def instruction_root_scope(base: Path) -> str | None:
    """``GLOBAL_RULES`` for the home / user-level harness dirs, else the root's project key."""
    try:
        home = Path.home().resolve()
        resolved = base.resolve()
    except (OSError, RuntimeError):
        return None
    if resolved == home or (resolved.parent == home and resolved.name in USER_HARNESS_DIRS):
        return GLOBAL_RULES
    return project_key_for_path(str(resolved))


_WORKSPACE_KEYS = ("workspace_dir", "cwd", "workspace", "workspace_root", "project_root")


def recorded_workspaces(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """Normalized workspace path -> project keys whose conversations recorded it."""
    found: dict[str, set[str]] = defaultdict(set)
    for key, raw in conn.execute(
        "SELECT project_key, metadata_json FROM conversations WHERE project_key IS NOT NULL"
    ):
        try:
            meta = json.loads(raw or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        for name in _WORKSPACE_KEYS:
            value = meta.get(name)
            norm = normalize_workspace_path(value) if isinstance(value, str) else None
            if norm:
                found[norm].add(str(key))
    return dict(found)


def root_scopes(base: Path, known: set[str],
                recorded: dict[str, set[str]]) -> set[str] | None:
    """``None`` for the user's global policy, else the projects ``base`` governs (maybe none)."""
    where = instruction_root_scope(base)
    if where == GLOBAL_RULES:
        return None
    scopes = {where} & known if where else set()
    try:
        norm = normalize_workspace_path(str(base.resolve()))
    except (OSError, RuntimeError):
        norm = None
    if norm:
        scopes |= recorded.get(norm, set())
    return scopes


def _rule_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        if root.suffix.lower() == ".md":
            yield root
        return
    for name in RULE_FILES:
        yield root / name


def artifact_rule_texts(conn: sqlite3.Connection, store: object | None = None, *,
                        matcher: Any = None) -> list[str]:
    """Bodies of stored, non-retracted ``rule`` artifacts (missing objects are skipped).

    With ``matcher`` (the operator's restrictions), a restricted project's rules are left
    unread: its repository policy never becomes another project's predicate.
    """
    if store is None:
        from aitopsy.board.objects import ObjectStore

        store = ObjectStore(conn)
    get_text = store.get_text  # type: ignore[attr-defined]
    texts: list[str] = []
    scoped = "project_key" in {str(r[1]) for r in conn.execute("PRAGMA table_info(artifacts)")}
    rows = conn.execute(
        f"SELECT artifact_id, body_hash, {'project_key' if scoped else 'NULL'} FROM artifacts "
        "WHERE kind = 'rule' AND status IN ('DRAFT', 'VERIFIED', 'PUBLISHED') "
        "ORDER BY artifact_id"
    ).fetchall()
    for row in rows:
        if matcher is not None and row[2] and matcher.match_key(str(row[2])):
            continue
        try:
            texts.append(str(get_text(row[1])))
        except Exception:  # a missing/corrupt object must not stop the sweep
            continue
    return texts


def load_workspace_rule_predicates(
    roots: Iterable[str | Path],
    *,
    conn: sqlite3.Connection | None = None,
    store: object | None = None,
    matcher: Any = None,
) -> tuple[RulePredicate, ...]:
    """Predicates from each root's ``AGENTS.md``/``CLAUDE.md`` plus stored ``rule`` artifacts.

    Output is de-duplicated by ``rule_id`` and sorted for deterministic detector runs. With
    ``matcher`` (``matcher_for(config)``) a restricted workspace's instruction files and a
    restricted project's rule artifacts are never read.
    """
    found: dict[tuple[str, str], RulePredicate] = {}
    known: set[str] | None = None
    recorded: dict[str, set[str]] = {}
    if conn is not None:
        known = {str(r[0]) for r in conn.execute(
            "SELECT DISTINCT project_key FROM conversations WHERE project_key IS NOT NULL")}
        recorded = recorded_workspaces(conn)
    for root in roots:
        base = Path(root).expanduser()
        if matcher is not None and matcher.workspace_reason(str(base)) is not None:
            continue  # a restricted workspace's policy is never read
        scopes: list[str | None] = [None]
        if known is not None:
            where = root_scopes(base, known, recorded)
            if where is not None and not where:
                continue  # an unknown or unrelated directory governs nobody
            scopes = [None] if where is None else sorted(where)
        for path in _rule_files(base):
            text = _read_text(path)
            for pred in predicates_from_text(text or ""):
                for scope in scopes:
                    found.setdefault((pred.rule_id, scope or ""),
                                     dataclasses.replace(pred, scope=scope))
    if conn is not None:
        for body in artifact_rule_texts(conn, store, matcher=matcher):
            for pred in predicates_from_text(body, prefix="ar"):
                found.setdefault((pred.rule_id, ""), pred)
    return tuple(found[k] for k in sorted(found))


__all__ = [
    "GLOBAL_RULES",
    "KNOWN_EXECUTABLES",
    "RULE_FILES",
    "artifact_rule_texts",
    "command_pattern",
    "instruction_root_scope",
    "is_executable",
    "load_workspace_rule_predicates",
    "normalize_intent",
    "predicates_from_text",
    "recorded_workspaces",
    "root_scopes",
    "rule_id_for",
]
