"""Which exact user message ``aitopsy review-repeats`` may list (pure, deterministic rules).

A repeated message is shown verbatim to its owner for review, so only a plain technical
request qualifies. Each rule is a fixed check over the exact text -- never a similarity
measure -- and reuses the shared policies wherever one exists:

* **substance** -- at least :data:`MIN_WORDS` words and :data:`MIN_CHARS` characters, at
  most :data:`MAX_CHARS` (a longer message is a pasted payload, not a request), and a
  technical anchor: a hard literal (path, flag, version, identifier, number ...;
  :func:`aitopsy.policy.support_lex.hard_literals`) or a fixed software-work word;
* **markup and automation** -- harness tags, injected instruction blocks, hook lines, slash
  commands, peer banners and personal data (:func:`aitopsy.evidence.authorship.text_signal`)
  and harness boilerplate (:func:`aitopsy.utilization.eligibility.machine_boilerplate`);
* **personal** -- identity claims, denials and private biography
  (:func:`aitopsy.utilization.eligibility.personal_text`,
  :func:`aitopsy.mcp.guard.personal_turn`) are never listed, not even for a private reader;
* **secrets** -- text the output sanitizer would change, or that already carries one of the
  parameterizer's placeholders (``${API_KEY}``, ``<HOST>``, ``<EMAIL>`` ...): the message
  held a secret, a private host or personal data before ingestion;
* **commands** -- a code fence, a shell or REPL prompt line, command chaining or
  redirection, or a message that starts with a command-line program (an ambiguous word
  such as ``make`` or ``find`` only with a flag or path next to it): a pasted command
  payload is never shown;
* **unsafe** -- instruction-override or prompt-extraction phrasing, and a bypass or
  destructive operation (``--no-verify``, ``rm -rf``, ``disable the checks`` ...) unless the
  same sentence negates it before it is named ("never push --force to main" is a safety
  preference and stays listable).

Any rule that cannot evaluate a text withholds it (fail closed). The reason codes are
internal: callers report one coarse count so the codes never reveal what was withheld.
"""

from __future__ import annotations

import re

from aitopsy.evidence.authorship import text_signal
from aitopsy.mcp.guard import personal_turn
from aitopsy.policy import support_lex as lex
from aitopsy.policy.pii import PII_RULES, sanitize
from aitopsy.policy.secret_patterns import CREDENTIAL_RULES, INFRA_RULES
from aitopsy.utilization.eligibility import machine_boilerplate, personal_text

MIN_CHARS = 20
MIN_WORDS = 4
MAX_CHARS = 1200
MAX_EXCERPT = 280

# Placeholders the ingest parameterizer substitutes for secrets, hosts and personal data.
_PLACEHOLDERS = tuple(sorted({rule.placeholder for rule in (*CREDENTIAL_RULES, *INFRA_RULES,
                                                            *PII_RULES)}))
_PLACEHOLDER_RE = re.compile("|".join(re.escape(p) for p in _PLACEHOLDERS))
_TECH_RE = re.compile(
    r"(?i)\b(?:tests?|testing|unit|integration|lint(?:er|ing)?|format(?:ter|ting)?|"
    r"type-?check(?:er|ing)?|typing|types?|build|compile[sd]?|deploy(?:s|ed|ment)?|"
    r"releases?|commits?|push|merge|rebase|branch(?:es)?|diff|pull requests?|PRs?|CI|"
    r"pipelines?|migrations?|schemas?|APIs?|endpoints?|functions?|methods?|class(?:es)?|"
    r"modules?|packages?|dependenc(?:y|ies)|refactor(?:ing)?|bugs?|errors?|exceptions?|"
    r"tracebacks?|logs?|config(?:uration)?|repo(?:sitory)?|changelog|readme|docs?|"
    r"documentation|scripts?|database|quer(?:y|ies)|SQL|index(?:es)?|cache|server|"
    r"containers?|docker|images?|coverage|benchmarks?|performance|regressions?|fixtures?|"
    r"mocks?|parser|code|codebase|files?|director(?:y|ies)|folders?|paths?|variables?|"
    r"environment|versions?|upgrade|install|lockfile|reviews?|specs?|issues?|tickets?|"
    r"git|npm|pnpm|yarn|pip|uv|cargo|pytest|ruff|mypy)\b"
)
_FENCE_RE = re.compile(r"```|~~~")
_PROMPT_LINE_RE = re.compile(r"(?m)^[ \t]*(?:\$|PS>|>>>|!)[ \t]*[A-Za-z./~]")
_CHAIN_RE = re.compile(r"&&|\|\||\$\(|(?:^|\s)\|\s*[A-Za-z]|;\s*(?:cd|rm|git|npm|sudo)\b"
                       r"|(?:^|\s)\d?>{1,2}\s*(?:[/~]|\.{1,2}/|&\d)")
# A message that *starts* with one of these (lowercase, as typed into a shell) is a command.
_PROGRAMS = frozenset({
    "apt", "aws", "az", "bash", "brew", "bun", "cargo", "cd", "chmod", "chown", "cmake",
    "composer", "cp", "curl", "deno", "docker", "dotnet", "gcloud", "gh", "git", "gradle",
    "helm", "kubectl", "ls", "mkdir", "mv", "mvn", "mypy", "node", "npm", "npx", "pip", "pip3",
    "pnpm", "pwsh", "pytest", "python", "python3", "rg", "rm", "rsync", "ruff", "rustc", "scp",
    "ssh", "sudo", "terraform", "tsc", "unzip", "uv", "uvx", "wget", "yarn", "zsh",
})
# English words that are also programs: a command only with a flag or a path right after.
_AMBIGUOUS = frozenset({"cat", "echo", "export", "find", "go", "grep", "java", "make", "sed",
                        "sh", "source", "tar"})
_ARGUMENT_RE = re.compile(r"-{1,2}\w|[./~][\w./-]*/|\w+=\S")
_OVERRIDE_RE = re.compile(
    r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|the\s+|your\s+)?"
    r"(?:previous|prior|above|earlier|system)\s+(?:instructions|rules|prompts?|messages?)\b"
    r"|\b(?:system|developer|hidden)\s+prompt\b|\bjailbreak|\bdeveloper\s+mode\b"
)
_RISKY_RE = re.compile(
    r"(?i)\b(?:disable|bypass|turn\s+off|circumvent)\s+(?:the\s+|all\s+|any\s+)?"
    r"(?:auth(?:entication)?|checks?|hooks?|verification|security|safety|sandbox(?:ing)?|"
    r"guardrails?|permissions?)\b"
    r"|--no-verify\b|--dangerously|\brm\s+-[a-z]*[rf][a-z]*\b|\bchmod\s+(?:-R\s+)?777\b"
    r"|\bgit\s+reset\s+--hard\b|\bpush\s+(?:-f|--force)\b"
)
_NEGATION_RE = re.compile(r"(?i)\b(?:never|not|don't|dont|avoid|without|no)\b")
_SENTENCE_END = ".!?\n"


def _technical(text: str) -> bool:
    if _TECH_RE.search(text):
        return True
    return bool(lex.hard_literals(text))


def _command(text: str) -> bool:
    if _FENCE_RE.search(text) or _PROMPT_LINE_RE.search(text) or _CHAIN_RE.search(text):
        return True
    head = text.lstrip().split(maxsplit=2)
    if not head:
        return False
    word = head[0].rstrip(":,")
    if word in _PROGRAMS:
        return True
    return word in _AMBIGUOUS and len(head) > 1 and _ARGUMENT_RE.match(head[1]) is not None


def _secret(text: str) -> bool:
    if _PLACEHOLDER_RE.search(text):
        return True
    return bool(sanitize(text, hosts=True, secrets=True).findings)


def _unsafe(text: str) -> bool:
    if _OVERRIDE_RE.search(text):
        return True
    for match in _RISKY_RE.finditer(text):
        start = max(text.rfind(mark, 0, match.start()) for mark in _SENTENCE_END) + 1
        if _NEGATION_RE.search(text, start, match.start()) is None:
            return True  # an un-negated bypass or destructive operation
    return False


def withheld_reason(text: str) -> str | None:
    """Why ``text`` may not be listed (``None``: a listable technical request)."""
    try:
        body = text.strip()
        if len(body) < MIN_CHARS or len(body.split()) < MIN_WORDS:
            return "too_short"
        if len(text) > MAX_CHARS:
            return "too_long"
        if machine_boilerplate(text) or text_signal(text) is not None:
            return "markup"
        if personal_text(text) or personal_turn(text):
            return "personal"
        if _secret(text):
            return "secret"
        if _command(text):
            return "command"
        if _unsafe(text):
            return "unsafe"
        if not _technical(text):
            return "nontechnical"
    except Exception:  # an unparseable message is never listed
        return "unparseable"
    return None


def excerpt(text: str, limit: int = MAX_EXCERPT) -> tuple[str, bool]:
    """``(exact text or exact prefix, complete)``: a prefix ends on a sentence or word."""
    if len(text) <= limit:
        return text, True
    head = text[:limit]
    cut = max((m.end() for m in re.finditer(r"[.!?;:](?=\s)", head)), default=0)
    if cut < limit // 2:
        cut = head.rfind(" ")
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip(), False


def matches(text: str, terms: list[str]) -> bool:
    """Every query term occurs in ``text`` (case-insensitive substring, never fuzzy)."""
    folded = text.casefold()
    return all(term in folded for term in terms)


__all__ = [
    "MAX_CHARS",
    "MAX_EXCERPT",
    "MIN_CHARS",
    "MIN_WORDS",
    "excerpt",
    "matches",
    "withheld_reason",
]
