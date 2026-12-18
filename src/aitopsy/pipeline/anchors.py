"""Literal-anchor patterns, normalization and verbatim quote location (C3/C4 helpers).

An anchor is accepted only when it is a concrete technical token (command, flag, path,
file, symbol, call, error signature, config key, ``key = value`` or rule id); a
declared anchor must additionally appear in the normalized claim or quote, so filler
like ``"the"`` or a noisy hyphenated word can never satisfy the specificity check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from aitopsy.domain.artifact import MIN_QUOTE_WORDS
from aitopsy.domain.evidence import SpanRef
from aitopsy.pipeline.triage import UnitView

WORD_RE = re.compile(r"[^\W_]+")

FILLER_RE = re.compile(
    r"(?i)\b(best practices?|ensure proper|robust solution|as needed|it is important|"
    r"properly handle|leverag(?:e|ing)|in general|various (?:issues|things)|seamless(?:ly)?)\b"
)
_TRIVIAL_SLASH_PAIRS = frozenset({
    "and/or", "or/and", "yes/no", "no/yes", "true/false", "false/true",
    "on/off", "in/out", "read/write", "r/w", "n/a", "either/or", "neither/nor",
    "min/max", "start/end", "before/after", "pros/cons", "client/server",
    "input/output", "src/dst",
})
ANCHOR_RES = (
    re.compile(r"`([^`]+)`"),  # inline code / command
    re.compile(r"(?<![\w-])(--?[A-Za-z][\w-]*)"),  # flag
    re.compile(r"([\w.~-]*[/\\][\w./\\-]+)"),  # path (filtered for trivial slash pairs)
    re.compile(r"\b([\w-]+\.(?:py|ts|tsx|js|md|toml|json|ya?ml|rs|go|sh|sql|lock|cfg|ini|txt))\b"),
    re.compile(r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b"),  # snake_case symbol
    re.compile(r"\b([a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*)\b"),  # camel/Pascal symbol
    re.compile(r"\b(\w+\(\))"),  # call
    re.compile(r"\b(\w*(?:Error|Exception)|E\d{3,4}|exit code \d+)\b"),  # error signature
    re.compile(r"\b([\w-]+\.[\w-]+\.[\w.-]+)\b"),  # dotted config key
    re.compile(r"\b([\w-]+\s*=\s*[\w\"'./-]+)"),  # key = value
    re.compile(r"\b([A-Z]{1,4}-?\d{1,4})\b"),  # rule id (D12, I8, ADR-0007)
    re.compile(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b"),  # ISO date (2024-05-12)
    re.compile(r"\b(v?\d+\.\d+(?:\.\d+)+)\b"),  # version string (v4.1.0, 3.13.13)
    re.compile(r"\b((?:RFC|HTTP|CVE|CWE|PEP|ADR|ISO|IEEE)[-\s]\d{1,5}(?:-\d+)?)\b"),  # std spec id
    re.compile(r"\b((?:uv|pip|npm|pnpm|yarn|cargo|go|make|docker|kubectl|git|pytest|ruff)"
               r"\s+[a-z][\w-]*)"),  # command
    re.compile(
        r"\b(\d+(?:[.,]\d+)?\s*(?:%|percent|EUR|USD|GBP|CHF|JPY|CAD|AUD|"
        r"ms|ns|us|s|sec|min|hr?s?|days?|weeks?|months?|years?|"
        r"B|KB|KiB|MB|MiB|GB|GiB|TB|TiB|tok/s|req/s|rps|"
        r"ng/mL|mg/dL|mmol/L|IU/L|bpm|mmHg|kg|mg|mcg))\b",
        re.IGNORECASE,
    ),
)


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def receipt_matches(turn_text: str, given: str) -> bool:
    """True when ``given`` echoes the opening Unicode words (first 80 tokens) of ``turn_text``."""
    exp_toks = WORD_RE.findall(turn_text.casefold())
    got_toks = WORD_RE.findall(given.casefold())
    if not exp_toks:
        return norm(given) == norm(" ".join(turn_text.split()[:8]))
    if len(exp_toks) < 5:
        return got_toks[: len(exp_toks)] == exp_toks
    if len(got_toks) < 5:
        return False
    cmp_n = min(8, len(exp_toks), len(got_toks))
    needle = got_toks[:cmp_n]
    window = exp_toks[:80]
    return any(window[i : i + cmp_n] == needle for i in range(len(window) - cmp_n + 1))


def _match_text_span(joined: str, quote: str) -> tuple[re.Match[str], str] | None:
    words = quote.split()
    if not words:
        return None
    # A later literal occurrence can differ from an earlier one only by a
    # case-sensitive path, identifier or significant whitespace.
    literal = quote.strip()
    if literal in joined:
        exact = re.search(re.escape(literal), joined)
        if exact is not None:
            return exact, "exact"
    match = re.search(r"\s+".join(re.escape(w) for w in words), joined, re.IGNORECASE)
    if match is not None:
        return match, "exact"
    cleaned = [w.strip("*`_~\"'") for w in words]
    if all(cleaned):
        pat = r"\s+".join(r"[*`_~\"']*" + re.escape(w) + r"[*`_~\"']*" for w in cleaned)
        match = re.search(pat, joined, re.IGNORECASE)
        if match is not None:
            return match, "markdown_wrap"
    q_toks = WORD_RE.findall(quote.casefold())
    if len(q_toks) >= MIN_QUOTE_WORDS:
        pat = r"(?<![^\W_])" + r"[\W_]{1,24}".join(re.escape(t) for t in q_toks)
        cand = re.search(pat + r"(?![^\W_])[*`_~\"')\]]*", joined, re.IGNORECASE)
        if cand is not None and len(WORD_RE.findall(cand.group(0))) >= MIN_QUOTE_WORDS:
            return cand, "token_sep"
    return None


def _valid_match(quote: str, matched: str) -> bool:
    return len(quote.split()) < MIN_QUOTE_WORDS or len(WORD_RE.findall(matched)) >= 6


Visible = Mapping[int, Any]  # turn -> excerpt text, or exact ``(start, end, text)`` parts


def visible_parts(text: str, entry: Any) -> list[tuple[int, str]]:
    """``(offset, excerpt)`` pairs of one visible turn, each verified against ``text``.

    Exact parts carry their own offsets, so repeated text resolves to the part the reader
    was actually shown. A bare string (legacy callers) is located by its first match.
    """
    if isinstance(entry, str):
        offset = text.find(entry)
        return [(offset, entry)] if offset >= 0 else []
    out: list[tuple[int, str]] = []
    for part in entry or ():
        start, end, excerpt = int(part[0]), int(part[1]), str(part[2])
        if 0 <= start <= end <= len(text) and text[start:end] == excerpt:
            out.append((start, excerpt))
    return out


_AUTHOR_PREF = {
    "human_typed": 0, "assistant": 1, "peer_agent": 2,
    "human_pasted": 3, "tool_result": 4, "tool_call": 5,
    "harness_injected": 6, "system": 7,
}


def locate_quote_in_turn(
    view: UnitView, quote: str, *, allow_cross_turn: bool = True,
    exclude_authors: frozenset[str] = frozenset(),
    visible: Visible | None = None,
) -> tuple[SpanRef, str, str, str, str] | None:
    """Locate ``quote`` preferring highest-trust single turns before fallback.

    With ``visible`` only the shown excerpts count (one part at a time, so a quote can
    never span two parts) and the ``SpanRef`` uses the exact offset of the matching part.
    """
    if not quote.split() or not view.turns:
        return None
    eligible = [
        (i, a, t, getattr(view, "turn_kinds", {}).get(i, "text"))
        for i, a, t in view.turns if a not in exclude_authors
        and (visible is None or i in visible)
    ]
    ordered = sorted(
        eligible,
        key=lambda r: (
            _AUTHOR_PREF.get(r[1], 8),
            1 if r[3] == "thinking" else 0,
            r[0],
        ),
    )
    for idx, author, text, tkind in ordered:
        parts = visible_parts(text, visible[idx]) if visible is not None else [(0, text)]
        if len(parts) > 1:
            parts.sort(key=lambda part: quote.strip() not in part[1])
        for offset, excerpt in parts:
            hit = _match_text_span(excerpt, quote)
            if hit is None:
                continue
            match, tier = hit
            if not _valid_match(quote, match.group(0)):
                continue
            ref = SpanRef.from_text(view.conv_id, idx, idx, text, offset + match.start(),
                                    offset + match.end())
            return ref, match.group(0), tier, author, tkind
    if not allow_cross_turn or visible is not None:
        return None
    joined = view.text
    hit = _match_text_span(joined, quote)
    if hit is None or not _valid_match(quote, hit[0].group(0)):
        return None
    match, tier = hit
    offsets, pos = [], 0
    for idx, author, text in view.turns:
        offsets.append((idx, pos, pos + len(text), author))
        pos += len(text) + 1
    first = next(o for o in offsets if o[2] >= match.start())
    last = next(o for o in offsets if o[2] >= match.end())
    span_text = joined[first[1] : last[2]]
    ref = SpanRef.from_text(
        view.conv_id, first[0], last[0], span_text, match.start() - first[1], match.end() - first[1]
    )
    tkind = getattr(view, "turn_kinds", {}).get(first[0], "text")
    return ref, match.group(0), tier, first[3], tkind


def locate_quote_matches(
    view: UnitView, quote: str, *, visible: Visible,
) -> list[tuple[SpanRef, str, str, str, str]]:
    """Every visible excerpt holding ``quote``, in turn and offset order (one per part).

    Unlike :func:`locate_quote_in_turn` this does not rank by author, so a caller can
    tell when a quote without an explicit ``quote_turn`` is ambiguous, including the same
    words shown twice inside one long turn.
    """
    if not quote.split():
        return []
    kinds = getattr(view, "turn_kinds", {})
    out: list[tuple[SpanRef, str, str, str, str]] = []
    for idx, author, text in view.turns:
        entry = visible.get(idx)
        if entry is None:
            continue
        for offset, excerpt in visible_parts(text, entry):
            hit = _match_text_span(excerpt, quote)
            if hit is None or not _valid_match(quote, hit[0].group(0)):
                continue
            match, tier = hit
            ref = SpanRef.from_text(view.conv_id, idx, idx, text, offset + match.start(),
                                    offset + match.end())
            out.append((ref, match.group(0), tier, author, kinds.get(idx, "text")))
    return out


def author_rank(author: str) -> int:
    """Trust rank of a transport author (lower is more trusted)."""
    return _AUTHOR_PREF.get(author, 8)


def locate_quote_with_tier(view: UnitView, quote: str) -> tuple[SpanRef, str, str] | None:
    """Mint ``(SpanRef, exact_text, match_tier)`` over a verified quote match."""
    found = locate_quote_in_turn(view, quote, allow_cross_turn=True)
    return (found[0], found[1], found[2]) if found is not None else None


def locate_quote(view: UnitView, quote: str) -> tuple[SpanRef, str] | None:
    """Mint a ``SpanRef`` over the first normalized match of ``quote`` (and the exact text)."""
    found = locate_quote_with_tier(view, quote)
    return (found[0], found[1]) if found is not None else None


def is_technical(token: str) -> bool:
    """True when ``token`` carries a concrete technical anchor (not ``"the"``/``well-known``)."""
    tok = token.strip()
    if not 0 < len(tok) <= 200 or tok.lower() in _TRIVIAL_SLASH_PAIRS:
        return False
    for idx, rx in enumerate(ANCHOR_RES):
        for match in rx.finditer(tok):
            val = (match.group(1) if match.groups() else match.group(0)).lower()
            if idx == 2 and val in _TRIVIAL_SLASH_PAIRS:
                continue
            return True
    return False


def claim_anchors(claim: str, declared: Sequence[str] = (), quote: str = "") -> list[str]:
    """Anchors found in ``claim`` plus declared ones that are technical and quoted/claimed."""
    found = [m.group(1) for rx in ANCHOR_RES for m in rx.finditer(claim)]
    hay = norm(claim) + "\n" + norm(quote)
    found.extend(
        a for a in declared
        if isinstance(a, str) and is_technical(a) and norm(a.strip().strip("`")) in hay
    )
    return list(dict.fromkeys(a.strip() for a in found if a.strip()))


__all__ = [
    "ANCHOR_RES", "FILLER_RE", "Visible", "author_rank", "claim_anchors", "is_technical",
    "locate_quote", "locate_quote_matches", "norm", "visible_parts",
]
