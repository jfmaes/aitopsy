"""Epistemic provenance for compiled artifacts: tier, stamps, spoof-proofing, code share.

Four tiers rank how a delivered knowledge document is grounded:

* ``canonical_doc``            -- committed repository specs federated by ``federate-specs``;
* ``human_verified``           -- every cited turn was typed by the user *and* the
                                  statement is a complete, plainly asserted sentence of
                                  the cited text (:func:`evidence_tier`);
* ``chat_extract``             -- only human turns, including pasted/forwarded text, or
                                  a supported paraphrase of typed turns;
* ``assistant_uncorroborated`` -- one or more non-human or missing sources.

Authorship (:func:`chat_tier`) and verification are separate questions: a generated
sentence that merely cites a typed turn is a paraphrase, so it is labelled
``chat_extract`` even when every cited author is the user.

Chat artifacts carry their tier three ways, all derived from the verified pullback (never
from model output): a ``[<tier> <YYYY-MM>]`` title prefix (``": "`` in the raw title is
rewritten first, so a downstream title parser cannot mint a short ``title:`` key from the
tail), a ``[Provenance: ...]`` body header, and envelope/frontmatter/``metadata.tags``
fields. Untrusted body text can never spoof a stamp: provenance-looking literals inside it
are neutralized before rendering.

``synthesized_code_share`` is the fraction of the body's *code lines* (fenced lines, and
lines carrying inline code) that are not traceable to the pulled-back evidence text.
Untraceable inline code in synthesized prose is demoted to plain text when it would
exceed :data:`~aitopsy.domain.artifact.MAX_SYNTHESIZED_CODE_SHARE`, so every compiled
artifact honestly satisfies the ``I4`` cap.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from aitopsy.domain.artifact import MAX_SYNTHESIZED_CODE_SHARE
from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.evidence.projection import ResolvedSpan
from aitopsy.policy.support_tags import neutralize

TIERS = ("canonical_doc", "human_verified", "chat_extract", "assistant_uncorroborated")
CHAT_TIERS = TIERS[1:]
STAMP_TAG_KEYS = ("source_type", "evidence_date", "harness")
# Identity / exact-match keys a retrieval engine may mint from metadata: chat artifacts
# never send any of them (only curated canonical docs may carry aliases).
ENTITY_KEYS = ("aliases", "entity_keys", "primary_ids")

_STAMP_PREFIX_RE = re.compile(
    r"^\s*\[(?:canonical_doc|human_verified|chat_extract|assistant_uncorroborated)"
    r"(?:\s+(?:\d{4}-\d{2}|undated))?\]\s*"
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def chat_tier(author_kinds: Iterable[AuthorKind | str | None]) -> str:
    """Least supported tier across every contributor, including missing authors."""
    kinds = {str(getattr(k, "value", k)) for k in author_kinds}
    if kinds == {AuthorKind.HUMAN_TYPED.value}:
        return "human_verified"
    if kinds and kinds <= {AuthorKind.HUMAN_TYPED.value, AuthorKind.HUMAN_PASTED.value}:
        return "chat_extract"
    return "assistant_uncorroborated"


def evidence_tier(statement: str, spans: Sequence[ResolvedSpan]) -> str:
    """Honest tier of ``statement`` over its verified ``spans``.

    The authorship tier caps the result. ``human_verified`` additionally needs a direct
    assertion: every sentence of ``statement`` is a complete, plain (not a question,
    hedge or condition) sentence of a cited typed excerpt and passes the support
    check. A supported paraphrase of typed turns is ``chat_extract``. A rendered
    statement is read as its spans prove it was written (a defused literal label is
    restored only where the source has it, :func:`~aitopsy.evidence.grounding.
    checked_text`).
    """
    tier = chat_tier(author for span in spans for author in span.author_kinds)
    if tier != "human_verified":
        return tier
    from aitopsy.evidence.grounding import checked_text, span_evidence
    from aitopsy.policy.support import verbatim_assertion

    if verbatim_assertion(checked_text(statement, spans),
                          [span_evidence(span) for span in spans]):
        return tier
    return "chat_extract"


def tier_rank(tier: str | None) -> int:
    """Index in :data:`TIERS` (lower = stronger claim); unknown tiers rank last."""
    return TIERS.index(tier) if tier in TIERS else len(TIERS)


@dataclass(frozen=True, slots=True)
class Provenance:
    source_type: str
    project: str | None = None
    evidence_date: str | None = None  # YYYY-MM-DD of the newest evidence turn
    harness: str | None = None

    def header(self) -> str:
        return (
            f"[Provenance: source_type={self.source_type} | project={self.project or 'unknown'}"
            f" | evidence_date={self.evidence_date or 'unknown'}"
            f" | harness={self.harness or 'unknown'}]"
        )

    def tags(self) -> list[str]:
        values = {"source_type": self.source_type, "evidence_date": self.evidence_date,
                  "harness": self.harness}
        return [f"{k}:{values[k]}" for k in STAMP_TAG_KEYS if values[k]]

    def as_dict(self) -> dict[str, str | None]:
        return {"source_type": self.source_type, "project": self.project,
                "evidence_date": self.evidence_date, "harness": self.harness}

    @property
    def month(self) -> str:
        return (self.evidence_date or "")[:7] or "undated"


def display_statement(text: str) -> str:
    """Keep Markdown headings from the source inside the statement paragraph.

    The compiler's own H1 and H2 delimit the assertion for independent readers.
    An escaped hash displays literally. The original quotation stays untouched.
    """
    return re.sub(r"(?m)^([ \t]*)(?=#{1,6}(?:[ \t]|$))", r"\1\\", text)


def bare_title(title: str) -> str:
    """A title without any earlier tier stamp (idempotent re-stamping)."""
    return _STAMP_PREFIX_RE.sub("", str(title or ""), count=1).strip()


def stamp_title(title: str, prov: Provenance, *, limit: int = 120) -> str:
    """``[<tier> <YYYY-MM>] <title>`` with ``": "`` rewritten first (no bogus short keys)."""
    base = " ".join(neutralize(bare_title(title)).replace(": ", " - ").split())
    prefix = f"[{prov.source_type} {prov.month}] "
    available = max(0, limit - len(prefix))
    if len(base) > available and not base[available].isspace():
        # A partial URL can itself be a valid, unrelated host.
        base = base[:available].rpartition(" ")[0] or "Source note"
    return (prefix + base)[:limit].rstrip()


def statement_title(statement: str, prov: Provenance) -> str:
    """Summarize in the title without truncating links or identifiers."""
    text = " ".join(statement.split())
    if len(text) > 80:
        text = text[:81].rpartition(" ")[0] or "Source note"
    return stamp_title(text, prov)


def evidence_context(
    conn: sqlite3.Connection, refs: Sequence[str], *, spans: Sequence[ResolvedSpan] = (),
) -> tuple[str | None, str | None]:
    """``(newest evidence date YYYY-MM-DD, harness)`` of the cited turns (board metadata)."""
    dates: list[str] = []
    harnesses: set[str] = set()
    frozen = {s.span_ref.format(): s.frozen_dates for s in spans if s.frozen_dates is not None}
    for raw in refs:
        try:
            span = SpanRef.parse(str(raw))
        except Exception:  # malformed legacy refs contribute nothing
            continue
        conv = conn.execute(
            "SELECT harness, started_at FROM conversations WHERE conv_id = ?", (span.conv_id,)
        ).fetchone()
        if raw in frozen:
            stamp = max(frozen[raw], default=None)
        else:
            row = conn.execute(
                "SELECT MAX(ts) FROM events WHERE conv_id = ? AND turn_index BETWEEN ? AND ?",
                (span.conv_id, span.turn_start, span.turn_end),
            ).fetchone()
            stamp = (row[0] if row and row[0] else None) or (conv["started_at"] if conv else None)
        if stamp and re.match(r"\d{4}-\d{2}-\d{2}", str(stamp)):
            dates.append(str(stamp)[:10])
        if conv is not None and conv["harness"]:
            harnesses.add(str(conv["harness"]))
    harness = ",".join(sorted(harnesses)) if harnesses else None
    return (max(dates) if dates else None), harness


# -- synthesized code share ------------------------------------------------------------
def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _code_lines(text: str) -> list[tuple[str, list[str]]]:
    """``(line, inline_code_spans)`` of every code line (fenced, or with inline code)."""
    out: list[tuple[str, list[str]]] = []
    fenced = False
    for line in (text or "").splitlines():
        if _FENCE_RE.match(line):
            fenced = not fenced
            continue
        if fenced:
            if line.strip():
                out.append((line, [line.strip()]))
            continue
        spans = _INLINE_CODE_RE.findall(line)
        if spans:
            out.append((line, spans))
    return out


def _traceable(spans: Sequence[str], evidence: str) -> bool:
    return all(_norm(s) in evidence for s in spans if s.strip())


def synthesized_code_share(synthesized: Sequence[str], evidence: Sequence[str]) -> float:
    """Untraceable synthesized code lines / every code line of the rendered body.

    Evidence is embedded verbatim, so each non-empty evidence line counts as a traceable
    (fenced) code line; a synthesized code line is traceable when every code span on it
    occurs verbatim (whitespace/case-folded) in the evidence text.
    """
    corpus = _norm("\n".join(evidence))
    evidence_lines = sum(1 for e in evidence for ln in str(e).splitlines() if ln.strip())
    untraceable = total = 0
    for text in synthesized:
        for _line, spans in _code_lines(text):
            total += 1
            if not _traceable(spans, corpus):
                untraceable += 1
    total += evidence_lines
    return round(untraceable / total, 4) if total else 0.0


def demote_untraceable(text: str, evidence: Sequence[str]) -> str:
    """Render untraceable inline code in synthesized prose as plain text."""
    corpus = _norm("\n".join(evidence))

    def repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        return match.group(0) if _norm(inner) in corpus else inner

    return _INLINE_CODE_RE.sub(repl, text or "")


def cap_synthesized(
    synthesized: Sequence[str], evidence: Sequence[str]
) -> tuple[list[str], float]:
    """``(synthesized texts, share)`` honoring the I4 cap (demoting untraceable code)."""
    texts = list(synthesized)
    share = synthesized_code_share(texts, evidence)
    if share <= MAX_SYNTHESIZED_CODE_SHARE:
        return texts, share
    texts = [demote_untraceable(t, evidence) for t in texts]
    return texts, synthesized_code_share(texts, evidence)


_HEADER_LINE_RE = re.compile(r"^\[Provenance: [^\n]*\]$")
_EVIDENCE_H2 = "## evidence"


def split_body(body: str) -> tuple[list[str], list[str]]:
    """``(synthesized lines, evidence texts)`` of a compiled artifact body.

    Synthesized lines are everything outside the H1 and the evidence section (stamp
    lines excluded); evidence texts are the fenced blocks under ``## Evidence``.
    """
    synthesized: list[str] = []
    evidence: list[str] = []
    in_evidence = fenced = False
    block: list[str] = []
    for line in (body or "").splitlines():
        if not fenced and line.startswith("## "):
            in_evidence = line.lower().startswith(_EVIDENCE_H2)
            continue
        if not fenced and (line.startswith("# ") or _HEADER_LINE_RE.match(line)):
            continue
        if in_evidence:
            if _FENCE_RE.match(line):
                if fenced:
                    evidence.append("\n".join(block))
                    block = []
                fenced = not fenced
            elif fenced:
                block.append(line)
            continue
        synthesized.append(line)
    if block:
        evidence.append("\n".join(block))
    return synthesized, evidence


def body_sections(body: str) -> dict[str, list[str]]:
    """Synthesized (non-evidence) lines of a compiled body keyed by lower-case H2 title.

    ``""`` holds the text before the first H2 (the statement, or a memory map's
    episode bullets). Stamp lines, the H1 and every fenced block are skipped.
    """
    sections: dict[str, list[str]] = {"": []}
    current = ""
    fenced = False
    for line in (body or "").splitlines():
        if _FENCE_RE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        if line.startswith("## "):
            current = line[3:].strip().lower()
            sections.setdefault(current, [])
            continue
        if line.startswith("# ") or _HEADER_LINE_RE.match(line) or not line.strip():
            continue
        sections.setdefault(current, []).append(line)
    return sections


def body_statement(body: str) -> str:
    """The statement a decision artifact renders before its first H2."""
    return "\n".join(body_sections(body).get("", [])).strip()


def restamp_body(body: str, title: str, header: str, *, evidence: Sequence[str] = ()) -> str:
    """Re-render a compiled body with ``title``/``header`` (idempotent, spoof-proof).

    Earlier stamp lines are dropped, untrusted text is neutralized, the header is placed
    under the H1 and every H2, and untraceable inline code in the synthesized (non-
    evidence) part is demoted when it would breach the synthesized-code cap.
    """
    synth_lines, _ = split_body(body)
    demote = synthesized_code_share(["\n".join(synth_lines)], evidence) > (
        MAX_SYNTHESIZED_CODE_SHARE)
    out: list[str] = []
    lines = (body or "").splitlines()
    in_evidence = fenced = False
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not fenced and _HEADER_LINE_RE.match(line):
            if i < len(lines) and not lines[i].strip():
                i += 1
            continue
        if not fenced and (line.startswith("# ") or line.startswith("## ")):
            if line.startswith("# "):
                out.extend([f"# {title}", ""])
            else:
                in_evidence = line.lower().startswith(_EVIDENCE_H2)
                out.extend([neutralize(line), ""])
            out.extend([header, ""])
            while i < len(lines) and not lines[i].strip():
                i += 1
            continue
        if _FENCE_RE.match(line):
            fenced = not fenced
            out.append(line)
            continue
        text = neutralize(line)
        if demote and not in_evidence and not fenced:
            text = demote_untraceable(text, evidence)
        out.append(text)
    return "\n".join(out).rstrip("\n") + ("\n" if (body or "").endswith("\n") else "")


def strip_entity_keys(metadata: dict) -> dict:
    """Drop every identity/exact-match key (chat artifacts must never mint aliases)."""
    return {k: v for k, v in metadata.items() if k not in ENTITY_KEYS}


__all__ = [
    "CHAT_TIERS",
    "ENTITY_KEYS",
    "STAMP_TAG_KEYS",
    "TIERS",
    "Provenance",
    "bare_title",
    "body_sections",
    "body_statement",
    "cap_synthesized",
    "chat_tier",
    "demote_untraceable",
    "display_statement",
    "evidence_context",
    "evidence_tier",
    "neutralize",
    "restamp_body",
    "split_body",
    "stamp_title", "statement_title",
    "strip_entity_keys",
    "synthesized_code_share",
    "tier_rank",
]
