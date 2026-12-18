"""Focused C4-phrase, C6-gist, and C7-episode validation helpers for ``validators.py``.

Episode summaries are claims too. A ``gist`` is kept only when one visible excerpt of
its own episode supports it (values, polarity, mood, outcome and two shared content words;
:mod:`aitopsy.policy.support`), so a memory map can later cite that turn. Intents, task
classes and correction labels keep the profile and host rules, and an intent naming a
value that no visible excerpt of the episode states is withheld. Episode coverage
(``C7``) counts only the human turns the reader was shown: a turn withheld from an
ordinary reader, or hidden by policy, cannot be expected in its episodes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from aitopsy.domain.artifact import MAX_VERBATIM_CHARS
from aitopsy.pipeline.anchors import WORD_RE, norm
from aitopsy.pipeline.map_view import render_map_turns, visible_slices
from aitopsy.pipeline.triage import STOPWORDS, UnitView
from aitopsy.policy.identity import identity_claim, safe_synthesis
from aitopsy.policy.support import Evidence, check_support
from aitopsy.policy.support_lex import (
    analyse,
    hard_literals,
    literal_matches,
    overlap_hint,
    quoted_in,
    scored_windows,
)

EPISODE_COVERAGE = 0.80
WITHHELD_INTENT = "Episode summary withheld"
OUTCOMES = frozenset({"resolved", "partial", "abandoned", "unknown"})
STRICT_ANCHOR_KINDS = frozenset({"knowledge_doc", "config_patch", "hook"})
_WEAK_WORDS = frozenset(
    {"always", "never", "please", "should", "ensure", "proper", "using", "problem", "fixed",
     "follow", "careful", "before", "after"}
)


def declared_domain_phrases(claim: str, quote: str, declared: Sequence[str] = ()) -> list[str]:
    """Multi-word domain phrases declared in anchors and present in both claim and quote."""
    cn, qn = norm(claim), norm(quote)
    q_set = set(WORD_RE.findall(qn.casefold()))
    hits: list[str] = []
    for item in declared:
        dn = norm(item)
        toks = [t for t in WORD_RE.findall(dn) if len(t) >= 4 and t not in STOPWORDS]
        if (
            len(toks) >= 2
            and not any(t.casefold() in _WEAK_WORDS for t in toks)
            and dn in cn
            and (dn in qn or all(t.casefold() in q_set for t in toks))
            and item.strip() not in hits
        ):
            hits.append(item.strip())
    return hits[:4]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def concrete_domain_phrases(claim: str, quote: str, declared: Sequence[str] = ()) -> list[str]:
    """Concrete 2-5 word domain phrases or >= 3 domain terms shared between claim & quote."""
    cn, qn = norm(claim), norm(quote)
    q_set = set(WORD_RE.findall(qn.casefold()))
    hits: list[str] = []
    for item in declared:
        dn = norm(item)
        toks = [t for t in WORD_RE.findall(dn) if len(t) >= 3 and t not in STOPWORDS]
        if (
            len(toks) >= 2
            and dn in cn
            and (dn in qn or all(t.casefold() in q_set for t in toks))
            and item.strip() not in hits
        ):
            hits.append(item.strip())
    q_words = [w.strip(".,;:!?`'\"()[]{}") for w in quote.split()]
    q_lower = [w.casefold() for w in q_words]
    for size in (4, 3, 2):
        for i in range(0, len(q_words) - size + 1):
            sub_raw = " ".join(q_words[i : i + size]).strip()
            sub = " ".join(q_lower[i : i + size]).strip()
            if len(sub) < 7 or sub not in cn:
                continue
            toks = [t for t in WORD_RE.findall(sub) if len(t) >= 3 and t not in STOPWORDS]
            if len(toks) >= 2 and sub_raw not in hits:
                hits.append(sub_raw)
    if not hits:
        c_toks = [
            t for t in dict.fromkeys(WORD_RE.findall(cn.casefold()))
            if len(t) >= 4 and t not in STOPWORDS and t not in _WEAK_WORDS
        ]
        shared = [t for t in c_toks if t in q_set]
        if len(shared) >= 3:
            hits.extend(shared[:3])
    return hits[:4]


def summary_supported(value: str, sources: Sequence[str]) -> bool:
    """One source turn supports ``value`` (best windows first, cheap prefilter)."""
    stems = analyse(value).stems()
    need = min(2, len(stems))
    ranked = sorted(
        (text for text in sources
         if not need or sum(1 for st in stems if st in text.casefold()) >= need),
        key=lambda text: -overlap_hint(value, text))
    for text in ranked[:8]:
        for lo, hi, _score in scored_windows(value, text, limit=3, max_chars=MAX_VERBATIM_CHARS):
            if check_support(value, [Evidence(text[lo:hi], context=text, offset=lo)],
                             summary=True):
                return True
    return False


def literals_supported(value: str, sources: Sequence[str]) -> bool:
    """Every hard value in ``value`` occurs in some source (labels such as intents)."""
    wanted = hard_literals(value)
    if not wanted:
        return True
    present = [lit for text in sources for lit in hard_literals(text, evidence=True)]
    return all(
        any(literal_matches(lit, other) for other in present)
        or (lit.kind == "quoted" and any(quoted_in(lit.key[6:], text) for text in sources))
        for lit in wanted
    )


def check_gist(result: Any, view: UnitView, disp: dict) -> list[str]:
    """Validate ``C6_gist`` against visible rendered turns, skipping stub-only units."""
    raw = disp.get("gist_terms")
    if not isinstance(raw, list):
        result.flag("C0_schema", view.unit_id, "gist_terms must be an array")
        return []
    terms = [t for t in raw if isinstance(t, str) and t.strip()]
    quotable_map = visible_slices(view)
    if not quotable_map:
        return []
    vis_text = norm("\n".join(p.text for parts in quotable_map.values() for p in parts))
    stub_text = norm(" ".join(str(r.get("text") or "") for r in render_map_turns(view)))
    present = [
        t for t in dict.fromkeys(terms)
        if norm(t) in vis_text or norm(t) in stub_text
    ]
    good = [
        t for t in present
        if (len(norm(t)) >= 3 and norm(t) not in STOPWORDS)
        or any(ch.isupper() or ch.isdigit() for ch in t)
    ]
    unit_tokens = {
        tok for tok in WORD_RE.findall(vis_text.casefold())
        if len(tok) >= 3 and tok not in STOPWORDS
    }
    needed = 0 if not unit_tokens else (1 if len(unit_tokens) < 3 else 2)
    distinct = {norm(t) for t in good}
    if len(distinct) < needed:
        result.flag(
            "C6_gist", view.unit_id,
            "NO_SIGNAL needs >= 2 distinct content gist_terms drawn verbatim from the unit",
        )
    return present


def check_episodes(
    result: Any, view: UnitView, disp: dict, buckets: frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Validate ``C7_episodes`` >= 80% coverage, keeping optional gist and bucket."""
    raw = disp.get("episodes")
    if not isinstance(raw, list):
        result.flag("C7_episodes", view.unit_id, "episodes[] is required")
        return []
    episodes: list[dict[str, Any]] = []
    covered: set[int] = set()
    first, last = view.turn_start, view.turn_end - 1
    visible = visible_slices(view)
    for ep in raw:
        ok = isinstance(ep, dict) and _is_int(ep.get("turn_start")) and _is_int(ep.get("turn_end"))
        intent = ep.get("intent") if isinstance(ep, dict) else None
        if not ok or ep["turn_start"] > ep["turn_end"] or not (
            isinstance(intent, str) and intent.strip()
        ):
            result.flag("C7_episodes", view.unit_id, "malformed episode")
            continue
        outcome = ep.get("outcome", "unknown")
        if not isinstance(outcome, str) or outcome not in OUTCOMES:
            result.flag("C7_episodes", view.unit_id, f"bad episode outcome {str(outcome)[:30]!r}")
            continue
        start, end = max(first, ep["turn_start"]), min(last, ep["turn_end"])
        if start > end:
            continue
        corrections = ep.get("corrections")
        gist = ep.get("gist") if isinstance(ep.get("gist"), str) and ep["gist"].strip() else None
        sources = [p.text for i, parts in visible.items() if start <= i <= end for p in parts]

        def safe(value: str, sources: list[str] = sources) -> bool:
            return not identity_claim(value) and safe_synthesis(value, sources)

        if not safe(intent):
            intent = "Profile review"
        elif not literals_supported(intent, sources):
            intent = WITHHELD_INTENT
        if gist:
            gist = re.sub(r"\s+", " ", gist).strip()
        if gist and (len(gist) > MAX_VERBATIM_CHARS
                     or not (safe(gist) and summary_supported(gist, sources))):
            gist = None
        task = ep.get("task_class")
        bucket_raw = ep.get("bucket")
        bucket = (
            bucket_raw
            if isinstance(bucket_raw, str) and (not buckets or bucket_raw in buckets)
            else None
        )
        episodes.append({
            "turn_start": start, "turn_end": end, "intent": intent, "outcome": outcome,
            "task_class": task if isinstance(task, str) and safe(task) else None,
            "corrections": [c for c in corrections if isinstance(c, str) and safe(c)]
            if isinstance(corrections, list) else [],
            "gist": gist,
            "bucket": bucket,
        })
        covered.update(range(start, end + 1))
    human = [t for t in view.human_turns() if t in visible]
    if len(human) >= 2:
        ratio = sum(1 for t in human if t in covered) / len(human)
        if ratio < EPISODE_COVERAGE:
            result.flag("C7_episodes", view.unit_id, f"episode coverage {ratio:.0%} < 80%")
    return episodes


__all__ = ["EPISODE_COVERAGE", "OUTCOMES", "STRICT_ANCHOR_KINDS", "WITHHELD_INTENT",
           "check_episodes", "check_gist", "concrete_domain_phrases", "literals_supported",
           "summary_supported"]
