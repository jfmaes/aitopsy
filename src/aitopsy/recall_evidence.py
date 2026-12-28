"""Opt-in lookup of supporting turns for questions about earlier requests."""

import re
from datetime import date

from aitopsy.recall import extract_query_terms

_FILLER = set(
    [
        "about",
        "discuss",
        "discussed",
        "mention",
        "mentioned",
        "relation",
        "say",
        "said",
        "ask",
        "asked",
        "tell",
        "told",
        "after",
        "before",
        "much",
        "should",
        "previously",
        "earlier",
        "question",
        "regarding",
        "think",
        "suggest",
        "wanted",
        "request",
    ]
)


def probes(query: str) -> list[dict]:
    terms, reason = extract_query_terms(query)
    if reason:
        return []
    day = re.search(r"\bon (\d{4}-\d{2}-\d{2})\b", query, re.I)
    filters = {}
    if day:
        try:
            value = date.fromisoformat(day[1]).isoformat()
            filters = dict(date_from=value, date_to=value)
        except ValueError:
            pass
    words = [w for w in terms if w not in _FILLER and len(w) >= 3]
    return [
        dict(query=w, event_role="user", limit=50, max_chars_per_event=500, **filters)
        for w in words[:2]
    ]


def features(event: dict) -> dict:
    text = event["text"]
    return dict(
        conv_id=event["conv_id"],
        turn_index=event["turn_index"],
        size=event["char_len"],
        words=set(re.findall(r"[a-z0-9_]+", text.lower())),
        boiler=bool(
            re.match(
                r"^(delegated task|background command|continue as|you are |<|#|\[earlier output)",
                text,
                re.I,
            )
        ),
    )


def rank_pointers(query: str, baseline: list[dict], candidates: list[dict]) -> list[dict]:
    """Fuse conversation rank and user-role word coverage, retaining one pointer per thread."""
    plan = probes(query)
    if not baseline:
        return []
    terms = set(extract_query_terms(query)[0]) - _FILLER
    identifiers = {w for w in terms if "_" in w or any(ch.isdigit() for ch in w)}
    dated = bool(plan and "date_from" in plan[0])
    prior = {h["conv_id"]: 1.0 / (1 + i * 0.35) for i, h in enumerate(baseline)}
    best = {h["conv_id"]: (prior[h["conv_id"]], h["turn_index"], "recall") for h in baseline}
    for c in candidates:
        cid = c["conv_id"]
        if c["boiler"] or not identifiers.issubset(c["words"]):
            continue
        overlap = len(terms.intersection(c["words"]))
        if overlap < (1 if dated or len(terms) == 1 else 2):
            continue
        strength = overlap / len(terms) + 0.12 * min(overlap, 4) + 0.4 * dated
        # Prefer concise source requests over long pasted instructions on tied coverage.
        strength *= min(1.0, 400 / max(1, c["size"])) ** 0.5
        score = strength + 0.65 * prior.get(cid, 0)
        # A partial lexical match alone should not evict the best conversation.
        if not dated and overlap * 2 <= len(terms) and cid != baseline[0]["conv_id"]:
            score = min(score, 0.99)
        if cid not in best or score > best[cid][0]:
            best[cid] = (score, c["turn_index"], "user_role")
    order = sorted(best, key=lambda cid: -best[cid][0])
    return [dict(conv_id=cid, turn_index=best[cid][1], via=best[cid][2]) for cid in order[:5]]


def evidence_hits(query: str, baseline: list[dict], events: list[dict]) -> list[dict]:
    return rank_pointers(query, baseline, [features(e) for e in events])
