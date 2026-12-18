"""Deterministic ``map.v1`` submit checks (run before any DB commit).

1. ``C1_bijection``   dispositions match the leased units 1:1 with consistent states.
2. ``C2_tail_receipt`` the seeded 8-word receipt from the unit's final 15% matches.
3. ``C3_quote``        every quote is a verbatim (whitespace/case-normalized) substring of
                       the unit; the kernel re-mints the ``SpanRef`` from where it matched.
4. ``C4_specificity``  claims name a literal anchor present in the unit and avoid filler
                       (``preference`` claims are exempt from the anchor rule).
5. ``C5_lazy_tail``    claims all in the first third while the final third carries
                       error/correction signal -> the tail is re-queued (not a rejection).
6. ``C6_gist``         ``NO_SIGNAL`` names >= 2 of the unit's top TF-IDF terms.
7. ``C7_episodes``     episode spans cover >= 80% of human turns of non-trivial units.
8. ``C8_injection``    guarded claims (preference/rule/policy/hook) need TRUSTED_USER
                       corroboration; tool/web/injected directives are never promoted.
                       The guard only reads the cited span turns plus the human_typed
                       turns of the same episode (never the whole 50-turn segment), a
                       blocked claim is dropped -- never relabeled ``knowledge_doc`` /
                       ``memory_map`` -- and one bad candidate is pruned without
                       quarantining its clean sibling candidates.

Every non-preference claim must also name an anchor that occurs inside the turn(s) it
cites (``C4_specificity``): a literal elsewhere in the segment proves nothing about the
quoted evidence.

``C10_grounding`` also requires lexical support (:mod:`aitopsy.policy.support`): the
claim keeps every value, unit, sign, version, operator, flag, path and host of its quote,
the polarity and mood of the clause the quote was cut from, and asserts no result the
quote does not report. A sentence its own turn retracts, or a non-typed turn the user's
very next typed reply denies ("no, that is wrong"), supports nothing. An optional
``quote_turn`` binds the quote to one visible turn of the unit. Without it, a quote found
in several turns resolves conservatively: a match inside a question or a contrary clause
never wins, and the least-trusted supporting author is chosen, so ambiguity can never
mint typed (human) authority. A complete short typed technical turn may be quoted whole
below the minimum length: an explicit correction ("No, use port 6432.") or a file path
with a value or an instruction and its object ("Set src/cache.py timeout to 45s.",
"Never use src/cache.py on Windows."). Above the maximum, the only extension is one
whole visible sentence of 21-40 words (420 characters) whose claim repeats it exactly,
bound by ``quote_turn`` to a typed statement or an assistant's technical observation
(:mod:`aitopsy.pipeline.whole_sentence`); its citation is that exact sentence.

``C0_schema`` runs first (defensive type checks on every worker-supplied field) and
``C9_classification`` validates the optional ``recommended_lane`` / ``bucket``.
Episode spans are clamped inside the unit before any range arithmetic, so a crafted
``turn_end = 10**11`` can never allocate or loop over the whole integer range.

Quotes are matched inside the exact parts the reader was shown
(:func:`aitopsy.pipeline.map_view.visible_slices`), one part at a time, and the
``SpanRef`` uses that part's own offset, so repeated text keeps its real position and a
quote never splices two parts. A profile claim additionally needs an explicitly private
reader (``C10_grounding``, ``profile.reader``).

Mixed units: with ``prune_invalid`` a candidate failing only a prunable check (``C3``,
``C4``, ``C8``, ``C10``) is pruned when at least one sibling candidate survives and the
unit's structural checks pass. Every pruned candidate becomes a
:class:`CandidateOmission` (index, check, bounded reason code, declared kind, bound
``quote_turn`` and, for a located non-profile quote, its verified ``SpanRef``), never its
claim or quote text, so no per-claim loss is silent. A pruned candidate whose quote was
located also leaves an ephemeral ``UnitDecision.protections`` entry (span, requested
lane, bucket; never text) so the commit keeps that restriction on overlapping siblings.
A malformed candidate (``C0``), an
unknown lane or bucket (``C9``), a unit whose every candidate fails, or any structural
failure keeps the retry contract.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.config import DEFAULT_BUCKETS, LANES
from aitopsy.domain.artifact import MAX_CLAIM_WORDS, MAX_QUOTE_WORDS, MIN_QUOTE_WORDS
from aitopsy.domain.coverage import KnowledgeVerdict, LedgerState
from aitopsy.domain.evidence import AuthorKind, SpanRef
from aitopsy.domain.policy import PolicyVerdict
from aitopsy.evidence.authorship import is_genuine_paste
from aitopsy.pipeline.anchors import (
    ANCHOR_RES,
    FILLER_RE,
    WORD_RE,
    author_rank,
    claim_anchors,
    is_technical,
    locate_quote,
    locate_quote_in_turn,
    locate_quote_matches,
    norm,
    receipt_matches,
)
from aitopsy.pipeline.map_view import Slice, rendered_texts_by_turn, visible_slices
from aitopsy.pipeline.pack_builder import TAIL_KIND, challenge_for
from aitopsy.pipeline.triage import HUMAN_AUTHORS, UnitView, tail_has_signal
from aitopsy.pipeline.validator_episodes import (
    EPISODE_COVERAGE,
    STRICT_ANCHOR_KINDS,
    check_episodes,
    check_gist,
    concrete_domain_phrases,
    declared_domain_phrases,
)
from aitopsy.pipeline.whole_sentence import WholeSentence, extended_length, whole_sentence
from aitopsy.policy.identity import direct_self_report, hosts, identity_claim, safe_synthesis
from aitopsy.policy.injection import (
    GUARDED_CLAIM_KINDS,
    EvidenceItem,
    guard_promotion,
    trust_for_author,
)
from aitopsy.policy.support import (
    FOLLOWUP_TURNS,
    Evidence,
    check_support,
    reply_contests,
    short_statement,
    support_literals,
    withdrawn_by_followup,
)

PRUNABLE_CANDIDATE_CHECKS = frozenset(
    {"C3_quote", "C4_specificity", "C8_injection", "C10_grounding"}
)
CANDIDATE_CHECKS = frozenset(
    {"C0_schema", "C3_quote", "C4_specificity", "C8_injection", "C9_classification",
     "C10_grounding"}
)
_REASON_RE = re.compile(r"[^a-z0-9_.]+")
_NO_REF_REASONS = ("profile.", "injection.", "promotion.")
DEFAULT_REASONS = {
    "C0_schema": "candidate.schema", "C3_quote": "quote.invalid",
    "C4_specificity": "claim.specificity", "C8_injection": "promotion.blocked",
    "C9_classification": "classification.invalid", "C10_grounding": "grounding.unsupported",
}
_NON_QUOTABLE_AUTHORS = frozenset({"system", "harness_injected", "tool_call"})
EPISODE_NARROW_SHARE = 0.6
GIST_TOP_K = 20
LAZY_TAIL_MIN_TURNS = 9
CLAIM_KINDS = frozenset(
    {"knowledge_doc", "skill", "workflow", "hook", "rule", "prompt_template", "memory_map",
     "config_patch", "preference"}
)
WORKER_STATES = {
    LedgerState.MAPPED_SIGNAL: KnowledgeVerdict.SIGNAL,
    LedgerState.MAPPED_NO_SIGNAL: KnowledgeVerdict.NO_SIGNAL,
}
@dataclass(frozen=True, slots=True)
class MintedCandidate:
    kind: str
    claim: str
    quote: str
    span_ref: SpanRef
    anchors: tuple[str, ...]
    task_class: str | None = None
    correction: str | None = None
    recommended_lane: str | None = None
    bucket: str | None = None
    sensitivity_reason: str | None = None
    rationale: str | None = None


@dataclass(slots=True)
class UnitDecision:
    unit: str
    state: LedgerState
    verdict: KnowledgeVerdict
    candidates: list[MintedCandidate] = field(default_factory=list)
    episodes: list[dict[str, Any]] = field(default_factory=list)
    gist_terms: list[str] = field(default_factory=list)
    reslice: bool = False
    # Ephemeral, never stored: (located span, requested lane, bucket) of each pruned
    # candidate, so surviving siblings citing the same characters keep its restriction.
    protections: list[tuple[SpanRef, str | None, str | None]] = field(default_factory=list)


def reason_code(value: Any, check: str) -> str:
    """A bounded ``[a-z0-9_.]{1,64}`` reason code (never free text)."""
    code = _REASON_RE.sub("_", str(value or "").strip().lower()).strip("_.")[:64]
    return code or DEFAULT_REASONS.get(check, "unspecified")


@dataclass(frozen=True, slots=True)
class CandidateOmission:
    """A pruned candidate of a unit that still commits (codes and ids only)."""

    unit: str
    index: int
    check: str
    reason: str
    kind: str | None = None
    quote_turn: int | None = None
    evidence_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"unit": self.unit, "candidate_index": self.index, "check": self.check,
                "reason": self.reason, "kind": self.kind, "quote_turn": self.quote_turn,
                "evidence_ref": self.evidence_ref}


@dataclass(slots=True)
class Validation:
    decisions: dict[str, UnitDecision] = field(default_factory=dict)
    violations: list[dict[str, Any]] = field(default_factory=list)
    quote_tiers: dict[str, int] = field(default_factory=dict)
    omissions: list[CandidateOmission] = field(default_factory=list)
    submitted: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations

    def omissions_for(self, units: Sequence[str] | set[str]) -> list[CandidateOmission]:
        keep = set(units)
        return [o for o in self.omissions if o.unit in keep]

    @property
    def reslices(self) -> list[str]:
        return sorted(u for u, d in self.decisions.items() if d.reslice)

    def flag(self, check: str, unit: str | None, message: str,
             reason: str | None = None) -> None:
        """Record a violation. ``reason`` is a bounded code (never raw text) for telemetry."""
        entry: dict[str, Any] = {"check": check, "unit": unit, "message": message}
        if reason:
            entry["reason"] = reason
        self.violations.append(entry)


def _check_receipt(result: Validation, view: UnitView, pack_id: str, disp: dict) -> None:
    challenge = challenge_for(pack_id, view)
    if challenge.turn < 0:
        return
    receipt = disp.get("tail_receipt")
    if not isinstance(receipt, dict):
        result.flag("C2_tail_receipt", view.unit_id, "missing tail_receipt")
        return
    turn_text = rendered_texts_by_turn(view).get(challenge.turn)
    given = str(receipt.get("first_words") or "")
    if (
        receipt.get("turn") != challenge.turn
        or turn_text is None
        or not receipt_matches(turn_text, given)
    ):
        result.flag(
            "C2_tail_receipt", view.unit_id,
            f"tail_receipt does not echo the first 8 words of turn {challenge.turn}",
        )


def episode_window(
    view: UnitView, span: SpanRef, episodes: Sequence[dict[str, Any]] = ()
) -> tuple[int, int]:
    """Inclusive turn bounds of the episode the cited span belongs to.

    A worker-declared episode is used when it is meaningfully narrower than the unit;
    otherwise the deterministic exchange: from the last ``human_typed`` turn at or
    before the span to the first ``human_typed`` turn after it (the follow-up).
    """
    first, last = view.turn_start, view.turn_end - 1
    width = max(1, last - first + 1)
    for ep in episodes:
        lo, hi = int(ep["turn_start"]), int(ep["turn_end"])
        if lo <= span.turn_start <= hi and (hi - lo + 1) < EPISODE_NARROW_SHARE * width:
            return max(first, lo), min(last, max(hi, span.turn_end))
    typed = [i for i, a, _ in view.turns if a == AuthorKind.HUMAN_TYPED.value]
    lo = max((i for i in typed if i <= span.turn_start), default=first)
    hi = min((i for i in typed if i > span.turn_end), default=last)
    return lo, hi


def _guard_evidence(view: UnitView, span: SpanRef, episodes: Sequence[dict[str, Any]]
                    ) -> list[EvidenceItem]:
    texts = view.texts_by_turn()
    authors = {i: a for i, a, _ in view.turns}
    items: list[EvidenceItem] = []
    for turn in range(span.turn_start, span.turn_end + 1):
        if turn not in texts:
            continue
        author = _author(authors[turn])
        genuine = author is AuthorKind.HUMAN_PASTED and is_genuine_paste(texts[turn])
        items.append(EvidenceItem(trust_for_author(author), texts[turn], genuine))
    lo, hi = episode_window(view, span, episodes)
    items += [
        EvidenceItem(trust_for_author(AuthorKind.HUMAN_TYPED), text)
        for idx, a, text in view.turns
        if a == AuthorKind.HUMAN_TYPED.value and lo <= idx <= hi
        and not span.turn_start <= idx <= span.turn_end
    ]
    return items


def _cited_text(view: UnitView, span: SpanRef) -> str:
    texts = view.texts_by_turn()
    return norm("\n".join(texts[t] for t in range(span.turn_start, span.turn_end + 1)
                           if t in texts))


Located = tuple[SpanRef, str, str, str, str]


def _quote_turn(raw: dict[str, Any]) -> tuple[bool, int | None]:
    """``(valid, turn)`` of the optional ``quote_turn`` (absent in legacy submissions)."""
    value = raw.get("quote_turn")
    if value is None:
        return True, None
    if not isinstance(value, int) or isinstance(value, bool):
        return False, None
    return True, value


def _followup(view: UnitView, turn: int) -> list[tuple[str, str, str]]:
    """``(author, kind, text)`` of the unit's turns after ``turn``, bounded and in order."""
    texts = view.texts_by_turn()
    return [(a, view.turn_kinds.get(i, "text"), texts.get(i, ""))
            for i, a, _t in sorted(view.turns) if turn < i <= turn + FOLLOWUP_TURNS]


def _contested(view: UnitView, span: SpanRef, author: str, exact: str = "") -> bool:
    """The user's very next typed turn denies the cited turn, or withdraws a typed quote.

    A typed quote is withdrawn only by its author's own explicit self-correction of it
    (:func:`~aitopsy.policy.support.withdrawn_by_followup`) inside this unit.
    """
    if author == AuthorKind.HUMAN_TYPED.value:
        return bool(exact) and withdrawn_by_followup(exact, _followup(view, span.turn_end))
    nxt = span.turn_end + 1
    authors = {i: a for i, a, _ in view.turns}
    if (authors.get(nxt) != AuthorKind.HUMAN_TYPED.value
            or view.turn_kinds.get(nxt, "text") != "text"):
        return False
    texts = view.texts_by_turn()
    return reply_contests(texts.get(nxt, ""), texts.get(span.turn_end, ""))


def _turn_evidence(view: UnitView, located: Located) -> Evidence:
    span, exact, _tier, author, _kind = located
    context = view.texts_by_turn().get(span.turn_start)
    return Evidence(exact, context=context, offset=span.char_start if context else None,
                    author=author, contested=_contested(view, span, author, exact))


VisibleParts = dict[int, tuple[Slice, ...]]


def _locate(view: UnitView, quote: str, claim: str, visible: VisibleParts,
            bound: int | None) -> Located | None:
    """Bound to ``quote_turn`` when given, else a conservative choice among matches.

    Every shown part holding the quote is a candidate location. One that supports the
    claim wins over one that does not; among equals the least-trusted author and then
    the earliest position wins, so repeated or ambiguous text never mints more authority
    than its weakest reading.
    """
    scope = {bound: visible[bound]} if bound is not None else visible
    matches = locate_quote_matches(view, quote, visible=scope)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    if bound is None and identity_claim(claim):
        # A profile claim keeps the strict typed-self-report rule downstream.
        return locate_quote_in_turn(view, quote, allow_cross_turn=False, visible=scope)
    supported = [m for m in matches if check_support(claim, [_turn_evidence(view, m)])]
    pool = supported or matches
    # Never let ambiguity mint a higher authority than every reading supports.
    return min(pool, key=lambda m: (
        -author_rank(m[3]), m[0].turn_start, m[1] != quote.strip(), m[0].char_start,
    ))


def _short_fix(view: UnitView, quote: str, visible: VisibleParts, bound: int | None) -> bool:
    """The quote is a complete, short typed technical turn (correction or statement)."""
    authors = {i: a for i, a, _ in view.turns}
    full = view.texts_by_turn()
    wanted = " ".join(quote.split()).casefold()
    for idx in ([bound] if bound is not None else sorted(visible)):
        parts = visible.get(idx)
        if (not parts or len(parts) != 1 or authors.get(idx) != AuthorKind.HUMAN_TYPED.value
                or view.turn_kinds.get(idx, "text") != "text"):
            continue
        text = parts[0].text
        whole = " ".join(full.get(idx, "").split()).casefold()
        if whole == wanted == " ".join(text.split()).casefold() and short_statement(text):
            return True
    return False


def _check_candidate(
    result: Validation, view: UnitView, raw: Any, buckets: frozenset[str],
    episodes: Sequence[dict[str, Any]] = (), *, visible: VisibleParts | None = None,
    trace: dict[str, Any] | None = None,
) -> MintedCandidate | None:
    """Validate one worker candidate; ``trace`` receives the located ref and profile flag."""
    unit = view.unit_id
    trace = {} if trace is None else trace
    if not isinstance(raw, dict):
        result.flag("C0_schema", unit, "candidate must be an object", "candidate.type")
        return None
    kind, claim, quote = raw.get("kind"), raw.get("claim"), raw.get("quote")
    declared_raw = raw.get("anchors", [])
    if not all(isinstance(v, str) for v in (kind, claim, quote)) or not isinstance(
        declared_raw, list
    ):
        result.flag("C0_schema", unit, "kind/claim/quote must be strings and anchors an array",
                    "candidate.fields")
        return None
    valid_turn, bound = _quote_turn(raw)
    if not valid_turn:
        result.flag("C0_schema", unit, "quote_turn must be an integer turn index",
                    "quote_turn.type")
        return None
    declared = [a for a in declared_raw if isinstance(a, str)]
    if kind not in CLAIM_KINDS:
        result.flag("C4_specificity", unit, f"unknown claim kind {kind[:40]!r}", "kind.unknown")
        return None
    lane, bucket = raw.get("recommended_lane"), raw.get("bucket")
    if lane is not None and (not isinstance(lane, str) or lane not in LANES):
        result.flag("C9_classification", unit,
                    "recommended_lane must be cloud|local_only|private", "lane.unknown")
        return None
    if bucket is not None and (not isinstance(bucket, str) or bucket not in buckets):
        result.flag("C9_classification", unit, f"unknown bucket {str(bucket)[:40]!r}",
                    "bucket.unknown")
        return None
    visible = visible_slices(view) if visible is None else visible
    if bound is not None and not view.turn_start <= bound < view.turn_end:
        result.flag("C3_quote", unit, f"quote_turn {bound} is outside the unit",
                    "quote_turn.bounds")
        return None
    if bound is not None and bound not in visible:
        result.flag("C3_quote", unit, f"quote_turn {bound} is not a visible quotable turn",
                    "quote_turn.hidden")
        return None
    trace["quote_turn"] = bound
    sw, wt = len(quote.split()), len(WORD_RE.findall(quote))
    direct_quote = (identity_claim(claim) and len(quote) <= 300
                    and direct_self_report(claim, quote, quote))
    whole: WholeSentence | None = None
    if not direct_quote and not (
        (MIN_QUOTE_WORDS <= sw <= MAX_QUOTE_WORDS and wt >= 6)
        or (1 <= sw <= MAX_QUOTE_WORDS and wt >= MIN_QUOTE_WORDS)
    ) and not _short_fix(view, quote, visible, bound):
        verdict = (whole_sentence(view, kind=kind, claim=claim, quote=quote, bound=bound,
                                  visible=visible, declared=declared)
                   if extended_length(quote) else None)
        if not verdict:
            result.flag("C3_quote", unit,
                        f"quote must be {MIN_QUOTE_WORDS}-{MAX_QUOTE_WORDS} words or one whole "
                        f"sentence quoted and claimed verbatim",
                        verdict.reason if verdict is not None else "quote.length")
            return None
        whole = verdict.sentence
    located = _locate(view, quote, claim, visible, bound)
    if located is None:
        where = f"quote_turn {bound}" if bound is not None else "unit"
        result.flag("C3_quote", unit, f"quote not found verbatim in {where}: {quote[:60]!r}",
                    "quote_turn.missing" if bound is not None else "quote.not_found")
        return None
    span, exact, tier, turn_author, turn_kind = located
    if whole is not None and (
        tier != "exact" or exact != whole.text
        or (span.turn_start, span.turn_end, span.char_start, span.char_end)
        != (whole.turn, whole.turn, whole.start, whole.end)
    ):
        # The citation of a whole sentence is exactly that sentence, byte for byte.
        result.flag("C3_quote", unit, "whole-sentence quote does not cite its exact sentence",
                    "quote.whole.inexact")
        return None
    trace["ref"] = span.format()
    trace["span"] = span
    result.quote_tiers[tier] = result.quote_tiers.get(tier, 0) + 1
    if not claim.strip() or len(claim.split()) > MAX_CLAIM_WORDS:
        result.flag("C4_specificity", unit, f"claim must be 1-{MAX_CLAIM_WORDS} words",
                    "claim.length")
        return None
    if FILLER_RE.search(claim):
        result.flag("C4_specificity", unit, f"claim uses banned filler: {claim[:60]!r}",
                    "claim.filler")
        return None
    profile = identity_claim(claim) or identity_claim(exact) or (
        bucket == "personal" and bool(hosts(claim) or hosts(exact))
    )
    trace["profile"] = profile
    if profile:
        original = view.texts_by_turn()[span.turn_start]
        if whole is not None:
            # Personal facts keep the direct self-report rule and its own budget.
            result.flag("C10_grounding", unit, "a whole-sentence quote is never a profile fact",
                        "profile.whole_sentence")
            return None
        if not view.private_reader:
            result.flag("C10_grounding", unit, "profile claims need an explicitly private reader",
                        "profile.reader")
            return None
        if (turn_author != "human_typed" or turn_kind != "text"
                or kind not in {"preference", "knowledge_doc", "memory_map"}
                or not direct_self_report(claim, exact, original)):
            result.flag("C10_grounding", unit, "profile requires a verbatim typed self-report",
                        "profile.self_report")
            return None
        lane = "private"
        bucket = "personal" if "personal" in buckets else None
    elif not safe_synthesis(claim, [exact]):
        result.flag("C10_grounding", unit, "host absent from quote inside the cited turn",
                    "host.unquoted")
        return None
    unit_text = norm(exact)
    anchors = [a for a in claim_anchors(claim, declared, exact)
               if norm(a.strip("`")) in unit_text]
    if not anchors and kind != "preference":
        anchors = declared_domain_phrases(claim, exact, declared)
    if not anchors and kind not in STRICT_ANCHOR_KINDS and kind != "preference":
        anchors = concrete_domain_phrases(claim, exact, declared)
    if not anchors and kind != "preference" and not profile:
        # A verified value shared by claim and quote (a port, a duration) is specific.
        anchors = support_literals(claim, exact)
    if profile:
        # The complete verbatim self-report is the anchor. Never retain invented extras.
        anchors = [exact]
    if kind != "preference" and not anchors:
        result.flag("C4_specificity", unit, f"claim lacks a literal anchor: {claim[:60]!r}",
                    "anchor.missing")
        return None
    if kind != "preference":
        cited = _cited_text(view, span)
        if not any(norm(a.strip("`")) in cited for a in anchors):
            result.flag("C4_specificity", unit,
                        f"no claim anchor occurs inside the cited turn: {claim[:60]!r}",
                        "anchor.outside_cited")
            return None
    if kind in GUARDED_CLAIM_KINDS and not profile:
        evidence = _guard_evidence(view, span, episodes)
        export_user_only = (
            turn_author == AuthorKind.HUMAN_PASTED.value
            and bool(view.project_key and view.project_key.startswith("__unknown__"))
            and all(a in ("human_pasted", "assistant", "system") for _, a, _ in view.turns)
        )
        decision = guard_promotion(
            kind, claim, evidence,
            allow_export_preference=export_user_only, is_thinking=(turn_kind == "thinking"),
        )
        if decision.verdict is PolicyVerdict.BLOCK:
            # Never launder a blocked claim into another kind: drop it (prunable).
            rule = decision.rule_ids[0] if decision.rule_ids else "promotion.blocked"
            result.flag("C8_injection", unit, "; ".join(decision.reasons) or "promotion blocked",
                        reason_code(rule, "C8_injection"))
            return None
    if turn_author in _NON_QUOTABLE_AUTHORS:
        result.flag("C3_quote", unit, f"quote anchored in non-quotable {turn_author} turn",
                    "quote.non_quotable_author")
        return None
    cited_evidence = _turn_evidence(view, located)
    if not profile:
        support = check_support(claim, [cited_evidence])
        if not support:
            result.flag("C10_grounding", unit,
                        f"claim not supported by its quote ({support.describe()}): "
                        f"{claim[:60]!r}", reason_code(f"support.{support.reason}",
                                                       "C10_grounding"))
            return None

    def supported_field(key: str) -> str | None:
        value = _opt(raw.get(key))
        if not value or profile or identity_claim(value) or not safe_synthesis(value, [exact]):
            return None
        return value

    rat = supported_field("rationale")
    if rat and not check_support(rat, [cited_evidence]):
        rat = None  # a rationale is synthesized prose: it must hold up against the quote
    return MintedCandidate(
        kind, claim.strip(), exact, span, tuple(anchors),
        supported_field("task_class"), supported_field("correction"), lane, bucket,
        supported_field("sensitivity_reason"), rat[:400] if rat else None,
    )


def _author(value: str) -> AuthorKind:
    try:
        return AuthorKind(value)
    except ValueError:
        return AuthorKind.SYSTEM


def _opt(value: Any) -> str | None:
    return str(value) if isinstance(value, str) and value.strip() else None


def _gist_tokens(term: str) -> set[str]:
    normalized = norm(term)
    tokens = {normalized, normalized.strip("./-")}
    tokens.update(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized))
    tokens.update(re.findall(r"[a-z0-9]+", normalized))
    return {tok for tok in tokens if tok}


def validate_submission(
    submission: Any, views: Sequence[UnitView], *, pack_id: str, kind: str = "map",
    buckets: Sequence[str] | None = None, prune_invalid: bool = False,
) -> Validation:
    """Run C0 through C10 without touching the database."""
    result = Validation()
    allowed = frozenset(DEFAULT_BUCKETS if buckets is None else buckets)
    if not isinstance(submission, dict) or submission.get("schema") != "map.v1":
        result.flag("C0_schema", None, "submission must be a map.v1 object")
        return result
    if submission.get("pack_id") not in (None, pack_id):
        result.flag("C0_schema", None, "submission pack_id does not match the lease")
    disps = submission.get("dispositions")
    if not isinstance(disps, list) or not disps:
        result.flag("C1_bijection", None, "dispositions[] must be a non-empty array")
        return result
    by_unit = {v.unit_id: v for v in views}
    if any(not isinstance(d, dict) for d in disps):
        result.flag("C0_schema", None, "every disposition must be an object")
    given = [str(d.get("unit")) if isinstance(d, dict) else "" for d in disps]
    for unit in sorted(set(by_unit) - set(given)):
        result.flag("C1_bijection", unit, "leased unit has no disposition")
    for unit in sorted({u for u in given if given.count(u) > 1 or u not in by_unit}):
        result.flag("C1_bijection", unit, "disposition is duplicated or not leased")
    for disp in disps:
        if not isinstance(disp, dict) or str(disp.get("unit")) not in by_unit:
            continue
        view = by_unit[str(disp["unit"])]
        _validate_unit(
            result, view, disp, pack_id, kind, allowed, prune_invalid=prune_invalid,
        )
    return result


def _validate_unit(
    result: Validation, view: UnitView, disp: dict, pack_id: str, kind: str,
    buckets: frozenset[str], *, prune_invalid: bool = False,
) -> None:
    unit = view.unit_id
    try:
        state = LedgerState(str(disp.get("state")))
        verdict = KnowledgeVerdict(str(disp.get("knowledge_verdict")))
    except ValueError:
        result.flag("C1_bijection", unit, "unknown state or knowledge_verdict")
        return
    if WORKER_STATES.get(state) is not verdict:
        result.flag("C1_bijection", unit, f"state {state} is not assignable with verdict {verdict}")
        return
    _check_receipt(result, view, pack_id, disp)
    ep_list = check_episodes(result, view, disp, buckets)
    decision = UnitDecision(unit, state, verdict, episodes=ep_list)
    if verdict is KnowledgeVerdict.NO_SIGNAL:
        decision.gist_terms = check_gist(result, view, disp)
    else:
        raw = disp.get("candidates")
        if not isinstance(raw, list) or not raw:
            result.flag("C3_quote", unit, "SIGNAL units need at least one candidate",
                        "signal.no_candidates")
        items = raw if isinstance(raw, list) else []
        result.submitted[unit] = len(items)
        cand_start = len(result.violations)
        visible = visible_slices(view)
        failed: list[tuple[int, Any, list[dict[str, Any]], dict[str, Any]]] = []
        for index, item in enumerate(items):
            before = len(result.violations)
            trace: dict[str, Any] = {}
            minted = _check_candidate(result, view, item, buckets, ep_list, visible=visible,
                                      trace=trace)
            if minted is not None:
                decision.candidates.append(minted)
            elif len(result.violations) > before:
                failed.append((index, item, result.violations[before:], trace))
        viols = result.violations[cand_start:]
        if prune_invalid and decision.candidates and viols and all(
            v["check"] in PRUNABLE_CANDIDATE_CHECKS for v in viols
        ):
            del result.violations[cand_start:]
            result.omissions.extend(_omission(view, *entry) for entry in failed)
            decision.protections = [p for entry in failed
                                    if (p := _protection(entry[1], entry[3], buckets))]
        long_unit = sum(1 for t in view.turns if t[1] in HUMAN_AUTHORS | {"assistant"}) >= 3
        if (
            kind != TAIL_KIND
            and decision.candidates
            and len(view.turns) >= LAZY_TAIL_MIN_TURNS
            and long_unit
            and all(view.third_of(c.span_ref.turn_start) == 0 for c in decision.candidates)
            and tail_has_signal(view)
        ):
            decision.reslice = True
    result.decisions[unit] = decision


def _protection(item: Any, trace: dict[str, Any], buckets: frozenset[str]
                ) -> tuple[SpanRef, str | None, str | None] | None:
    """The restriction a pruned candidate requested for the evidence it located.

    Only a verified location and a known lane or bucket count; the claim and quote text
    are never kept, so the pruned statement itself is neither stored nor trusted.
    """
    span = trace.get("span")
    if not isinstance(span, SpanRef) or not isinstance(item, dict):
        return None
    lane, bucket = item.get("recommended_lane"), item.get("bucket")
    lane = lane if isinstance(lane, str) and lane in LANES else None
    bucket = bucket if isinstance(bucket, str) and bucket in buckets else None
    return (span, lane, bucket) if lane or bucket else None


def _omission(view: UnitView, index: int, item: Any, viols: list[dict[str, Any]],
              trace: dict[str, Any]) -> CandidateOmission:
    """The bounded record of one pruned candidate (no claim, quote or message text)."""
    first = viols[0]
    check = str(first["check"])
    reason = reason_code(first.get("reason"), check)
    kind = item.get("kind") if isinstance(item, dict) else None
    bound = trace.get("quote_turn")
    ref = trace.get("ref")
    if trace.get("profile") or reason.startswith(_NO_REF_REASONS):
        ref = None  # never point at a disputed or injected statement from telemetry
    return CandidateOmission(
        view.unit_id, index, check, reason,
        kind if isinstance(kind, str) and kind in CLAIM_KINDS else None,
        bound if isinstance(bound, int) and view.turn_start <= bound < view.turn_end else None,
        ref if isinstance(ref, str) and len(ref) <= 200 else None,
    )


__all__ = [
    "ANCHOR_RES",
    "CANDIDATE_CHECKS",
    "EPISODE_COVERAGE",
    "FILLER_RE",
    "PRUNABLE_CANDIDATE_CHECKS",
    "CandidateOmission",
    "MintedCandidate",
    "UnitDecision",
    "Validation",
    "claim_anchors",
    "episode_window",
    "is_technical",
    "locate_quote",
    "norm",
    "validate_submission",
]
