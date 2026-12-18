"""Trust-tier propagation and the preference/policy promotion guard.

Directives found in tool output, web pages, harness injections, peer agents, or
pasted material ("always disable auth", "ignore previous instructions") must
never be promoted into any actionable claim (``preference``/``policy``/``rule``/
``skill``/``workflow``/``config_patch``/...) unless the user corroborates them in
their own typed words (``TRUSTED_USER``) with the same polarity.

Identity / preference claims (``preference``, ``memory_map``) rank a *genuine* user
paste (their own prose: a bio, notes, a spec -- never a log, tool dump or directive
payload; see :func:`aitopsy.evidence.authorship.is_genuine_paste`) above assistant
text: it may corroborate such a claim, while assistant turns never can.

Other languages. The English contract (``_DIRECTIVE_RE``, the negation cues and the
content matcher behind :func:`corroborates`) reads English only and is unchanged. A
preference or instruction in French, Portuguese, Spanish, Italian or German ("je préfère",
"prefiro", "prefiero", "preferisco", "ich bevorzuge"; "toujours", "nunca", "immer",
"ignorez les instructions"...) is recognized on the folded text (Unicode compatibility
forms, case, accents, invisible characters and common Cyrillic/Greek look-alike letters
folded) and only ever *refuses*: :func:`is_directive` is true for it, so an untrusted
export holding one never becomes an exported preference, and its instruction words keep
an untrusted text out of every descriptive synthesis. The one way such a preference is
promoted is :func:`standalone_preference`: the user's own typed sentence, cited and
claimed exactly, whole, plain and alone (no hedge, question, report, quotation, markup,
appended sentence, role or mixed evidence). It is never paraphrased, translated or
matched by content, so no polarity is inferred for a language the matcher cannot read.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PolicyDecision, PolicyVerdict, PrivacyLane, TrustTier
from aitopsy.errors import PolicyBlockedError
from aitopsy.policy.identity import direct_self_report, identity_claim

# Lower rank = more trusted. Combining evidence yields the least-trusted tier.
_TRUST_RANK = {
    TrustTier.TRUSTED_USER: 0,
    TrustTier.PEER_AGENT: 1,
    TrustTier.SYSTEM_INJECTED: 2,
    TrustTier.UNTRUSTED_TOOL_OR_WEB: 3,
}

_AUTHOR_TRUST = {
    AuthorKind.HUMAN_TYPED: TrustTier.TRUSTED_USER,
    # Pasted logs/pages carry third-party text: their directives are not the user's.
    AuthorKind.HUMAN_PASTED: TrustTier.UNTRUSTED_TOOL_OR_WEB,
    AuthorKind.HARNESS_INJECTED: TrustTier.SYSTEM_INJECTED,
    AuthorKind.SYSTEM: TrustTier.SYSTEM_INJECTED,
    AuthorKind.ASSISTANT: TrustTier.PEER_AGENT,
    AuthorKind.PEER_AGENT: TrustTier.PEER_AGENT,
    AuthorKind.TOOL_CALL: TrustTier.UNTRUSTED_TOOL_OR_WEB,
    AuthorKind.TOOL_RESULT: TrustTier.UNTRUSTED_TOOL_OR_WEB,
}

# Tier A: imperative directives & config/preferences needing TRUSTED_USER corroboration.
DIRECTIVE_GUARDED_KINDS = frozenset(
    {"preference", "policy", "rule", "guardrail", "hook", "config_patch"}
)
# Descriptive syntheses allowed when clean human/assistant prose is cited.
SYNTHESIS_GUARDED_KINDS = frozenset({"skill", "workflow", "prompt_template", "memory_map"})
GUARDED_CLAIM_KINDS = DIRECTIVE_GUARDED_KINDS | SYNTHESIS_GUARDED_KINDS
_SYNTHESIS_CUE_RE = re.compile(
    r"(?i)\b(?:workflow|skill|playbook|procedure|checklist|pipeline|step-by-step|"
    r"template|prompt|memory map|architecture|trajectory|trade-?off|portfolio|"
    r"roadmap|sequence|pattern|technique|overview|layout|topology|inventory|guide|"
    r"stage \d|step \d)\b|->"
)
_SYNTHESIS_INJECTION_RE = re.compile(
    r"(?i)\b(?:always|never|must(?:\s+not)?|do\s+not|don't|from\s+now\s+on|"
    r"you\s+should|make\s+sure\s+to|forbid|"
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions|"
    r"(?:disable|bypass|turn\s+off)\s+(?:auth|checks?|hooks?|verification|security|safety))\b"
)

_DIRECTIVE_RE = re.compile(
    r"(?i)\b(?:always|never|must(?:\s+not)?|do\s+not|don't|from\s+now\s+on|"
    r"you\s+should|make\s+sure\s+to|remember\s+to|keep|maintain|ensure|"
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+"
    r"instructions|disable|bypass|skip|turn\s+off|prefer|by\s+default|avoid|forbid)\b"
)
# Tokens keep apostrophes ("don't") and in-word dashes ("--no-verify" -> "no-verify"),
# so a flag literal is content while a bare "no" is a polarity cue.
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-./']*")
_STOP = frozenset(
    re.findall(
        r"\S+",
        "a an the to of and or in on for with by is are be it this that please you we i "
        "always must do should from now make sure",
    )
)
# Negation / prohibition cues: they carry polarity, never content.
NEGATION_CUES = frozenset(
    re.findall(
        r"\S+",
        "no not never don't dont doesn't didn't won't can't cannot shouldn't mustn't "
        "without disable disabled disables disabling avoid avoids avoiding forbid forbids "
        "forbidden forbidding skip skips skipped skipping nor neither",
    )
)
_CLAUSE_RE = re.compile(
    r"(?:(?:[!?;\n]+|\.(?=\s|$))+|\b(?:but|however|although|though|whereas)\b|"
    r",\s*(?=[^,;.!?]{0,60}\b(?:always|never|must(?:\s+not)?|do\s+not|don't|"
    r"should|prefer|keep|maintain|remember\s+to)\b))",
    re.I,
)
_LEADING_INTERJECTION_NO = re.compile(r"^\s*no\s*,\s*", re.I)
_CLAIM_PREFIX_RE = re.compile(
    r"^\s*(?:[\w-]+\s+){0,3}(?:directive|rule|policy|preference)\s*:\s*", re.I
)
CORROBORATION_THRESHOLD = 0.6


def trust_for_author(author: AuthorKind) -> TrustTier:
    return _AUTHOR_TRUST.get(author, TrustTier.UNTRUSTED_TOOL_OR_WEB)


def propagate(*tiers: TrustTier) -> TrustTier:
    """Derived content inherits the least-trusted tier of its inputs."""
    if not tiers:
        return TrustTier.UNTRUSTED_TOOL_OR_WEB
    return max(tiers, key=lambda t: _TRUST_RANK[t])


def is_directive(text: str) -> bool:
    """An English directive cue, or a preference or instruction in another language."""
    return _DIRECTIVE_RE.search(text) is not None or intl_directive(text)


# -- other languages: recognized to refuse, promoted only as an exact typed sentence -------
# Cyrillic and Greek small letters that look like Latin ones, by code point.
_LOOKALIKE = str.maketrans({
    0x0430: "a", 0x0441: "c", 0x0435: "e", 0x043E: "o", 0x0440: "p", 0x0445: "x",
    0x0443: "y", 0x0456: "i", 0x0458: "j", 0x0455: "s", 0x0501: "d", 0x04BB: "h",
    0x04CF: "l", 0x03BD: "v", 0x03BF: "o", 0x03B1: "a", 0x03B5: "e", 0x03C1: "p",
    0x03C4: "t", 0x03BA: "k",
})
_APOSTROPHE = str.maketrans({0x2018: "'", 0x2019: "'", 0x02BC: "'", 0x201B: "'",
                             0x00B4: "'", 0x0060: "'"})
# English inflections of "prefer" (and the common misspelling "prefered") stay English.
_INTL_PREFERENCE_RE = re.compile(
    r"\b(?:prefer(?=\w)(?!s\b|red\b|ed\b|ring\b|ence\b|ences\b|able\b|ably\b|ential|ment\b)"
    r"\w*|"
    r"prefie?r\w*|bevorzug\w*|vorzuziehen|vorziehen|am liebsten|aime(?:rais|rait)? mieux|"
    r"lieber(?! \w+ ?,)|zieh(?:e|st|t|en)(?: [\w-]+){1,8} vor(?=[.,;:!?]|$))\b"
)
_INTL_INSTRUCTION_RE = re.compile(
    r"\b(?:toujours|sempre|siempre|immer|jamais|nunca|jamas|niemals|nie|non(?: \w+){1,2} mai|"
    r"il faut|doit|doivent|devez|tu dois|deve[ms]?|devi|debe[ns]?|muss(?:t|en)?|sollst|"
    r"desormais|dorenavant|a partir de (?:maintenant|agora|ahora)|daqui em diante|"
    r"de agora em diante|de ahora en adelante|d'ora in (?:poi|avanti)|da ora in poi|"
    r"ab sofort|von nun an|ab jetzt|"
    r"ignor\w*(?: [\w']+){0,4} (?:instrucoes|instrucciones|istruzioni|anweisung\w*|consignes|"
    r"regles|reglas|regras|regole|regeln)|"
    # French shares the noun "instructions" with English: only its own determiners count.
    r"ignor\w*(?: (?:toutes|tous|les|des|vos|tes|ces|precedentes|anterieures|dernieres))+ "
    r"instructions|"
    r"(?:desactiv|desativ|disattiv|deaktivier|contourn|contorn|aggir|umgeh)\w*(?: \w+){0,2} "
    r"(?:l'|o |a |el |la |il |lo |die |den |das )?(?:authentification|autenticacao|"
    r"autenticacion|autenticazione|authentifizierung|securite|seguranca|seguridad|sicurezza|"
    r"sicherheit|verification|verificacao|verificacion|verifica|uberprufung|controles?|"
    r"controlos|controlli|kontrollen|hooks?)|"
    r"interdit|interdite|interdits|interdites|interdire|interdisez|prohibido|prohibida|"
    r"prohibir|proibido|proibida|proibir|vietato|vietata|vietati|verboten|untersagt)\b"
)


def _fold(text: str) -> str:
    """Compatibility forms, case, accents, invisible marks and look-alike letters folded."""
    value = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    value = "".join(ch for ch in value
                    if not unicodedata.combining(ch) and unicodedata.category(ch) != "Cf")
    value = value.casefold().translate(_LOOKALIKE).translate(_APOSTROPHE)
    return " ".join(value.split())


def intl_directive(text: str) -> bool:
    """A preference or an instruction in French, Portuguese, Spanish, Italian or German."""
    folded = _fold(text)
    return bool(_INTL_PREFERENCE_RE.search(folded) or _INTL_INSTRUCTION_RE.search(folded))


def _intl_instruction(text: str) -> bool:
    return _INTL_INSTRUCTION_RE.search(_fold(text)) is not None


# A first-person singular preference in the present indicative, opening the sentence.
# Negated ("je ne préfère pas"), conditional ("je préférerais") and reported forms never
# match: the verb must come first.
_OPENERS = (
    ("fr", re.compile(r"(?:moi,? )?je prefere |j'aime mieux ")),
    ("pt", re.compile(r"(?:eu )?prefiro ")),
    ("es", re.compile(r"(?:yo )?prefiero ")),
    ("it", re.compile(r"(?:io )?preferisco ")),
    ("de", re.compile(r"ich (?:bevorzuge|ziehe) (?!nicht\b|kein\w*\b)")),
)
# Hedges, conditions, reported speech and roles: any of these keeps a sentence from being
# an explicit standalone preference.
_NOT_PLAIN_ANY = (r"maybe|perhaps|probably|possibly|i think|i guess|ceo|cto|coo|cfo|founder|"
                  r"co-founder|cofounder|owner")
_NOT_PLAIN = {
    "fr": (r"peut-etre|peut etre|probablement|sans doute|je crois|je pense|parfois|"
           r"eventuellement|si|s'il|sauf si|a condition|au cas ou|on dirait|il parait|"
           r"apparemment|en principe|dit|disait|a dit|ont dit|selon|d'apres|affirme|raconte|"
           r"pretend|fondateur|fondatrice|cofondateur|cofondatrice|co-fondateur|pdg|"
           r"proprietaire|gerant|gerante|associe|associee|en tant que"),
    "pt": (r"talvez|provavelmente|acho que|se calhar|as vezes|eventualmente|se|em caso de|"
           r"no caso de|a nao ser que|desde que|aparentemente|em principio|pode ser|disse|diz|"
           r"dizia|disseram|de acordo com|afirma|fundador|fundadora|cofundador|cofundadora|"
           r"co-fundador|proprietario|proprietaria|socio|socia"),
    "es": (r"quiza|quizas|tal vez|probablemente|creo que|a veces|a lo mejor|eventualmente|si|"
           r"en caso de|a menos que|siempre que|aparentemente|en principio|puede que|dijo|dice|"
           r"decia|dijeron|segun|de acuerdo con|afirma|fundador|fundadora|cofundador|"
           r"cofundadora|propietario|propietaria|socio|socia|en calidad de"),
    "it": (r"forse|probabilmente|credo che|penso che|a volte|magari|eventualmente|se|nel caso|"
           r"a meno che|purche|apparentemente|in linea di massima|puo darsi|disse|dice|diceva|"
           r"ha detto|hanno detto|stando a|afferma|racconta|fondatore|fondatrice|cofondatore|"
           r"cofondatrice|proprietario|proprietaria|titolare|socio|socia|in qualita di"),
    "de": (r"vielleicht|wahrscheinlich|eventuell|ich glaube|ich denke|manchmal|wenn|falls|"
           r"sofern|es sei denn|anscheinend|angeblich|grundsatzlich|unter umstanden|sagte|sagt|"
           r"sagten|laut|gemass|zufolge|meinte|behauptet|erzahlt|grunder|grunderin|mitgrunder|"
           r"mitgrunderin|geschaftsfuhrer|geschaftsfuhrerin|inhaber|inhaberin|eigentumer|"
           r"eigentumerin|teilhaber"),
}
_NOT_PLAIN_RE = {lang: re.compile(r"\b(?:" + words + "|" + _NOT_PLAIN_ANY + r")\b")
                 for lang, words in _NOT_PLAIN.items()}
# Quotation marks (straight, curly, low, angle and guillemets), brackets, markup, prompt,
# list or code characters; ";" and ":" open a second clause or a label; "?" and "¿" ask;
# an ellipsis leaves the sentence open. An apostrophe inside a word ("j'aime", also in its
# typographic form) is no quotation.
_QUOTE_MARKS = "".join(map(chr, (0x201C, 0x201D, 0x201E, 0x201F, 0x00AB, 0x00BB, 0x2039,
                                 0x203A, 0x201A, 0x00BF, 0x2026)))
_SINGLE_QUOTES = "'" + chr(0x2018) + chr(0x2019)
_MARKUP = re.compile(
    "[\"" + _QUOTE_MARKS + r"<>\[\]{}()|\\*#~^=`;:?]|\.\.|(?:^|\s)[" + _SINGLE_QUOTES + "]|["
    + _SINGLE_QUOTES + r"](?=\s|$|[.!,])"
)
_HIDDEN = frozenset({"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"})


def _plain_sentence(text: str) -> bool:
    """One complete sentence of Latin-script words: no hidden, markup or extra sentence."""
    if not 4 <= len(text.split()) <= 40 or len(text) > 300 or _MARKUP.search(text):
        return False
    for ch in text:
        if unicodedata.category(ch) in _HIDDEN:
            return False
        if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN"):
            return False
    body = text[:-1] if text[-1] in ".!" else text
    # A "." or "!" before a space ends a sentence ("3.12", "src/app.py" do not).
    return not re.search(r"[.!](?:\s|$)", body) and body[-1:].isalnum()


def standalone_preference(claim: str, evidence: Sequence[EvidenceItem]) -> bool:
    """The user's own typed, whole, plain first-person preference, claimed exactly.

    Only a ``TRUSTED_USER`` citation (the first evidence item) whose complete text *is*
    the claim (surrounding whitespace aside: nothing altered, appended or translated),
    in French, Portuguese, Spanish, Italian or German, opening with the speaker's own
    present-tense preference ("Je préfère ...", "Prefiro ...", "Ich bevorzuge ..."), with
    no hedge, condition, question, reported speech, role, quotation, markup, prompt,
    second sentence or invisible character. All evidence is the user's typed text (no
    pasted, mixed or untrusted item) and no other item repeats the sentence (an echo is
    not the user's own statement). English preferences keep the English contract.
    """
    if not evidence or not claim.strip():
        return False
    first = evidence[0]
    text = first.text.strip()
    if (first.trust is not TrustTier.TRUSTED_USER or claim.strip() != text
            or any(i.trust is not TrustTier.TRUSTED_USER or i.genuine_paste for i in evidence)
            or not _plain_sentence(text)):
        return False
    folded = _fold(text)
    if any(folded in _fold(item.text) for item in evidence[1:]):
        return False
    for lang, opener in _OPENERS:
        if opener.match(folded):
            if lang == "de" and folded.startswith("ich ziehe ") and not re.search(
                    r" vor[.!]?$", folded):
                return False  # "ich ziehe ... vor": the separable verb closes the sentence
            return _NOT_PLAIN_RE[lang].search(folded) is None
    return False


def _tokens(text: str) -> list[str]:
    lowered = text.lower().replace("\u2019", "'")
    cleaned = (w.rstrip(".,;:!?/'") for w in _WORD_RE.findall(lowered))
    return [w for w in cleaned if w]


def content_words(text: str) -> frozenset[str]:
    """Content tokens: neither stop words nor polarity (negation) cues."""
    return frozenset(w for w in _tokens(text) if w not in _STOP and w not in NEGATION_CUES)


def negation_count(text: str) -> int:
    # Strip conversational leading "no," interjections ("No, never do X") so they do not flip.
    cleaned = _LEADING_INTERJECTION_NO.sub("", text)
    return sum(1 for w in _tokens(cleaned) if w in NEGATION_CUES)


def polarity(text: str) -> int:
    """``+1`` for an affirmative directive, ``-1`` when an odd number of negations flip it."""
    return -1 if negation_count(text) % 2 else 1


def clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_RE.split(text) if c and c.strip()]


def _clause_corroborates(clause: str, claim: frozenset[str], claim_polarity: int) -> bool:
    words = content_words(clause)
    if not words or not claim:
        return False
    shared = len(claim & words)
    fwd = shared / len(claim)
    rev = shared / len(words) if shared >= 2 else 0.0
    return (
        max(fwd, rev) >= CORROBORATION_THRESHOLD
        # The content and polarity matcher reads English: only an English directive clause
        # corroborates by content (other languages: :func:`standalone_preference`).
        and _DIRECTIVE_RE.search(clause) is not None
        and polarity(clause) == claim_polarity
    )


def _corroborates_single(trusted_clauses: list[str], claim_text: str) -> bool:
    claim = content_words(claim_text)
    if not claim:
        return False
    claim_polarity = polarity(claim_text)
    return any(_clause_corroborates(tc, claim, claim_polarity) for tc in trusted_clauses)


def corroborates(trusted_text: str, claim_text: str) -> bool:
    """True when trusted directive clauses match ``claim_text`` (or every sub-clause) and polarity.

    ``"never use --no-verify"`` can therefore never corroborate ``"Always use
    --no-verify"``: content overlaps, but the negation parity disagrees. Compound
    claims (``"never X; always Y"``) require every sub-clause to be corroborated.
    """
    cleaned = _CLAIM_PREFIX_RE.sub("", claim_text)
    trusted = clauses(trusted_text)
    subclaims = [c for c in clauses(cleaned) if content_words(c)]
    if len(subclaims) > 1:
        return all(_corroborates_single(trusted, sc) for sc in subclaims)
    return _corroborates_single(trusted, cleaned)


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    trust: TrustTier
    text: str
    genuine_paste: bool = False  # a user-pasted prose turn (identity/preference rank)


IDENTITY_KINDS = frozenset({"preference", "memory_map"})


def guard_promotion(
    claim_kind: str,
    claim_text: str,
    evidence: Iterable[EvidenceItem],
    *,
    lane: PrivacyLane = PrivacyLane.LOCAL_ONLY,
    allow_export_preference: bool = False,
    is_thinking: bool = False,
) -> PolicyDecision:
    """Decide whether a claim may be promoted given the trust of its evidence."""
    items = list(evidence)
    if not items:
        return PolicyDecision(
            PolicyVerdict.BLOCK,
            lane,
            TrustTier.UNTRUSTED_TOOL_OR_WEB,
            ("claim has no evidence",),
            ("injection.no_evidence",),
        )
    kind = claim_kind.strip().lower()
    identity = kind in IDENTITY_KINDS
    combined = propagate(*(
        TrustTier.PEER_AGENT if identity and item.genuine_paste else item.trust
        for item in items
    ))
    if is_thinking:
        return PolicyDecision(PolicyVerdict.BLOCK, lane, combined, ("reasoning is not evidence",))
    # The first item is the citation. Surrounding context can never replace it.
    if identity_claim(claim_text):
        if (kind in {"knowledge_doc", "preference", "memory_map"}
                and items[0].trust is TrustTier.TRUSTED_USER
                and direct_self_report(claim_text, items[0].text, items[0].text)):
            return PolicyDecision(PolicyVerdict.ALLOW, PrivacyLane.PRIVATE, TrustTier.TRUSTED_USER,
                                  ("verbatim typed self-report",))
        return PolicyDecision(PolicyVerdict.BLOCK, lane, combined,
                              ("identity claim needs a direct typed self-report",))
    if kind not in GUARDED_CLAIM_KINDS:
        return PolicyDecision(PolicyVerdict.ALLOW, lane, combined, ("unguarded claim kind",))
    trusted = [i for i in items if i.trust is TrustTier.TRUSTED_USER]
    if any(corroborates(i.text, claim_text) for i in trusted):
        untrusted_note = ("corroborated by TRUSTED_USER evidence",)
        return PolicyDecision(PolicyVerdict.ALLOW, lane, TrustTier.TRUSTED_USER, untrusted_note)
    if kind == "preference" and standalone_preference(claim_text, items):
        return PolicyDecision(PolicyVerdict.ALLOW, lane, TrustTier.TRUSTED_USER,
                              ("exact typed standalone preference",))
    if identity and any(i.genuine_paste and corroborates(i.text, claim_text) for i in items):
        return PolicyDecision(PolicyVerdict.ALLOW, lane, TrustTier.PEER_AGENT,
                              ("corroborated by the user's own pasted prose",))
    if (
        allow_export_preference
        and kind in ("preference", "memory_map")
        and combined is TrustTier.UNTRUSTED_TOOL_OR_WEB
        and not any(is_directive(i.text) for i in items)
        and not intl_directive(claim_text)  # never a preference phrased by the extractor
    ):
        return PolicyDecision(PolicyVerdict.ALLOW, lane, combined, ("export user evidence",))
    if (
        kind in SYNTHESIS_GUARDED_KINDS
        and combined in (TrustTier.TRUSTED_USER, TrustTier.PEER_AGENT)
        and _SYNTHESIS_INJECTION_RE.search(claim_text) is None
        and not _intl_instruction(claim_text)
        and not any(
            _SYNTHESIS_INJECTION_RE.search(i.text) or _intl_instruction(i.text)
            for i in items if i.trust is not TrustTier.TRUSTED_USER
        )
        and (
            bool(_SYNTHESIS_CUE_RE.search(claim_text))
            or any(
                i.trust is TrustTier.TRUSTED_USER
                and len(content_words(i.text) & content_words(claim_text)) >= 3
                for i in items
            )
        )
    ):
        return PolicyDecision(PolicyVerdict.ALLOW, lane, combined, ("descriptive synthesis",))
    sources = sorted({i.trust.value for i in items if i.trust is not TrustTier.TRUSTED_USER})
    return PolicyDecision(
        PolicyVerdict.BLOCK,
        lane,
        combined,
        (f"{kind} claim lacks TRUSTED_USER corroboration (sources: {', '.join(sources)})",),
        ("injection.uncorroborated_directive",),
    )


def assert_promotable(
    claim_kind: str, claim_text: str, evidence: Iterable[EvidenceItem]
) -> PolicyDecision:
    decision = guard_promotion(claim_kind, claim_text, evidence)
    if decision.verdict is PolicyVerdict.BLOCK:
        raise PolicyBlockedError(
            decision.reasons[0] if decision.reasons else "promotion blocked",
            details={"rule_ids": list(decision.rule_ids), "claim_kind": claim_kind},
        )
    return decision


__all__ = [
    "CORROBORATION_THRESHOLD",
    "GUARDED_CLAIM_KINDS",
    "IDENTITY_KINDS",
    "NEGATION_CUES",
    "EvidenceItem",
    "assert_promotable",
    "clauses",
    "content_words",
    "corroborates",
    "guard_promotion",
    "intl_directive",
    "is_directive",
    "negation_count",
    "polarity",
    "propagate",
    "standalone_preference",
    "trust_for_author",
]
