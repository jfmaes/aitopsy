"""Short source observations inside one visible turn (pure rules of ``aitopsy review-signals``).

A turn is cut into *units*: one sentence or one list line of its exact text, never a
paraphrase and never a partial clause. Each unit keeps its exact ``[start, end)`` offsets
in the turn, so a ``SpanRef`` over it reopens exactly these characters (a negation or a
condition of the same sentence is always inside the excerpt).

:func:`read` (and its older form :func:`units`) finds the candidates outside every range
:func:`aitopsy.utilization.signal_mask.mask` hides -- fenced, indented and unclear code,
HTML comments and tag blocks -- in ordinary text and in a turn that mixes prose with
code alike; :func:`judge` decides what one candidate is:

* **skipped** -- not an observation at all: too short or too long, a heading, a quoted or
  table line, code (fenced, indented, unclear, or a sentence that reads as a line of source
  code), harness markup and tags, a role label written as if another party spoke
  (``Assistant: ...``), a raw tool call, command line, shell prompt or bare argument list,
  a vague filler or an opener (``Let me check``), a bare unverified status
  (``All tests pass.``), or an assistant's claim about the user (``You prefer ...``);
* **withheld** -- possibly an observation, never shown: a personal statement, a secret,
  credential, private host or personal data (including the ingest placeholders such as
  ``${API_KEY}``), an un-negated unsafe operation, or a restricted (confidential) term;
* otherwise **eligible**, with one category from observable wording cues
  (:data:`CATEGORIES`) and a fixed ``cue`` code naming the rule that matched.

Categories are heuristics over visible words, not typed intent. A reported failure or
success is what someone wrote, never a confirmed outcome. English cues are the most
complete; French, German, Spanish, Portuguese, Italian and Dutch have the common phrasings;
any other language is still examined and lands in ``other`` when it is substantive.
Every rule is a fixed, deterministic check; a rule that cannot evaluate a text fails
closed (the unit is withheld).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aitopsy.evidence.authorship import text_signal
from aitopsy.mcp.guard import personal_turn
from aitopsy.policy import support_lex as lex
from aitopsy.policy.pii import PII_RULES, detect_pii, sanitize
from aitopsy.utilization.eligibility import machine_boilerplate, personal_text
from aitopsy.utilization.repeat_text import _command as command_line
from aitopsy.utilization.repeat_text import _unsafe as unsafe_operation
from aitopsy.utilization.signal_mask import MAX_TAGS, PLACEHOLDERS, Mask, lines, mask

CATEGORIES = (
    "correction", "decision", "constraint", "preference", "workflow", "explanation",
    "reported_failure", "reported_success", "question", "technical_context", "other",
)
REPORTED = frozenset({"reported_failure", "reported_success"})
SKIPS = ("short", "oversized", "layout", "markup", "code", "impersonation", "tool_call",
         "command", "filler", "status", "attribution")
WITHHOLDS = ("personal", "secret", "unsafe", "restricted")
MIN_CHARS = 12
MIN_WORDS = 3
MAX_CHARS = 400  # longest unit examined (a longer sentence is counted, never cut)
SUBSTANTIVE_WORDS = 6  # a unit without any cue or literal needs this many words
STATUS_WORDS = 8  # a bare success/failure line shorter than this is an unverified status
HUMAN = frozenset({"human_typed", "human_pasted"})

# Placeholders the ingest parameterizer substitutes for secrets, hosts and personal data.
_PLACEHOLDERS = tuple(sorted(PLACEHOLDERS))
_PLACEHOLDER_RE = re.compile("|".join(re.escape(p) for p in _PLACEHOLDERS))
_PII_PLACEHOLDER_RE = re.compile(
    "|".join(re.escape(p) for p in sorted({rule.placeholder for rule in PII_RULES})))


@dataclass(frozen=True, slots=True)
class Unit:
    """``[start, end)`` of one candidate sentence or line inside the turn text."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Verdict:
    """``category`` (with its ``cue``) when eligible; else exactly one ``skip``/``withhold``."""

    category: str | None = None
    cue: str | None = None
    skip: str | None = None
    withhold: str | None = None


# -- cutting a turn into units -----------------------------------------------------------
_CLOSERS = "\"'\u201d\u2019\u00bb)]"  # quotes and brackets that may close a sentence
_BREAK_RE = re.compile(
    r"(?<=[.!?\u2026])[\"'\u201d\u2019\u00bb)\]]*[ \t]+(?=\S)"  # a Latin sentence end
    r"|(?<=[\u3002\uff01\uff1f])"  # a full-width (CJK) sentence end, no space needed
)
_ABBREVIATIONS = frozenset({
    "e.g", "i.e", "etc", "vs", "cf", "approx", "incl", "mr", "mrs", "ms", "dr", "st", "no",
    "nr", "fig", "eq", "z.b", "d.h", "u.a", "bzw", "ca", "p.ex", "ex", "resp",
})
_LIST_NUMBER_RE = re.compile(r"[ \t]*\d{1,3}\.")
_BULLET_RE = re.compile(r"(?:[-*+\u2022\u00b7\u2013]|\d{1,3}[.)]|[a-z][.)]|\[[ xX]\])[ \t]+")
_HEADING_RE = re.compile(
    r"[ \t]*(?:#{1,6}[ \t]|={3,}|-{3,}[ \t]*\r?$|\*{3,}[ \t]*\r?$|_{3,}[ \t]*\r?$)")
_QUOTE_RE = re.compile(r"[ \t]*>")
_TABLE_RE = re.compile(r"[ \t]*\|.*\|[ \t]*\r?$")
_CODE_COMMENT_RE = re.compile(r"[ \t]*(?://|/\*|\*/|--[ \t]|;;)")
_LAYOUT = (_HEADING_RE, _QUOTE_RE, _TABLE_RE, _CODE_COMMENT_RE)


def _abbreviation(text: str, floor: int, stop: int) -> bool:
    """The period before ``stop`` ends an abbreviation or an initial, not a sentence.

    Only the last seven characters are read: no abbreviation is longer than six, so a
    longer final word is never one (constant time per sentence break).
    """
    end = stop
    while end > floor and text[end - 1] in _CLOSERS:
        end -= 1
    if end <= floor or text[end - 1] != ".":
        return False
    window = text[max(floor, end - 8):end - 1].split()
    token = window[-1].lstrip("(\"'[") if window else ""
    return token.casefold() in _ABBREVIATIONS or (len(token) == 1 and token.isupper())


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Sentence bounds inside one line segment (abbreviations and initials kept whole)."""
    out, pos = [], start
    for match in _BREAK_RE.finditer(text, start, end):
        stop = match.start()
        if _abbreviation(text, pos, stop) or (
                pos == start and _LIST_NUMBER_RE.fullmatch(text, pos, stop)):
            continue
        out.append((pos, stop))
        pos = match.end()
    out.append((pos, end))
    return out


@dataclass(frozen=True, slots=True)
class Reading:
    """The candidate units of one text, the lines it skipped, and where its code sits.

    ``skipped`` counts whole lines: ``layout`` (headings, quotes, tables, code comments),
    ``markup`` (comments and tag blocks) and ``code`` (fenced, indented or unclear code).
    ``outside`` is ``True`` when some non-blank text lies outside every masked range (a
    turn of code alone has none); ``mask`` is the masking that was applied.
    """

    units: tuple[Unit, ...]
    skipped: Mapping[str, int]
    outside: bool
    mask: Mask


_VISIBLE = re.compile(r"\S")


def read(text: str) -> Reading:
    """Candidate units of ``text`` outside its code and markup, in reading order.

    One pass over the lines with one cursor over the masked ranges (a range is visited
    once per line it touches): the cost is linear in the text, however many ranges.
    """
    skipped = {"layout": 0, "markup": 0, "code": 0}
    masking = mask(text)
    if masking.flooded:
        skipped["markup"] += 1
        return Reading((), skipped, False, masking)
    ranges, code = masking.ranges, masking.code
    found: list[Unit] = []
    outside = False
    at = code_at = 0
    for line_start, line_end in lines(text):
        while at < len(ranges) and ranges[at][1] <= line_start:
            at += 1
        pieces: list[tuple[int, int]] = []
        cursor, k = line_start, at
        while k < len(ranges) and ranges[k][0] < line_end:
            a, b = ranges[k]
            if a > cursor:
                pieces.append((cursor, a))
            cursor = max(cursor, b)
            if b >= line_end:
                break
            k += 1
        if cursor < line_end:
            pieces.append((cursor, line_end))
        if not any(_VISIBLE.search(text, a, b) for a, b in pieces):
            if _VISIBLE.search(text, line_start, line_end):  # masked, not blank
                while code_at < len(code) and code[code_at][1] <= line_start:
                    code_at += 1
                in_code = code_at < len(code) and code[code_at][0] < line_end
                skipped["code" if in_code else "markup"] += 1
            continue
        outside = True
        if any(rx.match(text, line_start, line_end) for rx in _LAYOUT):
            skipped["layout"] += 1  # headings, quotes of someone else, tables, code comments
            continue
        for a, b in pieces:
            for s, e in _sentences(text, a, b):
                while s < e and text[s].isspace():
                    s += 1
                bullet = _BULLET_RE.match(text, s, e)
                if bullet is not None:
                    s = bullet.end()
                while e > s and text[e - 1].isspace():
                    e -= 1
                if e > s:
                    found.append(Unit(s, e))
    return Reading(tuple(found), skipped, outside, masking)


def units(text: str) -> tuple[list[Unit], dict[str, int]]:
    """Candidate units of ``text`` in reading order, plus counts of skipped lines.

    The same cut as :func:`read` (kept for callers of the earlier form).
    """
    reading = read(text)
    return list(reading.units), dict(reading.skipped)


# -- what one unit is ------------------------------------------------------------------
def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts))


_QUESTION_END = ("?", "\uff1f", "\u061f")
_TRAILING = " \t*_" + _CLOSERS
_CORRECTION_STRONG = _rx(
    r"^(?:no|nope|nah|non|nein|n[aã]o|nee)[ \t]*[,.!;:\u2014\u2013-]",
    r"^(?:actually|correction|to clarify|en fait|en r[ée]alit[ée]|eigentlich|korrektur|"
    r"en realidad|na verdade|in realt[àa]|eigenlijk)\b",
    r"\b(?:that's|that is|this is|it's|it is) (?:wrong|incorrect|not (?:right|correct|what i "
    r"(?:meant|asked|said)))\b",
    r"\bi meant\b", r"\bwhat i meant\b", r"\byou misunderstood\b", r"\bnot what i asked\b",
    r"\bc'est faux\b", r"\bdas ist falsch\b", r"\beso (?:es|est[áa]) mal\b",
    r"\bisso est[áa] errado\b", r"\b[èe] sbagliato\b", r"\bdat klopt niet\b",
)
_CORRECTION_WEAK = _rx(
    r"\b(?:instead of|rather than|au lieu de|plut[ôo]t que|anstatt|statt|en lugar de|"
    r"en vez de|em vez de|ao inv[ée]s de|invece di|anzich[ée]|in plaats van)\b",
    r"\bnot \w+(?: \w+)?,? but\b",
)
_DECISION = _rx(
    r"\b(?:we|i|they|the team|everyone)(?: have| had|'ve| finally| all| just)? "
    r"(?:decided|agreed|chose|settled on|opted)\b",
    r"\b(?:decided|agreed) (?:to|on|that|we)\b",
    r"\b(?:let's|let us) (?:go with|use|keep|switch to|stick with|adopt|standardi[sz]e on)\b",
    r"\b(?:the )?(?:decision|consensus|verdict) (?:is|was)\b", r"^decision[ \t]*:",
    r"\bgoing with\b",
    r"\b(?:nous avons|on a|j'ai) (?:d[ée]cid[ée]|choisi|opt[ée])\b", r"\bd[ée]cid[ée] d",
    r"\bon part sur\b", r"\bon garde\b",
    r"\b(?:entschieden|beschlossen)\b", r"\bwir nehmen\b",
    r"\b(?:decidimos|hemos decidido|he decidido|elegimos|optamos por|vamos a usar)\b",
    r"\b(?:resolvemos|vamos usar)\b",
    r"\b(?:abbiamo deciso|ho deciso|decidiamo|abbiamo scelto|useremo)\b",
    r"\b(?:we hebben besloten|ik heb besloten|besloten)\b",
    r"决定|決定|決めた|결정",  # Chinese, Japanese and Korean "decided"
)
_DECISION_HUMAN = _rx(  # a plan in the first person decides something only for its owner
    r"\b(?:we|i)(?:'ll| will| are going to|'re going to|'m going to) "
    r"(?:go with|use|keep|switch to|adopt|stick with)\b",
)
_PREFERENCE = _rx(  # human authors only
    r"\bi(?: really| strongly| would| also)? (?:prefer|like|love|hate|dislike|want)\b",
    r"\bi(?:'d| would) (?:like|rather|prefer)\b", r"\bmy preference\b",
    r"\b(?:i'm|i am) not a fan of\b",
    r"^please\b", r"\bplease (?:always|never|don't|do not|use|keep|avoid|make|write|answer|"
    r"reply|respond|stop|add|remove)\b",
    r"\bje (?:pr[ée]f[èe]re|veux|voudrais|n'aime pas|aime|d[ée]teste)\b",
    r"\bs'il (?:te|vous) pla[iî]t\b", r"\bmerci de\b",
    r"\bich (?:bevorzuge|m[öo]chte|will|mag|h[äa]tte gern|hasse)\b", r"\bbitte\b",
    r"\b(?:prefiero|quiero|me gusta|no me gusta|odio)\b", r"\bpor favor\b",
    r"\b(?:prefiro|quero|gosto de|n[ãa]o gosto|odeio)\b",
    r"\b(?:preferisco|voglio|mi piace|non mi piace)\b", r"\bper favore\b",
    r"\b(?:ik wil|ik geef de voorkeur|ik heb liever|liever niet)\b",
    r"\b(?:alsjeblieft|alstublieft)\b",
)
_CONSTRAINT = _rx(
    r"^(?:never|always|don't|do not|dont|avoid|only|no) ",
    r"\b(?:must|mustn't|shall not|shan't|may not|should not|shouldn't|is required|are required|"
    r"required to|mandatory|forbidden|not allowed|is prohibited|are prohibited|no more than|"
    r"no less than|at most|at least|should never|must never)\b",
    r"\b(?:we|you|i|they) (?:should |must |will )?never\b",
    r"^(?:jamais|toujours|ne jamais|n'utilise jamais|n'utilisez jamais)\b",
    r"\b(?:il faut|il ne faut pas|ne doit pas|doit toujours|doit|obligatoire|interdit)\b",
    r"^(?:nie|niemals|immer)\b", r"\b(?:muss|m[üu]ssen|musst|darf nicht|d[üu]rfen nicht|"
    r"nicht erlaubt|verboten|niemals)\b",
    r"^(?:nunca|siempre|sempre|no uses|n[ãa]o use|mai|non usare|nooit|altijd|gebruik nooit)\b",
    r"\b(?:debe|deben|no debe|obligatorio|prohibido|deve|devem|devono|n[ãa]o deve|non deve|"
    r"obrigat[óo]rio|proibido|obbligatorio|vietato|moet|moeten|mag niet|verplicht|verboden)\b",
)
_FAILURE = _rx(
    r"\b(?:is|are|was|were|keeps?|kept|still) (?:\w+ )?(?:failing|crashing|broken|erroring|"
    r"timing out|hanging)\b",
    r"\b(?:failed|fails|crashed|crashes|errored|broke|timed out|times out|hangs|hung|"
    r"segfaulted|panicked|stopped working|no longer works|doesn't work|does not work|"
    r"didn't work|did not work|isn't working|is not working|regressed)\b(?! (?:requests?|"
    r"uploads?|downloads?|jobs?|tasks?|calls?|attempts?|logins?|messages?|items?|records?|"
    r"rows?|retries|connections?|payments?|transactions?|events?|tests? (?:are|were))\b)",
    r"\b(?:got|getting|get|gets|throws?|threw|raises?|raised|returns?|returned|hit|hits|"
    r"hitting|see|seeing) (?:an? |the )?(?:[\w.]+ )?(?:error|exception|traceback|"
    r"[45]\d\d)\b",
    r"\b(?:error|exception|traceback)[ \t]*:", r"\bexit (?:code|status) [1-9]\d*\b",
    r"\b(?:[ée]choue|[ée]chouent|a [ée]chou[ée]|ont [ée]chou[ée]|plante|a plant[ée]|"
    r"ne marche (?:pas|plus)|ne fonctionne (?:pas|plus))\b",
    r"\b(?:schl[äa]gt fehl|schlug fehl|fehlgeschlagen|funktioniert nicht|st[üu]rzt ab|"
    r"abgest[üu]rzt)\b",
    r"\b(?:falla|fallan|fall[óo]|fallaron|no funciona|se cuelga|se colg[óo])\b",
    r"\b(?:falha|falhou|falharam|n[ãa]o funciona|travou)\b",
    r"\b(?:fallisce|falliscono|[èe] fallito|non funziona|si blocca)\b",
    r"\b(?:mislukt|faalt|werkt niet|crasht)\b",
)
_EXPLANATION = _rx(
    r"\b(?:because|due to|caused by|the cause|root cause|the reason|this happens (?:when|"
    r"because)|that's why|which is why)\b",
    r"\bthe (?:problem|issue|bug|culprit) (?:was|is)\b",
    r"\b(?:the )?fix (?:is|was)\b", r"\bfixed (?:it |this |that )?by\b",
    r"\bto fix (?:this|it|that)\b", r"\bresolved (?:it |this )?by\b",
    r"\bthe solution (?:is|was)\b", r"\bworkaround\b",
    r"\b(?:parce que|parce qu'|[àa] cause de|la cause|le probl[èe]me (?:[ée]tait|est|venait)|"
    r"corrig[ée] en|la solution)\b",
    r"\b(?:weil|wegen|die ursache|das problem (?:war|ist)|behoben durch|die l[öo]sung)\b",
    r"\b(?:porque|debido a|la causa|el problema (?:era|es)|la soluci[óo]n)\b",
    r"\b(?:devido a|a causa|o problema (?:era|[ée])|a solu[çc][ãa]o)\b",
    r"\b(?:perch[ée]|a causa di|il problema (?:era|[èe])|la soluzione)\b",
    r"\b(?:omdat|doordat|de oorzaak|het probleem (?:was|is)|de oplossing)\b",
)
_SUCCESS = _rx(
    r"\b(?:tests?|checks?|ci|builds?|suites?|lint(?:ing)?|pipelines?|specs?|everything|"
    r"all|it|they)\b(?:\s+\S+){0,4}?\s+(?:now\s+)?(?:pass(?:es|ed)?|succeed(?:s|ed)?)\b",
    r"\b\d+ passed\b", r"\bpass(?:es)? now\b", r"\bnow pass(?:es)?\b",
    r"\b(?:works now|now works|is working|are working|working now|is fixed|was fixed|"
    r"are fixed|is resolved|was resolved|went green|is green|all green|"
    r"completed successfully)\b",
    r"\b(?:fonctionne maintenant|marche maintenant|est corrig[ée]|a r[ée]ussi|"
    r"passent? maintenant)\b",
    r"\b(?:funktioniert jetzt|ist behoben|wurde behoben|erfolgreich|l[äa]uft jetzt)\b",
    r"\b(?:funciona ahora|ya funciona|est[áa] arreglado|pasan? ahora)\b",
    r"\b(?:funciona agora|j[áa] funciona|est[áa] corrigido)\b",
    r"\b(?:funziona ora|ora funziona|[èe] risolto)\b", r"\b(?:werkt nu|is opgelost)\b",
)
_WORKFLOW = _rx(
    r"^(?:first|then|next|finally|afterwards|after that)\b",
    r"\b(?:before|after) (?:\w+ing|each|every|any|you|we|it|the)\b",
    r"\bstep \d+\b", r"\bwhenever\b", r"\beach time\b", r"\bevery time\b",
    r"\b(?:run|use|invoke|execute|call) `[^`\n]{2,120}`",
    r"^(?:d'abord|ensuite|puis|enfin|zuerst|dann|danach|anschlie(?:ss|ß)end|primero|luego|"
    r"despu[ée]s|finalmente|primeiro|depois|em seguida|prima|poi|dopo|infine|eerst|daarna|"
    r"vervolgens)\b",
    r"\b(?:avant de|apr[èe]s avoir|[ée]tape \d+|chaque fois que|bevor|nachdem|schritt \d+|"
    r"jedes mal|antes de|despu[ée]s de|paso \d+|cada vez que|depois de|passo \d+|"
    r"sempre que|prima di|dopo aver|ogni volta|voordat|nadat|stap \d+|elke keer)\b",
)
_FILLER_START = _rx(
    r"^(?:ok(?:ay)?|sure|thanks?|thank you|thx|great|perfect|awesome|got it|sounds good|"
    r"understood|noted|yes|yep|yeah|hi|hello|hey|alright|all right|merci|danke|gracias|"
    r"obrigad[oa]|grazie|bedankt|d'accord|parfait|genau|vale|perfecto|perfetto|oui)\b",
)
FILLER_WORDS = 10  # a unit opening with a filler word is filler below this many words
_CONDITIONAL_RE = re.compile(
    r"^(?:if|when|unless|in case|whenever|once|si|wenn|falls|se|als|cuando|quando|zodra)\b")
_OPENER = _rx(
    r"^(?:let me|let's (?:see|take|start|check|look|begin|dig)|i'll|i will|i'm going to|"
    r"i am going to|i'm now|now (?:let me|i'll|i will|let's)|here(?:'s| is| are)|"
    r"below (?:is|are)|the following|as requested|great question|good question|i see|"
    r"i understand|you're right|you are right|absolutely|certainly|of course)\b",
)
_ACK_RE = re.compile(  # "Rotation every ninety days is noted." acknowledges, observes nothing
    r"\b(?:is|are|was|were|has been|have been) (?:noted|understood|acknowledged|recorded)"
    r"\W*$")
_ATTRIBUTION = _rx(  # an assistant's claim about the user is never offered as an observation
    r"\byou (?:said|told me|mentioned|asked for|prefer|want|wanted|like|decided|usually|"
    r"always|never)\b",
    r"\b(?:the )?user (?:said|says|prefers|wants|asked|decided|likes)\b",
    r"\byour (?:preference|wife|husband|partner|company|employer|name|address|job)\b",
)
_IMPERSONATION_RE = re.compile(  # "Assistant: ...", "**ChatGPT said:** ..." (another voice)
    r"(?i)^\W{0,3}(?:the )?(?:assistant|ai|chatgpt|gpt(?:-?\d[\w.]*)?|claude|gemini|grok|"
    r"copilot|codex|model|bot|system|developer|user|human)"
    r"(?: (?:said|says|wrote|replied|answered|responded))?\W{0,3}[ \t]*:")
_TOOL_CALL_RE = re.compile(
    r"^[ \t]*[{\[][ \t]*\"(?:name|tool|function|arguments|input|type|command)\"[ \t]*:"
    r"|^[ \t]*[A-Z][A-Za-z]+\([ \t]*[{\"]|\b(?:tool_use|tool_call|function_call)\b")
# A sentence that reads as a line of source code, judged outside its inline code spans:
# a definition, declaration, import, assignment or whole call, a bracket that closes a
# block, a JSON member, a line that opens a block, a comparison or arrow operator, or a
# statement ending in ``;`` after a bracket or ``=``.
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_CODE_LINE_RE = re.compile(
    r"^[ \t]*(?:"
    r"(?:async[ \t]+)?def[ \t]+[A-Za-z_]\w*[ \t]*\("
    r"|class[ \t]+[A-Za-z_]\w*[ \t]*[(:{<]"
    r"|(?:function|func|fn)[ \t]+[A-Za-z_$][\w$]*[ \t]*[(<]"
    r"|(?:struct|enum|impl|interface|trait)[ \t]+[A-Za-z_]\w*[ \t]*[{<]"
    r"|(?:const|let|var|val|auto)[ \t]+[A-Za-z_$][\w$]*[ \t]*(?::[^=\n]{1,60})?=(?![=>])"
    r"|from[ \t]+[\w.]+[ \t]+import[ \t]+[\w*(]"
    r"|import[ \t]+[\w.]+(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+)*[ \t]*;?[ \t]*$"
    r"|#include[ \t]*[<\"]|(?:using|package)[ \t]+[\w.]+[ \t]*;"
    r"|(?:await[ \t]+|return[ \t]+|yield[ \t]+)?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*"
    r"\(.*\)[ \t]*;?[ \t]*$"
    r"|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\]\n]{0,60}\])*[ \t]*"
    r"(?:[-+*/%&|^]|//|\*\*|<<|>>|\?\?)?=(?![=>])"
    r"|[}\])]|\"[^\"\n]{1,80}\"[ \t]*:"
    r")"
    r"|\{[ \t]*$|==|!=|=>")
_CODE_CHAR_RE = re.compile(r"[(){}\[\]=]")  # with a final ";": a statement, not a list item
# Shell input no sentence starts with (beyond the shared command rules): a zsh or Windows
# prompt, a ``user@host:dir$`` prompt, or a bare argument list (``--flag value ...``).
_SHELL_RE = re.compile(
    r"[ \t]*(?:%[ \t]+[A-Za-z./~]"
    r"|(?:PS[ \t]+)?[A-Za-z]:\\[^>\n]{0,200}>[ \t]*\S"
    r"|[\w.-]{1,64}@[\w.-]{1,253}:\S{0,200}?[$#][ \t]+\S"
    r"|-{1,2}[A-Za-z][\w-]*(?:[ \t=]|$))")
_CAUSE_RE = re.compile(r"\b(?:because|after|when|since|due to|by|with|so|parce|weil|porque)\b")
_TAG_IN_TEXT = re.compile(r"(?<!\w)<[A-Za-z/!][^<>]{0,400}>")
_IMPERATIVE = frozenset(re.findall(r"\S+", """
add adjust allow apply avoid bump call cap change check clean clear commit compare configure
convert copy create debug decrease define delete deploy describe disable document drop
enable ensure exclude export extract fetch fill fix force format generate handle ignore
implement import increase install keep limit load lock log lower make mark merge migrate move
note open pass patch pin prefer print publish pull push put raise read record reduce refactor
release reload remove rename replace require reset restart restore retry return reuse revert
review rewrite rotate run save send serialize set sort split start stop store strip switch
tag test throttle treat trim try turn unpin update upgrade use validate verify wait wrap write
"""))
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_WORD_RE = re.compile(r"[^\W\d_]{2,}|\d+")


def words(text: str) -> int:
    """Approximate word count (a run of CJK characters counts one word per two)."""
    return len(_WORD_RE.findall(text)) + len(_CJK_RE.findall(text)) // 2


def _norm(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").casefold()


def is_question(text: str) -> bool:
    body = text.rstrip(_TRAILING)
    return body.endswith(_QUESTION_END) or text.lstrip().startswith("\u00bf")


def imperative(norm: str) -> bool:
    head = norm.lstrip("*_` \t").split(maxsplit=1)
    return bool(head) and head[0].strip(",:;") in _IMPERATIVE


def anchored(text: str) -> bool:
    """A hard literal (path, flag, version, number, identifier ...) or inline code."""
    if "`" in text and re.search(r"`[^`\n]{2,120}`", text):
        return True
    try:
        return bool(lex.hard_literals(text))
    except Exception:  # an unreadable literal scan anchors nothing
        return False


def classify(text: str, *, author: str) -> tuple[str, str]:
    """``(category, cue)`` from visible wording (never called on skipped text)."""
    norm = _norm(text)
    human = author in HUMAN
    if is_question(text):
        return "question", "interrogative"
    if _CORRECTION_STRONG.search(norm):
        return "correction", "explicit_correction"
    if _DECISION.search(norm) or (human and _DECISION_HUMAN.search(norm)):
        return "decision", "decision_phrase"
    if human and _PREFERENCE.search(norm):
        return "preference", "first_person_preference"
    if _CONSTRAINT.search(norm):
        return "constraint", "obligation_or_prohibition"
    command = imperative(norm)
    report = not command and not _CONDITIONAL_RE.match(norm)  # "If it fails, ..." reports none
    if report and _FAILURE.search(norm):
        return "reported_failure", "failure_wording"
    if _EXPLANATION.search(norm):
        return "explanation", "cause_or_fix_wording"
    if author == "assistant" and command and anchored(text):
        return "explanation", "proposed_change"
    if report and _SUCCESS.search(norm):
        return "reported_success", "success_wording"
    if _WORKFLOW.search(norm):
        return "workflow", "sequence_wording"
    if _CONDITIONAL_RE.match(norm) and "," in norm and imperative(norm.split(",", 1)[1]):
        return "workflow", "conditional_step"  # "If the upload fails, retry twice."
    if _CORRECTION_WEAK.search(norm):
        return "correction", "replacement_wording"
    if anchored(text):
        return "technical_context", "literal"
    return "other", "none"


def _secret(text: str) -> bool:
    if _PLACEHOLDER_RE.search(text):
        return True
    return bool(sanitize(text, hosts=True, secrets=True).findings)


def bare_code(text: str) -> bool:
    """``text`` reads as a line of source code rather than a sentence (see the regexes).

    Inline code spans (```x == y```) are set aside first: prose about code stays prose.
    """
    body = _INLINE_CODE_RE.sub("code", text)
    if _CODE_LINE_RE.search(body) is not None:
        return True
    tail = body.rstrip()
    return tail.endswith(";") and _CODE_CHAR_RE.search(tail, 0, len(tail) - 1) is not None


def identity_text(text: str) -> bool:
    """A personal statement or denial, private biography, or personal data -- also when
    ingest already replaced it with a placeholder such as ``<EMAIL>``. Fails closed."""
    try:
        return bool(personal_turn(text) or personal_text(text)
                    or _PII_PLACEHOLDER_RE.search(text) or detect_pii(text))
    except Exception:  # an unreadable turn is treated as identity content
        return True


def judge(text: str, *, author: str, matcher: Any = None) -> Verdict:
    """What the unit ``text`` is (see the module docstring); fails closed on any error."""
    try:
        return _judge(text, author=author, matcher=matcher)
    except Exception:  # an unevaluable unit is never shown
        return Verdict(withhold="secret")


def _judge(text: str, *, author: str, matcher: Any) -> Verdict:
    if len(text) > MAX_CHARS:
        return Verdict(skip="oversized")
    if len(text) < MIN_CHARS or words(text) < MIN_WORDS:
        return Verdict(skip="short")
    if _IMPERSONATION_RE.match(text):
        return Verdict(skip="impersonation")
    if _PLACEHOLDER_RE.search(text):
        return Verdict(withhold="secret")  # it held a secret, host or personal data
    if _TAG_IN_TEXT.search(text) or machine_boilerplate(text):
        return Verdict(skip="markup")
    if _TOOL_CALL_RE.search(text):
        return Verdict(skip="tool_call")
    if command_line(text) or _SHELL_RE.match(text):
        return Verdict(skip="command")
    if bare_code(text):
        return Verdict(skip="code")  # source code outside a fence is never a statement
    norm = _norm(text)
    if author == "assistant" and _ATTRIBUTION.search(norm):
        return Verdict(skip="attribution")
    category, cue = classify(text, author=author)
    count = words(text)
    filler = _FILLER_START.search(norm) is not None and count < FILLER_WORDS
    if category in ("technical_context", "other"):
        if filler or (author == "assistant" and (_OPENER.search(norm) or _ACK_RE.search(norm))):
            return Verdict(skip="filler")  # "Let me check src/x.py." describes no observation
        if category == "other" and count < SUBSTANTIVE_WORDS:
            return Verdict(skip="filler")
    elif category in REPORTED and count < STATUS_WORDS and not anchored(text) \
            and not _CAUSE_RE.search(norm):
        return Verdict(skip="status")
    elif filler and count < SUBSTANTIVE_WORDS and not anchored(text):
        return Verdict(skip="filler")
    # Expensive checks last, only for what would otherwise be shown.
    if unsafe_operation(text):
        return Verdict(withhold="unsafe")
    signal = text_signal(text)
    if signal == "pii" or _secret(text):
        return Verdict(withhold="secret")
    if signal is not None:
        return Verdict(skip="markup")
    if personal_text(text):  # the shared identity claim plus private biography (fail closed)
        return Verdict(withhold="personal")
    if matcher is not None and (matcher.confidential_hit(text)
                                or matcher.restricted_paths(text)[1]):
        return Verdict(withhold="restricted")
    return Verdict(category=category, cue=cue)


def matches(text: str, terms: list[str]) -> bool:
    """Every query term occurs in ``text`` (case-insensitive substring, never fuzzy)."""
    folded = _norm(text)
    return all(term in folded for term in terms)


def query_terms(query: str | None) -> list[str]:
    """At most 8 case-folded terms (single characters only for scripts without spaces)."""
    terms = []
    for raw in _norm(query or "").split():
        if len(raw) >= 2 or _CJK_RE.match(raw):
            terms.append(raw)
    return terms[:8]


__all__ = [
    "CATEGORIES",
    "MAX_CHARS",
    "MAX_TAGS",
    "MIN_CHARS",
    "MIN_WORDS",
    "REPORTED",
    "SKIPS",
    "WITHHOLDS",
    "Reading",
    "Unit",
    "Verdict",
    "anchored",
    "bare_code",
    "classify",
    "identity_text",
    "imperative",
    "is_question",
    "judge",
    "matches",
    "query_terms",
    "read",
    "units",
    "words",
]
