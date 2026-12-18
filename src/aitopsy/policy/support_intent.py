"""Asked, intended, refused and purposed actions: a framed verb is not a reported one.

"We asked the vendor to resend the report" reports a request, not a resent report; "The
team refused to authorize payment" reports the opposite of an authorization; "We opened a
ticket to recover the records" names the purpose of the ticket, not a recovery. Each such
*frame* binds its own verb (the *framed action*) and that verb's participants:

* an infinitive after a verb or noun of requesting, intending, attempting, refusing or
  denying, read a few words back across its object ("asked the vendor to resend", "was
  asked to publish", "the request to move", "still refuses to publish", "planned to
  restart"), past an adverb in "-ly" ("to promptly resend") and a passive "be" ("for the
  report to be resent"), with each further base verb joined to it ("to resend the report and
  sign the form", "... and to sign the form");
* a gerund after a verb of avoiding or denying ("avoided sending", "denied deleting");
* the verb of a ``that`` clause after a verb of requesting or hoping ("requested that the
  engineer sign the form");
* the base verb after "will" or "shall" ("the vendor will resend the report"), a future
  that a plan may restate;
* a purpose: "in order to" or "so as to" and a verb, or "to" and a verb with its own
  object right after a clause's object ("opened a ticket to recover the records"), or
  after the participle of a passive whose subject is introduced ("A ticket was opened to
  recover the records"; "The importer was changed to skip rows" is left alone).

Not every "to" is unfulfilled: an implicative verb ("managed to", "had to", "began to",
"used to", "was able to") reports its action, a destination ("moved the reports to the
archive", "deployed to production in ...") is no verb, and a "to" with no listed frame and
no object before it is left alone. On doubt nothing is reported.

:func:`intent_shifts` compares a statement with the cited sentence it restates. A verb the
statement reports as done (an inflected, unnegated form outside any frame: "resent",
"authorized", "publishes", "were moved") whose family the cited sentence only frames is a
*dropped* frame, unless the cited sentence also reports that verb done for participants the
statement shares ("We asked the vendor to resend the report, and the vendor resent the
report"): its written subject and its object must each be the statement's, so "planned to
sign the budget but signed the contract" leaves the budget unsigned; a verb the statement
frames that the cited sentence only reports done is an *added* frame ("The team authorized
payment" is not "The team refused to authorize payment", nor is a plan on one object a
plan on another the cited sentence reports done); and the same verb under frames of
different classes is an *exchange*. An action one sentence *withholds* (:func:`withheld`:
refused or denied, a gerund after a verb of stopping or after "against", a frame noun a
reversal governs: "scrapped the plan to widen"; the nearest earlier request, plan or rule
that a later clause refuses or withdraws: "asked me to purge it, but I refused", "had to
badge visitors; that rule was dropped") is no instruction to perform it, and a withheld
approval or adoption is none to use its object ("refused to approve the schema"): a
:func:`commanded` base verb of that family and object ("Widen the road", "Please approve
the budget") is a *dropped* frame, and the reverse an *added* one, unless the withholding
sentence also commands that action, or (cited) reports it done. Frames and actions are
read once per sentence (memoized) in linear time, a chain of joined verbs only once;
reported actions are read only for a pair that frames or withholds something; a
comparison is quadratic only in the few framed and reported verbs two sentences hold.
Everything is a surface reading of :class:`aitopsy.policy.support_lex.Sentence`; nothing
is analysed again.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_fields as fields
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_predicates as preds
from aitopsy.policy import support_slots as slots
from aitopsy.policy import support_time as timing


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\S+", text))


def _classed(**classes: str) -> dict[str, str]:
    return {word: cls for cls, text in classes.items() for word in _words(text)}


# Verbs and nouns whose infinitive is not (yet) done, by class. "agreed to the plan" has no
# verb after "to" and frames nothing.
_TO_FRAMES = _classed(
    request="""ask asks asked asking request requests requested requesting tell tells told
        telling instruct instructs instructed instructing instruction instructions order
        orders ordered invite invites invited inviting invitation urge urges urged urging
        remind reminds reminded reminding""",
    intent="""plan plans planned planning intend intends intended intending intention want
        wants wanted wanting hope hopes hoped hoping aim aims aimed aiming agree agrees
        agreed agreeing promise promises promised promising decide decides decided deciding
        decision offer offers offered offering expect expects expected expecting wait waits
        waited waiting propose proposes proposed proposal vow vows vowed pledge pledges
        pledged going ready eager willing""",
    attempt="""attempt attempts attempted attempting try tries tried trying seek seeks
        sought seeking""",
    refusal="""refuse refuses refused refusing refusal decline declines declined declining
        fail fails failed failing forget forgets forgot forgotten neglect neglects
        neglected unable reluctant""",
)
_GERUND_FRAMES = _classed(
    refusal="""avoid avoids avoided avoiding postpone postpones postponed postponing delay
        delays delayed resist resists resisted refrain refrains refrained skip skips
        skipped""",
    denial="deny denies denied denying",
)
_THAT_FRAMES = _classed(
    request="""ask asks asked request requests requested demand demands demanded insist
        insists insisted propose proposes proposed suggest suggests suggested recommend
        recommends recommended urge urges urged require requires required""",
    intent="hope hopes hoped want wants wanted",
)
# A "to" after these reports its action ("managed to fix", "had to restart").
_IMPLICATIVE = _words("""
manage manages managed have has had having need needs needed use used get gets got begin
begins began start starts started continue continues continued proceed proceeds proceeded
happen happens happened remember remembers remembered able bother bothered dare dared
come came help helps helped chose choose chooses
""")
_PURPOSE = (("in", "order", "to"), ("so", "as", "to"))
_DETERMINERS = _words("""
a an the this that these those our your my their its his her some any each every all both
""")
_PRONOUNS = _words("it them him her us me you we they he she i")
_AUXILIARIES = _words("is are was were be been being has have had did does do get got")
_UNREAL = _words("to will would should shall must can could may might")
_JOINS = _words("and or")
_INDEFINITE = _words("a an some another")  # a subject the sentence introduces
_CUTS = _words("and or but while whereas then because although though yet so")
# A future or conditional auxiliary frames the base verb after it ("will resend", "would
# not sign"); "should", "must" and "may" are modals of :mod:`aitopsy.policy.support_force`.
_FUTURE = _words("will shall")  # not "would": it also reports a habit ("would fail nightly")
_FUTURE_SKIP = _words("not also then still soon later probably likely")
# Classes one may restate as the other: a plan is a future ("plans to"/"will").
_KIN = frozenset({frozenset({"intent", "future"})})
# A gerund after these is discontinued ("stopped polling", "quit using"); after "against"
# it is rejected ("voted against merging", "decided against keeping").
_ENDS = _words("""
stop stops stopped stopping quit quits quitting cease ceases ceased ceasing discontinue
discontinues discontinued discontinuing halt halts halted halting abandon abandons abandoned
abandoning
""")
_AGAINST = "against"
# A frame noun these govern is rejected with its action ("scrapped the plan to widen", "rejected
# the request to remove"); so is one a refusal or denial governs ("declined the offer to").
_REVERSALS = _words("""
reject rejects rejected rejecting cancel cancels cancelled canceled cancelling canceling scrap
scraps scrapped scrapping withdraw withdraws withdrew withdrawn withdrawing veto vetoes vetoed
vetoing overrule overrules overruled overruling shelve shelves shelved shelving
""") | _ENDS | frozenset(w for w, c in _TO_FRAMES.items() if c == "refusal") | frozenset(
    _GERUND_FRAMES)
_WITHHELD = frozenset({"refusal", "denial"})  # frame classes that withhold their action
# A later clause that refuses or withdraws points back to the nearest earlier request, plan
# or rule ("asked me to purge the cache, but I refused"; "had to badge visitors; that rule
# was dropped"). A refusal may point back bare, by a pronoun or by a rule noun; a word that
# only withdraws ("dropped", "lifted") needs the rule noun, since "dropped it" may comply.
_REFUSE_BACK = _words("""
refuse refuses refused refusing decline declines declined declining reject rejects rejected
rejecting deny denies denied denying veto vetoes vetoed vetoing overrule overrules overruled
overruling rebuff rebuffs rebuffed rebuffing
""")
_WITHDRAW_BACK = _REFUSE_BACK | _words("""
cancel cancels cancelled canceled cancelling canceling scrap scraps scrapped scrapping withdraw
withdraws withdrew withdrawn withdrawing shelve shelves shelved shelving drop drops dropped
dropping revoke revokes revoked revoking rescind rescinds rescinded rescinding retract
retracts retracted retracting repeal repeals repealed repealing abolish abolishes abolished
abolishing lift lifts lifted lifting waive waives waived waiving reverse reverses reversed
reversing overturn overturns overturned overturning
""")
_TURN = _words("turn turns turned turning")  # "turned them down", "turned down the request"
_SAY = _words("say says said saying")  # "said no"
_RULE_NOUNS = _words("""
request requests plan plans rule rules requirement requirements idea ideas proposal proposals
order orders instruction instructions policy policies suggestion suggestions demand demands
offer offers invitation motion mandate directive change choice decision approval
""")
_BACK_PRONOUNS = _words("it them that this")
# An obligation whose infinitive or verb a withdrawn rule takes back ("had to badge", "must
# rotate"); a request, plan or attempt is a frame (:data:`_TO_FRAMES`).
_OBLIGE = _words("had has have having need needs needed require requires required")
_OBLIGE_MODALS = _words("must should")
_BACK_CLASSES = frozenset({"request", "intent", "attempt", "future"})
# Withholding approval or adoption withholds the use it would license ("refused to approve
# the new schema" is no "Use the new schema").
_LICENSE = frozenset(lex.stem(w) for w in _words(
    "approve authorize authorise adopt accept endorse sanction permit allow"))
_LICENSED = frozenset(lex.stem(w) for w in _words("use keep adopt employ"))
# A permission or a discussion alone never instructs the reader to perform the action.
_UNSETTLED = frozenset({"intent", "attempt", "request", "discussion", "approval"})
# A discussion or an authorization can take a gerund as its object. Each
# describes the status of the action, without reporting the action done.
_DELIBERATION = frozenset(lex.stem(w) for w in _words("""
discuss debate consider suggest recommend propose contemplate explore weigh deliberate
think talk speculate muse ponder
"""))
# An intent frame that settles its action ("decided to prune", "agreed to repaint").
_DECIDED = _words("decide decides decided deciding decision agree agrees agreed agreeing")
_READER = _words("us me you")  # a request to these asks the reader ("asked us to")
_GOVERNS = _words("about of on")  # a gerund's link to the verb it completes ("thought about")
# An instruction about the start or continuation of an action entails that action.
# Other commands govern their own verb ("consider using" only asks for consideration).
_PERFORM = _words("begin start commence keep continue resume")
# Words that may open a command before its verb ("Please send", "Just renew").
_COURTESY = _words("please kindly just simply now then first also always")
# An action written as a noun ("a move", "the removal of", "a rollback") is settled only by
# a word that approves, decides, requires or orders it, or by a command to perform it.
_NOMINAL_ENDS = ("ation", "sion", "ion", "ment", "al", "ure")
_PARTICLES = _words("back up down out off over")
_TOWARD = _words("to into onto from")  # "Move to the cloud": a command with a direction
_AFFIRM = slots._CHOOSING | frozenset(lex.stem(w) for w in _words("""
approve authorize authorise adopt accept endorse sanction permit allow confirm decide agree
schedule order mandate require need
"""))
_VOTE = frozenset({lex.stem("vote")})  # "voted for the move"; "voted against" is no vote for
_PROCEED = frozenset(lex.stem(w) for w in _words("""
proceed do perform execute carry run start begin commence continue resume complete finish go
"""))
# An open question leaves its action undone ("whether to keep", "deciding if we should
# disable"): "if" only after a word of deciding, weighing or not knowing.
_OPEN_SKIP = _words("to or not we i you they he she it should would could might can will "
                    "shall must")
_OPEN_IF = _DECIDED | _words("unsure unclear undecided uncertain wonder wonders wondered "
                             "wondering ask asks asked asking know knows sure")
# A former practice: "used to" with no "be" or "get" before it ("is used to compress" says
# what a tool does), a former option named by a copula ("Elm was our old renderer") or by
# a label ("Previous choice: Violet").
_FORMER = _words("old former previous prior earlier")
_COPULA = _words("is are was were")
_NOT_HABIT = _words("is are was were be been being am get gets got getting become became")
_HABIT_ENDS = _words("until till before after when since once now currently today")
_ANY = "~any"  # a pronoun or an elided subject: shares every participant
_TO_WINDOW = 6  # words read back from "to" to its frame ("asked the vendor of record to")
_BREAK = re.compile(r"[,;:!?()\[\]\n]|\.(?:\s|$)")


class _Action(NamedTuple):
    index: int  # token index of the verb
    surface: str  # the verb as written
    frame: str  # the frame word as written ("" for a reported action)
    cls: str  # request, intent, attempt, refusal, denial, purpose ("" when reported)
    parts: frozenset[str]  # content stems of the verb's clause, the verb left out


def _forms(tok: lex.Token) -> frozenset[str]:
    """Stems ``tok`` stands for, a prefixed irregular past included ("resent": "resend")."""
    out = set(slots.forms(tok))
    word = tok.text
    for prefix in ("re", "un", "pre", "mis"):
        base = slots._IRREGULAR.get(word[len(prefix):]) if word.startswith(prefix) else None
        if base:
            out.add(lex.stem(prefix + base))
    verb = slots._verb_forms(tok)
    if verb == {"ing"}:
        # The base of a gerund whose stem keeps it whole ("using": "use").
        out.add(lex.stem(word[:-3] + "e"))
    elif word.endswith("ed") and verb & {"past", "part"}:
        # The base of a past whose stem keeps it whole ("used": "use").
        out.add(lex.stem(word[:-1]))
    return frozenset(out)


def _same(a: frozenset[str], b: frozenset[str]) -> bool:
    return any(x == y or slots._variant(x, y)
               or (min(len(x), len(y)) >= 3 and x.rstrip("e") == y.rstrip("e"))
               for x in a for y in b)


def _gap(sent: lex.Sentence, a: int, b: int) -> str:
    toks = sent.tokens
    return sent.text[toks[a].end:toks[b].start]


def _verbish(sent: lex.Sentence, k: int) -> bool:
    """Token ``k`` can open a verb phrase: a content-like word, no article or pronoun."""
    if not 0 <= k < len(sent.tokens):
        return False
    tok = sent.tokens[k]
    return (tok.text.isalpha() and tok.text not in _DETERMINERS and tok.text not in _PRONOUNS
            and tok.text not in slots._PREPOSITIONS and tok.text not in _UNREAL
            and tok.text not in _JOINS and tok.text not in _AUXILIARIES)


def _has_object(sent: lex.Sentence, k: int) -> bool:
    """Token ``k`` is followed, in its clause, by an object: an article, a pronoun or a word."""
    toks = sent.tokens
    if k + 1 >= len(toks) or _BREAK.search(_gap(sent, k, k + 1)):
        return False
    nxt = toks[k + 1].text
    return (nxt in _DETERMINERS or nxt in _PRONOUNS
            or (nxt.isalpha() and nxt not in slots._PREPOSITIONS and nxt not in _CUTS
                and nxt not in _UNREAL and nxt not in _AUXILIARIES))


def _clause(sent: lex.Sentence, k: int) -> tuple[int, int]:
    """Token range of the clause around ``k``: cut at punctuation and at a conjunction."""
    toks = sent.tokens
    lo = k
    while lo > 0 and toks[lo - 1].text not in _CUTS and not _BREAK.search(_gap(sent, lo - 1, lo)):
        lo -= 1
    hi = k + 1
    while hi < len(toks) and toks[hi].text not in _CUTS and not _BREAK.search(
            _gap(sent, hi - 1, hi)):
        hi += 1
    return lo, hi


def _stems(sent: lex.Sentence, a: int, b: int, mine: frozenset[str]) -> set[str]:
    """Content stems of tokens ``a:b`` other than the verb ``mine``; a pronoun is ``_ANY``."""
    toks = sent.tokens[a:b]
    out = {t.stem for t in toks if t.content and not _same(frozenset({t.stem}), mine)}
    if any(t.text in _PRONOUNS for t in toks):
        out.add(_ANY)
    return out


def _parts(sent: lex.Sentence, k: int, lo: int | None = None,
           head: tuple[int, int] | None = None) -> frozenset[str]:
    """Participants of the verb at ``k``: its clause, from ``lo`` when given; a joined verb
    adds only its frame's ``head`` span ("asked the vendor"), not the verbs between."""
    a, b = _clause(sent, k)
    mine = _forms(sent.tokens[k])
    if head is not None:
        return frozenset(_stems(sent, k, b, mine) | _stems(sent, *head, mine))
    if lo is not None:
        a = min(a, lo)
    out = _stems(sent, a, b, mine)
    # A subject left out after "and" refers back, like a pronoun: it shares any participant
    # ("... and the vendor resent it", "agreed to update the draft and updated it").
    if a == k:
        out.add(_ANY)
    return frozenset(out)


def _labels(sent: lex.Sentence, start: int, end: int) -> set[str]:
    """Keys of the values written between text offsets ``start`` and ``end``: the ordinal,
    number or date that tells one object of a noun from another ("the first order", "the
    account 7"). The sentence's own literals, read once; a path or host is no label."""
    return {lit.key for lit in sent.literals
            if start <= lit.start and lit.end <= end and lit.kind in lex.VALUE_KINDS}


@lru_cache(maxsize=4096)
def _roles(sent: lex.Sentence, k: int) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    """Written subject and object of the verb at ``k``: the stems of the clause's words
    before it and of its noun phrase after it, up to a preposition, with the values that
    label them (:func:`_labels`). ``None`` for a pronoun or a subject left out (either may
    be anyone); empty when nothing is written."""
    toks = sent.tokens
    lo, hi = _clause(sent, k)
    before = toks[lo:k]
    subj = None if lo == k or any(t.text in _PRONOUNS for t in before) else frozenset(
        {t.stem for t in before if t.content and t.text not in _AUXILIARIES}
        | _labels(sent, toks[lo].start, toks[k].start))
    obj: set[str] | None = set()
    end = toks[hi].start if hi < len(toks) else len(sent.text)
    for j in range(k + 1, hi):
        t = toks[j]
        if t.text in _PRONOUNS:
            obj = None
            break
        if t.text in slots._PREPOSITIONS:
            end = t.start
            break
        if t.content:
            obj.add(t.stem)
        elif (t.text.isalpha() and toks[j - 1].text in _DETERMINERS and j + 1 < hi
              and toks[j + 1].content and t.text not in _DETERMINERS):
            # A word read as a function word between an article and its noun modifies
            # that noun ("the May edition", "the other order"): it labels the object.
            obj.add(t.text)
    if obj is not None:
        obj |= _labels(sent, toks[k].end, end)
    return subj, (None if obj is None else frozenset(obj))


def _covered(own: frozenset[str] | None, theirs: frozenset[str] | None, *,
             labels: bool = False) -> bool:
    """Every written word and label of the role ``own`` is one of ``theirs``, unless either
    leaves the role open: "the second order" is not "the first order", while "the order"
    may restate either. A label is matched by its key alone ("ord:1" is no "ord:2").
    ``labels`` compares the labels only (a subject's words may hold its frame: "refused")."""
    return own is None or theirs is None or not own or not theirs or all(
        x in theirs if ":" in x else labels or _same(frozenset({x}), theirs) for x in own)


def _fits(parts: frozenset[str], mine: tuple[frozenset[str] | None, frozenset[str] | None],
          other: tuple[frozenset[str] | None, frozenset[str] | None]) -> bool:
    """Each written role of ``other`` is among ``parts`` (whose roles are ``mine``), unless
    either side leaves that role open, and each role ``mine`` writes is covered by the same
    role of ``other`` (:func:`_covered`; the subject by its labels only)."""
    return all((theirs is None or not theirs or own is None or _same(theirs, parts))
               and _covered(own, theirs, labels=role == 0)
               for role, (own, theirs) in enumerate(zip(mine, other, strict=True)))


def _surface(sent: lex.Sentence, k: int) -> str:
    tok = sent.tokens[k]
    return sent.text[tok.start:tok.end]


def _frame_before(sent: lex.Sentence, t: int) -> tuple[int, str] | None:
    """The frame of the "to" at token ``t``: (token index, class), else ``None``."""
    toks = sent.tokens
    for i in range(t - 1, max(-1, t - 1 - _TO_WINDOW), -1):
        if _BREAK.search(_gap(sent, i, i + 1)):
            return None
        word = toks[i].text
        if word in _IMPLICATIVE or word == "to":
            return None
        if word in _TO_FRAMES:
            if word == "going" and i + 1 != t:
                return None
            return i, _TO_FRAMES[word]
    return None


def _purpose_before(sent: lex.Sentence, t: int) -> int | None:
    """A purpose "to" at ``t``: after "in order"/"so as", or after a clause's own object."""
    toks = sent.tokens
    for phrase in _PURPOSE:
        n = len(phrase) - 1
        if t >= n and tuple(x.text for x in toks[t - n:t + 1]) == phrase and not any(
                _BREAK.search(_gap(sent, i, i + 1)) for i in range(t - n, t)):
            return t - n
    if t < 2 or _BREAK.search(_gap(sent, t - 1, t)):
        return None
    before = toks[t - 1]
    if not before.content or before.text in _IMPLICATIVE or before.text in _TO_FRAMES:
        return None
    # A participle right before "to" ("was changed to skip") is a verb, not an object; but
    # the passive of a clause whose subject is introduced moved its object there ("A ticket
    # was opened to recover the records" is "opened a ticket to recover the records").
    if _inflected(before):
        if toks[t - 2].text not in _AUXILIARIES or _BREAK.search(_gap(sent, t - 2, t - 1)):
            return None
        lo, _hi = _clause(sent, t - 2)
        return t - 1 if lo < t - 2 and toks[lo].text in _INDEFINITE else None
    # The object follows a word of its own clause (the verb that the purpose serves).
    lo, _hi = _clause(sent, t - 1)
    if not any(x.content and x.text not in _TO_FRAMES for x in toks[lo:t - 1]):
        return None
    return t - 1


def _infinitive(sent: lex.Sentence, t: int) -> list[int]:
    """Verbs the "to" at ``t`` opens: the next word, and past an adverb in "-ly" the word
    after it ("to promptly resend"); past a passive "be", its participle ("to be resent")."""
    toks = sent.tokens
    k = t + 1
    if k + 1 < len(toks) and toks[k].text == "be" and _inflected(toks[k + 1]) and not (
            _BREAK.search(_gap(sent, t, k + 1))):
        return [k + 1]
    if not _verbish(sent, k) or _BREAK.search(_gap(sent, t, k)):
        return []
    if toks[k].text.endswith("ly") and _verbish(sent, k + 1) and not _inflected(
            toks[k + 1]) and not _BREAK.search(_gap(sent, k, k + 1)):
        return [k, k + 1]
    return [k]


def _coordinated(sent: lex.Sentence, k: int, seen: dict[int, object]) -> list[int]:
    """Base verbs joined, clause after clause, to the framed verb ``k`` ("to resend the
    report and sign the form", "... and to sign the form"). A chain already read for an
    earlier frame (in ``seen``) is not read again."""
    toks = sent.tokens
    out: list[int] = []
    _lo, hi = _clause(sent, k)
    while hi + 1 < len(toks) and toks[hi].text in _JOINS and not _BREAK.search(
            _gap(sent, hi - 1, hi)):
        j = hi + 1
        if toks[j].text == "to" and j + 1 < len(toks):
            j += 1
        if (j in seen or _BREAK.search(_gap(sent, hi, j)) or toks[j].text in _CUTS
                or not _verbish(sent, j)
                or _inflected(toks[j]) or not _has_object(sent, j)):
            break
        out.append(j)
        _lo, hi = _clause(sent, j)
    return out


def _that_clause(sent: lex.Sentence, at: int) -> list[int]:
    """Verbs of the ``that`` clause opening at token ``at``."""
    toks = sent.tokens
    _lo, hi = _clause(sent, at + 1) if at + 1 < len(toks) else (at, at)
    found = [i for p in preds.predicates(sent) for i in [p.verb.index]
             if p.verb.kind == "word" and at < i < hi]
    # A pronoun subject and a base verb with an object ("that we disable the job") is the
    # clause's verb even when the predicate lexicon does not list it.
    k = at + 2
    if (not found and k < hi and toks[at + 1].text in _PRONOUNS and _verbish(sent, k)
            and not _inflected(toks[k]) and _has_object(sent, k)
            and not _BREAK.search(_gap(sent, at, k))):
        found.append(k)
    return found


def _inflected(tok: lex.Token) -> bool:
    word = tok.text
    return (len(word) > 4 and word.endswith("ed")) or word in slots._IRREGULAR or any(
        word.startswith(p) and word[len(p):] in slots._IRREGULAR for p in ("re", "un"))


def _gerund_frame(sent: lex.Sentence, k: int) -> tuple[int, str] | None:
    """The predicate governing a gerund such as "discussed delaying the launch"."""
    toks = sent.tokens
    j = k - 1
    if j >= 0 and toks[j].text.endswith("ly"):
        j -= 1
    topic = j >= 0 and toks[j].text in _GOVERNS
    if topic:
        j -= 1
    if j < 0 or _BREAK.search(_gap(sent, j, k)):
        return None
    words = _forms(toks[j])
    if words & _DELIBERATION or (
            topic and toks[j + 1].text == "about" and toks[j].text in _AUXILIARIES):
        return j, "discussion"
    if not topic and words & _LICENSE:
        return j, "approval"
    return None


@lru_cache(maxsize=4096)
def framed(sent: lex.Sentence) -> tuple[_Action, ...]:
    """The framed actions of ``sent`` (see the module docstring)."""
    toks = sent.tokens
    out: dict[int, _Action] = {}

    def add(k: int, f: int, cls: str, head: tuple[int, int] | None = None) -> None:
        if k not in out and toks[k].text not in _TO_FRAMES:
            out[k] = _Action(k, _surface(sent, k), _surface(sent, f), cls,
                             _parts(sent, k, f, head))

    for t, tok in enumerate(toks):
        word = tok.text
        if word == "to" and (verbs := _infinitive(sent, t)):
            found = _frame_before(sent, t)
            if found is not None:
                f, cls = found
            elif (p := _purpose_before(sent, t)) is not None and _has_object(sent, verbs[-1]):
                f, cls = p, "purpose"
            else:
                continue
            for k in verbs:
                add(k, f, cls)
            for k in _coordinated(sent, verbs[-1], out):
                add(k, f, cls, (f, t))
        elif word in _GERUND_FRAMES:
            k = t + 1
            if k < len(toks) and toks[k].text == "from":
                k += 1
            if k < len(toks) and toks[k].text.endswith("ing") and _verbish(sent, k) and not (
                    _BREAK.search(_gap(sent, t, k))):
                add(k, t, _GERUND_FRAMES[word])
        elif word.endswith("ing") and t not in out and _verbish(sent, t):
            found = _gerund_frame(sent, t)
            if found is not None:
                f, cls = found
                add(t, f, cls)
                for k in _coordinated(sent, t, out):
                    if not toks[k].text.endswith("ing"):
                        break
                    add(k, f, cls, (f, t))
        elif word in _FUTURE:
            k = t + 1
            while k < len(toks) and toks[k].text in _FUTURE_SKIP:
                k += 1
            if k < len(toks) and _verbish(sent, k) and not _inflected(toks[k]) and not (
                    _BREAK.search(_gap(sent, t, k))):
                add(k, t, "future")
        elif word in _THAT_FRAMES and t + 1 < len(toks) and toks[t + 1].text == "that" and (
                not _BREAK.search(_gap(sent, t, t + 1))):
            for k in _that_clause(sent, t + 1):
                add(k, t, _THAT_FRAMES[word])
    return tuple(out[k] for k in sorted(out))


@lru_cache(maxsize=4096)
def reported(sent: lex.Sentence) -> tuple[_Action, ...]:
    """Verbs ``sent`` reports done: inflected, unnegated, outside every frame and modal."""
    toks = sent.tokens
    inside = {a.index for a in framed(sent)}
    out = []
    for k, tok in enumerate(toks):
        if k in inside or sent.negated[k] or not tok.text.isalpha():
            continue
        prev = toks[k - 1].text if k else ""
        if prev in _DETERMINERS or prev in _PRONOUNS - {"we", "they", "i", "he", "she", "you",
                                                        "it"}:
            continue
        word = tok.text
        progressive = word.endswith("ing") and prev in _AUXILIARIES
        present = (word.endswith("s") and not word.endswith("ss") and k > 0
                   and (toks[k - 1].content or prev in _PRONOUNS or prev in _words("still also"))
                   and k + 1 < len(toks) and toks[k + 1].text in _DETERMINERS)
        if not (_inflected(tok) or progressive or present):
            continue
        if any(toks[j].text in _UNREAL for j in range(max(0, k - 2), k)):
            continue
        out.append(_Action(k, _surface(sent, k), "", "", _parts(sent, k)))
    return tuple(out)


def _shares(a: frozenset[str], b: frozenset[str]) -> bool:
    return not a or not b or _ANY in a or _ANY in b or _same(a, b)


def _rejected_noun(sent: lex.Sentence, f: int) -> int | None:
    """The word that rejects the frame noun at ``f`` ("scrapped the plan", "rejected the
    request"): an article, up to two modifiers, then a reversal; else ``None``."""
    toks = sent.tokens
    i = f - 1
    while i > 0 and f - i <= 3 and toks[i].text not in _DETERMINERS:
        i -= 1
    if i < 1 or toks[i].text not in _DETERMINERS or toks[i - 1].text not in _REVERSALS or any(
            _BREAK.search(_gap(sent, j, j + 1)) for j in range(i - 1, f)):
        return None
    return i - 1


@lru_cache(maxsize=4096)
def withheld(sent: lex.Sentence) -> tuple[_Action, ...]:
    """Actions ``sent`` refuses, denies, discontinues or rejects: the framed actions of a
    refusal or denial, a gerund after a verb of stopping or after "against", and a framed
    action whose frame noun a reversal governs ("cancelled the plan to build")."""
    toks = sent.tokens
    out: dict[int, _Action] = {}
    for act in framed(sent):
        if act.cls in _WITHHELD:
            out[act.index] = act
        elif (r := _frame_index(sent, act)) is not None:
            out[act.index] = act._replace(frame=_surface(sent, r), cls="rejected")
    for t, tok in enumerate(toks):
        k = t + 1
        if (tok.text in _ENDS or tok.text == _AGAINST) and k < len(toks) and k not in out and (
                toks[k].text.endswith("ing") and _verbish(sent, k)
                and not _BREAK.search(_gap(sent, t, k))):
            out[k] = _Action(k, _surface(sent, k), _surface(sent, t),
                             "rejected" if tok.text == _AGAINST else "discontinued",
                             _parts(sent, k, t))
    _taken_back(sent, out)
    return tuple(out[k] for k in sorted(out))


def _rule_phrase(sent: lex.Sentence, a: int, b: int) -> bool:
    """Tokens ``a:b`` are an article, up to two modifiers and a rule noun ("that rule",
    "the old request"): a name for an earlier request, plan or rule."""
    toks = sent.tokens
    return (1 < b - a <= 4 and toks[a].text in _DETERMINERS and toks[b - 1].text in _RULE_NOUNS
            and all(t.text.isalpha() and t.text not in slots._PREPOSITIONS
                    and t.text not in _CUTS for t in toks[a + 1:b - 1])
            and not any(_BREAK.search(_gap(sent, j, j + 1)) for j in range(a, b - 1)))


def _refers_back(sent: lex.Sentence, r: int) -> tuple[int, int] | None:
    """The span of the subject that a passive refusal or withdrawal at ``r`` governs, or
    ``(lo, lo)`` when the refusal points back to an earlier action of the sentence (bare,
    by a pronoun or by a rule noun: "but I refused", "we said no", "we turned them down",
    "the board rejected the request", "that rule was dropped"); else ``None``."""
    toks = sent.tokens
    word = toks[r].text
    if word == "longer" and r and toks[r - 1].text == "no" and r + 1 < len(toks):
        # A rule or an explicit reference back to it is the subject of
        # "that is no longer required" or "that rule no longer applies".
        if toks[r + 1].text not in {"required", "necessary", "needed", "applies", "binding"}:
            return None
        lo, _ = _clause(sent, r)
        end = r - 1
        if end > lo and toks[end - 1].text in _AUXILIARIES:
            end -= 1
        if (end == lo + 1 and toks[lo].text in _BACK_PRONOUNS) or _rule_phrase(sent, lo, end):
            return lo, lo
        return None
    if sent.negated[r]:
        return None
    lo, hi = _clause(sent, r)
    j = r + 1
    if word in _SAY:
        if j >= hi or toks[j].text != "no":
            return None
        j += 1
    elif j < hi and (toks[j].text == "to" or toks[j].text.endswith("ing")):
        return None  # a refusal with its own action ("refused to rename")
    down = False
    obj: list[int] = []
    for k in range(j, hi):
        if word in _TURN and toks[k].text == "down" and not down:
            down = True
            continue
        if toks[k].text in slots._PREPOSITIONS:
            break
        obj.append(k)
    strong = word in _REFUSE_BACK or word in _SAY or (word in _TURN and down)
    if not strong and word not in _WITHDRAW_BACK:
        return None
    a = r
    while a > lo and toks[a - 1].text in _AUXILIARIES | {"later", "subsequently"}:
        a -= 1
    if a < r and toks[a].text in _AUXILIARIES:  # the subject is what was withdrawn
        if obj or a == lo or word in _SAY or word in _TURN:
            return None
        if _rule_phrase(sent, lo, a) or (strong and a - lo == 1
                                          and toks[lo].text in _BACK_PRONOUNS):
            return lo, lo
        return lo, a
    if not obj:
        return (lo, lo) if strong else None
    if strong and all(toks[k].text in _PRONOUNS or toks[k].text in _BACK_PRONOUNS
                      for k in obj):
        return lo, lo
    end = obj[-1] + 1
    if end < hi and toks[end].text == "to":
        return None  # the rule noun's own infinitive ("rejected the request to remove")
    return (lo, lo) if _rule_phrase(sent, obj[0], end) else None


def _frame_at(sent: lex.Sentence, act: _Action) -> int:
    """Token index of ``act``'s frame word (the verb itself when none is found)."""
    for f in range(act.index - 1, -1, -1):
        if _surface(sent, f) == act.frame:
            return f
    return act.index


def _obligations(sent: lex.Sentence, inside: set[int]) -> list[tuple[int, int]]:
    """``(frame, verb)`` of each action a rule imposes: an infinitive after a verb of
    obligation ("had to badge", "required everyone to reset", with its joined verbs) or a
    base verb after "must" or "should"."""
    toks = sent.tokens
    out: list[tuple[int, int]] = []
    for t, tok in enumerate(toks):
        if tok.text == "to" and (verbs := _infinitive(sent, t)) and verbs[-1] not in inside:
            for i in range(t - 1, max(-1, t - 1 - _TO_WINDOW), -1):
                if _BREAK.search(_gap(sent, i, i + 1)) or toks[i].text == "to":
                    break
                if toks[i].text in _OBLIGE:
                    out.extend((i, k) for k in [*verbs, *_coordinated(sent, verbs[-1], {})])
                    break
        elif tok.text in _OBLIGE_MODALS:
            k = t + 1
            while k < len(toks) and toks[k].text in _FUTURE_SKIP:
                k += 1
            if (k < len(toks) and not sent.negated[k] and _verbish(sent, k)
                    and not _inflected(toks[k]) and not _BREAK.search(_gap(sent, t, k))):
                out.append((t, k))
    return out


def _taken_back(sent: lex.Sentence, out: dict[int, _Action]) -> None:
    """Add to ``out`` the actions a later clause refuses or withdraws (:func:`_refers_back`):
    the request, plan or rule of the nearest earlier frame, with each verb joined to it, or
    the framed action of a rule noun that a passive withdrawal governs ("the request to
    rename the folder was rejected"). One pass over the sentence after its frames."""
    toks = sent.tokens
    cues = _WITHDRAW_BACK | _TURN | _SAY | {"longer"}
    if not any(t.text in cues for t in toks):
        return
    acts = framed(sent)
    inside = {a.index for a in acts}
    # A decision, like a rule, may be withdrawn by name in a later clause.
    choices = [(j, j) for j, t in enumerate(toks) if j not in inside
               and _inflected(t) and _forms(t) & slots._CHOOSING]
    targets = sorted(choices +
                     [(a.index, _frame_at(sent, a)) for a in acts if a.cls in _BACK_CLASSES]
                     + [(k, f) for f, k in _obligations(sent, inside)])
    by_index = {a.index: a for a in acts}
    groups: dict[int, list[int]] = {}
    latest = -1
    pos = 0
    for r, tok in enumerate(toks):
        if tok.text not in cues:
            continue
        span = _refers_back(sent, r)
        if span is None:
            continue
        lo, a = span
        while pos < len(targets) and targets[pos][0] < lo:
            k, f = targets[pos]
            groups.setdefault(f, []).append(k)
            latest = max(latest, f)
            pos += 1
        if a > lo:  # a frame noun of the subject, with its own infinitive, is withdrawn
            chosen = [act.index for act in acts
                      if lo <= act.index < a and act.frame.lower() in _RULE_NOUNS
                      and lo <= _frame_at(sent, act) < act.index]
        else:
            chosen = groups.get(latest, [])
        for k in chosen:
            if k not in out:
                act = by_index.get(k)
                out[k] = _Action(k, _surface(sent, k), _surface(sent, r), "rejected",
                                 act.parts if act is not None else _parts(sent, k))


def _frame_index(sent: lex.Sentence, act: _Action) -> int | None:
    """Token index of ``act``'s frame noun, when a reversal governs it."""
    for f in range(act.index - 1, max(-1, act.index - 2 - _TO_WINDOW), -1):
        if _surface(sent, f) == act.frame:
            return _rejected_noun(sent, f)
    return None


def _literal_after(sent: lex.Sentence, k: int) -> bool:
    """A literal (a file, a host) is written right after token ``k``, before any next token:
    the only object of "Rename src/api.py." lies outside the token stream."""
    toks = sent.tokens
    end = toks[k + 1].start if k + 1 < len(toks) else len(sent.text)
    return any(toks[k].end <= lit.start and lit.end <= end
               and not sent.text[toks[k].end:lit.start].strip() for lit in sent.literals)


@lru_cache(maxsize=4096)
def commanded(sent: lex.Sentence) -> tuple[int, ...]:
    """Verbs ``sent`` instructs: an unnegated base form with an object (a word, or a file
    or other literal written right after it) that opens the sentence, past words of
    courtesy ("Please send the draft", "Just renew the lease", "Rename src/api.py"), or
    opens a clause after a join or a mark with an article or a literal after it ("..., so
    archive the receipts"). A framed verb is no command."""
    if sent.question:
        return ()
    toks = sent.tokens
    inside = {a.index for a in framed(sent)}
    out = []
    for k, tok in enumerate(toks):
        if (k in inside or sent.negated[k] or tok.text in _COURTESY or not _verbish(sent, k)
                or "base" not in slots._verb_forms(tok)):
            continue
        literal = _literal_after(sent, k)
        # "Turn on logging" and "log in to the dashboard" keep their
        # particle even though the same word elsewhere is a preposition.
        particle = (k + 2 < len(toks) and toks[k + 1].text in {"in", "on"}
                    and not _BREAK.search(_gap(sent, k, k + 2))
                    and (_has_object(sent, k + 1) or toks[k + 2].text == "to"))
        if not (literal or _has_object(sent, k) or particle):
            continue
        j = k - 1
        while j >= 0 and toks[j].text in _COURTESY and not _BREAK.search(_gap(sent, j, j + 1)):
            j -= 1
        # Without a literal, ``_has_object`` held: a token follows ``k``.
        if j < 0 or ((toks[j].text in _CUTS or _BREAK.search(_gap(sent, j, j + 1)))
                     and (literal or toks[k + 1].text in _DETERMINERS)):
            out.append(k)
    return tuple(out)


def _open_question(sent: lex.Sentence, j: int) -> int | None:
    """Token index of the "whether" or "if" whose open question holds the verb at ``j``
    ("whether to keep", "whether or not to keep", "deciding if we should disable"); "if"
    only after a word of deciding or not knowing (:data:`_OPEN_IF`). Else ``None``."""
    toks = sent.tokens
    i = j - 1
    while i >= 0 and j - i <= 4 and toks[i].text in _OPEN_SKIP:
        i -= 1
    if i < 0 or j - i > 4 or _BREAK.search(_gap(sent, i, j)):
        return None
    word = toks[i].text
    if word == "whether":
        return i
    if word == "if" and i and toks[i - 1].text in _OPEN_IF and not _BREAK.search(
            _gap(sent, i - 1, i)):
        return i
    return None


def _habit(sent: lex.Sentence, j: int) -> int | None:
    """Token index of the "used" of a former practice whose "to" opens the verb at ``j``
    ("We used to archive", "used to always archive"); ``None`` after "be" or "get" ("is
    used to compress" says what a tool does, "got used to" what one is accustomed to)."""
    toks = sent.tokens
    t = j - 1
    if t >= 0 and (toks[t].text.endswith("ly") or toks[t].text in {"always", "often"}):
        t -= 1
    if t < 1 or toks[t].text != "to" or toks[t - 1].text != "used" or _BREAK.search(
            _gap(sent, t - 1, j)):
        return None
    k = t - 2
    while k >= 0 and (toks[k].text.endswith("ly") or toks[k].text in {"always", "often"}):
        k -= 1
    return None if k >= 0 and toks[k].text in _NOT_HABIT else t - 1


def _former_at(sent: lex.Sentence, p: int) -> str | None:
    """The word that makes the mention at ``p`` a former option, else ``None``: the verb
    phrase of a former practice ("used to store images in Dropbox"), a copula that pairs
    it with "old", "former" or "previous" ("Elm was our old renderer") or a label that
    does ("Previous choice: Violet")."""
    toks = sent.tokens
    lo, hi = _clause(sent, p)
    for v in range(lo + 2, p):
        u = _habit(sent, v)
        if u is not None and u >= lo and not any(
                t.text in _HABIT_ENDS or t.text in _AUXILIARIES or _inflected(t)
                for t in toks[v + 1:p]):
            return _surface(sent, u)
    copulas = [c for c in range(lo, hi) if toks[c].text in _COPULA]
    for a in range(lo, hi):
        if toks[a].text in _FORMER and any(p < c < a or a < c < p for c in copulas):
            return _surface(sent, a)
    at = toks[p].start
    for f in fields.fields(sent):
        value = [v for v in f.value if not v.stop]
        if (f.strict and value and f.label_text.split()[0].casefold() in _FORMER
                and value[0].start <= at < value[-1].end):
            return f.label_text.split()[0]
    return None


def _former_use(held: lex.Sentence, orders: lex.Sentence, k: int,
                obj: frozenset[str] | None) -> str | None:
    """The word that makes every mention in ``held`` of the object of the use command at
    ``k`` of ``orders`` a former option (:func:`_former_at`): "We used to keep the
    invoices in Airtable" is no instruction to use Airtable. ``None`` when one mention is
    current ("... but now use Airtable"), the object is not all written, or the command
    does not select an option to use."""
    if not obj or not slots._actions(orders.tokens[k]) & slots._CHOSEN_USE:
        return None
    toks = held.tokens
    spots = [j for j, t in enumerate(toks) if t.content and _same(frozenset({t.stem}), obj)]
    named = {x for x in obj if ":" not in x}
    if not spots or not all(any(_same(frozenset({x}), frozenset({toks[j].stem})) for j in spots)
                            for x in named):
        return None
    found = [_former_at(held, j) for j in spots]
    return found[0] if all(found) else None


def _unsettled_at(sent: lex.Sentence, j: int, acts: dict[int, _Action],
                  orders: frozenset[int]) -> str | None:
    """The word that leaves the verb at ``j`` unsettled, else ``None`` (on doubt): a plan,
    wish or attempt not decided ("planned to rename", "tried to unblock"); a request whose
    written addressee is not the reader ("asked the courier to redeliver"); "whether to";
    a gerund that completes another verb or is a subject ("considered pruning", "thought
    about muting", "Mirroring the uploads was rejected"), unless the command is to start
    or continue it ("Keep polling"); a past or participle that reports a change ("archived
    the ledger", "was renamed"); an open question, even under a decision ("not yet decided
    whether to keep"), or a former practice ("used to archive")."""
    toks = sent.tokens
    for at in (_open_question(sent, j), _habit(sent, j)):
        if at is not None:
            return _surface(sent, at)
    act = acts.get(j)
    if act is not None:
        frame = act.frame.lower()
        if act.cls == "request":
            f = next((i for i in range(j - 1, -1, -1) if toks[i].text == frame), j)
            between = toks[f + 1:j]
            third = any(t.content and t.text not in _PRONOUNS for t in between) and not any(
                t.text in _READER or t.text == "by" for t in between)
            return act.frame if third else None
        return act.frame if act.cls in _UNSETTLED and frame not in _DECIDED else None
    if j >= 2 and toks[j - 1].text == "to" and toks[j - 2].text == "whether":
        return _surface(sent, j - 2)
    if (j >= 3 and toks[j - 1].text == "to" and toks[j - 2].content
            and toks[j - 3].text in _DETERMINERS and not _BREAK.search(_gap(sent, j - 3, j))):
        return _surface(sent, j - 2)  # a noun's infinitive ("the idea to rebuild")
    prev = toks[j - 1].text if j else ""
    if prev in _DETERMINERS:
        return None  # a noun or an adjective ("the archived ledger", "the mirroring")
    forms = slots._verb_forms(toks[j])
    if "ing" in forms:
        g = j - 2 if prev in _GOVERNS else j - 1
        if g >= 0 and toks[g].text in {"prefer", "prefers"} and not sent.negated[g]:
            return None
        if g in orders and toks[g].text in _PERFORM:
            return None
        return _surface(sent, g if g >= 0 else j)
    if forms & {"past", "part"} and "base" not in forms:
        # "run", "read", "set" may as well be commands after a fronted phrase.
        return _surface(sent, j)
    return None


def _unsettled(sent: lex.Sentence, forms: frozenset[str],
               obj: frozenset[str] | None) -> str | None:
    """The word that leaves unsettled every mention in ``sent`` of the action of family
    ``forms`` on ``obj`` (:func:`_unsettled_at`); ``None`` when one may settle it or none
    is written."""
    found = [j for j in range(len(sent.tokens)) if _gives(sent, j, forms, obj)]
    if not found:
        return None
    acts = {a.index: a for a in framed(sent)}
    orders = frozenset(commanded(sent))
    words = [_unsettled_at(sent, j, acts, orders) for j in found]
    return words[0] if all(words) else None


def _same_object(a: frozenset[str] | None, b: frozenset[str] | None) -> bool:
    """Two written objects that may be one: either left open, or one covers the other."""
    return (a is None or not a or b is None or not b
            or (_same(a, b) and (_covered(a, b) or _covered(b, a))))


def _gives(sent: lex.Sentence, j: int, forms: frozenset[str],
           obj: frozenset[str] | None) -> bool:
    """The verb at ``j`` is of the family ``forms`` with an object that may be ``obj``."""
    return _same(forms, _forms(sent.tokens[j])) and _same_object(obj, _roles(sent, j)[1])


def _licensed(sent: lex.Sentence, j: int, forms: frozenset[str],
              obj: frozenset[str] | None) -> bool:
    """The verb at ``j`` approves or adopts what a command of the family ``forms`` would use,
    on an object that may be ``obj`` ("approve the new schema" for "Use the new schema")."""
    return (_same(forms, _LICENSED) and _same(_forms(sent.tokens[j]), _LICENSE | slots._CHOOSING)
            and _same_object(obj, _roles(sent, j)[1]))


def _orders(sent: lex.Sentence) -> tuple[int, ...]:
    """:func:`commanded`, and a base verb that opens the sentence past words of courtesy
    with a direction after it ("Move to the cloud", "Upgrade to the new server"): a
    command with no object, read here only."""
    out = commanded(sent)
    toks = sent.tokens
    k = 0
    while (k + 1 < len(toks) and toks[k].text in _COURTESY
           and not _BREAK.search(_gap(sent, k, k + 1))):
        k += 1
    if (sent.question or k in out or k + 2 >= len(toks) or toks[k + 1].text not in _TOWARD
            or sent.negated[k] or not _verbish(sent, k) or _inflected(toks[k])
            or "base" not in slots._verb_forms(toks[k]) or k in {a.index for a in framed(sent)}
            or _BREAK.search(_gap(sent, k, k + 2))):
        return out
    return tuple(sorted((*out, k)))


def _nominal_of(sent: lex.Sentence, j: int, orders: lex.Sentence, k: int) -> bool:
    """The token ``j`` of ``sent`` names as a noun the action of the command at ``k`` of
    ``orders``: the same word after an article or before "of" ("a move", "an update of"),
    a noun derived from it ("migration", "removal", "closure", "expansion") or its verb and
    particle written as one word ("rollback", "cleanup")."""
    toks, word = sent.tokens, sent.tokens[j].text
    verb = orders.tokens[k]
    if (k + 1 < len(orders.tokens) and orders.tokens[k + 1].text in _PARTICLES
            and not _BREAK.search(_gap(orders, k, k + 1))
            and word == verb.text + orders.tokens[k + 1].text):
        return True
    stems = _forms(verb)
    for end in _NOMINAL_ENDS:
        base = word[:-len(end)]
        if word.endswith(end) and len(base) >= 4 and any(
                v == base or (v.startswith(base) and len(v) - len(base) <= 1) for v in stems):
            return True
    verb_forms = slots._verb_forms(toks[j])
    if not _same(stems, _forms(toks[j])) or "ing" in verb_forms or _inflected(toks[j]):
        return False
    # An unpunctuated condition can end just before a verb whose only
    # object is a file. The file is absent from the word-token stream.
    if j and toks[j - 1].text not in _DETERMINERS and _literal_after(sent, j):
        return False
    if j + 1 < len(toks) and toks[j + 1].text == "of":
        return True
    # The head of its noun phrase: a word after it makes it a modifier ("the read timeout")
    # or a verb ("the replica uses port 6432"); a third-person form needs its article.
    # A new article opens the verb's object after a fronted clause, even
    # without a comma ("after the auditor checks the draft send the form").
    if (j + 1 < len(toks) and (toks[j + 1].content or toks[j + 1].text in _DETERMINERS)
            and not _BREAK.search(_gap(sent, j, j + 1))):
        return False
    i = j - 1
    while (i >= 0 and j - i <= (1 if "s" in verb_forms else 3)
           and toks[i].text not in _DETERMINERS and toks[i].content):
        i -= 1
    return i >= 0 and toks[i].text in _DETERMINERS and not any(
        _BREAK.search(_gap(sent, x, x + 1)) for x in range(i, j))


def _nominal_object(sent: lex.Sentence, j: int) -> frozenset[str] | None:
    """The written object of the nominal action at ``j``: its "of" phrase up to the next
    preposition ("the removal of staging from ..."); ``None`` (open) when none is written."""
    toks = sent.tokens
    if j + 1 >= len(toks) or toks[j + 1].text != "of":
        return None
    _lo, hi = _clause(sent, j)
    out = set()
    for t in toks[j + 2:hi]:
        if t.text in slots._PREPOSITIONS or t.text == "to":
            break
        if t.content:
            out.add(t.stem)
    return frozenset(out) or None


def _affirms(sent: lex.Sentence, j: int) -> bool:
    """A word of the clause of the nominal action at ``j`` settles it: an unnegated approval
    or decision not itself refused, planned or turned "against" ("approved the move", "the
    removal was approved", "decided on a migration", "voted for"), or an opening command to
    perform it ("Proceed with the upgrade", "Start the installation"); and no later word of
    the sentence withdraws it ("approved the move but later reversed it")."""
    toks = sent.tokens
    lo, hi = _clause(sent, j)
    held = {a.index for a in withheld(sent)}
    acts = {a.index: a for a in framed(sent)}
    first = 0
    while first < len(toks) and toks[first].text in _COURTESY:
        first += 1
    for i in range(lo, hi):
        if i == j or sent.negated[i] or i in held or not toks[i].text.isalpha():
            continue
        act = acts.get(i)
        if act is not None and act.cls in _UNSETTLED and act.frame.lower() not in _DECIDED:
            continue
        nxt = toks[i + 1].text if i + 1 < len(toks) else ""
        forms = _forms(toks[i])
        if nxt == _AGAINST or not (
                _same(forms, _AFFIRM) or (nxt == "for" and _same(forms, _VOTE))
                or (i == first and _same(forms, _PROCEED))):
            continue
        return not any(_withdraws(sent, r) for r in range(i + 1, len(toks)))
    return False


def _withdraws(sent: lex.Sentence, r: int) -> bool:
    """The token ``r`` refuses or withdraws what came before it: bare at the end of its
    clause, or with a pronoun or "against" after it ("rejected it", "voted against it")."""
    toks = sent.tokens
    if sent.negated[r] or (toks[r].text not in _WITHDRAW_BACK and toks[r].text != _AGAINST):
        return False
    _lo, hi = _clause(sent, r)
    return r + 1 >= hi or toks[r + 1].text in _BACK_PRONOUNS or toks[r + 1].text == _AGAINST


def _nominal_unsettled(held: lex.Sentence, orders: lex.Sentence, k: int,
                       obj: frozenset[str] | None) -> str | None:
    """The word that governs a nominal action of ``held`` that is the command at ``k`` of
    ``orders`` and that nothing settles (:func:`_affirms`): a discussion, a proposal, a
    comparison, a refusal or a bare mention of "a move" is no instruction to move. ``None``
    when ``held`` also writes that action as a verb (left to :func:`_unsettled`), when one
    mention is settled, or when none is written."""
    toks = held.tokens
    forms = _forms(orders.tokens[k])
    if any(_gives(held, j, forms, obj) and not _nominal_of(held, j, orders, k)
           for j in range(len(toks))):
        return None
    found = [j for j in range(len(toks)) if _nominal_of(held, j, orders, k)
             and _same_object(obj, _nominal_object(held, j))]
    if not found or any(_affirms(held, j) for j in found):
        return None
    # A time phrase ("twice daily", "after 2 days") or a field label
    # ("owner of the project: ...") may also open the restatement.
    head = orders.tokens[k]
    if head.text in lex._ORDER_TIMED or head.text in timing._ADVERBS:
        return None
    if any(f.strict and f.start == head.start and head.stem in f.label
           for f in fields.fields(orders)):
        return None
    j = found[0]
    lo, hi = _clause(held, j)
    before = [i for i in range(lo, j) if toks[i].content and toks[i].text.isalpha()]
    after = [i for i in range(j + 1, hi) if toks[i].content and toks[i].text.isalpha()]
    return _surface(held, before[-1] if before else after[-1] if after else j)


def _past_use_of_other(held: lex.Sentence, orders: lex.Sentence, k: int,
                       obj: frozenset[str] | None, frame: str) -> bool:
    """A past passive use names its object before the verb. In "A was used until
    B replaced A" that history concerns A alone. Only a settled selection of
    the command's complete object can supply the instruction to use B.
    """
    if not obj or not slots._actions(orders.tokens[k]) & slots._CHOSEN_USE:
        return False
    from aitopsy.policy import support_assignments as assignments

    if assignments.replacement_use(orders, held) is not True:
        return False
    toks = held.tokens
    return any(j and t.text == frame.casefold() and toks[j - 1].text in {"was", "were"}
               and "part" in slots._verb_forms(t) and not _same_object(obj, _roles(held, j)[0])
               for j, t in enumerate(toks))


def _command_shifts(stated: lex.Sentence, cited: lex.Sentence
                    ) -> list[tuple[str, tuple[str, str]]]:
    """A command of an action the other sentence withholds (:func:`withheld`): ``dropped``
    when ``stated`` commands it, ``added`` when ``stated`` withholds a cited command. The
    side that withholds may also command or (when cited) report the same action done on
    the same object; then it gives that action and nothing shifts. A command that the cited
    sentence only plans, weighs, asks of someone else, asks whether to do or reports done
    (:func:`_unsettled`) is ``dropped`` too, unless the cited sentence commands it."""
    out: list[tuple[str, tuple[str, str]]] = []
    for orders, held, kind in ((stated, cited, "dropped"), (cited, stated, "added")):
        withheld_acts = withheld(held)
        if not withheld_acts and kind == "added":
            continue
        for k in _orders(orders):
            forms = _forms(orders.tokens[k])
            obj = _roles(orders, k)[1]
            if any(_gives(held, j, forms, obj) for j in _orders(held)):
                continue
            match = [a for a in withheld_acts if _gives(held, a.index, forms, obj)
                     or _licensed(held, a.index, forms, obj)]
            if match:
                if kind == "dropped" and any(
                        _gives(held, r.index, forms, obj) for r in reported(held)):
                    continue
                out.append((kind, (match[0].frame, _surface(orders, k))))
            elif kind == "dropped":
                frame = _unsettled(held, forms, obj)
                if frame and _past_use_of_other(held, orders, k, obj, frame):
                    frame = None
                frame = (frame or _nominal_unsettled(held, orders, k, obj)
                         or _former_use(held, orders, k, obj))
                if frame:
                    out.append((kind, (frame, _surface(orders, k))))
    return out


def intent_shifts(stated: lex.Sentence, cited: lex.Sentence
                  ) -> tuple[tuple[str, tuple[str, str]], ...]:
    """``(kind, (frame, verb))`` for each action ``stated`` reports, frames or reframes
    unlike ``cited``: ``dropped`` (a framed action reported done, or a withheld action
    commanded), ``added`` (a reported action framed, or a commanded action withheld) or
    ``exchange`` (another class of frame)."""
    if stated.text == cited.text or stated.question:
        return ()
    out: list[tuple[str, tuple[str, str]]] = _command_shifts(stated, cited)
    mine_f, theirs_f = framed(stated), framed(cited)
    if not (mine_f or theirs_f):
        return tuple(out)
    mine_r, theirs_r = reported(stated), reported(cited)
    for act in mine_r:
        forms = _forms(stated.tokens[act.index])
        bound = [f for f in theirs_f if _same(forms, _forms(cited.tokens[f.index]))
                 and _shares(act.parts, f.parts)]
        if not bound:
            continue
        # The cited report of the same verb covers this one only for its own written subject
        # and object ("planned to sign the budget but signed the contract").
        roles = _roles(stated, act.index)
        done = any(_same(forms, _forms(cited.tokens[r.index])) and _shares(act.parts, r.parts)
                   and _fits(act.parts, roles, _roles(cited, r.index)) for r in theirs_r)
        if not done:
            out.append(("dropped", (bound[0].frame, act.surface)))
    for act in mine_f:
        forms = _forms(stated.tokens[act.index])
        roles = _roles(stated, act.index)
        obj = roles[1]
        # A frame of the same verb on another written object is not this frame.
        same = [f for f in theirs_f if _same(forms, _forms(cited.tokens[f.index])) and (
            obj is None or not obj or (o := _roles(cited, f.index)[1]) is None or not o
            or (_same(obj, o) and _covered(obj, o)))]
        if same:
            if all(f.cls != act.cls and frozenset({f.cls, act.cls}) not in _KIN for f in same
                   ) and act.cls != "purpose" and all(f.cls != "purpose" for f in same):
                out.append(("exchange", (same[0].frame, act.frame)))
            continue
        # Only a cited report of this verb for the same written subject and object is the
        # action this statement frames ("pruned the roses" is no plan to prune the hedge).
        if any(_same(forms, _forms(cited.tokens[r.index])) and _shares(act.parts, r.parts)
               and _fits(act.parts, roles, _roles(cited, r.index)) for r in theirs_r):
            out.append(("added", (act.frame, act.surface)))
    return tuple(out)


__all__ = ["commanded", "framed", "intent_shifts", "reported", "withheld"]
