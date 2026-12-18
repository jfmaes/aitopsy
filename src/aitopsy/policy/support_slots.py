"""In-place substitutions between a statement and the cited sentence it restates.

A bag of shared words cannot see that "signed by the gateway key" became "signed by the
merchant key": nearly every word is still there. This module aligns a statement sentence
with the cited sentence (stdlib :mod:`difflib` over words, values and clause marks) and
reports the edits that keep the frame of a sentence while changing what it is about:

* a *substitution* (:func:`substitution`): cited content words replaced in place by words
  that no cited sentence uses, between the same neighbours ("the western datacenter" ->
  "the eastern datacenter", "student subscribers" -> "corporate subscribers", "point the
  tests at the sandbox cluster" -> "... at the production cluster", "importes netos" ->
  "importes brutos", "reads the settings" -> "requires the settings", "reviewed by one
  editor" -> "reviewed by one manager"). The comparison is by position, not by
  vocabulary: it reads every language the same way, and no synonym list can make two
  nouns agree. Three more edits of a nearly verbatim clause count as substitutions:
  - a verb exchanged for one that names another action, as the predicate of the same
    subject ("drops the entries" -> "renames the entries", "deletes the records" ->
    "uploads the records", "uses the ledger" -> "deletes the ledger"). A generic verb
    ("uses", "runs", "sets", "gets") is compared in both directions wherever the clause is
    complete ("deletes the records" -> "uses the records", "checks the report" -> "runs
    the report", "limits approvals" -> "sets approvals"), and a verb that moves data in or
    out ("uploads", "downloads", "imports") restates an undirected copy, transfer or
    retrieval only where both sentences state its route ("copies the local database" is
    not "uploads the local database"). Each sentence reads the verb as a predicate in
    every grammatical form: after a plural or joined subject ("the workers in src/x.py
    use" -> "delete", "Clients and workers use"), after an auxiliary that takes its form
    ("is used" -> "is uploaded", "is using" -> "is purging", "has used", "should have
    been used", "was not used", "isn't used", "doesn't use"), inside a verb group the
    statement rewrites, also after an ordinary noun subject ("is using the table" ->
    "purges the table", "The exporter has retained" -> "The exporter purged", "does not
    keep" -> "never deletes"), after an adverb, when joined to an earlier verb ("reads and
    uses" -> "reads and deletes") and opening a clause ("In staging, use ..."). A noun
    written like a verb stays a noun: "the nightly runs fail", "the test set covers", "the
    use of";
  - a new modifier inserted before a cited noun, which restricts what the clause is about
    ("accepts orders" -> "accepts wholesale orders", "the review" -> "the final review");
  - a cited word replaced by a universal quantifier or by a broader phrase, which widens
    where the clause applies ("in Spain" -> "in all countries", "the Frankfurt region" ->
    "any region", "for customers in Portugal" -> "for customers worldwide");
* a *dropped place* (:func:`dropped_place`): a named place, platform or group cut out of
  the clause the statement restates ("for customers in Portugal" -> "for customers",
  "never use src/x.py on Windows" -> "never use src/x.py");
* a *scope change* (:func:`scope_change`): a deployment stage, environment, region,
  jurisdiction, day or time window (:func:`scope_terms`: "in staging", "to prod", "in CI",
  "in the EU", "in the western datacenter", "on weekdays", "during business hours")
  dropped from the clause the statement restates, replaced (also with another
  preposition: "in staging" -> "on development"), inverted ("in the EU" -> "outside the
  EU") or widened ("in staging" -> "in staging and production");
* an *exchange* (:func:`exchange`): two cited words, anchors or phrases of up to three
  words that trade places in one clause, so the actor becomes the recipient ("the
  importer notifies the exporter" -> "the exporter notifies the importer", "Alice
  approves the request from Bob" -> "Bob approves the request from Alice", "the vendor
  manager notifies the account officer" -> "the account officer notifies the vendor
  manager"). Members of one list ("lint and tests") may be reordered, and a change of
  voice ("the batch is reviewed by the editor") is not an exchange;
* a *polar edit* (:func:`polar_edit`): an in-place change that flips the negation of the
  words after it ("sent without a signature" -> "sent with a signature", "ohne" -> "mit",
  "turn off" -> "turn on") or exchanges a polar particle ("on"/"off", "in"/"out",
  "all"/"some", "con"/"sin").

Still allowed: reordering, shortening, dropping words other than a named place or a
scope (a scope may move, or be named by a path: "Run the smoke tests in ci/smoke.yml in
CI" -> "... in ci/smoke.yml"; a format, a purpose and the date of a past event are no
scope), adding words that replace nothing
and restrict no cited noun ("the job in src/x.py" for "src/x.py", "the worker silently
drops rows" for "the worker drops rows"), inflections and derivations of a cited word
("deploy"/"deployment", "keep"/"kept"), articles and determiners, an acronym used as a
label ("the cache TTL" for "the cache layer ... expires entries"), a clause rebuilt around
another subject or auxiliary ("I updated the import" -> "fix imports"), an instruction
restated as an account of the same action or of a discussion of it ("Keep X" -> "Kept X",
"Keep X" -> "Discussed X"), the wording of a qualifier, comparator or reporting verb
within its class ("occasionally"/"sometimes", "exceeds"/"above", "saying"/"claiming"), one
common English verb for another *of the same action* as the predicate of the same subject
("lib/x.py handles UTF-8" -> "lib/x.py supports UTF-8", "stores a copy" -> "saves a
copy", "drops items" -> "removes items"; never a polar pair such as "keeps"/"deletes"),
a generic verb on a short topic ("Verify wal backup" -> "Use wal backup"),
identifiers (compared by the identifier check) and any word a cited sentence uses
elsewhere, as often as the statement uses it: a word of the same family kept elsewhere
("the audit report") never stands for the cited word it replaced ("to the auditor" ->
"to the customer"), and a word the cited sentences say once is not new only once ("to
the customer" -> "to the auditor" beside "the audit report" is new). A noun or modifier
put in a cited one's place is refused even when it is a synonym ("the replica database"
-> "the secondary database"): a lexical check cannot tell a synonym from a different
subject, and a different subject is the error that matters.
The action classes (:data:`_ACTION_CLASSES`) are near-synonym groups of common English
verbs, one line per sense; other languages are compared strictly.

Cost: one alignment per statement sentence and best-aligned cited sentence, quadratic at
worst in two bounded sentences; slots, alignments and sentence vocabularies are memoized
per analysed sentence, and reading a verb's clause looks at a bounded number of slots
(:data:`_GROUP_SPAN`, :data:`_SUBJECT_SPAN`, :data:`_OBJECT_SPAN`).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
from typing import NamedTuple

from aitopsy.policy import support_abbreviations as abbreviations
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy.support_time import left_out_with_its_clause, past_account

_MARK_RE = re.compile(r"[,;:()]|\s-\s")
# Articles, determiners and possessives (English, French, Spanish, Portuguese, German,
# Italian): exchanging one rewords a phrase without changing what it names. Quantifiers
# ("all", "some") and pronouns ("I", "we") are not light.
_LIGHT = frozenset(re.findall(r"\S+", """
a an the this that these those our your my their its his her
le la les un une des du de au aux ce cet cette ces son sa ses leur leurs notre nos votre vos
mon ma mes el los las una unos unas lo al del este esta estos estas ese esa esos esas su sus
o os as um uma uns umas do da dos das na nas ao aos à às em esse essa esses essas seu sua
seus suas der die das den dem ein eine einen einem einer eines dieser diese dieses il gli
uno della dei degli delle dello alla ai agli alle nel nella nei negli nelle questo questa
questi queste
"""))
# English prepositions and quantifying determiners. A quantifier that opens a phrase inside
# an edit ("all countries") belongs to that phrase, and so does a preposition when the
# cited side of the edit names a place ("in Spain" -> "worldwide"): neither marks a clause
# rebuilt around a new subject or auxiliary. Other prepositions ("works" -> "for staging"),
# pronouns, auxiliaries, modals, conjunctions, negators and the particle of a phrasal verb
# ("shut down", "turn on") still do.
_PREPOSITIONS = frozenset(re.findall(r"\S+", """
in on at for from into onto with within by via across through throughout over under inside
outside around about between among beyond behind per during toward towards
"""))
_QUANTIFIERS = frozenset(re.findall(r"\S+", "all every each any some both many most few"))
# A cited word replaced by one of these widens the scope of the clause ("any region").
_UNIVERSAL = frozenset(re.findall(r"\S+", "all every each any"))
# Quantity words written as content words: a quantifier exchanged for one of them is a
# shift of force (:mod:`aitopsy.policy.support_force`), not a widened place or group.
_QUANTITY_WORDS = _QUANTIFIERS | frozenset(re.findall(r"\S+", """
several numerous multiple various certain majority single one
"""))
# Linking verbs inserted before a cited word make it a predicate ("migrations stay
# idempotent" for "keep migrations idempotent"); they modify no noun.
_LINKING = frozenset(re.findall(r"\S+", """
stay stays stayed remain remains remained become becomes became seem seems seemed appear
appears appeared keep keeps kept turn turns turned grow grows grew
"""))
_OUTCOME_WORDS = lex.SUCCESS_WORDS | lex.FAILURE_WORDS | lex.COMPLETION_WORDS
# Particles whose exchange in place reverses a statement without a negation word.
_POLAR = (("on", "off"), ("in", "out"), ("all", "some"), ("every", "some"), ("con", "sin"))
POLAR_PAIRS = frozenset({*_POLAR, *((b, a) for a, b in _POLAR)})
_MAX_SIDE = 3  # content slots per side of one in-place edit
_MIN_FRAME = 2  # identical slots around an edit (both sides together) that make it in place
# Irregular English inflections: "kept" restates "keep", it does not replace it. Regular
# inflections and derivations share a stem or a word family (see ``_variant``).
_IRREGULAR = dict(pair.split(":") for pair in re.findall(r"\S+", """
kept:keep ran:run sent:send built:build wrote:write written:write made:make took:take
taken:take gave:give given:give found:find held:hold left:leave lost:lose meant:mean
paid:pay said:say saw:see seen:see sold:sell spent:spend stood:stand told:tell
thought:think began:begin begun:begin broke:break broken:break brought:bring bought:buy
caught:catch chose:choose chosen:choose drew:draw drawn:draw drove:drive driven:drive
fell:fall fallen:fall felt:feel forgot:forget forgotten:forget froze:freeze frozen:freeze
grew:grow grown:grow hid:hide hidden:hide hung:hang knew:know known:know led:lead
rode:ride ridden:ride rose:rise risen:rise shook:shake shaken:shake shot:shoot
showed:show shown:show sat:sit slept:sleep spoke:speak spoken:speak stole:steal
stolen:steal stuck:stick struck:strike threw:throw thrown:throw woke:wake woken:wake
wore:wear worn:wear won:win fed:feed fled:flee dealt:deal dug:dig done:do
rebuilt:rebuild rewrote:rewrite rewritten:rewrite overrode:override overridden:override
undid:undo undone:undo withdrew:withdraw withdrawn:withdraw spun:spin swept:sweep
taught:teach understood:understand went:go gone:go came:come became:become got:get
gotten:get ate:eat eaten:eat did:do had:have
"""))


# Common English action verbs (base forms) in near-synonym classes, one line per sense of
# a verb. Exchanging two verbs that share a line, right after the subject, rewords the
# predicate ("lib/x.py handles UTF-8" -> "lib/x.py supports UTF-8"); two verbs that share
# none name different actions ("drops entries" -> "renames entries", "sends the report"
# -> "deletes the report"). A verb on a line of its own has no synonym here. The mood and
# the outcome of the predicate are compared by the modality, outcome and polarity checks,
# and polar pairs never count as a rewording. A line never mixes a verb that moves data
# across a boundary ("upload", "download", "import") with one that names no direction or
# stays local ("copy", "get", "load", "read"): those are compared by :func:`_same_route`.
# A phrasal verb whose sense is not its bare verb's is listed as one word ("calloff" is a
# cancellation, never a call; "ruleout", "turndown" a refusal): see :func:`_relation_actions`.
_ACTION_CLASSES = tuple(tuple(line.split()) for line in """
handle process manage treat
handle support
handle catch trap
support accept
accept allow permit admit enable activate
show display render present print output list draw
list enumerate
send transmit dispatch deliver forward emit post submit
send upload push
download fetch pull
fetch retrieve get obtain
receive get obtain
read load parse
load import ingest
write save store persist dump
export dump
keep retain hold preserve store save maintain
log record track trace report
remove delete drop discard purge erase prune evict wipe eliminate uninstall
remove strip trim
clear flush empty reset purge clean
create generate build produce make construct add
add insert append include
start launch begin initiate spawn boot
run execute perform invoke launch start
call invoke trigger fire
stop halt terminate kill end shut abort cancel calloff
pause suspend freeze
resume continue
restart reboot relaunch
check verify validate test inspect examine audit review scan assess analyze analyse
monitor watch observe track
compute calculate derive evaluate determine
count tally
measure gauge
update modify change edit alter adjust tweak amend revise patch set
fix repair patch resolve correct solve
set configure define assign specify
limit cap restrict constrain throttle
use utilize employ leverage reuse
apply run execute
query search lookup look find
find locate detect discover identify spot
convert transform translate map
encode serialize marshal format
decode deserialize unmarshal parse
compress zip pack
decompress unzip unpack extract
copy duplicate clone replicate
move transfer relocate migrate shift
sync synchronize mirror replicate
merge combine join unify consolidate
split divide partition separate shard
deploy release ship publish roll
install setup
upgrade update bump
downgrade revert rollback
revert rollback undo restore
restore recover
wrap encapsulate enclose
lock acquire
unlock release free
release free deallocate
block refuse reject deny forbid prohibit prevent decline turndown ruleout
grant give award
revoke withdraw rescind
allocate assign reserve
rotate renew regenerate
refresh reload renew
notify alert warn inform message
raise throw
attach bind link
connect link
detach unbind unlink disconnect
wait sleep
retry repeat rerun redo
try attempt
cache memoize
index catalog
filter select screen
sort order rank arrange
group cluster bucket
aggregate collect gather accumulate combine
summarize condense reduce
describe explain document outline detail cover
expose serve provide offer publish host
contain include hold cover have
want wish
do perform
go
schedule plan queue
queue enqueue
route direct redirect forward steer
ignore omit skip disregard bypass exclude
disable deactivate
open
close
expire
hash
sign
stream
batch
poll
archive
encrypt
decrypt
mount
unmount
rename
exercise
""".strip().splitlines())
# Verbs that report talking about an action rather than acting: "Keep the migrations
# idempotent" may be restated as "Discussed the migrations", never as "Purged them".
_DISCOURSE = frozenset(lex.stem(w) for w in re.findall(r"\S+", """
discuss mention describe explain note consider propose suggest recommend request ask plan
decide agree debate address
"""))
# Common verbs the tokenizer reads as stop words ("uses", "sets", "runs"). They are still
# the predicate of their subject: a verb put in their place is compared like any other.
_STOP_VERBS = {form: base for base, written in (
    ("use", "use uses used using"), ("set", "set sets setting"),
    ("run", "run runs ran running"), ("make", "make makes made making"),
    ("get", "get gets got gotten"), ("try", "try tries tried"), ("look", "look looks"),
    ("have", "have has had having"), ("do", "do does did done doing"),
    ("want", "want wants wanted"), ("go", "go goes went going"),
) for form in written.split()}


def _inflections(base: str) -> set[str]:
    """Regular inflections of an English verb ("drop": drops, dropped, dropping).

    Doubled and plain forms are both listed; only their stems are kept, so a form that
    English never writes adds nothing but the stem of a real one.
    """
    out = {base}
    if len(base) > 2 and base.endswith("y") and base[-2] not in "aeiou":
        return out | {base[:-1] + "ies", base[:-1] + "ied", base + "ing"}
    out.add(base + ("es" if base.endswith(("s", "sh", "ch", "x", "z", "o")) else "s"))
    out.add(base + "d" if base.endswith("e") else base + "ed")
    out.add((base[:-1] if base.endswith("e") and not base.endswith("ee") else base) + "ing")
    out |= {base + base[-1] + "ed", base + base[-1] + "ing"}
    return out


def _action_index() -> dict[str, frozenset[int]]:
    found: dict[str, set[int]] = {}
    for number, words in enumerate(_ACTION_CLASSES):
        for base in words:
            for form in _inflections(base):
                found.setdefault(lex.stem(form), set()).add(number)
    return {key: frozenset(value) for key, value in found.items()}


_ACTION_OF = _action_index()


def _route_index() -> dict[str, str]:
    found: dict[str, str] = {}
    for kind, words in _ROUTES:
        for base in words.split():
            for form in _inflections(base):
                found.setdefault(lex.stem(form), kind)
    return found


_POLAR_VERB_PAIRS = [pair.split(":") for pair in re.findall(r"\S+", """
send:receive create:delete create:destroy create:drop create:remove add:drop add:delete
insert:delete keep:delete keep:remove keep:drop keep:discard keep:purge retain:delete
retain:remove retain:discard retain:purge retain:drop preserve:delete preserve:discard
save:discard save:delete store:discard store:delete grow:shrink expand:collapse begin:end
enter:exit raise:lower increase:reduce raise:reduce accept:refuse include:omit
include:skip encrypt:hash compress:expand grant:deny lock:release
""")]
# Exchanged in place these reverse an action, whatever the classes above say (contrast and
# opposite pairs of :mod:`aitopsy.policy.support_lex` and negators count as well).
_POLAR_VERBS = frozenset(
    pair for a, b in _POLAR_VERB_PAIRS for pair in ((lex.stem(a), lex.stem(b)),
                                                     (lex.stem(b), lex.stem(a))))
# Verbs that move data across a boundary in one direction ("out": the data leaves, "in": it
# arrives), and verbs that name a transfer without a direction ("free": an unspecified copy,
# move or sync) or a local retrieval ("take": get, load, read). An unspecified copy is no
# evidence that something was uploaded or downloaded; see :func:`_same_route`.
_ROUTES = (
    ("out", "upload push send transmit export publish"),
    ("in", "download pull import ingest receive"),
    ("free", "copy duplicate clone replicate transfer move relocate migrate shift sync "
             "synchronize mirror"),
    ("take", "get retrieve obtain fetch load read"),
)
_ROUTE_OF = _route_index()
# Words after which the next word is a predicate verb: a subject pronoun, a modal or
# auxiliary, an infinitive marker.
_BEFORE_VERB = frozenset(re.findall(r"\S+", """
i we you they he she it this that which who to will would can could should must may might
shall does do did also then always never often usually
"""))
# Auxiliaries of a verb group, by the form of the verb they take: "be" a participle or a
# present participle ("is used", "were running", "is being purged"), "have" and a passive
# "get" a participle ("has dropped", "gets deleted"); after "do", a modal or "to" the base
# form follows. Contracted and negated forms are read by :func:`_auxiliary` ("isn't",
# "they're", "we've", "won't", "cannot").
_AUXILIARIES = {word: kind for kind, words in (
    ("be", "am is are was were be been being"),
    ("have", "has have had having"),
    ("get", "get gets got gotten getting"),
    ("do", "do does did"),
    ("modal", "will would can could should must may might shall"),
    ("to", "to"),
) for word in words.split()}
_CONTRACTED = {"s": "is", "re": "are", "m": "am", "ve": "have", "ll": "will", "d": "would"}
_CONTRACTING = frozenset(re.findall(r"\S+", """
i we you they he she it that there what who where here how
"""))
_NEGATED_AUX = {"won't": "will", "wont": "will", "can't": "can", "cant": "can",
                "cannot": "can", "shan't": "shall", "ain't": "is", "needn't": "must"}
# Negators and adverbs that may stand inside a verb group ("is not used", "has also run",
# "should never be used", "no longer uses"); qualifier slots ("often", "only") and words
# in -ly that name no action ("silently deletes") count as well.
_GROUP_ADVERBS = frozenset(re.findall(r"\S+", """
not never also then always often usually sometimes still already now just only even really
actually simply again ever first later finally please
"""))
_NEGATING = frozenset({"not", "never"})
_COORDINATING = frozenset({"and", "or", "but", "nor"})
# Words before a gerund that heads its own phrase ("before using the cache", "by deleting
# the rows", "instead of uploading it"), and demonstratives that stand as a plural subject
# ("These use the archive"; "these use cases" names cases).
_GERUND_BEFORE = frozenset(re.findall(r"\S+", """
before after without by for while when of from on upon in into through via since until
instead besides despite
"""))
_DEMONSTRATIVES = frozenset({"these", "those"})
# Words that join the members of a subject ("clients and workers", "both A and B").
_JOINING = frozenset({"and", "or", "nor", "both", "either", "neither"})
# Stop words that still name the actor of a clause ("users in the EEA can fetch").
_SUBJECT_NOUNS = frozenset({"user", "users"})
# Pronouns that may stand as the object right after a verb ("upload it").
_OBJECT_PRONOUNS = frozenset(re.findall(r"\S+", "it them us him her me you"))
# Prepositions that start a post-modifier of a subject ("the owners of the cache").
_POSTMODIFIER = _PREPOSITIONS | {"of"}
# Verbs whose past or participle is written like the base ("set", "read"; "run").
_UNCHANGED = lex.UNCHANGED_PAST
_BASE_PARTICIPLE = frozenset({"run", "rerun", "come", "become", "overcome"})
_NOT_ING = frozenset({"bring", "string", "spring", "swing", "sting", "cling", "fling",
                      "wring", "thing", "king", "ring"})
_GROUP_SPAN = 4  # adverbs and negators read between a verb and its auxiliary or subject
_SUBJECT_SPAN = 12  # slots read back from a verb to the start of its subject
_OBJECT_SPAN = 6  # slots read back from "and" to an earlier verb of the same clause


class Slot(NamedTuple):
    """One aligned unit of a sentence: a word, a hard literal or a clause mark."""

    key: str  # "w:<stem>" content word, "f:<word>" function word, literal key, "p:<mark>"
    kind: str  # word, function, literal, mark, soft
    index: int  # token index (word, function, soft), literal index (literal), -1 (mark)
    start: int
    end: int


class Edit(NamedTuple):
    """A non-equal stretch of the alignment, the first slot after it on each side and the
    number of identical slots right before and after it (its frame)."""

    cited: tuple[Slot, ...]
    stated: tuple[Slot, ...]
    cited_next: Slot | None
    stated_next: Slot | None
    frame: int
    opening: bool  # the edit opens both sentences
    stated_prev: Slot | None  # the identical slot right before the edit


def _classed_spans(sent: lex.Sentence) -> list[tuple[int, int, str, str]]:
    """``(start, end, key, kind)`` of words another check compares by class.

    Qualifiers ("occasionally" and "sometimes" are both partial) and the comparator of a
    value ("exceeds 100" and "above 100" are both ``gt``) are ``soft``: never a
    substitution. A mood word ("requires", "mandates", "must") aligns with any word of its
    own class but is still a word: "requires" replaced by "recommends" is a substitution.
    """
    spans = [(q.start, q.end, "q:" + q.cls, "soft") for q in scope.qualifiers(sent)]
    for lit in sent.literals:
        span = lex.comparator_span(sent, lit)
        if span is not None:
            spans.append((span[0], span[1], f"c:{lit.cmp}", "soft"))
    spans.extend((a, b, "m:" + cls, "word") for cls, a, b in scope.modality_spans(sent))
    return spans


@lru_cache(maxsize=8192)
def slots(sent: lex.Sentence) -> tuple[Slot, ...]:
    """Words, non-content literals and clause marks of ``sent`` in reading order.

    A quoted string or an assigned setting is represented by its own words; its value is
    compared by the literal check. Reporting verbs ("saying", "claimed"), qualifiers and
    comparator words are ``soft``: they keep their place in the alignment but are never a
    substitution (see :func:`_classed_spans`).
    """
    classed = _classed_spans(sent)
    out: list[Slot] = []
    for k, tok in enumerate(sent.tokens):
        hit = next(((key, kind) for a, b, key, kind in classed
                    if a <= tok.start and tok.end <= b), None)
        if tok.text in lex.REPORTING_WORDS:
            out.append(Slot("s:report", "soft", k, tok.start, tok.end))
        elif hit is not None:
            out.append(Slot(hit[0], hit[1], k, tok.start, tok.end))
        elif tok.content:
            # One deployment stage however it is written: "prod" restates "production".
            stem = lex.stem(_STAGES[tok.text]) if tok.text in _STAGES else tok.stem
            out.append(Slot("w:" + stem, "word", k, tok.start, tok.end))
        elif _acronym(sent.text[tok.start:tok.end]) and not lex.negation_trigger(sent, k):
            # "EU", "US", "IT": a short or stop-word-shaped name is still a name
            out.append(Slot("f:" + tok.text, "word", k, tok.start, tok.end))
        else:
            out.append(Slot("f:" + tok.text, "function", k, tok.start, tok.end))
    taken: list[tuple[int, int]] = []
    for k, lit in enumerate(sent.literals):
        if lit.kind in lex.CONTENT_KINDS:
            continue
        taken.append((lit.start, lit.end))
        out.append(Slot(lit.key, "literal", k, lit.start, lit.end))
    for m in _MARK_RE.finditer(sent.text):
        if not any(a <= m.start() < b for a, b in taken):
            out.append(Slot("p:" + m.group().strip(), "mark", -1, m.start(), m.end()))
    out.sort(key=lambda s: (s.start, s.end))
    return tuple(out)


def _stated_key(unit: lex.Sentence, slot: Slot, sent: lex.Sentence) -> str:
    """A statement value aligns with the cited value it equals ("30 seconds" = "30s").

    So does a number word that only evidence reads as a value: "one" in "reviewed by one
    editor" is the cited ``num:1``, never an edit of its own.
    """
    if slot.kind in ("word", "function"):
        key = lex.evidence_number_key(unit.tokens[slot.index].text)
        if key is not None and any(lit.key == key for lit in sent.literals):
            return key
        return slot.key
    if slot.kind != "literal":
        return slot.key
    lit = unit.literals[slot.index]
    for other in sent.literals:
        if lex.literal_matches(lit, other):
            return other.key
    return slot.key


@lru_cache(maxsize=4096)
def edits(unit: lex.Sentence, sent: lex.Sentence) -> tuple[Edit, ...]:
    """The non-equal opcodes of the alignment of ``unit`` (stated) with ``sent`` (cited)."""
    cited = slots(sent)
    stated = slots(unit)
    keys_a = [s.key for s in cited]
    keys_b = [_stated_key(unit, s, sent) for s in stated]
    codes = SequenceMatcher(None, keys_a, keys_b, autojunk=False).get_opcodes()
    out: list[Edit] = []
    for k, (tag, i1, i2, j1, j2) in enumerate(codes):
        if tag == "equal":
            continue
        frame = sum(c[2] - c[1] for c in (codes[k - 1] if k else None,
                                          codes[k + 1] if k + 1 < len(codes) else None)
                    if c is not None and c[0] == "equal")
        out.append(Edit(cited[i1:i2], stated[j1:j2], cited[i2] if i2 < len(cited) else None,
                        stated[j2] if j2 < len(stated) else None, frame, i1 == 0 and j1 == 0,
                        stated[j1 - 1] if j1 else None))
    return tuple(out)


def _variant(a: str, b: str) -> bool:
    """Two stems of one word family ("deploy"/"deployment", "notif"/"notify")."""
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    return common >= 4 and common >= min(len(a), len(b)) - 1


_SEPARATED = re.compile(r"[-_.']")


def _squash(word: str) -> str:
    return _SEPARATED.sub("", word)


_PART_RE = re.compile(r"[-_.']|(?<=[a-z])(?=[A-Z])")


def forms(token: lex.Token) -> tuple[str, ...]:
    """The stems a token stands for: its own and its base form if irregular ("kept")."""
    base = _IRREGULAR.get(token.text)
    return (token.stem,) if base is None else (token.stem, lex.stem(base))


class Vocabulary:
    """Content stems of some text, with their word families and compound parts.

    The words are counted as well: a word family the text uses once ("audit" in "the audit
    report") does not also stand for a second member of it that a cited sentence uses
    ("the auditor"), see :meth:`count`. A sentence given twice (a Fold claim equal to its
    quote) is counted once.
    """

    @classmethod
    def of(cls, sentences: Iterable[lex.Sentence]) -> Vocabulary:
        seen: set[str] = set()
        words: list[tuple[str, ...]] = []
        for sent in sentences:
            if sent.text in seen:
                continue
            seen.add(sent.text)
            words.extend(forms(tok) for tok in sent.tokens
                         if tok.content or _acronym(sent.text[tok.start:tok.end]))
        return cls((form for word in words for form in word), words=words)

    def __init__(self, stems: Iterable[str],
                 words: Iterable[tuple[str, ...]] | None = None) -> None:
        self.stems = frozenset(stems)
        self.squashed = frozenset(_squash(s) for s in self.stems)
        index: dict[str, set[str]] = {}
        for stem in self.stems:
            if len(stem) >= 4:
                index.setdefault(stem[:4], set()).add(stem)
        self._index = index
        # The forms of each word, in reading order (each stem is a word of its own when
        # only stems are given), indexed by spelling and by first four letters.
        self._words = tuple(words) if words is not None else tuple((s,) for s in self.stems)
        spelled: dict[str, set[int]] = {}
        opened: dict[str, set[int]] = {}
        for number, word in enumerate(self._words):
            for form in word:
                spelled.setdefault(_squash(form), set()).add(number)
                if len(form) >= 4:
                    opened.setdefault(form[:4], set()).add(number)
        self._spelled = spelled
        self._opened = opened

    def has(self, stem: str) -> bool:
        """``stem``, a spelling of it without separators, or a word of its family."""
        if stem in self.stems or stem in self.squashed:  # "autostart" for "auto-start"
            return True
        if _SEPARATED.search(stem) and _squash(stem) in self.squashed:
            return True
        return len(stem) >= 4 and any(_variant(stem, other)
                                      for other in self._index.get(stem[:4], ()))

    def knows(self, token: lex.Token, surface: str) -> bool:
        """``token`` (a form of it, or every part of the compound ``surface``) is used."""
        if any(self.has(form) for form in forms(token)):
            return True
        parts = [lex.stem(p) for p in _PART_RE.split(surface) if len(p) >= 3]
        return len(parts) > 1 and all(self.has(p) for p in parts)

    def count(self, token: lex.Token) -> int:
        """How many words of the text belong to the family of ``token`` ("audit" and
        "auditor" are two words of one family; a compound read only through its parts
        counts as none)."""
        found: set[int] = set()
        for form in forms(token):
            found |= self._spelled.get(_squash(form), set())
            if len(form) >= 4:
                found.update(number for number in self._opened.get(form[:4], ())
                             if any(_variant(form, other) for other in self._words[number]))
        return len(found)


@lru_cache(maxsize=4096)
def _own(sent: lex.Sentence) -> Vocabulary:
    """The vocabulary of one sentence (memoized: statements and cited sentences repeat)."""
    return Vocabulary.of((sent,))


def _dropped(stated: Vocabulary, sent: lex.Sentence, slot: Slot) -> bool:
    """The statement no longer says the cited word ``slot`` of ``sent``.

    A word of the same family the statement keeps elsewhere restates it only while the
    statement uses that family as often as ``sent`` does: "sends the audit report to the
    auditor" restated as "sends the audit report to the customer" keeps "audit" once and
    drops "auditor", and "the warehouse manager" of "The warehouse supplies ... to the
    warehouse manager" is gone when only one "warehouse" is left.
    """
    tok = sent.tokens[slot.index]
    if not stated.knows(tok, _surface(sent, slot)):
        return True
    kept = stated.count(tok)
    return 0 < kept < _own(sent).count(tok)


def _grounded(cited: Vocabulary, unit: lex.Sentence, slot: Slot) -> bool:
    """A statement word ``slot`` of ``unit`` is said by the cited sentences.

    Every use of its word family in the statement needs one in the cited sentences:
    "sends the audit report to the auditor" for "sends the audit report to the customer"
    has two words of the family "audit" and the cited sentence one, so "auditor" is new.
    """
    tok = unit.tokens[slot.index]
    if not cited.knows(tok, _surface(unit, slot)):
        return False
    have = cited.count(tok)
    return have == 0 or have >= _own(unit).count(tok)


def _surface(sent: lex.Sentence, slot: Slot) -> str:
    return sent.text[slot.start:slot.end]


def _light(sent: lex.Sentence, slot: Slot) -> bool:
    return slot.kind == "soft" or (
        slot.kind == "function" and sent.tokens[slot.index].text in _LIGHT)


def _phrasal(sent: lex.Sentence, slot: Slot) -> bool:
    return slot.kind == "function" and (sent.tokens[slot.index].text in _PREPOSITIONS
                                        or sent.tokens[slot.index].text in _QUANTIFIERS)


def _phrase(sent: lex.Sentence, side: tuple[Slot, ...], k: int) -> list[Slot] | None:
    """The words of the phrase ``side[k]`` opens in the same side, if it is a preposition
    or quantifier with its noun after it ("in Spain", "all countries"), else None."""
    if not _phrasal(sent, side[k]):
        return None
    for n, slot in enumerate(side[k + 1:], start=k + 1):
        if slot.kind in ("word", "literal"):
            return [s for s in side[n:] if s.kind in ("word", "literal")]
        if not (_light(sent, slot) or _phrasal(sent, slot)):
            return None
    return None


def _names_place(sent: lex.Sentence, side: tuple[Slot, ...]) -> bool:
    """A preposition of ``side`` opens a phrase that names something ("in Portugal", "on
    Windows", "for the EU") or a scope (:func:`scope_terms`: "in staging", "on weekdays",
    "in the western datacenter"): a place, platform, group, stage or time the clause is
    limited to, so "in staging" -> "on development" replaces the scope itself."""
    scoped: set[Slot] | None = None
    for k, slot in enumerate(side):
        words = _phrase(sent, side, k)
        if not words or sent.tokens[slot.index].text not in _PREPOSITIONS:
            continue
        if any(w.kind == "word" and (_acronym(_surface(sent, w)) or sent.tokens[w.index].text
                                     in lex.names(sent, w.start, w.end)) for w in words):
            return True
        if scoped is None:
            seq = slots(sent)
            scoped = {seq[term.at] for term in scope_terms(sent)}
        if any(w in scoped for w in words):
            return True
    return False


def _kept(sent: lex.Sentence, side: tuple[Slot, ...], *, places: bool = False) -> list[Slot]:
    """The slots of one side of an edit that carry what it says.

    Articles, determiners and words compared by class (:func:`_light`) are left out, and
    so is a quantifier that opens a phrase of the same side ("all countries"): it belongs
    to the noun after it. With ``places`` (the cited side names a place: "in Spain") so is
    a preposition opening a phrase, which then puts a new scope in that place's stead.
    Any other preposition, and a particle ending a phrasal verb ("shut down"), is kept:
    "works" -> "for staging" rebuilds the clause rather than replacing a word.
    """
    out = []
    for k, slot in enumerate(side):
        if _light(sent, slot):
            continue
        if _phrase(sent, side, k) is not None and (
                places or sent.tokens[slot.index].text in _QUANTIFIERS):
            continue
        out.append(slot)
    return out


def _acronym(surface: str) -> bool:
    return 2 <= len(surface) <= 6 and surface.isupper() and surface.isalnum()


def _literal(sent: lex.Sentence, side: Sequence[Slot]) -> bool:
    """The words of ``side`` are a spelling-sensitive label, key, identifier or exact text."""
    return bool(side) and abbreviations.literal(sent.text, side[0].start, side[-1].end)


def _initials(owner: lex.Sentence, name: Slot, sent: lex.Sentence,
              side: Sequence[Slot]) -> bool:
    """The short name ``name`` of ``owner`` stands for exactly the words of ``side`` in
    ``sent`` (``"TTL"``: "time to live").

    Matching initials are no evidence ("MFA" is not "monthly finance accounts"): the term
    must be an established one, defined by ``sent`` itself, or the name of a body
    (:mod:`aitopsy.policy.support_abbreviations`). Neither side may be a spelling-sensitive
    label, key, identifier or exact text ("the label: MFA"). Known short names such as
    "prod" for "production" already align in `slots`.
    """
    if not side or any(slot.kind not in ("word", "function") for slot in side):
        return False
    if _literal(owner, [name]) or _literal(sent, side):
        return False
    return abbreviations.stands_for(_surface(owner, name),
                                    [_surface(sent, slot) for slot in side],
                                    defined=sent.text)


def short_form(unit: lex.Sentence, sent: lex.Sentence) -> bool:
    """Only one multiword phrase changed, replaced by its own initials in place."""
    changes = edits(unit, sent)
    if len(changes) != 1:
        return False
    change = changes[0]
    if len(change.stated) != 1 or len(change.cited) < 2:
        return False
    name = change.stated[0]
    short = _surface(unit, name)
    return (name.kind == "word" and _acronym(short)
            and _initials(unit, name, sent, change.cited)
            and unit.text[:name.start] == sent.text[:change.cited[0].start]
            and unit.text[name.end:] == sent.text[change.cited[-1].end:])


def _expiry_duration(unit: lex.Sentence, sent: lex.Sentence, name: Edit) -> bool:
    """A time to live can also be stated as an expiration after that duration.

    Both edits must describe the same measurement. A number elsewhere in the
    sentence never licenses a new label, even if it is also a time.
    """
    changes = edits(unit, sent)
    if len(changes) != 2 or changes[0] != name or name.stated_prev is None:
        return False
    event = changes[1]
    value, original = event.stated_next, event.cited_next
    return (len(event.stated) == 1 and _auxiliary(unit, event.stated[0]) == "be"
            and value is not None and original is not None
            and value.kind == original.kind == "literal"
            and unit.literals[value.index].dim == "time"
            and lex.literal_matches(unit.literals[value.index], sent.literals[original.index])
            and 2 <= len(event.cited) <= 6 and event.cited[0].kind == "word"
            and sent.tokens[event.cited[0].index].stem == lex.stem("expire")
            and _surface(sent, event.cited[-1]).lower() == "after"
            and all(s.kind == "word" for s in event.cited[1:-1]))


def _new_short_name(unit: lex.Sentence, sent: lex.Sentence, edit: Edit,
                    quoted_heading: str) -> str | None:
    """Check a new acronym even in a long edit or an insertion after a noun."""
    for slot in edit.stated:
        if slot.kind != "word" or not _acronym(short := _surface(unit, slot)):
            continue
        if slot.start == 0 and short == quoted_heading:
            continue
        word = unit.tokens[slot.index].text
        if any(t.text == word for t in sent.tokens):
            continue
        if len(edit.stated) == 1 and (_initials(unit, slot, sent, edit.cited)
                or (short == "TTL" and _expiry_duration(unit, sent, edit))):
            continue
        return short
    return None


def _new_term(unit: lex.Sentence, sent: lex.Sentence, edit: Edit) -> tuple[str, str] | None:
    """An established term written out in place of other cited words ("single sign on").

    Its function words ("on", "to") and a leading "single" never make it a rebuilt clause or
    a count: the term is new unless the cited sentence writes it out too, or writes its
    abbreviation with that meaning (a local definition decides: "the software support
    office (SSO)" is not single sign-on).
    """
    if not edit.cited or not edit.stated:
        return None
    run = abbreviations.words(" ".join(_surface(unit, slot) for slot in edit.stated))
    if len(edit.cited) == 1 and len(run) >= 2:
        original = _surface(sent, edit.cited[0])
        if _acronym(original) and (abbreviations.ambiguous(
                original, run, sent.text, edit.cited[0].start) or (
                _literal(unit, edit.stated) and abbreviations.stands_for(
                    original, run, defined=sent.text))):
            return _surface(unit, edit.stated[0]), original
    cited = f" {' '.join(abbreviations.words(sent.text))} "
    defined = abbreviations.definitions(sent.text)
    for short, phrase in abbreviations.terms_in(run):
        if f" {' '.join(phrase)} " in cited or (
                abbreviations.says(short, sent.text)
                and phrase in abbreviations.meanings(short, defined)):
            continue
        return _surface(unit, edit.stated[0]), _surface(sent, edit.cited[0])
    return None


def _past(token: lex.Token) -> bool:
    word = token.text
    return (len(word) >= 4 and word.endswith("ed")) or word in _IRREGULAR


def _actions(token: lex.Token) -> frozenset[int]:
    """The action classes of a verb token (its stem, its irregular base, a stop-word verb)."""
    base = _STOP_VERBS.get(token.text)
    if base is not None:
        return _ACTION_OF.get(lex.stem(base), frozenset())
    found: frozenset[int] = frozenset()
    for form in forms(token):
        found |= _ACTION_OF.get(form, frozenset())
    return found


def _verb(token: lex.Token) -> bool:
    return bool(_actions(token))


def _polar_verbs(said: lex.Token, cited: lex.Token) -> bool:
    if (said.text, cited.text) in lex.OPPOSITES:
        return True
    return any((a, b) in _POLAR_VERBS or (a, b) in lex.CONTRAST_PAIRS
               for a in forms(said) for b in forms(cited))


def _same_action(said: lex.Token, cited: lex.Token) -> bool:
    """Two verbs that share an action class and are not each other's reversal."""
    return bool(_actions(said) & _actions(cited)) and not _polar_verbs(said, cited)


_SETTING = r"(?:timeout|delay|limit|interval|threshold|capacity|budget|port|rate|size)"


def _assigned_setting(sent: lex.Sentence, verb: lex.Token) -> bool:
    """Keep 'has a 30s timeout' and 'uses a 30s timeout' interchangeable.

    The value must belong to this setting. An unrelated quantity later in
    the sentence cannot turn possession of records into use of the records.
    """
    value = next((v for v in sent.literals if v.start >= verb.end), None)
    if value is None or value.kind not in {"quantity", "number"}:
        return False
    before = sent.text[verb.end:value.start].strip().lower()
    if re.fullmatch(rf"(?:(?:an?|the) )?{_SETTING}(?: of)?", before):
        return True
    return before in ("", "a", "an", "the") and bool(
        re.match(rf"\s+{_SETTING}\b", sent.text[value.end:], re.I))


def _route(token: lex.Token) -> str | None:
    """``out``, ``in``, ``free`` or ``take`` for a verb of :data:`_ROUTES`, else None."""
    base = _STOP_VERBS.get(token.text)
    if base is not None:
        return _ROUTE_OF.get(lex.stem(base))
    for form in forms(token):
        kind = _ROUTE_OF.get(form)
        if kind is not None:
            return kind
    return None


def _same_route(unit: lex.Sentence, sent: lex.Sentence, said: lex.Token, cited: lex.Token
                ) -> bool | None:
    """Whether a verb that moves data and one that names no direction state one action.

    "uploads", "pushes", "sends" or "exports" move data out of the actor's side;
    "downloads", "pulls", "imports" or "receives" move it in. "copies", "transfers" or
    "syncs" name no direction, and "gets", "loads" or "reads" only retrieve. Such a verb
    restates a moving one only where the statement keeps a source or target the cited
    sentence states ("copies new invoices from S3 to the local disk" -> "downloads new
    invoices from S3 to the local disk"): "copies the local database" never becomes
    "uploads the local database". Opposite directions are never one action. ``None``
    leaves the pair to the action classes ("fetches" and "downloads" share one).
    """
    kinds = {_route(said), _route(cited)}
    if kinds == {"in", "out"}:
        return False
    moving = kinds & {"in", "out"}
    if not moving or len(kinds) != 2 or None in kinds:
        return None
    other = next(iter(kinds - moving))
    if other == "take" and ("out" in moving or _actions(said) & _actions(cited)):
        return None
    mine = lex.roles(unit)
    return bool(mine) and mine <= lex.roles(sent)


class _VerbPair(NamedTuple):
    """The verbs of a one-verb edit and the auxiliaries before them in the same edit."""

    said: Slot  # the statement's verb
    cited: Slot  # the cited verb it stands in place of
    said_group: tuple[Slot, ...]  # auxiliaries and adverbs before ``said`` in the edit
    cited_group: tuple[Slot, ...]


def _verb_pair(unit: lex.Sentence, sent: lex.Sentence, mine: list[Slot], theirs: list[Slot]
               ) -> _VerbPair | None:
    """A verb substitution with a known action or an explicit auxiliary.

    Each side is one word, or one verb after auxiliaries, adverbs and negators of its verb
    group: "is using the archive" restated as "purges the archive", "have used the rows"
    as "purged the rows", or "is not using the archive" as "never purges the archive",
    names another action as much as "uses" -> "purges" does (a negation kept, dropped or
    added is the polarity check's to compare). A common verb written as a stop word
    ("uses", "sets", "runs", "gets") takes part on either side: "uses the ledger" restated
    as "deletes the ledger" names another action, and so does "deletes the records"
    restated as "uses the records". Where the verbs are compared at all is decided by
    :func:`_compared`. Any edit with another function word (a rebuilt clause) is left to
    the other checks.
    """
    found: list[tuple[Slot, tuple[Slot, ...]]] = []
    for sentence, side in ((unit, mine), (sent, theirs)):
        *group, head = side
        if head.kind not in ("word", "function"):
            return None
        tok = sentence.tokens[head.index]
        if head.kind == "function" and tok.text not in _STOP_VERBS:
            return None
        # An adverb formed from a verb ("has repeatedly been") counts beside a function word.
        derived = any(s.kind == "function" for s in group)
        if any(_auxiliary(sentence, s) is None and not _adverb(sentence, s, derived=derived)
               and not _negator(sentence, s) for s in group):
            return None
        found.append((head, tuple(group)))
    (said, said_group), (cited, cited_group) = found
    a, b = unit.tokens[said.index], sent.tokens[cited.index]
    if not (_verb(a) or _verb(b)):
        # "is shredding" and "photocopies" can both be absent from the synonym
        # list. Require a real auxiliary before treating unfamiliar words as
        # actions. The form and subject checks still apply to both sides.
        if not any(_auxiliary(sentence, s) in {"be", "have", "do", "modal"}
                   for sentence, group in ((unit, said_group), (sent, cited_group))
                   for s in group):
            return None
        if a.stem == b.stem or _variant(a.stem, b.stem):
            return None
    return _VerbPair(said, cited, said_group, cited_group)


_DETERMINERS = _LIGHT | _QUANTIFIERS
_SUBJECT_GLUE = _DETERMINERS | _JOINING  # function words inside a subject noun phrase
_FULL_CLAUSE = 5  # words and values that make a cited sentence more than a short topic


def _full_clause(unit: lex.Sentence, sent: lex.Sentence, edit: Edit) -> bool:
    """A generic verb of the statement replaces the predicate of a complete clause.

    After a subject, pronoun, modal or auxiliary (:func:`_predicate`) the clause has a
    clear actor. An opening instruction needs an explicit object (an article, determiner,
    quantifier, value or anchor right after the verb) or a cited sentence long enough not
    to be a short topic: "Check the report before notification" restated as "Run the
    report before notification" names another action, while "Verify wal backup" restated
    as "Use wal backup" still names the same short topic and is left to the other checks.
    """
    if edit.stated_prev is not None:
        return True
    nxt = edit.stated_next
    if nxt is not None and (nxt.kind == "literal" or (
            nxt.kind == "function" and unit.tokens[nxt.index].text in _DETERMINERS)):
        return True
    return sum(1 for s in slots(sent) if s.kind in ("word", "literal")) >= _FULL_CLAUSE


def _plain_subject(unit: lex.Sentence, edit: Edit, said: lex.Token, cited: lex.Token
                   ) -> bool:
    """A generic verb exchanged right after a sentence-initial noun phrase, before an object.

    "The scheduler checks the report" restated as "The scheduler runs the report" (or
    back): the statement opens with an optional article and one to three nouns, its
    actor, both words are finite verbs and the next word starts an object, in a nearly
    verbatim clause. A noun the edit only renames is followed by its verb instead ("the
    nightly jobs fail" -> "the nightly runs fail").
    """
    prev, nxt = edit.stated_prev, edit.stated_next
    if (prev is None or nxt is None or prev.kind != "word" or edit.frame <= _MIN_FRAME
            or not (_finite(said) and _finite(cited))):
        return False
    stated = slots(unit)
    head = [s for s in stated[:stated.index(prev) + 1] if not _light(unit, s)]
    if not 1 <= len(head) <= _MAX_SIDE or any(
            s.kind != "word" or (_finite(unit.tokens[s.index]) and _verb(unit.tokens[s.index]))
            for s in head):
        return False
    if nxt.kind == "literal":
        return True
    if nxt.kind not in ("word", "function"):
        return False
    tok = unit.tokens[nxt.index]
    if nxt.kind == "function":
        return tok.text in _DETERMINERS
    return not (tok.text in _OUTCOME_WORDS or _past(tok) or (_verb(tok) and not _finite(tok)))


def _predicate(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, said: lex.Token,
               cited: lex.Token) -> bool:
    """The edit replaces the predicate of the same subject.

    The word before the edit is the subject (a path or identifier), a pronoun, a modal or
    auxiliary, or the edit opens both sentences and one of them is an instruction
    ("Delete the temp files" / "Remove the temp files"; "Mask the emails" / "Export the
    emails"): the word it replaces stands where the instruction's verb does. After a path
    or identifier only a finite form is a predicate: "src/x.py indexes" is a verb, "the
    src/x.py index" a noun.
    """
    prev = edit.stated_prev
    if prev is None:
        return edit.opening and (lex.instructs(unit) or lex.instructs(sent))
    finite = _finite(said) and _finite(cited)
    if prev.kind == "literal":
        return finite and unit.literals[prev.index].kind in lex.ANCHOR_KINDS
    if prev.kind in ("word", "function", "soft"):
        tok = unit.tokens[prev.index]
        return tok.text in _BEFORE_VERB or (
            finite and lex.code_shaped(unit.text[tok.start:tok.end]))
    return False


def _finite(token: lex.Token) -> bool:
    word = token.text
    return word in _IRREGULAR or word.endswith("ed") or (
        word.endswith("s") and not word.endswith("ss"))


def _compared(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, pair: _VerbPair) -> bool:
    """The verb edit replaces the predicate of the same clause.

    A one-word edit is compared after a path or identifier, a pronoun, a modal or "do", as
    the opening verb of an instruction (:func:`_predicate`), and, when a generic verb
    ("uses", "runs", "sets") takes part, right after a sentence-initial noun phrase
    (:func:`_plain_subject`); a generic verb of the statement counts only in a complete
    clause (:func:`_full_clause`). Every other edit is compared where each sentence reads
    its verb as the predicate of its own clause (:func:`_predicate_of`): after an
    auxiliary that takes its form ("is used", "were running", "has dropped", "was not
    used", "isn't used", "Does the worker use"), after its subject in agreement with it
    ("the workers in src/x.py delete", "Clients and workers use", "the scheduler silently
    drops"), joined to an earlier verb of the same form ("reads and deletes"), or opening
    its sentence, clause or gerund phrase with its object ("Just use the ledger", "In
    staging, use the ledger", "before deleting the rows"). An ordinary noun subject counts
    where a generic verb or a function word of either verb group takes part: an
    auxiliary, adverb or negator written as a stop word ("The exporter is retaining" ->
    "The exporter purges", "The workers delete" -> "The workers have been keeping",
    "retains" -> "already purges", "does not keep" -> "never deletes") hides the edit from
    the word comparison of :func:`substitution`, as a generic verb does.
    """
    said, cited = unit.tokens[pair.said.index], sent.tokens[pair.cited.index]
    plain = "function" in (pair.said.kind, pair.cited.kind)
    if not (pair.said_group or pair.cited_group):
        if _predicate(unit, sent, edit, said, cited):
            return pair.said.kind != "function" or _full_clause(unit, sent, edit)
        if plain and _plain_subject(unit, edit, said, cited):
            return True
    plain = plain or any(s.kind == "function" for s in (*pair.said_group, *pair.cited_group))
    prev = edit.stated_prev
    if prev is not None and _ends_no_longer(unit, prev):
        plain = True
    # In "Workers are validating records" the subject and object are the
    # entire shared frame. Compare the predicates even when one side has
    # an auxiliary or adverb and the two actions are unrelated.
    if (edit.frame == _MIN_FRAME and prev is not None and edit.stated_next is not None
            and _nominal(unit, prev) and _nominal(unit, edit.stated_next)
            and (pair.said_group or pair.cited_group)):
        return True
    return (_predicate_of(unit, pair.said, pair.said_group, plain=plain, frame=edit.frame)
            and _predicate_of(sent, pair.cited, pair.cited_group, plain=plain,
                              frame=edit.frame))


# -- predicates of their own clause -------------------------------------------------------------
def _verb_forms(token: lex.Token) -> frozenset[str]:
    """What a verb token may be: third person (``s``), ``base``, ``past``, participle
    (``part``) or present participle (``ing``). "set" and "read" may be base, past or
    participle, "run" base or participle, "proceed" (not a past in -ed) base."""
    word = token.text
    if word in _UNCHANGED:
        return frozenset({"base", "past", "part"})
    if word in _BASE_PARTICIPLE:
        return frozenset({"base", "part"})
    if word in _IRREGULAR:
        return frozenset({"past", "part"})
    if len(word) > 4 and word.endswith("ing") and word not in _NOT_ING:
        return frozenset({"ing"})
    if len(word) >= 4 and word.endswith("ed"):
        if word.endswith("eed"):
            return frozenset({"base", "past", "part"})
        return frozenset({"past", "part"})
    if _plural(word):
        return frozenset({"s"})
    return frozenset({"base"})


def _plural(word: str) -> bool:
    """A word written like a plural noun or a third-person verb ("workers", "uses")."""
    return len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "'s"))


def _fits(kind: str, verb: frozenset[str]) -> bool:
    """A verb form after an auxiliary of ``kind``: a participle or a present participle
    after "be", a participle after "have" and a passive "get"; any form after "do", a
    modal or "to" (as after a pronoun)."""
    if kind == "be":
        return bool(verb & {"part", "ing"})
    if kind in ("have", "get"):
        return "part" in verb
    return True


def _auxiliary(sent: lex.Sentence, slot: Slot) -> str | None:
    """``be``, ``have``, ``get``, ``do``, ``modal`` or ``to`` for an auxiliary, also when
    contracted or negated ("isn't", "doesnt", "they're", "we've", "won't", "cannot")."""
    if slot.kind not in ("word", "function"):
        return None
    word = sent.tokens[slot.index].text
    if word in _NEGATED_AUX:
        word = _NEGATED_AUX[word]
    elif word in ("let's", "lets"):
        return "modal" if word == "let's" else None
    elif word.endswith("n't"):
        word = word[:-3]
    elif "'" in word:
        head, _, tail = word.partition("'")
        word = _CONTRACTED.get(tail, "") if head in _CONTRACTING else ""
    elif word.endswith("nt") and not sent.tokens[slot.index].content:
        word = word[:-2]  # "doesnt", "isnt", "hasnt" typed without an apostrophe
    return _AUXILIARIES.get(word)


def _adverb(sent: lex.Sentence, slot: Slot, *, derived: bool = False) -> bool:
    """An adverb that may stand inside a verb group ("also", "only", "silently"), no
    negator. With ``derived`` an adverb formed from a verb counts as well: "repeatedly"
    and "directly" between the auxiliaries of one group ("has repeatedly been") are no
    verbs (no listed verb in -ly is that long)."""
    if slot.kind == "soft":
        return slot.key.startswith("q:")
    if slot.kind not in ("word", "function"):
        return False
    tok = sent.tokens[slot.index]
    if tok.text in _GROUP_ADVERBS:
        return tok.text not in _NEGATING
    return (slot.kind == "word" and not slot.key.startswith("m:") and len(tok.text) > 5
            and tok.text.endswith("ly") and (derived or not _verb(tok)))


def _negator(sent: lex.Sentence, slot: Slot) -> bool:
    """A negator inside a verb group ("is not used", "never uses")."""
    return slot.kind == "function" and sent.tokens[slot.index].text in _NEGATING


def _ends_no_longer(sent: lex.Sentence, slot: Slot) -> bool:
    """The end of 'no longer' as a time qualifier, excluding 'no longer than'."""
    i = slot.index
    return (slot.kind in ("word", "function") and i > 0 and sent.tokens[i].text == "longer"
            and sent.tokens[i - 1].text == "no" and i + 1 < len(sent.tokens)
            and sent.tokens[i + 1].text != "than")


def _negative_form(sent: lex.Sentence, side: list[Slot]) -> str | None:
    """Keep the difference between a discontinued action and a general negative."""
    found = None
    for slot in side:
        if _ends_no_longer(sent, slot):
            return "no longer"
        if slot.kind == "function":
            word = sent.tokens[slot.index].text
            if word in _NEGATING or word.endswith("n't") or word == "cannot":
                found = word
    return found


def _group_start(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int:
    """The index of the slot before the adverbs and negators that end right before
    ``seq[at]`` ("is not used", "no longer uses", "silently deletes"), -1 if none."""
    k, read = at - 1, 0
    while k >= 0 and read < _GROUP_SPAN:
        slot = seq[k]
        if slot.kind in ("word", "function"):
            text = sent.tokens[slot.index].text
            if text == "longer" and k and seq[k - 1].kind in ("word", "function") and (
                    sent.tokens[seq[k - 1].index].text == "no"):
                k -= 1
            elif text not in _NEGATING and not _adverb(sent, slot):
                break
        elif not _adverb(sent, slot):
            break
        k -= 1
        read += 1
    return k


def _predicate_of(sent: lex.Sentence, head: Slot, group: tuple[Slot, ...], *, plain: bool,
                  frame: int, joined: bool = True, shared: Slot | None = None) -> bool:
    """``head``, a verb after the auxiliaries ``group`` of its edit, is the predicate of
    its own clause in ``sent``.

    An auxiliary of the edit or right before it decides by the verb's form: "is used",
    "were running", "has dropped", "gets deleted", "should have been used", "was not
    used", "isn't used" (never "is data" or "has runs"); a pronoun, modal, "do", "to" or
    "please" before it; a verb that opens its sentence or clause with its object, as an
    instruction or a gerund ("Just use the ledger", "In staging, use the ledger", "Using
    the cache ...", "before deleting the rows"); an earlier verb of the same form joined
    by "and" or "or" that is a predicate itself (``joined``: "reads and deletes"); and a
    subject that agrees with it (:func:`_subject_agrees`). ``shared`` reads the object
    after ``shared`` instead of after ``head`` (the earlier verb of "read and use the
    records").
    """
    verb = _verb_forms(sent.tokens[head.index])
    for slot in reversed(group):
        kind = _auxiliary(sent, slot)
        if kind is not None:
            return _fits(kind, verb)
    seq = slots(sent)
    at = seq.index(group[0] if group else head)
    if at and seq[at - 1].kind in ("word", "function", "soft") and (
            sent.tokens[seq[at - 1].index].text in _BEFORE_VERB):
        return True  # a pronoun, modal, "do", "to" or adverb right before it (as before)
    obj = shared or head
    k = _group_start(sent, seq, at)
    if k < 0 or seq[k].kind == "mark":
        # it opens its sentence or clause: an instruction or a gerund with its object
        return bool(verb & {"base", "ing"}) and _object_after(sent, seq, obj, verb,
                                                              strict=True)
    prev = seq[k]
    kind = _auxiliary(sent, prev)
    if kind is not None:
        return _fits(kind, verb)
    if prev.kind in ("word", "function", "soft"):
        text = sent.tokens[prev.index].text
        if text in _BEFORE_VERB:
            return True
        if prev.kind == "function" and text in _COORDINATING:
            return joined and _coordinated(sent, seq, k, head, verb, plain=plain, frame=frame)
        if prev.kind == "function" and (
                (text in _GERUND_BEFORE and "ing" in verb)
                or (text in _DEMONSTRATIVES and "base" in verb)):
            # "before deleting the rows", "These use the archive"
            return _object_after(sent, seq, obj, verb, strict=True)
    return _subject_agrees(sent, seq, k, obj, verb, plain=plain, frame=frame)


def _coordinated(sent: lex.Sentence, seq: tuple[Slot, ...], k: int, head: Slot,
                 verb: frozenset[str], *, plain: bool, frame: int) -> bool:
    """The "and"/"or" at ``seq[k]`` joins the verb ``head`` after it to an earlier
    predicate of the same form, across that verb's object ("reads and deletes the
    records", "Validate the batch and upload it") or sharing the object of ``head`` ("The
    workers read and use the records")."""
    for j in range(k - 1, max(-1, k - 1 - _OBJECT_SPAN), -1):
        slot = seq[j]
        if slot.kind == "mark":
            return False
        if slot.kind not in ("word", "function"):
            continue
        tok = sent.tokens[slot.index]
        if (slot.kind == "word" or tok.text in _STOP_VERBS) and _verb(tok) and (
                verb & _verb_forms(tok)):
            if all(_light(sent, s) for s in seq[:j]) and "base" in verb and (
                    lex.instructs(sent) or _object_after(sent, seq, slot, verb, strict=True)):
                return True  # the opening verb of an instruction
            if _predicate_of(sent, slot, (), plain=plain, frame=frame, joined=False,
                             shared=head if j == k - 1 else None):
                return True
        elif slot.kind == "function" and not (_light(sent, slot) or _phrasal(sent, slot)):
            return False
    return False


def _subject_agrees(sent: lex.Sentence, seq: tuple[Slot, ...], k: int, head: Slot,
                    verb: frozenset[str], *, plain: bool, frame: int) -> bool:
    """A subject ends at ``seq[k]`` and agrees with the verb ``head`` after it.

    The subject is a path or identifier, alone or closing a post-modifier ("src/x.py
    deletes", "the workers in src/x.py delete"), or, where a generic verb or a function
    word of a verb group takes part (``plain``, see :func:`_compared`), a noun phrase
    opening its clause in a nearly verbatim one ("The schedulers check the report",
    "Clients and workers use", "The exporter purges"). A singular subject takes a
    third-person or past form, a plural one ("workers") the base or past form, a joined
    one ("A and B") any of them. Except after a singular path or identifier (read as
    before), the next word must start an object (:func:`_object_after`). A question puts
    its auxiliary before the subject ("Does the worker use ...", "Is the importer using
    ..."), which then decides by the verb's form.
    """
    slot = seq[k]
    anchored = (slot.kind == "literal" and sent.literals[slot.index].kind in lex.ANCHOR_KINDS
                ) or (slot.kind == "word" and lex.code_shaped(_surface(sent, slot)))
    if anchored and verb & {"s", "past"}:
        return True  # "src/x.py deletes", "the worker in src/x.py deleted" (as before)
    if not anchored and not (plain and frame > _MIN_FRAME and _nominal(sent, slot)):
        return False
    found = _subject(sent, seq, k)
    if found is None:
        return False
    number, start = found
    kind = _auxiliary(sent, seq[start - 1]) if start else None
    if kind not in (None, "to") and _asks(sent, seq, start - 1):
        return ("base" in verb if kind in ("do", "modal") else _fits(kind, verb)) and (
            anchored or _object_after(sent, seq, head, verb))
    agree = {"one": {"s", "past"}, "many": {"base", "past"}}.get(number, {"s", "base", "past"})
    reading = verb & agree
    # A post-modifier that names a path already ends a noun phrase before the verb.
    return bool(reading) and (anchored or _object_after(sent, seq, head, reading))


_QUESTION_WORDS = frozenset(re.findall(r"\S+", "what when where why how which who whom"))


def _asks(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """The auxiliary ``seq[at]`` opens a question: first in its sentence or clause, or
    after a question word ("When does the worker use ...")."""
    if at == 0 or seq[at - 1].kind == "mark":
        return True
    prev = seq[at - 1]
    return prev.kind in ("word", "function") and sent.tokens[prev.index].text in _QUESTION_WORDS


def _nominal(sent: lex.Sentence, slot: Slot) -> bool:
    """A word that may close a noun phrase: a content word or acronym, a value, "users"."""
    if slot.kind == "literal":
        return True
    if slot.kind == "word":
        return not slot.key.startswith("m:")
    return slot.kind == "function" and sent.tokens[slot.index].text in _SUBJECT_NOUNS


# These nouns can take a base verb without an -s suffix on the subject.
# Collective agreement varies by dialect. Read it only in the subject slot,
# since neither class tells us how a verb itself is inflected.
_IRREGULAR_PLURALS = frozenset({
    "children", "criteria", "feet", "indices", "matrices", "men", "mice", "people",
    "personnel", "phenomena", "police", "teeth", "women",
})
_COLLECTIVES = frozenset({
    "audience", "board", "committee", "company", "council", "crew", "data", "department",
    "faculty", "family", "government", "group", "jury", "management", "media", "public",
    "staff", "team",
})


def _subject(sent: lex.Sentence, seq: tuple[Slot, ...], k: int) -> tuple[str, int] | None:
    """``(number, start)`` of the subject whose last word or value is ``seq[k]``: ``one``,
    ``many`` or ``any`` and the index of its first slot.

    Read leftwards to the start of its clause: noun phrases (words, values, articles,
    quantifiers) joined by "and"/"or" or by a preposition that starts a post-modifier ("the
    workers in src/x.py", "the owners of the cache"). The head is the last word of the
    first noun phrase ("workers"), a joined subject ("clients and workers", "both A and
    B") is ``any``. A verb inside it ("the scheduler checks runs", "the workers send
    records") makes the edited word an object, not a predicate: None, unless an "and"
    after that verb starts a new clause ("... and the workers use").
    """
    chain: list[int] = []
    i = k
    while i >= 0 and len(chain) < _SUBJECT_SPAN:
        slot = seq[i]
        text = sent.tokens[slot.index].text if slot.kind == "function" else ""
        # A word, value, article, quantifier or "and", or a preposition that starts the
        # post-modifier of a noun before it.
        if not (_nominal(sent, slot) or text in _SUBJECT_GLUE or (
                text in _POSTMODIFIER and i and _nominal(sent, seq[i - 1]))):
            break
        chain.append(i)
        i -= 1
    if i >= 0 and len(chain) >= _SUBJECT_SPAN:
        return None  # too long to be read as one subject
    chain.reverse()
    start = 0
    for n, at in enumerate(chain):
        if n >= start and n and _clause_verb(sent, seq, at, last=at == k):
            joins = [m for m in range(n + 1, len(chain)) if seq[chain[m]].kind == "function"
                     and sent.tokens[seq[chain[m]].index].text in _COORDINATING]
            if not joins:
                return None
            start = joins[0] + 1
    chain = chain[start:]
    if not chain:
        return None
    words = [seq[at] for at in chain]
    if not any(_nominal(sent, s) for s in words):
        return None
    if any(s.kind == "function" and sent.tokens[s.index].text in _JOINING for s in words):
        return "any", chain[0]
    first = []  # the first noun phrase: up to its post-modifier
    for s in words:
        if s.kind == "function" and sent.tokens[s.index].text in _POSTMODIFIER and first:
            break
        first.append(s)
    head = next((s for s in reversed(first) if _nominal(sent, s)), None)
    if head is None:
        return None
    if head.kind == "literal":
        return "one", chain[0]
    tok = sent.tokens[head.index]
    if _verb(tok) and _past(tok):
        return None  # "the scheduler checked runs": a past verb heads no subject
    if tok.text in _COLLECTIVES:
        return "any", chain[0]
    return ("many" if _plural(tok.text) or tok.text in _IRREGULAR_PLURALS else "one"), chain[0]


def _clause_verb(sent: lex.Sentence, seq: tuple[Slot, ...], at: int, *, last: bool) -> bool:
    """``seq[at]``, inside a would-be subject, is the verb of a clause: a finite form after
    a noun ("the scheduler checks") or after a path ("the worker in src/x.py deletes"), or
    a base form after a plural noun ("the workers send"). A word written like a plural
    noun closing the subject after another noun ("the audit logs") is left to the
    agreement with the verb after it."""
    slot, before = seq[at], seq[at - 1]
    if slot.kind != "word" or not _nominal(sent, before):
        return False
    tok = sent.tokens[slot.index]
    if not _verb(tok):
        return False
    form = _verb_forms(tok)
    if before.kind == "literal":
        return sent.literals[before.index].kind in lex.ANCHOR_KINDS and bool(
            form & {"s", "past"})
    if "base" in form and before.kind == "word" and _plural(sent.tokens[before.index].text):
        return True
    return not last and bool(form & {"s", "past"})


def _object_after(sent: lex.Sentence, seq: tuple[Slot, ...], head: Slot,
                  reading: frozenset[str] | set[str], *, strict: bool = False) -> bool:
    """The word after the verb ``head`` starts its object.

    An article, determiner, quantifier, object pronoun or value does ("deletes the
    records", "upload it", "use 3 workers"); unless ``strict``, so does a word that is not
    the clause's own verb ("limit weekly approvals", "drop expired rows": a past or
    outcome form before a noun modifies it). A noun the edit only renames is followed by
    its verb instead: a base verb, an outcome or a past form after a finite one ("the
    nightly jobs fail on Mondays"), or a finite verb with its own object after a base form
    ("the sales report covers the period"). A verb used as a noun before another noun
    starts the object of a past form ("deleted release notes") or of a known verb in -s
    (:func:`_adjunct`: "keeps audit logs", "deletes test results").
    """
    at = seq.index(head) + 1
    while at < len(seq) and seq[at].kind == "soft" and seq[at].key.startswith("q:"):
        at += 1  # "uses only the archive"
    nxt = seq[at] if at < len(seq) else None
    if nxt is None or nxt.kind in ("mark", "soft"):
        return False
    if nxt.kind == "literal":
        return True
    tok = sent.tokens[nxt.index]
    if nxt.kind == "function":
        if (tok.text in lex._NEGATORS and _past(tok) and at + 1 < len(seq)
                and _nominal(sent, seq[at + 1])):
            return True  # "retains rejected orders" has an object after "retains"
        return tok.text in _DETERMINERS or tok.text in _OBJECT_PRONOUNS or (
            tok.text in _SUBJECT_NOUNS)
    if strict or nxt.key.startswith("m:"):
        return False
    after = seq[at + 1] if at + 1 < len(seq) else None
    if tok.text in _OUTCOME_WORDS or _past(tok):
        return after is not None and after.kind == "word" and not after.key.startswith("m:")
    if "base" not in reading:  # a finite form: "checks", "deleted"
        if not (_verb(tok) and not _finite(tok)) or "s" not in reading:
            return True  # a past form never closes a plural subject: "deleted release notes"
        # A known verb before a noun used as a modifier: "keeps audit logs" (never the
        # plural noun of "the export jobs write reports").
        return _verb(sent.tokens[head.index]) and _adjunct(sent, seq, at)
    if _verb(tok) and _finite(tok):
        return not (after is not None and (after.kind == "literal" or (
            after.kind == "function" and (sent.tokens[after.index].text in _DETERMINERS
                                          or sent.tokens[after.index].text
                                          in _OBJECT_PRONOUNS))))
    return True


def _adjunct(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> bool:
    """``seq[at]``, a base verb right after a finite one, modifies the noun after it ("keeps
    audit logs", "deletes test results"): that noun is a content word ending the phrase,
    not an adverb, past or outcome form ("the scheduler checks run nightly"), a value or
    a word followed by an explicit object of its own."""
    after = seq[at + 1] if at + 1 < len(seq) else None
    if after is None or after.kind != "word" or after.key.startswith("m:"):
        return False
    word = sent.tokens[after.index]
    if (_adverb(sent, after) or _past(word) or word.text in _OUTCOME_WORDS
            or (_verb(word) and not _finite(word))):
        return False
    nxt = seq[at + 2] if at + 2 < len(seq) else None
    return not (nxt is not None and nxt.kind == "function" and (
        sent.tokens[nxt.index].text in _DETERMINERS
        or sent.tokens[nxt.index].text in _OBJECT_PRONOUNS))


def _mood_swap(unit: lex.Sentence, sent: lex.Sentence, mine: list[Slot],
               theirs: list[Slot]) -> bool:
    """The opening verb of an instruction restated as an account, or back ("Keep the
    migrations idempotent" -> "Kept the migrations"; "Keep the migrations idempotent" ->
    "Discussed the migrations"). Mood and reported outcomes are compared by the modality
    and outcome checks ("Removed the migrations" still reports no removal). The account
    keeps the instruction's action or only reports a discussion of it: "Keep the backups"
    is never restated as "Purged the backups"."""
    if len(mine) != 1 or len(theirs) != 1 or mine[0].kind != "word" or theirs[0].kind != "word":
        return False
    said, cited = unit.tokens[mine[0].index], sent.tokens[theirs[0].index]
    if not ((lex.instructs(sent) and _past(said)) or (lex.instructs(unit) and _past(cited))):
        return False
    if _polar_verbs(said, cited):
        return False
    return _same_action(said, cited) or any(
        form in _DISCOURSE for token in (said, cited) for form in forms(token))


def _restriction(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, cited: Vocabulary
                 ) -> tuple[str, str] | None:
    """``(new modifier, cited noun)`` of a modifier inserted before a cited noun.

    "accepts orders from regional suppliers" restated as "accepts wholesale orders from
    regional suppliers" keeps every cited word and still narrows what the clause is about.
    The inserted words must be new to every cited sentence (a word the statement uses more
    often than they do is new: "accepts import orders" for "The importer accepts orders")
    and sit right before a cited word the two sentences share in place, after a
    determiner, a preposition or the verb whose object they restrict. An adverb before the
    predicate ("the worker silently drops rows", "the workers silently drop rows"), a head
    noun added to a cited name ("the job in src/x.py") and a label before a noun its own
    value identifies ("Policy Decree 2024-05-12", "the internal port 3210") restrict
    nothing.
    """
    after, before = edit.stated_next, edit.cited_next
    if (after is None or before is None or after.kind != "word" or before.kind != "word"
            or after.key != before.key):
        return None
    cited_slots = slots(sent)
    at = cited_slots.index(before)
    if at + 1 < len(cited_slots) and cited_slots[at + 1].kind == "literal":
        return None  # "Decree 2024-05-12": a value names the one thing meant
    added = _kept(unit, edit.stated)
    if not added or len(added) > _MAX_SIDE or any(
            s.kind != "word" or unit.tokens[s.index].text in _LINKING for s in added):
        return None  # "migrations stay idempotent": a predicate, not a modifier
    if _verb_follows(unit, sent, edit, unit.tokens[after.index]):
        return None
    new = [s for s in added
           if not lex.code_shaped(_surface(unit, s)) and not _grounded(cited, unit, s)]
    return (_surface(unit, new[0]), _surface(unit, after)) if new else None


def _verb_follows(unit: lex.Sentence, sent: lex.Sentence, edit: Edit,
                  word: lex.Token) -> bool:
    """The cited word after an insertion is a verb, so the insertion modifies a verb.

    After an article, a determiner, a preposition or a quantifier the word is a noun
    ("the final review"). Otherwise a past or outcome form ("first failed", "3 tests
    failed") is a verb, as is the opening verb of an instruction, a finite form after a
    path or identifier ("src/x.py silently drops"), a pronoun, modal or qualifier, a form
    an auxiliary takes ("is quietly deleting", "has often used"; never "has stale
    entries"), a finite common verb after a subject that is not itself a verb ("the
    worker silently drops"; "accepts wholesale orders" restricts the object of
    "accepts") and a base form after a plural subject ("the workers silently drop"; "the
    workers send old records" restricts the object of "send").
    """
    prev = edit.stated_prev
    if prev is not None and prev.kind == "function" and (
            _light(unit, prev) or _phrasal(unit, prev)):
        return False
    if _past(word) or word.text in _OUTCOME_WORDS:
        return True
    if prev is None:
        return lex.instructs(sent)
    if prev.kind == "literal":
        return unit.literals[prev.index].kind in lex.ANCHOR_KINDS and (
            _finite(word) or _verb(word))
    if prev.kind == "soft":
        return True
    if prev.kind == "function":
        before = unit.tokens[prev.index].text
        if before == "to":  # "to safely export" is a verb, "to regional managers" a noun
            return _verb(word) and not _finite(word)
        kind = _auxiliary(unit, prev)
        if kind in ("be", "have", "get"):
            return _verb(word) and _fits(kind, _verb_forms(word))
        return before in _BEFORE_VERB
    if prev.kind != "word":
        return False
    tok = unit.tokens[prev.index]
    if _verb(tok) and (_finite(tok) or "base" in _verb_forms(tok)) and _predicate_of(
            unit, prev, (), plain=True, frame=_MIN_FRAME + 1, joined=False):
        return False  # the word before is the predicate, the insertion modifies its object
    if _verb(word) and _finite(word):
        return not (_verb(tok) and _finite(tok))
    return _verb(word) and "base" in _verb_forms(word) and _plural(tok.text)


def _widened(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, mine: list[Slot],
             theirs: list[Slot], stated: Vocabulary) -> tuple[str, str] | None:
    """``(quantifier, cited word)`` of a cited word replaced by a universal quantifier.

    "Store the backups in the Frankfurt region" restated as "... in any region", or
    "mask customer emails" as "mask all emails", applies the clause where the evidence
    never did. A quantifier added next to the cited word ("all customer emails") replaces
    nothing, and one put in another quantifier's place ("several" -> "each") is a shift of
    force for :mod:`aitopsy.policy.support_force`.
    """
    quantifier = next((s for s in edit.stated if s.kind == "function"
                       and unit.tokens[s.index].text in _UNIVERSAL), None)
    if quantifier is None or any(not _phrasal(unit, s) for s in mine):
        return None
    if not theirs or any(s.kind != "word" or sent.tokens[s.index].text in _QUANTITY_WORDS
                         for s in theirs):
        return None
    gone = [s for s in theirs if not lex.code_shaped(_surface(sent, s))
            and _dropped(stated, sent, s)]
    return (_surface(unit, quantifier), _surface(sent, gone[0])) if gone else None


# Particles that finish a phrasal verb ("rolled back", "set aside", "shut down"): the verb
# and its particle name one action, looked up as one word ("rollback", "setup") first.
_VERB_PARTICLES = frozenset(re.findall(r"\S+", "up down off out over away back aside"))
# Function words a rewritten predicate may gain or lose around the words that name its
# relation: prepositions and particles of the verb or adjective ("lives in", "is allergic
# to", "moved to"). Auxiliaries, copulas and group adverbs are read by their own helpers.
# A preposition exchanged on its own ("by Friday" -> "on Friday", "in" -> "outside") is
# left to the direction and scope checks.
_RELATION_GLUE = _PREPOSITIONS | _VERB_PARTICLES | {"of", "to"}


def _relation_words(sent: lex.Sentence, side: list[Slot]) -> list[Slot] | None:
    """The slots of one side of an edit that name the relation of its predicate, or None
    when the side is not a predicate rebuilt around auxiliaries, copulas, adverbs,
    particles and prepositions (a pronoun, conjunction, negator, mark or value rebuilds
    the clause and is left to the other checks).

    The relation is named by the content words of the side and by a common verb written
    as a stop word ("set aside"; an auxiliary only where it ends its verb group: "has
    peanuts", never the "has" of "has visited"); a side made only of a copula and a
    preposition ("is from") is named by its preposition. The side reads in predicate
    order: auxiliaries and adverbs, the relation, then its particles and prepositions.
    """
    words: list[Slot] = []
    glue: list[Slot] = []
    copula = False
    for n, slot in enumerate(side):
        if slot.kind not in ("word", "function") or _negator(sent, slot):
            return None
        if slot.key.startswith("m:"):
            return None  # a mood word is compared by the modality check
        text = sent.tokens[slot.index].text
        kind = _auxiliary(sent, slot)
        if text in _RELATION_GLUE and (slot.kind == "function" or words):
            glue.append(slot)  # a particle or preposition after the predicate
        elif glue:
            return None  # "intends to file": another verb after it frames an action
        elif slot.kind == "word" or (text in _STOP_VERBS and (kind is None or not any(
                s.kind == "word" for s in side[n + 1:]))):
            words.append(slot)
        elif words or (kind is None and not _adverb(sent, slot)):
            return None  # an auxiliary after the predicate belongs to a verb outside
        else:
            copula = copula or kind == "be"
    if len(words) > _MAX_SIDE or not (words or glue):
        return None  # "are" of "jobs are | failing": the predicate is outside the edit
    if words or not copula:
        return words
    return [s for s in glue if sent.tokens[s.index].text in _PREPOSITIONS]


def _relation_actions(sent: lex.Sentence, side: list[Slot]) -> frozenset[int]:
    """The action classes of the verbs of one side; a verb with its particle is looked up
    as one word ("rolled back": "rollback") and falls back on the verb alone."""
    found: frozenset[int] = frozenset()
    for n, slot in enumerate(side):
        if slot.kind not in ("word", "function"):
            continue
        tok = sent.tokens[slot.index]
        nxt = side[n + 1] if n + 1 < len(side) else None
        particle = (sent.tokens[nxt.index].text if nxt is not None
                    and nxt.kind in ("word", "function")
                    and sent.tokens[nxt.index].text in _VERB_PARTICLES else None)
        joined: frozenset[int] = frozenset()
        if particle is not None:
            base = _STOP_VERBS.get(tok.text)
            for form in (lex.stem(base),) if base is not None else forms(tok):
                joined |= _ACTION_OF.get(lex.stem(form + particle), frozenset())
        found |= joined or _actions(tok)
    return found


def _relation(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, mine: list[Slot],
              theirs: list[Slot], cited: Vocabulary, stated: Vocabulary
              ) -> tuple[str, str] | None:
    """``(new word, replaced word)`` of a predicate that asserts another relation of the
    same subject while it gains or loses an auxiliary, a copula, a particle or a
    preposition: "Ana lives in Porto" -> "Ana was born in Porto", "Bob is allergic to
    peanuts" -> "Bob likes peanuts", "The migration was rolled back" -> "... was applied",
    "Lia visited Oslo" -> "Lia moved to Oslo", "Luis lives in Porto" -> "Luis is from
    Porto". The shared subject, place or object is no evidence for the new relation.

    The edit follows a word both sentences share (the subject), and each side is a
    predicate (:func:`_relation_words`). The relation is new when the statement names it
    with a word no cited sentence uses (:func:`_grounded`, so a word of the same family
    restates it: "is allergic" -> "has an allergy", "lives" -> "is living") and drops a
    cited one (:func:`_dropped`); a relation named only by a preposition is new where the
    other side of the edit does not write it ("lives in" -> "is in" keeps the place). Two
    verbs of one action class (:data:`_ACTION_CLASSES`, a phrasal verb read as one word:
    "rolled back" -> "reverted", "shut down" -> "stopped") restate one action unless they
    are each other's reversal. Negations are compared by the polarity check.
    """
    if edit.stated_prev is None:
        return None
    said, was = _relation_words(unit, mine), _relation_words(sent, theirs)
    if not said or not was or len(said) + len(was) == len(mine) + len(theirs):
        return None  # no auxiliary, copula, particle or preposition: words in place

    def other(sentence: lex.Sentence, side: list[Slot]) -> set[str]:
        return {sentence.tokens[s.index].text for s in side if s.kind == "function"}

    new = [s for s in said if (
        not lex.code_shaped(_surface(unit, s)) and (
            not _grounded(cited, unit, s) if s.kind == "word"
            else _uses(sent, unit.tokens[s.index]) < _uses(unit, unit.tokens[s.index])
            if unit.tokens[s.index].text in _STOP_VERBS
            else unit.tokens[s.index].text not in other(sent, theirs)))]
    gone = [s for s in was if (
        not lex.code_shaped(_surface(sent, s)) and (
            _dropped(stated, sent, s) if s.kind == "word"
            else _uses(unit, sent.tokens[s.index]) < _uses(sent, sent.tokens[s.index])
            if sent.tokens[s.index].text in _STOP_VERBS
            else sent.tokens[s.index].text not in other(unit, mine)))]
    if not new or not gone:
        return None
    if any(_polar_verbs(unit.tokens[a.index], sent.tokens[b.index])
           for a in said for b in was):
        return _surface(unit, new[0]), _surface(sent, gone[0])
    if _relation_actions(unit, mine) & _relation_actions(sent, theirs):
        return None
    return _surface(unit, new[0]), _surface(sent, gone[0])


# Verbs that pick an object rather than act on it. A choice made for the object ("We chose
# the local cache", "We decided on a local cache", "The team voted for remote backups")
# authorizes using or keeping it (:data:`_CHOSEN_USE`), never another action on it.
# "choose" and its kin take the object directly; "decide" and its kin only through a
# preposition of choice ("decided against" is a rejection).
_CHOOSING = frozenset(lex.stem(form) for w in re.findall(r"\S+", """
choose select pick adopt approve prefer favor favour
""") for form in _inflections(w))
_DECIDING = frozenset(lex.stem(form) for w in re.findall(r"\S+", "decide opt settle agree vote go")
                      for form in _inflections(w))
_FOR_CHOICE = frozenset({"on", "upon", "for", "with"})
_CHOSEN_USE = frozenset(n for n, line in enumerate(_ACTION_CLASSES)
                        if line[0] in ("use", "keep"))
_SUBJECT_PRONOUNS = frozenset(re.findall(r"\S+", "i we you they he she"))
_COMMAND_GLUE = _RELATION_GLUE | {"against"}  # "decided against", "voted against"


def _opens_command(sent: lex.Sentence, verb: lex.Token, nxt: Slot | None) -> bool:
    """``verb``, the opening verb of ``sent``, is the base form of an instruction followed by
    its object (an article, determiner, pronoun, value or noun): "Apply the migration",
    "Accept the invitation", "Enable remote backups"; never "Stopped the queue"."""
    if not (lex.instructs(sent) or (_verb(verb) and "base" in _verb_forms(verb)
                                    and not _finite(verb))):
        return False
    if nxt is None or nxt.kind == "literal":
        return nxt is not None
    if nxt.kind == "function":
        return sent.tokens[nxt.index].text in _DETERMINERS | _OBJECT_PRONOUNS
    tok = sent.tokens[nxt.index]
    return nxt.kind == "word" and not _past(tok)


def _chosen(sent: lex.Sentence, verb: Slot, glue: list[Slot]) -> bool:
    """The cited predicate ``verb`` with its particles ``glue`` chooses its object."""
    stems = set(forms(sent.tokens[verb.index]))
    base = _STOP_VERBS.get(sent.tokens[verb.index].text)
    if base is not None:
        stems.add(lex.stem(base))
    words = {sent.tokens[s.index].text for s in glue}
    if stems & _CHOOSING:
        return not glue
    return bool(stems & _DECIDING) and len(words) == 1 and words <= _FOR_CHOICE


def _command(unit: lex.Sentence, sent: lex.Sentence, edit: Edit, mine: list[Slot],
             theirs: list[Slot]) -> tuple[str, str] | None:
    """``(command verb, cited verb)`` of a claim that opens with a command the cited
    predicate does not give.

    The statement opens with an instruction whose verb (after group adverbs: "Please
    start") replaces the opening predicate of the cited sentence: an instruction with its
    particle ("Roll back" -> "Apply", "Shut down" -> "Start") or a short subject with its
    verb group and particles ("We ruled out" -> "Use", "The team voted against" ->
    "Enable", "We declined" -> "Accept", "We chose" -> "Remove"). The shared object is no
    evidence for the new action. The command is supported only where the cited predicate
    names the same action (:data:`_ACTION_CLASSES`, a phrasal verb read as one word:
    "Shut down" -> "Stop", "We rebooted" -> "Restart"; never its reversal) or chooses its
    object (:func:`_chosen`) and the command uses or keeps it ("We chose the local cache"
    -> "Use the local cache"). An observation or a rejection of the object gives no action
    on it. A lone cited verb is compared by :func:`_compared`, a negation by the polarity
    check. Bounded: the cited side is at most one subject, one verb group and particles.
    """
    if not edit.opening:
        return None
    *lead, head = mine
    said = unit.tokens[head.index] if head.kind in ("word", "function") else None
    if said is None or (head.kind == "function" and said.text not in _STOP_VERBS) or any(
            not _adverb(unit, s) for s in lead) or not _opens_command(unit, said,
                                                                      edit.stated_next):
        return None
    n = len(theirs)
    while n and theirs[n - 1].kind == "function" and (
            sent.tokens[theirs[n - 1].index].text in _COMMAND_GLUE):
        n -= 1
    if n == 0 or n == len(theirs) == 1:
        return None
    verb, glue, before = theirs[n - 1], theirs[n:], theirs[:n - 1]
    if verb.kind not in ("word", "function") or len(glue) > 2:
        return None
    was = sent.tokens[verb.index]
    if verb.kind == "function" and was.text not in _STOP_VERBS:
        return None
    k = 0
    while k < len(before) and _auxiliary(sent, before[k]) is None and not (
            _adverb(sent, before[k]) or _negator(sent, before[k])):
        k += 1
    subject, group = before[:k], before[k:]
    if any(_negator(sent, s) for s in (*before, *mine)) or len(group) > _GROUP_SPAN or any(
            _auxiliary(sent, s) is None and not _adverb(sent, s) for s in group):
        return None
    if subject:
        if len(subject) > _MAX_SIDE or not all(
                (s.kind == "function" and sent.tokens[s.index].text in _SUBJECT_PRONOUNS)
                or (s.kind == "word" and not _verb(sent.tokens[s.index])) for s in subject):
            return None
        if not (group or _finite(was)):
            return None
    elif group or not _opens_command(sent, was, edit.cited_next):
        return None
    said_actions = _actions(said)
    if said_actions & _relation_actions(sent, [verb, *glue]) and not _polar_verbs(said, was):
        return None
    if said_actions & _CHOSEN_USE:
        from aitopsy.policy import support_assignments as assignments

        if _chosen(sent, verb, glue) or assignments.replacement_use(unit, sent) is True:
            return None
    return _surface(unit, head), _surface(sent, verb)


def substitution(unit: lex.Sentence, sent: lex.Sentence, *, cited: Vocabulary,
                 stated: Vocabulary, quoted_heading: str = "",
                 following: lex.Sentence | None = None) -> tuple[str, str] | None:
    """``(new word, replaced word)`` of an in-place substitution of a cited word, else None.

    ``cited`` holds every cited sentence's content stems (a word any of them uses is not
    new); ``stated`` the statement's own (a cited word it still uses is not replaced).
    The edit must stay inside one clause, sit in a frame of identical words or values
    (at least two around it, so a lone shared word between two rewritten stretches is a
    rewording: "if the checksum differs" -> "after a checksum mismatch") and change no
    function word other than an article, a determiner, a quantifier opening a phrase of
    the edit, or a preposition when the cited side names a place ("in Spain" ->
    "worldwide"): "I updated the import" -> "fix imports" rebuilds a clause around a new
    subject and mood, it does not put another word in a cited word's place. A cited
    common verb written as a stop word ("uses") counts as a verb, and so does a verb
    after auxiliaries of the same edit ("is using" -> "purges"), also where its verb
    group is longer than an edit's bound of words ("will already have been keeping" ->
    "deletes"); such a side is never read word by word. One verb exchanged for
    another as the predicate of the same clause (:func:`_compared`) is a substitution
    unless the two name the same action (:func:`_same_action`). A cited word counts as
    replaced while the statement says its word family less often than the cited sentence
    (:func:`_dropped`), and a statement word as new while it says its family more often
    than the cited sentences (:func:`_grounded`): a cognate kept elsewhere ("the audit
    report") never stands for the replaced word ("the auditor"). An insertion is reported
    when it restricts a cited noun (:func:`_restriction`), and a cited word replaced by a
    universal quantifier when it widens the clause (:func:`_widened`).
    """
    for edit in edits(unit, sent):
        unknown = _new_short_name(unit, sent, edit, quoted_heading)
        if unknown:
            return unknown, _surface(sent, edit.cited[0]) if edit.cited else ""
        term = _new_term(unit, sent, edit)
        if term is not None:
            return term
        if not edit.stated or edit.frame < _MIN_FRAME:
            continue  # a deletion replaces nothing
        if not edit.cited:
            found = _restriction(unit, sent, edit, cited)
            if found is not None:
                return found
            continue
        places = _names_place(sent, edit.cited)
        mine = _kept(unit, edit.stated, places=places)
        theirs = _kept(sent, edit.cited, places=places)
        # Both sides can be negative, yet describe different histories.
        # "No longer" describes a change. "Never" rules out any earlier use.
        negative = _negative_form(unit, mine)
        prior = _negative_form(sent, theirs)
        if negative and prior and negative != prior and "no longer" in (negative, prior):
            return negative, prior
        # A side longer than the bound is read only as one verb after its verb group ("has
        # just been keeping", "will already have been saving"), never as words in place.
        long = len(mine) > _MAX_SIDE or len(theirs) > _MAX_SIDE
        if not long:
            widened = _widened(unit, sent, edit, mine, theirs, stated)
            if widened is not None:
                return widened
        if not mine or not theirs:
            continue
        found = _command(unit, sent, edit, mine, theirs)
        if found is not None:
            return found
        pair = _verb_pair(unit, sent, mine, theirs)
        if long and pair is None:
            found = _relation(unit, sent, edit, mine, theirs, cited, stated)
            if found is not None:
                return found
            continue
        if pair is not None and _compared(unit, sent, edit, pair):
            said, was = unit.tokens[pair.said.index], sent.tokens[pair.cited.index]
            if ({_STOP_VERBS.get(said.text), _STOP_VERBS.get(was.text)} == {"have", "use"}
                    and _assigned_setting(unit, said) and _assigned_setting(sent, was)):
                continue
            same = _same_route(unit, sent, said, was)
            if (_same_action(said, was) if same is None else same) or (
                    edit.opening and _mood_swap(unit, sent, mine, theirs)):
                continue
            if (_moved(said, unit, sent, cited, _surface(unit, pair.said))
                    or _uses(unit, was) > _uses(sent, was) - 1):
                continue  # a cited verb moved here, or the replaced verb is still said
            return _surface(unit, pair.said), _surface(sent, pair.cited)
        # One short name may stand for a cited phrase with its function words ("time to
        # live" -> "TTL"); any other function word replaced rebuilds the clause.
        short = len(mine) == 1 and mine[0].kind == "word" and _acronym(_surface(unit, mine[0]))
        if long or any(s.kind == "mark" for s in theirs) or any(
                s.kind in ("mark", "function") for s in mine) or (
                not short and any(s.kind == "function" for s in theirs)):
            # The predicate may still be another relation of the same subject, rebuilt
            # around an auxiliary, copula, particle or preposition (:func:`_relation`).
            found = None if long else _relation(unit, sent, edit, mine, theirs, cited,
                                                stated)
            if found is not None:
                return found
            continue
        if edit.opening and _mood_swap(unit, sent, mine, theirs):
            continue
        gone = [s for s in theirs if s.kind == "word" and not lex.code_shaped(_surface(sent, s))
                and _dropped(stated, sent, s)]
        # A supported short name still cannot replace another acronym. An
        # expansion may stand for the acronym it spells.
        named = any(_acronym(_surface(sent, s)) for s in gone)
        if named and len(theirs) == 1 and _initials(sent, theirs[0], unit, mine):
            continue
        new = [s for s in mine if s.kind == "word"
               and not (lex.code_shaped(_surface(unit, s))
                        or (_acronym(_surface(unit, s)) and not named))
               and not _grounded(cited, unit, s)]
        if new and gone:
            return _surface(unit, new[0]), _surface(sent, gone[0])
    # A change of voice or recipient framing splits the verb from its roles: compare the
    # predicates themselves (imported here: that module reads helpers of this one).
    from aitopsy.policy import support_predicates
    return support_predicates.changed(unit, sent, cited=cited, quoted_heading=quoted_heading,
                                      following=following)


def _uses(sent: lex.Sentence, token: lex.Token) -> int:
    """How often ``sent`` writes a form of ``token`` ("export", "exports", "exported")."""
    base = _STOP_VERBS.get(token.text)
    want = {lex.stem(base)} if base is not None else set(forms(token))
    count = 0
    for tok in sent.tokens:
        other = _STOP_VERBS.get(tok.text)
        if ({lex.stem(other)} if other is not None else set(forms(tok))) & want:
            count += 1
    return count


def _moved(said: lex.Token, unit: lex.Sentence, sent: lex.Sentence, cited: Vocabulary,
           surface: str) -> bool:
    """The statement's new verb restates a cited word rather than replacing one.

    "We parse the file and then validate it" supports "We validate the file": the cited
    sentence says "validate" where the statement does not. "Mask the emails before
    export" never supports "Export the emails before export": the statement keeps the
    cited "export" and adds another one. A word only another cited sentence uses is
    pooled evidence, as long as the cited sentences use its family as often as the
    statement does: "The importer checks the queue" never supports "The importer imports
    the queue".
    """
    here = _uses(sent, said)
    if here == 0:
        if not cited.knows(said, surface):
            return False
        have = cited.count(said)
        return have == 0 or have >= _own(unit).count(said)
    return here > _uses(unit, said) - 1


def _traded(unit: lex.Sentence, sent: lex.Sentence, edit: Edit
            ) -> tuple[frozenset[str], frozenset[str]] | None:
    """``(cited keys, stated keys)`` of an edit made only of words and values."""
    if not edit.cited or not edit.stated:
        return None
    mine, theirs = _kept(unit, edit.stated), _kept(sent, edit.cited)
    if (not mine or not theirs or len(mine) > _MAX_SIDE or len(theirs) > _MAX_SIDE
            or any(s.kind not in ("word", "literal") for s in (*mine, *theirs))):
        return None
    return (frozenset(s.key for s in theirs),
            frozenset(_stated_key(unit, s, sent) for s in mine))


def _apart(sent: lex.Sentence, lo: int, hi: int) -> bool:
    """Two cited words at ``lo`` and ``hi`` play different parts of one clause: a word or
    value stands between them (not only "and", "or" or an article) and no clause mark."""
    between = [s for s in slots(sent) if lo <= s.start and s.end <= hi]
    return (any(s.kind in ("word", "literal") for s in between)
            and not any(s.kind == "mark" for s in between))


def _transposed(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """Two words or anchors that each sit exactly where the other one stood.

    The alignment may read such a swap as one item moved across the other ("src/a.py
    imports src/b.py" -> "src/b.py imports src/a.py"); its neighbours tell it apart: in
    the statement each item has the neighbours the other one has in the cited sentence,
    and a word or value is among them, so two clauses that only trade places ("back up
    the database at 02:00 and rotate the logs at 03:30") are not read as a swap. Only
    words and anchors that occur once in each sentence are compared; values keep their
    own subjects through the binding check.
    """
    cited = [s for s in slots(sent) if not _light(sent, s)]
    stated = [s for s in slots(unit) if not _light(unit, s)]
    keys_a = [s.key for s in cited]
    keys_b = [_stated_key(unit, s, sent) for s in stated]
    count_a, count_b = Counter(keys_a), Counter(keys_b)
    where_a = {key: i for i, key in enumerate(keys_a) if count_a[key] == 1}
    where_b = {key: j for j, key in enumerate(keys_b) if count_b[key] == 1}

    def item(slot: Slot) -> bool:
        return slot.kind == "word" or (
            slot.kind == "literal" and sent.literals[slot.index].kind in lex.ANCHOR_KINDS)

    def around(keys: list[str], i: int) -> tuple[str | None, str | None]:
        return (keys[i - 1] if i else None, keys[i + 1] if i + 1 < len(keys) else None)

    def framed(i: int) -> bool:
        return any(0 <= n < len(cited) and cited[n].kind in ("word", "literal")
                   for n in (i - 1, i + 1))

    items = sorted((where_a[key], key) for key in where_a.keys() & where_b.keys()
                   if item(cited[where_a[key]]) and framed(where_a[key]))
    for k, (i, first) in enumerate(items):
        for i2, second in items[k + 1:]:
            j, j2 = where_b[first], where_b[second]
            if (j2 < j and around(keys_a, i) == around(keys_b, j2)
                    and around(keys_a, i2) == around(keys_b, j)
                    and _apart(sent, cited[i].end, cited[i2].start)):
                return _surface(sent, cited[i]), _surface(sent, cited[i2])
    return None


_PHRASE_WORDS = 3  # words or anchors of one traded phrase ("the senior vendor manager")
_PIVOT_SLOTS = 4  # slots between two traded phrases ("notifies", "in src/x.py must brief")
# Words that join list members or clauses: phrases on either side of them may trade places.
_JOINS = _COORDINATING | frozenset({"then", "while", "whereas", "plus", "versus", "vs"})


@lru_cache(maxsize=4096)
def _phrases_traded(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """Two cited phrases, one of several words, that trade places around the same words.

    "The vendor manager notifies the account officer" restated as "The account officer
    notifies the vendor manager": the alignment reads one phrase as kept and the other as
    moved, but each phrase (one to three words or anchors, articles aside) now stands
    between the neighbours the other one had, and the words between them ("notifies",
    "must brief", "in src/x.py notifies") are the same in both sentences. Those words hold
    a word or value and no clause mark or coordinator, so a reordered list ("the vendor
    manager and the account officer"), a change of voice ("is notified by" keeps other
    words between the phrases) and two clauses that trade places are no exchange. Each
    phrase occurs once in each sentence. Linear in the sentence length: the phrases of the
    statement are indexed once and each cited phrase is looked up.
    """
    cited = [s for s in slots(sent) if not _light(sent, s)]
    stated = [s for s in slots(unit) if not _light(unit, s)]
    keys_a = tuple(s.key for s in cited)
    keys_b = tuple(_stated_key(unit, s, sent) for s in stated)

    def item(sentence: lex.Sentence, slot: Slot) -> bool:
        return slot.kind == "word" or (
            slot.kind == "literal" and sentence.literals[slot.index].kind in lex.ANCHOR_KINDS)

    def runs(keys: tuple[str, ...], flags: list[bool]) -> dict[tuple[str, ...], list[int]]:
        found: dict[tuple[str, ...], list[int]] = {}
        for i in range(len(keys)):
            for n in range(1, _PHRASE_WORDS + 1):
                if i + n > len(keys) or not flags[i + n - 1]:
                    break
                found.setdefault(keys[i:i + n], []).append(i)
        return found

    def pivot(i: int, j: int) -> bool:
        between = cited[i:j]
        return (any(s.kind in ("word", "literal") for s in between)
                and not any(s.kind == "mark" or (s.index >= 0 and s.kind != "literal"
                                                 and sent.tokens[s.index].text in _JOINS)
                            for s in between))

    flags_a = [item(sent, s) for s in cited]
    flags_b = [item(unit, s) for s in stated]
    runs_a, runs_b = runs(keys_a, flags_a), runs(keys_b, flags_b)

    def edge(keys: tuple[str, ...], i: int) -> str | None:
        return keys[i] if 0 <= i < len(keys) else None

    for i in range(len(keys_a)):
        for n1 in range(1, _PHRASE_WORDS + 1):
            first = keys_a[i:i + n1]
            if len(first) < n1 or len(runs_a.get(first, ())) != 1 or len(
                    runs_b.get(first, ())) != 1:
                continue
            for gap in range(1, _PIVOT_SLOTS + 1):
                k = i + n1 + gap
                if k >= len(keys_a) or not pivot(i + n1, k):
                    continue
                middle = keys_a[i + n1:k]
                for n2 in range(1, _PHRASE_WORDS + 1):
                    second = keys_a[k:k + n2]
                    if (max(n1, n2) < 2 or len(second) < n2 or set(first) & set(second)
                            or len(runs_a.get(second, ())) != 1
                            or len(runs_b.get(second, ())) != 1):
                        continue
                    (j,) = runs_b[second]
                    if (keys_b[j + n2:j + n2 + gap] != middle
                            or keys_b[j + n2 + gap:j + n2 + gap + n1] != first
                            or edge(keys_b, j - 1) != edge(keys_a, i - 1)
                            or edge(keys_b, j + n2 + gap + n1) != edge(keys_a, k + n2)):
                        continue
                    return (sent.text[cited[i].start:cited[i + n1 - 1].end],
                            sent.text[cited[k].start:cited[k + n2 - 1].end])
    return None


def exchange(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, str] | None:
    """``(words, words)`` of two cited words, anchors or phrases that trade places in a clause.

    "The importer in src/x.py notifies the exporter" restated as "The exporter in src/x.py
    notifies the importer" keeps every word and swaps the actor with the recipient. Both
    edits hold only words and values (a change of voice brings "is" and "by" with it), and
    a word or value separates them, so members of one list ("lint and tests" -> "tests and
    lint") may be reordered. Phrases of several words ("the vendor manager notifies the
    account officer" -> "the account officer notifies the vendor manager") trade places
    the same way (:func:`_phrases_traded`).
    """
    found = [(edit, keys) for edit in edits(unit, sent)
             if (keys := _traded(unit, sent, edit)) is not None]
    for k, (first, (cited_a, stated_a)) in enumerate(found):
        for second, (cited_b, stated_b) in found[k + 1:]:
            if cited_a == stated_b and stated_a == cited_b and cited_a != cited_b and _apart(
                    sent, first.cited[-1].end, second.cited[0].start):
                return _surface(sent, first.cited[0]), _surface(sent, second.cited[0])
    from aitopsy.policy import support_assignments, support_predicates

    swapped = _transposed(unit, sent) or _phrases_traded(unit, sent)
    if swapped:
        return swapped
    inverted = support_predicates.inverted(unit, sent)
    # "A was replaced by B" makes B the new choice. In "Use B", B is
    # correctly the object, even though it was the agent in the passive.
    if inverted and len(edits(unit, sent)) == 1 and (
            support_assignments.replacement_use(unit, sent) is True):
        return None
    return inverted


# Prepositions that place a clause somewhere ("in Portugal", "on Windows").
_PLACE = frozenset(re.findall(r"\S+", "in on at within across throughout inside"))


def dropped_place(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, ...] | None:
    """The words of a named place, platform or group the statement drops in place.

    "Enable the discount for customers in Portugal" restated as "Enable the discount for
    customers" (or "for all customers") applies the rule to every customer; "Never use
    src/x.py on Windows" as "Never use src/x.py" forbids it everywhere. The dropped phrase
    is a place preposition and at most three words with a capitalized name or a platform
    among them (a clause comma at its edge goes with it), cut out next to a word the
    statement keeps; a name the statement still uses has only moved. An acronym alone
    ("in CI", "in JSON") is not read as a place (stages and acronyms named with "the" are
    :func:`scope_change`'s), the day of a past event is a narrative detail ("On Monday the
    importer dropped 40 rows" -> "The importer dropped 40 rows"), and shortening otherwise
    stays allowed ("supports Python 3.12 across all supported platforms" -> "supports
    Python 3.12").
    """
    said = {t.text for t in unit.tokens}
    for edit in edits(unit, sent):
        if edit.stated or not edit.cited or edit.frame < 1:
            continue
        side = [s for s in edit.cited if not _light(sent, s)]
        while side and side[-1].kind == "mark":
            side.pop()
        while side and side[0].kind == "mark":
            side.pop(0)
        if not 2 <= len(side) <= _MAX_SIDE + 1:
            continue
        head, rest = side[0], side[1:]
        if head.kind != "function" or sent.tokens[head.index].text not in _PLACE or any(
                s.kind != "word" for s in rest):
            continue
        named = [s for s in rest if not _acronym(_surface(sent, s))
                 and sent.tokens[s.index].text in lex.names(sent, s.start, s.end)]
        if named and not any(sent.tokens[s.index].text in said for s in named) and not (
                _narrative(unit, sent) and all(
                    _dated(sent.tokens[s.index].text) for s in named)):
            return tuple(_surface(sent, s) for s in side)
    return None


# -- scope phrases -------------------------------------------------------------------------
# A deployment stage or environment as written in running text ("in staging", "to prod",
# "in CI", "the dev environment"), each with one canonical name so "prod" restates
# "production".
_STAGES = {word: stage for stage, words in (
    ("staging", "staging stg"),
    ("production", "production prod"),
    ("development", "development dev"),
    ("preprod", "preprod pre-prod preproduction pre-production"),
    ("qa", "qa"), ("uat", "uat"), ("sandbox", "sandbox sandboxes"), ("canary", "canary"),
    ("ci", "ci"),
) for word in words.split()}
_STAGE_NAMES = frozenset(_STAGES.values())
# A stage is the scope itself where it heads its phrase ("in staging", "to prod") or names
# an environment ("in the staging environment"); before another noun it is part of that
# thing's name ("for the staging cluster", "the prod database"), which may be shortened.
_ENVIRONMENT_NOUNS = frozenset(lex.stem(w) for w in re.findall(r"\S+", """
environment environments env envs tier tiers
"""))
# Nouns that make a phrase a region, jurisdiction or zone ("in the western datacenter",
# "from the northern region") or a day or window of time ("on weekdays", "at night",
# "during business hours", "during scheduled maintenance"). No place, customer or group is
# listed: a capitalized name or an acronym named with "the" ("in the EEA") is recognised by
# its form.
_REGION_NOUNS = frozenset(lex.stem(w) for w in re.findall(r"\S+", """
region regions zone zones datacenter datacenters datacentre datacentres jurisdiction
jurisdictions country countries territory territories continent continents province
provinces
"""))
_TIME_NOUNS = frozenset(re.findall(r"\S+", """
weekday weekdays weekend weekends workday workdays weeknight weeknights holiday holidays
night nights nighttime daytime morning mornings afternoon afternoons evening evenings
dawn dusk sunrise sunset
monday mondays tuesday tuesdays wednesday wednesdays thursday thursdays friday fridays
saturday saturdays sunday sundays maintenance
"""))
_HOURS = frozenset({"hour", "hours"})  # a window only with a word before it: "office hours"
# Prepositions that open a scope phrase, and those that put the clause outside it.
_SCOPE_OPEN = frozenset(re.findall(r"\S+", """
in on at within across throughout inside during for from to into onto over
"""))
_SCOPE_EXCLUDE = frozenset(re.findall(r"\S+", "outside beyond except excluding"))
# A purpose or beneficiary ("for staging", "Keep the pool at 10 connections for staging")
# may be shortened away like other adjuncts; another stage put in its place is still a
# substitution (:func:`substitution`, the contrast pairs of the support check).
_PURPOSE = frozenset({"for"})
# Parts of a path or identifier that name a CI configuration ("ci/smoke.yml", "gitlab-ci",
# ".github/workflows/lint.yml"): a script kept there runs in CI.
_CI_PARTS = frozenset(re.findall(r"\S+", "ci circleci jenkinsfile travis buildkite"))
_PARTS_RE = re.compile(r"[\W_]+")


class ScopeTerm(NamedTuple):
    """A word that limits where or when its clause applies (see :func:`scope_terms`)."""

    at: int  # index of the scope word in :func:`slots`
    opener: int  # index of the preposition opening its phrase, -1 if none ("the dev env")
    kind: str  # stage, region, time, named (an acronym named with "the"), name
    keys: tuple[tuple[int, str], ...]  # (slot index, canonical key) of it and its modifiers
    plural: bool


def _scope_key(word: str) -> str:
    low = word.casefold()
    return _STAGES.get(low) or lex.stem(low)


def _says(key: str, kind: str, named: frozenset[str], vocab: Vocabulary) -> bool:
    """``key`` is named by a sentence whose scope keys are ``named`` and vocabulary
    ``vocab``. A stage is matched by its own names only ("prod" for "production", never
    "product"); a region or time noun also by its word family ("weekday"/"weekdays")."""
    if key in named:
        return True
    if kind == "stage" or key in _STAGE_NAMES:
        return any(lex.stem(word) in vocab.stems for word, stage in _STAGES.items()
                   if stage == key)
    return vocab.has(key)


def _opener(sent: lex.Sentence, seq: tuple[Slot, ...], at: int) -> int:
    """The preposition that opens the phrase of ``seq[at]``, or -1.

    Articles, determiners and up to two modifying words ("in the western datacenter",
    "during business hours") may stand between them; another function word, a value or a
    clause mark ends the phrase.
    """
    words = 0
    for k in range(at - 1, -1, -1):
        slot = seq[k]
        if slot.kind == "function":
            text = sent.tokens[slot.index].text
            if text in _SCOPE_OPEN or text in _SCOPE_EXCLUDE:
                return k
            if text not in _DETERMINERS:
                return -1
        elif slot.kind == "word" and words < _MAX_SIDE - 1:
            words += 1
        else:
            return -1
    return -1


@lru_cache(maxsize=4096)
def scope_terms(sent: lex.Sentence) -> tuple[ScopeTerm, ...]:
    """Words of ``sent`` that limit where or when its clause applies.

    A deployment stage heading a phrase opened by a preposition or naming an environment
    ("in staging", "to prod", "in CI", "the staging environment"; "the staging cluster"
    names a thing); a region, zone, day or time noun in a phrase opened by a preposition
    ("in the western datacenter", "on weekdays", "at night", "during business hours"); an
    acronym named with "the" ("in the EU", "across the EEA"); and a capitalized name in
    such a phrase ("in Portugal", "on Windows"), which :func:`dropped_place` already
    compares when it is dropped. An acronym without "the" ("in JSON", "in UTC", "as CSV")
    states a format or a unit, not a place.
    """
    seq = slots(sent)
    out: list[ScopeTerm] = []
    for at, slot in enumerate(seq):
        if slot.kind not in ("word", "function"):
            continue
        tok = sent.tokens[slot.index]
        text, surface = tok.text, _surface(sent, slot)
        opener = _opener(sent, seq, at)
        nxt = seq[at + 1] if at + 1 < len(seq) else None
        if text in _STAGES:
            setting = nxt is not None and nxt.kind == "word" and (
                sent.tokens[nxt.index].stem in _ENVIRONMENT_NOUNS)
            if setting or (opener >= 0 and (nxt is None or nxt.kind != "word")):
                out.append(ScopeTerm(at, opener, "stage", ((at, _STAGES[text]),), False))
            continue
        if opener < 0:
            continue
        prev = seq[at - 1]
        mods = tuple((k, _scope_key(sent.tokens[seq[k].index].text))
                     for k in range(opener + 1, at) if seq[k].kind == "word")
        plural = text.endswith("s") and not text.endswith("ss")
        if tok.stem in _REGION_NOUNS or (text in ("center", "centre") and prev.kind == "word"
                                         and sent.tokens[prev.index].text == "data"):
            out.append(ScopeTerm(at, opener, "region", (*mods, (at, tok.stem)), plural))
        elif text in _TIME_NOUNS or (text in _HOURS and prev.kind == "word"):
            out.append(ScopeTerm(at, opener, "time", (*mods, (at, tok.stem)), plural))
        elif _acronym(surface) and prev.kind == "function" and opener == at - 2 and (
                sent.tokens[prev.index].text == "the"):
            out.append(ScopeTerm(at, opener, "named", ((at, text),), False))
        elif slot.kind == "word" and not _acronym(surface) and (
                surface[:1].isupper() or lex.platform(surface)) and text in lex.names(
                sent, slot.start, slot.end):
            out.append(ScopeTerm(at, opener, "name", ((at, text),), False))
    return tuple(out)


@lru_cache(maxsize=4096)
def _named_keys(sent: lex.Sentence) -> frozenset[str]:
    """Scope keys ``sent`` names anywhere: its words and the parts of its paths, hosts and
    identifiers ("ci/smoke.yml" names CI, "deploy_prod.sh" names production)."""
    keys: set[str] = set()
    pieces = [sent.text[t.start:t.end] for t in sent.tokens]
    pieces += [lit.surface for lit in sent.literals]
    for tok in sent.tokens:
        keys.update(forms(tok))
    for piece in pieces:
        parts = {p for p in _PARTS_RE.split(piece.casefold()) if p}
        keys.update(_scope_key(p) for p in parts)
        if parts & _CI_PARTS or {"github", "workflows"} <= parts:
            keys.add("ci")
    return frozenset(keys)


def _narrative(unit: lex.Sentence, sent: lex.Sentence) -> bool:
    """Both sentences are accounts of a past event ("On Monday the importer dropped 40
    rows"): a day or time they mention dates the event rather than limiting a rule."""
    return past_account(unit) and past_account(sent)


def _dated(word: str) -> bool:
    """A single day or time ("Monday", "night"), not a recurring one ("Mondays")."""
    return word in _TIME_NOUNS and not word.endswith("s")


def _excluded(sent: lex.Sentence, seq: tuple[Slot, ...], term: ScopeTerm) -> bool:
    """The phrase puts its clause outside the scope ("outside the EU", "except on
    weekdays")."""
    for k in (term.opener, term.opener - 1):
        if 0 <= k < len(seq) and seq[k].kind == "function" and (
                sent.tokens[seq[k].index].text in _SCOPE_EXCLUDE):
            return True
    return False


def _beside(sent: lex.Sentence, seq: tuple[Slot, ...], changed: Mapping[int, Edit], at: int,
            step: int) -> tuple[int, bool]:
    """``(identical words, crossed a clause mark)`` next to a phrase on one side.

    Walks from ``seq[at]`` in direction ``step`` over articles and over dropped or edited
    words and values (another adjunct cut with the phrase: "in src/x.py in staging"), and
    counts identical words or values up to :data:`_MIN_FRAME`. One clause mark may be
    crossed before the first of them; a dropped or edited function word (a conjunction, a
    pronoun, an auxiliary) means the phrase belongs to a clause the statement leaves out.
    """
    count, crossed = 0, False
    while 0 <= at < len(seq) and count < _MIN_FRAME:
        slot = seq[at]
        if slot.kind == "mark":
            if count or crossed:
                break
            crossed = True
        elif at in changed:
            if not (_light(sent, slot) or slot.kind in ("word", "literal") or _phrasal(
                    sent, slot)):
                break
        elif not _light(sent, slot):
            count += 1
        at += step
    return count, crossed


def _restated(sent: lex.Sentence, seq: tuple[Slot, ...], changed: Mapping[int, Edit],
              first: int, last: int) -> bool:
    """The scope phrase ``seq[first:last]`` belongs to a clause the statement restates.

    Identical words stand next to it, in the same clause, or across its own comma when the
    phrase opens ("In staging, enable ...") or closes ("..., in staging.") the sentence.
    """
    left, left_mark = _beside(sent, seq, changed, first - 1, -1)
    right, right_mark = _beside(sent, seq, changed, last, 1)
    opens = all(_light(sent, seq[k]) for k in range(first))
    closes = all(_light(sent, seq[k]) or seq[k].kind == "mark" for k in range(last, len(seq)))
    return ((left >= _MIN_FRAME and (not left_mark or closes))
            or (right >= _MIN_FRAME and (not right_mark or opens)))


def _other_stage(sent: lex.Sentence, omit: Edit, term: ScopeTerm,
                 theirs: tuple[ScopeTerm, ...], mine: tuple[ScopeTerm, ...]) -> bool:
    """A second action on the same object has its own environment.

    In "enabled it in staging and kept it disabled in production" a
    statement of the first action need not mention the second stage.
    A list of stages and an omitted qualifier on a single action stay
    under the usual comparison.
    """
    if term.kind != "stage" or omit.stated or len(omit.cited) < 4:
        return False
    join, verb, obj = omit.cited[:3]
    if (join.key not in {"f:and", "f:but"} or verb.kind != "word"
            or not _past(sent.tokens[verb.index]) or obj.key not in {"f:it", "f:them"}):
        return False
    kept = {s.keys[-1][1] for s in mine if s.kind == term.kind}
    return any(s.kind == term.kind and s.at < term.at and s.keys[-1][1] in kept
               for s in theirs)


def scope_change(unit: lex.Sentence, sent: lex.Sentence, *, cited: Vocabulary,
                 stated: Vocabulary) -> tuple[str, tuple[str, ...]] | None:
    """``(reason, words)`` of a scope the statement drops, replaces, inverts or widens.

    A deployment stage, environment, region, jurisdiction, day or time window
    (:func:`scope_terms`) limits where or when a clause applies. Where the statement
    restates that clause it may move the scope ("In staging, enable ...") or reword it
    within its own forms ("prod" -> "production", "on staging" -> "in staging"), but it may
    not:

    * drop it (``condition``): "Enable the payment provider in staging" -> "Enable the
      payment provider", "users in the EEA can fetch" -> "users can fetch", "on weekdays",
      "in the western datacenter" -> "in the datacenter";
    * replace it (``subject``), also with another preposition: "in staging" -> "on
      development", "on weekdays" -> "at weekends", "within the EEA" -> "across the US",
      "in the EU" -> "everywhere";
    * invert it (``condition``): "in the EU" -> "outside the EU";
    * widen it with another scope of the same kind that no cited sentence names
      (``subject``): "in staging" -> "in staging and production".

    A scope the statement still names elsewhere, also as part of a path or identifier, is
    kept: "Run the smoke tests in ci/smoke.yml in CI" may drop "in CI". A scope added to a
    clause that had none only narrows a fact the evidence states. An acronym without "the"
    ("in JSON") states a format; the day or time of a past event ("On Monday the importer
    dropped 40 rows") is a narrative detail; a purpose ("for the staging cluster") may be
    shortened like other adjuncts. A dropped capitalized place is :func:`dropped_place`'s,
    and a member of a list ("on Fridays or holidays") is compared by
    :mod:`aitopsy.policy.support_force`.
    """
    theirs, mine = scope_terms(sent), scope_terms(unit)
    if not theirs:
        return None
    seq, own = slots(sent), slots(unit)
    status: dict[str, set[bool]] = {}
    for term in theirs:
        status.setdefault(term.keys[-1][1], set()).add(_excluded(sent, seq, term))
    for term in mine:
        cited_status = status.get(term.keys[-1][1])
        if cited_status and _excluded(unit, own, term) not in cited_status:
            return "condition", (_surface(unit, own[term.at]),)
    found = edits(unit, sent)
    position = {slot: k for k, slot in enumerate(seq)}
    changed = {position[slot]: edit for edit in found for slot in edit.cited}
    named = _named_keys(unit)
    narrative = _narrative(unit, sent)
    for term in theirs:
        if term.kind == "name" or (narrative and term.kind == "time" and not term.plural) or (
                term.opener >= 0 and sent.tokens[seq[term.opener].index].text in _PURPOSE):
            continue
        if not any(k in changed and not _says(key, term.kind, named, stated)
                   for k, key in term.keys):
            continue
        first = term.opener if term.opener >= 0 else term.at
        if term.at in changed and _other_stage(sent, changed[term.at], term, theirs, mine):
            continue
        if term.opener >= 0 and len(sent.literals) >= 2:
            from aitopsy.policy import support_force

            if support_force.omitted_count_scope(unit, sent, seq[first].start):
                continue
        if not _restated(sent, seq, changed, first, term.at + 1) or (
                term.kind == "time" and left_out_with_its_clause(
                    unit, sent, sent.tokens[seq[term.at].index].start)):
            continue  # the phrase belongs to a clause the statement leaves out
        phrase = tuple(_surface(sent, s) for s in seq[first:term.at + 1] if not _light(sent, s))
        said = {s: None for k in range(first, term.at + 1) if k in changed
                for s in changed[k].stated if not _light(unit, s)}
        if not said:
            return "condition", phrase
        if len(said) <= _MAX_SIDE + 1:
            return "subject", (*(_surface(unit, s) for s in said), *phrase)
    return _widened_scope(unit, sent, found, mine, cited)


_PLACE_KINDS = frozenset({"named", "name"})


def _scope_kind(sent: lex.Sentence, slot: Slot) -> str | None:
    """The kind of scope one word names on its own ("production", "weekends", "US")."""
    if slot.kind not in ("word", "function"):
        return None
    tok = sent.tokens[slot.index]
    surface = _surface(sent, slot)
    if tok.text in _STAGES:
        return "stage"
    if tok.stem in _REGION_NOUNS:
        return "region"
    if tok.text in _TIME_NOUNS:
        return "time"
    if _acronym(surface) or (slot.kind == "word" and (
            surface[:1].isupper() or lex.platform(surface)) and tok.text in lex.names(
            sent, slot.start, slot.end)):
        return "place"
    return None


def _widened_scope(unit: lex.Sentence, sent: lex.Sentence, found: tuple[Edit, ...],
                   mine: tuple[ScopeTerm, ...], cited: Vocabulary
                   ) -> tuple[str, tuple[str, ...]] | None:
    """A scope of the same kind joined to a restated one: "in staging" -> "in staging and
    production", "in the EU" -> "in the EU and the US", "on weekdays" -> "on weekdays and
    weekends". A scope added to a clause that had none narrows it and is left alone."""
    own = slots(unit)
    named = _named_keys(sent)
    for edit in found:
        if edit.cited or edit.stated_prev is None or edit.frame < _MIN_FRAME:
            continue
        joined = next((t for t in mine if own[t.at] == edit.stated_prev), None)
        run = [s for s in edit.stated if not _light(unit, s)]
        if joined is None or len(run) < 2 or run[0].kind != "function" or (
                unit.tokens[run[0].index].text not in ("and", "or")):
            continue
        want = "place" if joined.kind in _PLACE_KINDS else joined.kind
        for slot in run[1:]:
            if _scope_kind(unit, slot) != want:
                continue
            key = _scope_key(unit.tokens[slot.index].text)
            if not _says(key, want, named, cited):
                return "subject", (_surface(unit, slot), _surface(unit, edit.stated_prev))
    return None


def fresh_words(unit: lex.Sentence, cited: Vocabulary) -> tuple[str, ...]:
    """Words of ``unit`` that no cited sentence uses (identifiers aside).

    A noun substitution or an inserted modifier needs one. A verb exchange, a widening
    quantifier, an exchange or a dropped place may need none, so the support check aligns
    every statement that differs from its cited sentence; this stays a diagnostic aid.
    """
    out = []
    for tok in unit.tokens:
        surface = unit.text[tok.start:tok.end]
        if (tok.content or _acronym(surface)) and not lex.code_shaped(surface) and (
                not cited.knows(tok, surface)):
            out.append(surface)
    return tuple(out)


@lru_cache(maxsize=8192)
def _polar_words(sent: lex.Sentence) -> tuple[bool, frozenset[str]]:
    trigger = any(lex.negation_trigger(sent, k) for k in range(len(sent.tokens)))
    return trigger, frozenset(t.text for t in sent.tokens) & _POLAR_WORDS


_POLAR_WORDS = frozenset(word for pair in POLAR_PAIRS for word in pair)


def may_reverse(unit: lex.Sentence, sent: lex.Sentence) -> bool:
    """A negation word in either sentence, or a polar particle in one whose partner is in
    the other: without either :func:`polar_edit` cannot report anything."""
    trig_a, words_a = _polar_words(unit)
    trig_b, words_b = _polar_words(sent)
    return trig_a or trig_b or any((a, b) in POLAR_PAIRS for a in words_a for b in words_b)


def _negated(sent: lex.Sentence, slot: Slot) -> bool | None:
    if slot.kind in ("word", "function"):
        return sent.negated[slot.index]
    if slot.kind == "literal":
        return sent.literal_negated[slot.index]
    return None


def _trigger(sent: lex.Sentence, slot: Slot) -> bool:
    return slot.kind in ("word", "function") and lex.negation_trigger(sent, slot.index)


def _words(sent: lex.Sentence, side: Iterable[Slot]) -> set[str]:
    return {sent.tokens[s.index].text for s in side if s.kind in ("word", "function")}


def _choice_before_file(unit: lex.Sentence, sent: lex.Sentence, edit: Edit) -> bool:
    """Only the rejected option was removed before an unchanged trailing file location."""
    if (edit.stated or len(edit.cited) < 3 or edit.opening or len(edits(unit, sent)) != 1
            or (edit.cited[0].key, edit.cited[1].key) not in {
                ("f:instead", "f:of"), ("f:rather", "f:than")}
            or not all(s.kind == "word" for s in edit.cited[2:])):
        return False
    before, after = slots(sent)[-2:], slots(unit)[-2:]
    return (len(before) == len(after) == 2 and before[0] == edit.cited_next
            and after[0] == edit.stated_next and before[0].key == "f:in"
            and before[1].key.startswith("path:") and before[1].key == after[1].key)


def polar_edit(unit: lex.Sentence, sent: lex.Sentence) -> tuple[str, ...] | None:
    """The words of an in-place edit that reverses the cited sentence, else None.

    Either a polar particle exchanged in place ("turn the cache on" for "turn the cache
    off") or a negation word added, removed or exchanged right before words both
    sentences share, which the edit leaves negated on one side only ("sent without
    authorization" -> "sent with authorization", "sem" -> "com").
    """
    for edit in edits(unit, sent):
        mine = [s for s in edit.stated if not _light(unit, s)]
        theirs = [s for s in edit.cited if not _light(sent, s)]
        if edit.frame < _MIN_FRAME or len(mine) > _MAX_SIDE or len(theirs) > _MAX_SIDE or any(
                s.kind == "mark" for s in (*mine, *theirs)):
            continue
        said, cited_words = _words(unit, mine), _words(sent, theirs)
        for word in sorted(said - cited_words):
            for other in sorted(cited_words - said):
                if (word, other) in POLAR_PAIRS:
                    return word, other
        if edit.cited_next is None or edit.stated_next is None:
            continue
        if not (any(_trigger(unit, s) for s in mine) or any(_trigger(sent, s) for s in theirs)):
            continue
        ours, theirs_neg = _negated(unit, edit.stated_next), _negated(sent, edit.cited_next)
        if ours is not None and theirs_neg is not None and ours != theirs_neg:
            if _choice_before_file(unit, sent, edit):
                continue
            return (_surface(unit, edit.stated_next),)
    return None


__all__ = [
    "POLAR_PAIRS",
    "Edit",
    "ScopeTerm",
    "Slot",
    "Vocabulary",
    "dropped_place",
    "edits",
    "exchange",
    "forms",
    "fresh_words",
    "may_reverse",
    "polar_edit",
    "scope_change",
    "scope_terms",
    "short_form",
    "slots",
    "substitution",
]
