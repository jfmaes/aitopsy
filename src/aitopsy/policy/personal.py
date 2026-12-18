"""Lexical screen for personal details stated about a person, in six languages.

Names, places of residence and neighbourhoods, birth details and age, family relationships
and personal contact details share the privacy floor of founding roles, ventures and
personal sites: :func:`aitopsy.policy.identity.identity_claim` returns ``True`` for them,
so every existing gate (map withholding, raw readers, fold, compile, audit) applies to
them whoever wrote them -- the user, an assistant or pasted text.

:func:`personal_statement` recognizes a statement or a specific denial about a person in
English, French, Portuguese, Spanish, Italian and German: the first person ("my name is
X", "I live in X", "je m'appelle X", "eu moro em X", "mi nombre es X", "ich wohne in X"),
the person addressed ("your home address is in X", "you are married to X") and the user
or operator in the third person ("the user lives in X", "the user's legal name is X"),
including qualifiers such as "legal", "personal" or "home". Software descriptions stay
ordinary: a field, label, input, column, form, profile or file *about* names, addresses,
phone numbers or dates of birth ("the profile name is a required field", "validate the
date of birth input", "your email address is required", "my home directory") names no
person's value, and a value word that is a technical predicate ("required", "stored",
"obligatoire", "erforderlich") never makes a contact or birth frame personal. A name
must look like one (capitalized, or a lower-case word right after an unambiguous naming
verb such as "je m'appelle"); team, product and file names are never matched because
only a person's own possessive or subject opens a frame. Right after a relative or
conditional word, a frame about the person addressed or a third person is a condition or
a form label ("if the user lives in the EU", "the country where you live"), not a
statement; the user's own first-person words keep the floor even there.

:func:`personal_declaration` is the first-person subset used by the direct self-report
rule: a complete typed statement that opens in the first person and holds a personal
detail, with no hedge, hypothetical, quotation or instruction in any of the six languages.

This is a lexical screen, not language understanding. It misses paraphrases ("folks call
me D."), statements about other named people ("Dana lives in X"), lower-case names after
a possessive outside English, and languages other than these six; it can over-match a
figurative statement ("I live in the terminal"). Over-matching withholds a turn from an
ordinary reader (an explicitly private reader still sees it); it never grants anything.
Frames open on an anchor word, so the cost is one tokenizing pass over the text plus an
anchored match at each anchor occurrence.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from typing import NamedTuple

__all__ = ["personal_declaration", "personal_statement"]

# Dashes and apostrophes unified; soft hyphen, zero-width and byte-order marks removed.
_FOLD = str.maketrans({
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-",
    0x2018: "'", 0x2019: "'", 0x02BC: "'", 0x201B: "'", 0x2032: "'",
    0x00AD: None, 0x200B: None, 0x200C: None, 0x200D: None, 0x2060: None, 0xFEFF: None,
})
_EMPHASIS = re.compile(r"(?<!\w)_+|_+(?!\w)|\*+")
_TOKEN = re.compile(r"[^\W\d_][\w'-]*")


def _wordset(words: str) -> frozenset[str]:
    return frozenset(words.split())


_PUNCT = "\"'`«»“”„()[]{}<>.,;:!?*_…"

# -- value rules ---------------------------------------------------------------------------
ANY, NAME, LENIENT, FREE, VALUE, CONCRETE, DATE = (
    "any", "name", "lenient", "free", "value", "concrete", "date")

# Words that never start a person's name (case-insensitive, accents ignored): function
# words, pronouns, technical predicates and weekdays ("call me Monday").
_NAME_STOP = _wordset("""
the a an this that these those it its in on at to for from by with of not no none null nil
true false undefined unknown unset default here there now also still just only your my our
their his her its yes ok okay n/a nan required optional missing empty blank used set stored
saved shown displayed listed printed hidden visible public private needed mandatory spelled
misspelled truncated changed updated important irrelevant unimportant long short common rare
unusual weird hard difficult easy simple fine good bad wrong right correct incorrect different
same unique known mine yours ours theirs gone back over out up down done new old being been
mentioned written generated random fake dummy sample example placeholder test demo user admin
administrator root guest anonymous everywhere nowhere somewhere like as how what who why when
where which so too very really actually
monday tuesday wednesday thursday friday saturday sunday tomorrow today tonight yesterday later
soon
sie es das der die den dem ein eine einen nicht kein keine wie so versehen
le la les l' un une du des de pas comme ainsi ici
o os as um uma do dos da das assim aqui
el los las unos unas del como asi aqui
il lo gli i uno di dei della cosi qui
""")
# A value word that makes a contact, address or birth frame a software description.
_TECH = _wordset("""
required optional needed mandatory missing invalid valid empty blank null none nil undefined
unset used stored saved kept cached hashed encrypted masked redacted hidden shown displayed
rendered printed visible invisible verified unverified validated checked confirmed unconfirmed
sent synced exported imported editable readonly read-only unique case-sensitive optional
wrong incorrect outdated truncated misspelled formatted parsed normalized trimmed lowercased
uppercased generated random fake dummy sample example placeholder field column key string
integer int str property attribute parameter param input form variable var type label header
index identifier id prop detected auto-detected inferred derived computed calculated fetched
loaded retrieved geocoded resolved passed returned provided supplied entered typed selected
long short malformed incomplete unsupported unknown taken registered pending expired blocked
locked disabled enabled unreachable undeliverable mandatory
obligatoire obligatoires requis requise requises facultatif facultative optionnel optionnelle
invalide invalides vide vides manquant manquante incorrecte valide masque cache affiche
utilise enregistre stocke verifie champ colonne chaine cle parametre attribut exemple fictif
fictive
obrigatorio obrigatoria opcional invalido invalida vazio vazia valido incorreto incorreta
oculto oculta exibido exibida usado usada guardado armazenado verificado campo coluna chave
variavel atributo exemplo ficticio
obligatorio obligatoria requerido requerida vacio vacia incorrecto incorrecta mostrado
almacenado columna clave cadena ejemplo
obbligatorio obbligatoria richiesto richiesta facoltativo facoltativa opzionale vuoto vuota
errato errata nascosto nascosta mostrato usato salvato memorizzato verificato colonna chiave
stringa variabile parametro attributo esempio fittizio
erforderlich pflicht pflichtfeld ungultig gultig leer falsch notwendig benotigt versteckt
ausgeblendet angezeigt gespeichert verwendet verifiziert feld spalte schlussel zeichenkette
beispiel fiktiv
""")
# Leading words skipped before the first meaningful value word.
_SKIP = _wordset("""
a an the not also still now currently actually really just only always never then being been
getting automatically too already le la les un une des pas ne o os as um uma nao el los las
unos unas no
il lo gli uno una der die das den dem ein eine einen nicht kein keine auch noch jetzt nur
""")
_CONJ = _wordset("and but so et mais e mas y pero ma und aber")
_DATE_WORDS = _wordset("""
january february march april may june july august september october november december jan
feb mar apr jun jul aug sep sept oct nov dec first second third fourth fifth sixth seventh
eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth
eighteenth nineteenth twentieth thirtieth today tomorrow yesterday
""")

# -- shared fragments (lower case, matched on the lower-cased normalized text) --------------
_QUAL = (r"(?:(?:full|legal|real|actual|official|first|last|given|family|middle|maiden|birth|"
         r"preferred|current|new|old|former|previous|earlier|married|personal|private|home|"
         r"mobile|cell|work|primary|main|own|true|complete|exact|postal|mailing|street|"
         r"residential|physical|permanent|billing|shipping|direct|daytime) ){0,3}")
_COP_BODY = (r" has never been| has always been| has been| had been| is still| is now|"
             r" was once| was originally| remains| isn't| is not| wasn't| was not| is| was|'s|"
             r" =| :|:")
_COP = "(?:" + _COP_BODY + ")"
_BE_NOW = r"(?: (?:actually|really|legally|officially|still|now|just|simply|technically))?"
_NUM = (r"(?:\d{1,3}|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
        r"(?:-(?:one|two|three|four|five|six|seven|eight|nine))?|seventeen|eighteen|nineteen)")
_KIN = (r"(?:wife|husband|spouse|partner|fianc[eé]e?|girlfriend|boyfriend|sons?|daughters?|"
        r"kids?|children|child|baby|mother|mom|mum|mommy|mummy|father|dad|daddy|parents|"
        r"sisters?|brothers?|siblings?|twin|grandmother|grandfather|grandma|grandpa|granny|"
        r"grandparents|grandchildren|grandson|granddaughter|aunt|uncle|niece|nephew|cousin|"
        r"in-laws|(?:mother|father|sister|brother|son|daughter)-in-law|stepson|stepdaughter|"
        r"stepmother|stepfather|stepmom|stepdad|family)")
_KIN_ADJ = (r"(?:(?:older|younger|little|big|elder|eldest|youngest|oldest|late|ex-|ex|future|"
            r"twin|baby|step-|half-|first|second|only|dear|beloved) )?")
_EN_SUBJ = r"(?:i|you|he|she|the user|the operator)"
_EN_AUX = (r"(?:(?:'m|'re|'s|'ve|'d| am| are| is| was| were| have| has| had| do| does| did|"
           r" don't| doesn't| didn't| do not| does not| did not| will| won't| would| used to|"
           r" no longer| never| still| now| currently| also| actually| really| originally|"
           r" recently| just| mostly| both| not| been)){0,3}")
_TECH_NOUN = (r"(?:process|node|element|component|widget|class|object|thread|task|item|row|"
              r"table|window|branch|director|folder|file|entr|key|record|account|repo|module|"
              r"package|job|pod|container|span|frame|view|control|span)\w*")
_EN_AT = r"(?=[.,;:!?)]|$| (?:and|but|so|which|who|now|anymore|too|since|though|although)\b)"
_DE_STAY = (r"(?: (?:nicht|nicht mehr|jetzt|derzeit|aktuell|momentan|schon|noch|auch|gerne|"
            r"seit(?: \w+){1,2}))* (?:in|im|bei|nahe|n[äa]he|an der|am|auf|au(?:ß|ss)erhalb|"
            r"zwischen|mitten in)\b")
_DE_STATUS = r"(?:verheiratet|verlobt|geschieden|verwitwet|ledig)\b"
_DE_KIN = (r"(?:(?:[äa]ltere|j[üu]ngere|gro(?:ß|ss)e|kleine|kleiner|[äa]lterer|j[üu]ngerer|ex-|"
           r"zuk[üu]nftige|verstorbene|verstorbener) )?(?:frau|ehefrau|mann|ehemann|partnerin|"
           r"partner|freundin|freund|verlobte|verlobter|t[öo]chter|tochter|sohn|s[öo]hne|kinder|"
           r"kind|mutter|mama|mutti|vater|papa|vati|eltern|schwester|schwestern|bruder|br[üu]der|"
           r"geschwister|oma|opa|gro(?:ß|ss)mutter|gro(?:ß|ss)vater|gro(?:ß|ss)eltern|tante|onkel|"
           r"cousine|cousin|nichte|neffe|familie|enkel|enkelin|enkelkinder|schwiegermutter|"
           r"schwiegervater|schwiegereltern|stiefvater|stiefmutter|baby)(?: und ich\b|"
           r" (?:ist|war|hei(?:ß|ss)t|arbeitet|arbeiten|lebt|leben|wohnt|wohnen|hat|haben|sind|"
           r"waren|wurde|wurden|kommt|kommen)\b|,)")
_DE_CONTACT = (r"(?:telefonnummer|handynummer|mobilnummer|festnetznummer|nummer|rufnummer|"
               r"e-?mail(?:-?adresse)?|emailadresse|mailadresse|adresse|anschrift|wohnadresse|"
               r"postanschrift|heimatstadt|postleitzahl|stra(?:ß|ss)e|nachbarschaft)"
               r"(?: (?:ist|war|lautet|liegt)| :|:)")
_DE_PLACE = (r"(?:geburtstag|geburtsdatum|geburtsort|geburtsjahr|wohnort|stadtteil|viertel|kiez|"
             r"heimatort|wohnsitz|bezirk|dorf)(?: (?:ist|war|liegt|lautet|f[äa]llt)| :|:)")


class _Frame(NamedTuple):
    anchors: str  # space-separated lower-case first words the frame can open on
    pattern: str  # lower-case, matched on the lower-cased normalized text
    rule: str
    initial: bool = False  # the anchor must start a sentence or follow a pronoun
    capital: bool = False  # the anchor is capitalized ("Sie", "Ihr": the polite "you")


_F = _Frame
_FRAMES: tuple[_Frame, ...] = (
    # ---------------------------------------------------------------- English: names
    _F("my", r"my " + _QUAL + r"(?:sur|fore|nick)?name" + _COP + _BE_NOW, LENIENT),
    _F("your his her the", r"(?:your|his|her|the user's|the operator's) " + _QUAL
       + r"(?:sur|fore|nick)?name" + _COP + _BE_NOW, NAME),
    _F("i i'm you you're the he he's she she's",
       r"(?:i'm|i am|i was|you're|you are|you were|the user is|the operator is|he is|she is|"
       r"he's|she's)(?: (?:also|actually|really|usually|now|not|officially|commonly|legally))*"
       r" (?:called|named|known as)", NAME),
    _F("i", r"i go by", NAME),
    _F("call please", r"(?:please )?call me", NAME),
    _F("i you the", r"(?:i|you|the user) changed (?:my|your|their|his|her) name to", NAME),
    # -------------------------------------------------- English: residence and origin
    _F("i you he she the", _EN_SUBJ + _EN_AUX + r" (?:live|lives|lived|living|reside|resides|"
       r"resided|residing)(?: (?:here|there|now|still|currently|mostly|full-time|abroad|"
       r"together|alone))? (?:in|at|near|outside|close to|around|on|with|by|next to|"
       r"just outside|across)\b", ANY),
    _F("i i'm you you're the he he's she she's",
       r"(?:i'm|i am|i was|you're|you are|you were|the user is|the user was|the operator is|"
       r"he is|she is|he's|she's)(?: (?:currently|now|still|also|mostly|actually|not|"
       r"no longer|originally|primarily))* (?:based|located|situated|settled) "
       r"(?:in|at|near|out of|outside|around|close to)\b", ANY),
    _F("i i'm you you're the he he's she she's",
       r"(?:i'm|i am|you're|you are|the user is|he is|she is|he's|she's)"
       r"(?: (?:originally|actually|also|not))* from", NAME),
    _F("i you he she the", _EN_SUBJ + r" (?:come|comes|came) from", NAME),
    _F("i you he she the", _EN_SUBJ + r"(?: (?:also|actually|originally|mostly))? (?:grew up|"
       r"was raised|were raised|was brought up) (?:in|at|near|on|around|outside|by)\b", ANY),
    # "... where I live"; another person only as a predicate ("X is where you live"): a form
    # label such as "the country where you live" describes an input, not a person.
    _F("where", r"where i (?:live|lived|grew up|was born|am based|reside|resided)(?![\w-])",
       ANY),
    _F("is was isn't wasn't it that this", r"(?:(?:it|that|this)'s|isn't|wasn't|is|was) "
       r"where (?:you|the user|the operator|he|she) (?:live|lives|lived|grew up|was born|"
       r"were born|are based|is based|reside|resides|resided)(?![\w-])", ANY),
    _F("my your his her the", r"(?:my|your|his|her|the user's|the operator's) (?:home|house|"
       r"flat|apartment|residence)(?: is| was|'s)(?: (?:located|situated|based|now|still|"
       r"currently|just|right))* (?:in|at|near|on|by|outside|close to|next to|around|across)"
       r"\b", ANY),
    _F("my your", r"(?:my|your) " + _QUAL + r"(?:neighbou?rhood|district|borough|suburb|"
       r"postcode|post code|zip(?: code)?|postal code|city|town|village|street|address)" + _COP,
       VALUE),
    _F("his her the", r"(?:his|her|the user's|the operator's) " + _QUAL + r"(?:neighbou?rhood|"
       r"district|borough|suburb|postcode|post code|zip(?: code)?|postal code|city|town|village|"
       r"street|address)" + _COP, CONCRETE),
    _F("my your his her the", r"(?:my|your|his|her|the user's|the operator's) " + _QUAL
       + r"(?:place of birth|birthplace|hometown|home town|country of birth|city of birth)"
       + _COP, CONCRETE),
    # ----------------------------------------------------- English: birth and age
    _F("i you he she the", _EN_SUBJ + r"(?:'m|'re| am| are| is| was| were| wasn't| weren't|"
       r" was not| were not)(?: (?:actually|originally|also|not))? born\b", ANY),
    _F("my your", r"(?:my|your) " + _QUAL + r"(?:birthday|birth ?date|date of birth|day of birth|"
       r"d\.?o\.?b\.?)(?: falls| fell|" + _COP_BODY + ")", VALUE),
    _F("his her the", r"(?:his|her|the user's|the operator's) " + _QUAL + r"(?:birthday|"
       r"birth ?date|date of birth|day of birth|d\.?o\.?b\.?)(?: falls| fell|" + _COP_BODY + ")",
       DATE),
    _F("i i'm you you're he he's she she's the",
       r"(?:i|you|he|she|the user|the operator)(?:'m|'re|'s| am| are| is| was| were| will be|"
       r" turned| turn| just turned| am turning)(?: (?:now|almost|nearly|about|over|under|only|"
       r"already|not|barely|just))? " + _NUM + r"(?:[ -]years?[ -]old| years? of age|"
       r"(?=[.,;!?]|$)| (?=last|this|in|on|next|yesterday|today)\b)", ANY),
    _F("my your his her the", r"(?:my|your|his|her|the user's|the operator's) age" + _COP
       + r" (?:about |around |nearly |almost |over |under )?" + _NUM + r"\b", ANY),
    # --------------------------------------------------------- English: family
    _F("i i'm you you're he he's she she's the", _EN_SUBJ + r"(?:'m|'re|'s| am| are| is| was|"
       r" were| got| get| have been|'ve been| has been| had been| will be| am getting|"
       r" are getting| is getting)?(?: (?:not|never|no longer|happily|recently|newly|now|still|"
       r"also|just|already|soon|currently|legally))* (?:married|engaged|divorced|separated|"
       r"widowed|remarried)\b", ANY),
    _F("i i've you you've he she the", _EN_SUBJ + r"(?: have| has| had|'ve got| have got|"
       r" has got| don't have| do not have| doesn't have| does not have)(?: (?:a|an|one|two|"
       r"three|four|five|six|\d{1,2}|no|several|many|young|little|small|grown|adult|teenage|"
       r"twin|baby|older|younger|big|elder|step|half|lovely)){1,3} (?:wife|husband|spouse|"
       r"fianc[eé]e?|girlfriend|boyfriend|sons?|daughters?|kids?|child(?:ren)?|bab(?:y|ies)|"
       r"brothers?|"
       r"sisters?|siblings?|twins|grandchild(?:ren)?|grandsons?|granddaughters?|stepsons?|"
       r"stepdaughters?|nieces?|nephews?)(?![\w-])(?! " + _TECH_NOUN + r")", ANY),
    _F("my your his her the", r"(?:my|your|his|her|the user's|the operator's) " + _KIN_ADJ
       + _KIN + r"(?:(?: and i| and me)\b|(?:'s| is| was| are| were| has| had| named| called|"
       r" works| worked| lives| lived| died| passed| turned| turns| just| recently| got|"
       r" will| loves| likes| said| says| was born| gave birth)\b)", ANY),
    _F("is was isn't wasn't are were it that this he she",
       r"(?:(?:it|that|this|he|she)'s|isn't|is not|wasn't|was not|is|was|are|were) "
       r"(?:my|your|his|her|the user's|the operator's) " + _KIN_ADJ + _KIN + _EN_AT, ANY),
    _F("is was isn't wasn't", r"(?:isn't|is not|wasn't|was not|is|was) (?:my|your|his|her|"
       r"the user's|the operator's) " + _QUAL + r"(?:(?:sur|fore|nick)?name|(?:phone|telephone|"
       r"mobile|cell) number|e-?mail address|address|birthday|birth ?date|date of birth|"
       r"day of birth|place of birth|birthplace|hometown|home town|neighbou?rhood)" + _EN_AT,
       ANY),
    # -------------------------------------------------- English: contact details
    _F("my your", r"(?:my|your) " + _QUAL + r"(?:(?:phone|telephone|mobile|cell|cellphone|"
       r"landline|whatsapp|signal|fax|contact) (?:number|no\.?|#)|e-?mail address|"
       r"contact (?:details|info|information))" + _COP, VALUE),
    _F("his her the", r"(?:his|her|the user's|the operator's) " + _QUAL + r"(?:(?:phone|"
       r"telephone|mobile|cell|cellphone|landline|whatsapp|signal|fax|contact) "
       r"(?:number|no\.?|#)|e-?mail address|contact (?:details|info|information))" + _COP,
       CONCRETE),
    _F("my your his her the", r"(?:my|your|his|her|the user's|the operator's) " + _QUAL
       + r"(?:e-?mail|phone|telephone|mobile|cell|cellphone|landline|whatsapp)" + _COP
       + r" (?:\S*@|\+?\(?\d)", ANY),
    _F("reach contact call text email e-mail message ping phone write whatsapp",
       r"(?:reach|contact|call|text|email|e-mail|message|ping|phone|write to|whatsapp) me "
       r"(?:at|on|via) (?:\+?\(?\d[\d ().-]{5,}\d|[\w.+-]+@[\w-]+(?:\.[\w-]+)+)", ANY),
    # ----------------------------------------------------------------- French
    _F("je on", r"(?:je (?:ne )?(?:m'appelle|me nomme|me pr[ée]nomme)(?: (?:pas|plus))?|"
       r"on m'appelle)", FREE),
    _F("tu vous l'utilisateur l'utilisatrice",
       r"(?:tu t'appelles|vous vous appelez|l'utilisat(?:eur|rice) s'appelle)", NAME),
    _F("mon ton votre", r"(?:mon|ton|votre) (?:(?:vrai|v[ée]ritable|nouveau|ancien) )?"
       r"(?:nom de famille|nom de jeune fille|nom complet|nom|pr[ée]nom|surnom)"
       r"(?: (?:est|[ée]tait|c'est|reste)| n'est (?:pas|plus)| :|:)", NAME),
    _F("le", r"le (?:nom|pr[ée]nom) de l'utilisat(?:eur|rice) (?:est|[ée]tait)", NAME),
    _F("j'habite je tu vous l'utilisateur l'utilisatrice",
       r"(?:j'habite|je (?:n'habite|ne vis|ne r[ée]side) (?:pas|plus)|je vis|je r[ée]side|"
       r"je demeure|tu habites|tu vis|vous habitez|vous vivez|vous r[ée]sidez|"
       r"l'utilisat(?:eur|rice) (?:habite|vit|r[ée]side))(?: (?:actuellement|maintenant|"
       r"toujours|encore|d[ée]sormais|depuis(?: [\w']+){1,2}))? (?:[àa]|au|aux|en|dans|"
       r"pr[èe]s de|[àa] c[ôo]t[ée] de|chez|sur|vers)\b", ANY),
    _F("j'habite tu vous l'utilisateur l'utilisatrice",
       r"(?:j'habite|tu habites|vous habitez|l'utilisat(?:eur|rice) habite)", NAME),
    _F("je tu vous l'utilisateur l'utilisatrice",
       r"(?:je suis|tu es|vous [êe]tes|l'utilisat(?:eur|rice) est)(?: (?:actuellement|"
       r"maintenant|toujours|d[ée]sormais|pas|plus|aussi))* (?:bas[ée]e?s?|install[ée]e?s?|"
       r"domicili[ée]e?s?|[ée]tablie?s?) (?:[àa]|au|aux|en|dans|pr[èe]s de|sur)\b", ANY),
    _F("je tu vous", r"(?:je suis originaire|je viens|tu viens|vous venez) (?:de|du|des|d')",
       NAME),
    _F("j'ai tu vous", r"(?:j'ai|tu as|vous avez) grandi (?:[àa]|au|aux|en|dans|pr[èe]s)\b",
       ANY),
    _F("je tu vous l'utilisateur l'utilisatrice",
       r"(?:je suis|tu es|vous [êe]tes|l'utilisat(?:eur|rice) est)(?: (?:pas|aussi))? "
       r"n[ée]e?s? (?:[àa]|au|aux|en|le|dans|il y a|vers|pendant)\b", ANY),
    _F("j'ai tu vous", r"(?:j'ai|tu as|vous avez) (?:\d{1,3}|vingt|trente|quarante|cinquante|"
       r"soixante)(?:[- ](?:et[- ])?\w+)? ans(?! d'| de| dans| chez| sur| en| [àa] | pour|"
       r" comme| que| qu')", ANY),
    _F("je tu vous l'utilisateur l'utilisatrice",
       r"(?:je suis|tu es|vous [êe]tes|l'utilisat(?:eur|rice) est)(?: (?:pas|plus|aussi|"
       r"d[ée]j[àa]|toujours|r[ée]cemment))* (?:mari[ée]e?s?|pacs[ée]e?s?|fianc[ée]e?s?|"
       r"divorc[ée]e?s?|veuf|veuve|s[ée]par[ée]e?s?|c[ée]libataire|en couple)\b", ANY),
    _F("ma mon mes ta ton tes votre vos", r"(?:ma|mon|mes|ta|ton|tes|votre|vos) "
       r"(?:(?:petite?|grande?|ex-|futur|future|ch[èe]re?|feu) )?(?:femme|mari|[ée]pouse|"
       r"[ée]poux|conjointe?|compagne|compagnon|copine|copain|petite?-amie?|fils|filles?|"
       r"enfants?|b[ée]b[ée]|m[èe]re|maman|p[èe]re|papa|parents|s(?:œ|oe)urs?|fr[èe]res?|"
       r"grand-m[èe]re|grand-p[èe]re|grands-parents|oncle|tante|cousine?s?|neveu|ni[èe]ce|"
       r"famille|belle-m[èe]re|beau-p[èe]re|petits-enfants|petit-fils|petite-fille)"
       r"(?: et moi\b| (?:est|[ée]tait|s'appelle|s'appellent|travaille|travaillent|vit|vivent|"
       r"habite|habitent|a|ont|vient|viennent|sont|[ée]taient)\b|,)", ANY),
    _F("est c'est", r"(?:est|[ée]tait|c'est) (?:ma|mon|ta|ton|votre) (?:femme|mari|[ée]pouse|"
       r"[ée]poux|conjointe?|compagne|compagnon|fils|fille|m[èe]re|p[èe]re|s(?:œ|oe)ur|"
       r"fr[èe]re|famille)(?=[.,;:!?)]|$| (?:et|mais)\b)", ANY),
    _F("j'ai tu vous", r"(?:j'ai|tu as|vous avez) (?:un|une|deux|trois|quatre|cinq|\d{1,2}) "
       r"(?:enfants?|filles?|fr[èe]res?|s(?:œ|oe)urs?|petits-enfants|jumeaux|jumelles|"
       r"gar[çc]ons?)\b(?! (?:processus|n(?:œ|oe)uds?|[ée]l[ée]ments?|fichiers?|threads?|"
       r"widgets?|composants?))", ANY),
    _F("mon ton votre", r"(?:mon|ton|votre) (?:num[ée]ro(?: de (?:t[ée]l[ée]phone|portable|"
       r"mobile|fixe|t[ée]l|contact))?|t[ée]l[ée]phone|portable|mobile|adresse(?: (?:e-?mail|"
       r"mail|[ée]lectronique|courriel|postale|personnelle|perso|de domicile))?|e-?mail|mail|"
       r"courriel|domicile|quartier|code postal|lieu de r[ée]sidence|anniversaire|"
       r"lieu de naissance)(?: (?:perso|personnel(?:le)?|priv[ée]e?|pro|professionnel(?:le)?))?"
       r"(?: (?:est|[ée]tait|c'est|reste|tombe|se trouve|se situe)| :|:)", VALUE),
    _F("ma ta votre", r"(?:ma|ta|votre) (?:date de naissance|ville(?: natale)?|commune|"
       r"adresse)(?: (?:est|[ée]tait|c'est|se trouve)| :|:)", VALUE),
    # -------------------------------------------------------------- Portuguese
    _F("eu me não nao chamo-me", r"(?:(?:eu )?(?:n[ãa]o )?me chamo|chamo-me)", FREE),
    _F("o meu", r"(?:o )?meu (?:nome(?: completo| verdadeiro| pr[óo]prio)?|apelido|sobrenome|"
       r"primeiro nome|[úu]ltimo nome|nome de fam[íi]lia)(?: (?:[ée]|era)| n[ãa]o [ée]| :|:)",
       NAME),
    _F("você voce tu o seu teu", r"(?:(?:voc[êe]) se chama|tu te chamas|(?:o )?(?:seu|teu) "
       r"(?:nome|apelido|sobrenome)(?: (?:[ée]|era)| :|:)|o nome do (?:utilizador|usu[áa]rio) "
       r"(?:[ée]|era))", NAME),
    _F("eu sou venho", r"(?:eu )?(?:sou (?:natural )?(?:de|do|da|dos|das)|venho (?:de|do|da))",
       NAME),
    _F("eu não nao já ja moro resido você voce tu o a",
       r"(?:(?:eu )?(?:n[ãa]o |j[áa] n[ãa]o )?(?:moro|resido)|(?:voc[êe]) (?:mora|vive|reside)|"
       r"tu (?:moras|vives|resides)|o (?:utilizador|usu[áa]rio) (?:mora|vive|reside)|"
       r"a (?:utilizadora|usu[áa]ria) (?:mora|vive|reside))(?: (?:atualmente|actualmente|agora|"
       r"ainda|tamb[ée]m|hoje))? (?:em|no|na|nos|nas|perto d[eoa]s?|ao lado d[eoa]s?|junto a|"
       r"fora d[eoa])\b", ANY),
    _F("eu", r"eu (?:n[ãa]o )?vivo (?:em|no|na|nos|nas|perto d[eoa]s?)\b", ANY),
    _F("vivo", r"vivo (?:em|no|na|nos|nas|perto d[eoa]s?)\b", ANY, True),
    _F("eu estou fico", r"(?:eu )?(?:estou|fico) (?:baseado|baseada|sediado|sediada|radicado|"
       r"radicada|instalado|instalada) (?:em|no|na)\b", ANY),
    _F("eu cresci", r"(?:eu )?cresci (?:em|no|na|nos|nas|perto)\b", ANY),
    _F("eu não nao nasci você voce tu o", r"(?:(?:eu )?(?:n[ãa]o )?nasci|voc[êe] nasceu|"
       r"tu nasceste|o (?:utilizador|usu[áa]rio) nasceu) (?:em|no|na|a|ao|h[áa]|perto|num|numa|"
       r"nos)\b", ANY),
    _F("eu tenho faço faco", r"(?:(?:eu )?tenho (?:\d{1,3}|vinte|trinta|quarenta|cinquenta|"
       r"sessenta)(?: e \w+)? anos(?! de| a | em| na| no| nos| nas| com| para| que)|"
       r"(?:eu )?fa[çc]o \d{1,3} anos)", ANY),
    _F("eu não nao sou estou você voce tu o", r"(?:(?:eu )?(?:n[ãa]o )?(?:sou|estou)|"
       r"(?:voc[êe]|tu|o (?:utilizador|usu[áa]rio)) (?:[ée]|[ée]s|est[áa]s?)) (?:casad[oa]|"
       r"divorciad[oa]|vi[úu]v[oa]|noiv[oa]|separad[oa]|solteir[oa])\b", ANY),
    _F("a minha o meu os meus as minhas tua teu sua seu",
       r"(?:(?:a )?minha|(?:o )?meu|(?:os )?meus|(?:as )?minhas|(?:a )?tua|(?:o )?teu|"
       r"(?:a )?sua|(?:o )?seu) (?:mulher|esposa|marido|esposo|companheir[oa]|namorad[oa]|"
       r"filh[oa]s?|m[ãa]e|pai|pais|irm[ãa]s?|irm[ãa]os?|av[óôo]s?|tia|tio|prim[oa]s?|"
       r"sobrinh[oa]s?|fam[íi]lia|net[oa]s?|sogr[oa]|cunhad[oa]|madrasta|padrasto|"
       r"entead[oa]|beb[éêe])(?: e eu\b| (?:[ée]|era|chama-se|se chama|trabalha|trabalham|"
       r"vive|vivem|mora|moram|tem|t[êe]m|est[áa]|est[ãa]o|nasceu|s[ãa]o|foi|eram)\b|,)", ANY),
    _F("eu tenho", r"(?:eu )?tenho (?:um|uma|dois|duas|tr[êe]s|quatro|cinco|\d{1,2}) "
       r"(?:filh[oa]s?|irm[ãa]s?|irm[ãa]os?|net[oa]s?|g[ée]meos|g[êe]meos)\b(?! (?:processos?|"
       r"n[óo]s|elementos?|ficheiros?|arquivos?|componentes?))", ANY),
    _F("o meu teu seu", r"(?:o )?(?:meu|teu|seu) (?:n[úu]mero(?: de (?:telefone|telem[óo]vel|"
       r"celular|contacto|contato|whatsapp))?|telefone|telem[óo]vel|celular|contacto|contato|"
       r"e-?mail|endere[çc]o(?: de e-?mail| eletr[óo]nico)?|correio eletr[óo]nico|bairro|"
       r"c[óo]digo postal|cep|anivers[áa]rio|local de nascimento|dia de anos)"
       r"(?: (?:pessoal|privado|do trabalho))?(?: (?:[ée]|era|fica|calha|cai)| :|:)", VALUE),
    _F("a minha tua sua", r"(?:a )?(?:minha|tua|sua) (?:morada|resid[êe]ncia|data de nascimento|"
       r"cidade(?: natal)?|terra(?: natal)?|freguesia|aldeia)(?: (?:[ée]|era|fica)| :|:)",
       VALUE),
    # ----------------------------------------------------------------- Spanish
    _F("yo me no", r"(?:yo )?(?:no )?me llamo", FREE),
    _F("mi", r"mi (?:nombre(?: completo| real| verdadero| de pila)?|apellido|primer apellido|"
       r"segundo apellido|apodo)(?: (?:es|era)| no es| :|:)", NAME),
    _F("te usted tu el", r"(?:te llamas|usted se llama|tu (?:nombre|apellido)(?: (?:es|era)|"
       r" :|:)|el nombre del usuario (?:es|era))", NAME),
    _F("yo soy vengo", r"(?:yo )?(?:soy (?:de|del)|vengo (?:de|del))", NAME),
    _F("yo no ya resido tú tu vives usted el la", r"(?:(?:yo )?(?:no |ya no )?resido|"
       r"(?:t[úu] )?vives|usted vive|el usuario (?:vive|reside)|la usuaria (?:vive|reside))"
       r"(?: (?:actualmente|ahora|todav[íi]a|a[úu]n|tambi[ée]n))? (?:en|cerca de|al lado de|"
       r"junto a|fuera de)\b", ANY),
    _F("yo", r"yo (?:no |ya no )?vivo (?:actualmente |ahora |todav[íi]a |tambi[ée]n )?"
       r"(?:en|cerca de|al lado de|junto a|fuera de)\b", ANY),
    _F("vivo no", r"(?:no |ya no )?vivo (?:actualmente |ahora |todav[íi]a |tambi[ée]n )?"
       r"(?:en|cerca de|al lado de|junto a|fuera de)\b", ANY, True),
    _F("yo estoy", r"(?:yo )?estoy (?:basad[oa]|radicad[oa]|instalad[oa]|ubicad[oa]) en\b", ANY),
    _F("yo crecí creci me", r"(?:yo )?(?:crec[íi]|me cri[ée]) en\b", ANY),
    _F("yo no nací naci naciste tú tu usted el",
       r"(?:(?:yo )?(?:no )?nac[íi]|(?:t[úu] )?naciste|usted naci[óo]|el usuario naci[óo]) "
       r"(?:en|el|a|hace|cerca|un|una)\b", ANY),
    _F("yo tengo cumplo", r"(?:(?:yo )?tengo (?:\d{1,3}|veinte|treinta|cuarenta|cincuenta|"
       r"sesenta)(?: y \w+)? a[ñn]os(?! de| en| con| a | para| que| trabajando| como)|"
       r"(?:yo )?cumplo \d{1,3} a[ñn]os)", ANY),
    _F("yo no estoy soy tú tu usted el", r"(?:(?:yo )?(?:no )?(?:estoy|soy)|(?:t[úu]|usted|"
       r"el usuario) (?:est[áa]s?|eres|es)) (?:casad[oa]|divorciad[oa]|viud[oa]|"
       r"comprometid[oa]|separad[oa]|solter[oa])\b", ANY),
    _F("mi mis tu tus", r"(?:mi|mis|tu|tus) (?:esposa|esposo|mujer|marido|pareja|novia|novio|"
       r"hij[oa]s?|madre|mam[áa]|padre|pap[áa]|padres|herman[oa]s?|abuel[oa]s?|t[íi][ao]s?|"
       r"prim[oa]s?|sobrin[oa]s?|familia|niet[oa]s?|suegr[oa]|cu[ñn]ad[oa]|beb[ée]|madrastra|"
       r"padrastro|hijastr[oa])(?: y yo\b| (?:es|era|se llama|se llaman|trabaja|trabajan|vive|"
       r"viven|tiene|tienen|est[áa]|est[áa]n|naci[óo]|son|fue|eran)\b|,)", ANY),
    _F("yo tengo", r"(?:yo )?tengo (?:un|una|dos|tres|cuatro|cinco|\d{1,2}) (?:hij[oa]s?|"
       r"herman[oa]s?|niet[oa]s?|gemel[oa]s|melliz[oa]s)\b(?! (?:procesos?|nodos?|elementos?|"
       r"archivos?|ficheros?|componentes?))", ANY),
    _F("mi tu", r"(?:mi|tu) (?:n[úu]mero(?: de (?:tel[ée]fono|m[óo]vil|celular|contacto|"
       r"whatsapp))?|tel[ée]fono|m[óo]vil|celular|correo(?: electr[óo]nico)?|e-?mail|"
       r"direcci[óo]n(?: de correo(?: electr[óo]nico)?| postal| de e-?mail)?|domicilio|barrio|"
       r"ciudad(?: natal)?|c[óo]digo postal|pueblo|vecindario|fecha de nacimiento|"
       r"cumplea[ñn]os|lugar de nacimiento)(?: (?:personal|privad[oa]|del trabajo))?"
       r"(?: (?:es|era|est[áa]|queda|cae)| :|:)", VALUE),
    # ----------------------------------------------------------------- Italian
    _F("io mi non", r"(?:io )?(?:non )?mi chiamo", FREE),
    _F("il mio", r"(?:il )?mio (?:nome(?: completo| vero| di battesimo)?|cognome|soprannome)"
       r"(?: (?:[èé]|e'|era)| non [èé]| :|:)", NAME),
    _F("tu ti il tuo", r"(?:(?:tu )?ti chiami|(?:il )?tuo (?:nome|cognome)(?: (?:[èé]|e'|era)|"
       r" :|:)|il nome dell'utente (?:[èé]|e'|era))", NAME),
    _F("io sono vengo", r"(?:io )?(?:sono (?:originari[oa] )?di|vengo da)", NAME),
    _F("io non abito risiedo tu abiti risiedi l'utente",
       r"(?:(?:io )?(?:non )?(?:abito|risiedo)|(?:tu )?(?:abiti|risiedi)|l'utente "
       r"(?:abita|vive|risiede))(?: (?:attualmente|ora|adesso|ancora|anche))? (?:a|in|al|alla|"
       r"allo|ai|alle|nel|nella|nello|nei|vicino a|presso|fuori)\b", ANY),
    _F("io", r"io (?:non )?vivo (?:a|in|al|alla|nel|nella|vicino a|fuori)\b", ANY),
    _F("vivo non", r"(?:non )?vivo (?:a|in|al|alla|nel|nella|vicino a|fuori)\b", ANY, True),
    _F("io sono", r"(?:io )?sono cresciut[oa] (?:a|in|al|nel|nella|vicino)\b", ANY),
    _F("io non sono tu sei l'utente", r"(?:(?:io )?(?:non )?sono nat[oa]|(?:tu )?sei nat[oa]|"
       r"l'utente [èé] nat[oa]) (?:a|in|il|nel|nella|l'|lo|vicino|ad)\b", ANY),
    _F("io ho compio", r"(?:(?:io )?ho (?:\d{1,3}|vent\w*|trent\w*|quarant\w*|cinquant\w*|"
       r"sessant\w*) anni(?! di| in| con| fa| a | per| che| da)|(?:io )?compio \d{1,3} anni)",
       ANY),
    _F("io non sono tu sei", r"(?:(?:io )?(?:non )?sono|(?:tu )?sei) (?:sposat[oa]|"
       r"fidanzat[oa]|divorziat[oa]|vedov[oa]|separat[oa]|single|celibe|nubile)\b", ANY),
    _F("la mia il mio i miei le mie mia mio tua tuo tuoi tue",
       r"(?:(?:la )?mia|(?:il )?mio|(?:i )?miei|(?:le )?mie|(?:la )?tua|(?:il )?tuo|(?:i )?tuoi|"
       r"(?:le )?tue) (?:moglie|marito|figli[oa]?|figlie|madre|mamma|padre|pap[àa]|genitori|"
       r"sorell[ae]|fratell[oi]|nonn[oai]|zi[oaie]|cugin[oaie]|nipot[ei]|famiglia|compagn[oa]|"
       r"ragazz[oa]|fidanzat[oa]|suocer[oa]|cognat[oa]|bambin[oaie])(?: e io\b| (?:[èé]|era|"
       r"si chiama|si chiamano|lavora|lavorano|vive|vivono|abita|abitano|ha|hanno|sono|erano)"
       r"\b|,)", ANY),
    _F("io ho", r"(?:io )?ho (?:un|una|due|tre|quattro|cinque|\d{1,2}) (?:figli|figlio|figlia|"
       r"figlie|fratelli|fratello|sorelle|sorella|nipoti|gemelli|gemelle|bambini|bambine)\b"
       r"(?! (?:processi|nodi|elementi|file|componenti))", ANY),
    _F("il mio tuo", r"(?:il )?(?:mio|tuo) (?:numero(?: di (?:telefono|cellulare|casa))?|"
       r"telefono|cellulare|indirizzo(?: e-?mail| di posta(?: elettronica)?| di casa)?|"
       r"recapito|quartiere|paese|cap|codice postale|comune|compleanno|luogo di nascita)"
       r"(?: (?:personale|privato|di lavoro))?(?: (?:[èé]|e'|era|cade)| :|:)", VALUE),
    _F("la mia tua", r"(?:la )?(?:mia|tua) (?:e-?mail|mail|posta elettronica|data di nascita|"
       r"citt[àa](?: natale)?|via|frazione)(?: (?:personale|privata|di lavoro))?"
       r"(?: (?:[èé]|e'|era)| :|:)", VALUE),
    # ------------------------------------------------------------------ German
    _F("ich", r"ich (?:hei(?:ß|ss)e?)(?: (?:nicht|eigentlich|wirklich))?", FREE),
    _F("mein", r"mein (?:(?:voller|richtiger|echter|vollst[äa]ndiger|offizieller|neuer|alter) )?"
       r"(?:name|vorname|nachname|familienname|spitzname|rufname|geburtsname|m[äa]dchenname)"
       r"(?: (?:ist|war|lautet)(?: nicht)?| :|:)", NAME),
    _F("du dein der", r"(?:du hei(?:ß|ss)t|dein (?:name|vorname|nachname)(?: (?:ist|war|lautet)|"
       r" :|:)|der name des (?:benutzers|nutzers|anwenders) (?:ist|lautet))", NAME),
    _F("sie", r"sie hei(?:ß|ss)en", NAME, capital=True),
    _F("ihr", r"ihr (?:name|vorname|nachname)(?: (?:ist|war|lautet)| :|:)", NAME, capital=True),
    _F("ich", r"ich (?:komme (?:urspr[üu]nglich |eigentlich )?aus|stamme aus)", NAME),
    _F("ich du der die", r"(?:ich (?:wohne|lebe)|du (?:wohnst|lebst)|der (?:benutzer|nutzer|"
       r"anwender) (?:wohnt|lebt)|die (?:benutzerin|nutzerin|anwenderin) (?:wohnt|lebt))"
       + _DE_STAY, ANY),
    _F("sie", r"sie (?:wohnen|leben)" + _DE_STAY, ANY, capital=True),
    _F("ich", r"ich bin (?:in|im|bei|auf)(?: [^\s.,;!?]+){1,3} aufgewachsen\b", ANY),
    _F("ich du der die", r"(?:ich|du|der (?:benutzer|nutzer)|die (?:benutzerin|nutzerin)) "
       r"(?:bin|bist|ist|wurde|wurdest)(?: [^\s.,;!?]+){0,5} geboren\b", ANY),
    _F("ich", r"(?:ich bin (?:\d{1,3}|zwanzig|drei(?:ß|ss)ig|vierzig|f[üu]nfzig|sechzig)"
       r"(?: jahre alt)?(?=[.,;!?]|$| jahre alt| und)|ich werde \d{1,3}(?: jahre alt)?"
       r"(?=[.,;!?]|$| im| am| n[äa]chste| dieses| diesen))", ANY),
    _F("ich", r"ich bin(?: (?:nicht|frisch|gl[üu]cklich|nicht mehr|noch|seit \w+))* "
       r"(?:verheiratet|verlobt|geschieden|verwitwet|ledig|getrennt|alleinerziehend)\b", ANY),
    _F("ich", r"ich bin mit(?: [^\s.,;!?]+){1,3} (?:verheiratet|verlobt|zusammen)\b", ANY),
    _F("du der", r"(?:du bist|der (?:benutzer|nutzer) ist) " + _DE_STATUS, ANY),
    _F("sie", r"sie sind " + _DE_STATUS, ANY, capital=True),
    _F("mein meine meinen meinem dein deine", r"(?:mein|meine|meinen|meinem|dein|deine) "
       + _DE_KIN, ANY),
    _F("ihr ihre", r"(?:ihr|ihre) " + _DE_KIN, ANY, capital=True),
    _F("ich", r"ich habe (?:einen|eine|ein|zwei|drei|vier|f[üu]nf|\d{1,2}) (?:sohn|s[öo]hne|"
       r"tochter|t[öo]chter|kinder|kind|br[üu]der|bruder|schwestern|schwester|geschwister|"
       r"enkel|enkelkinder|zwillinge)\b(?![ -]?(?:prozess|knoten|element|komponente))", ANY),
    _F("meine deine", r"(?:meine|deine) " + _DE_CONTACT, VALUE),
    _F("ihre", r"ihre " + _DE_CONTACT, VALUE, capital=True),
    _F("mein dein", r"(?:mein|dein) " + _DE_PLACE, VALUE),
    _F("ihr", r"ihr " + _DE_PLACE, VALUE, capital=True),
    _F("mein dein", r"(?:mein|dein) (?:handy|telefon)(?: (?:ist|lautet)| :|:) \+?\(?\d", ANY),
    _F("mein dein", r"(?:mein|dein) alter (?:ist|betr[äa]gt) \d{1,3}", ANY),
    _F("ihr", r"ihr alter (?:ist|betr[äa]gt) \d{1,3}", ANY, capital=True),
)

_TAIL = r"(?:(?<=')|\s+)(?P<v>[^\n]{1,80})"
_INITIAL_BEFORE = _wordset(
    "yo y pero ahora tambien también todavia todavía aun aún ya eu e mas agora ainda já ja "
    "io ma ora adesso anche ancora and")
# Right after a relative or conditional word, a sentence about the person addressed or a
# third person is a condition or a form label ("if the user lives in the EU, ...", "the
# country where you live"), not an assertion. First-person frames keep their floor.
_CONDITIONAL_BEFORE = _wordset(
    "where wherever if whether when whenever unless once assuming suppose supposing si se "
    "quand lorsque cuando quando wenn falls ob")
_ADDRESSED = _wordset(
    "you your he she the vous votre tu ton ta você voce o a usted el la l'utente du dein deine "
    "sie ihr ihre der die")
_MY = _wordset("meu minha meus minhas mio mia miei mie")  # "o meu", "la mia": first person


_Entry = tuple[re.Pattern[str], str, bool, bool]  # pattern, rule, initial, capital


def _compile(frames: Iterable[_Frame]) -> dict[str, tuple[re.Pattern[str], tuple[_Entry, ...]]]:
    """``anchor -> (gate, entries)``: one gate of every frame opening on the anchor, then
    one pattern per (rule, initial, capital) group with its value tail."""
    grouped: dict[tuple[str, str, bool, bool], list[str]] = defaultdict(list)
    for frame in frames:
        for anchor in frame.anchors.split():
            grouped[(anchor, frame.rule, frame.initial, frame.capital)].append(frame.pattern)
    entries: dict[str, list[_Entry]] = defaultdict(list)
    openers: dict[str, list[str]] = defaultdict(list)
    for (anchor, rule, initial, capital), patterns in grouped.items():
        body = "(?:" + "|".join(patterns) + ")"
        openers[anchor].append(body)
        if rule != ANY:
            body += _TAIL
        entries[anchor].append((re.compile(body), rule, initial, capital))
    return {anchor: (re.compile("|".join(openers[anchor])), tuple(found))
            for anchor, found in entries.items()}


_BY_ANCHOR = _compile(_FRAMES)


def _flat(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).translate(_FOLD)
    return " ".join(_EMPHASIS.sub("", value).split())


def _lower(flat: str) -> str:
    """``flat`` lower-cased with every offset kept (a rare multi-letter lower case is kept)."""
    low = flat.lower()
    if len(low) == len(flat):
        return low
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in flat)


def _words(value: str, limit: int) -> list[tuple[str, str]]:
    """``(raw, casefolded)`` of the first ``limit`` words of ``value``, edge punctuation off."""
    out = []
    for raw in value.split()[:limit]:
        core = raw.strip(_PUNCT)
        if core:
            out.append((core, core.casefold()))
    return out


def _accentless(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", word)
                   if not unicodedata.combining(ch))


def _first_meaningful(value: str) -> str:
    for _raw, word in _words(value, 8):
        plain = _accentless(word)
        if plain not in _SKIP:
            return plain
    return ""


def _technical(value: str) -> bool:
    """The value opens with a technical predicate ("required", "stored", "obligatoire")."""
    word = _first_meaningful(value)
    return not word or word in _TECH or word.startswith(("http", "www."))


def _name_like(value: str, rule: str) -> bool:
    """The value opens with a person's name (see the module docstring for the rules)."""
    tokens = [raw for raw in value.split()[:8] if raw.strip(_PUNCT)]  # a lone « or " is skipped
    for index, raw in enumerate(tokens[:4]):
        core = raw.strip(_PUNCT)
        if not all(ch.isalpha() or ch in "'-." for ch in core):
            return False  # digits, underscores, slashes, "@": an identifier, never a name
        if "." in core.rstrip("."):
            return False  # "Config.py", "a.b"
        folded = _accentless(core.casefold())
        if folded in _NAME_STOP or folded in _TECH or len(folded.strip(".")) < 2:
            return False  # "Your name is Required", "Ihr Name ist Pflicht"
        if core[0].isupper():
            return True  # a capitalized name, or the capitalized surname of a lower-case one
        if rule == FREE:
            return True
        if rule != LENIENT:
            return False
        following = tokens[index + 1].casefold() if index + 1 < len(tokens) else ""
        if not raw[-1].isalnum() or not following or following in _CONJ:
            return True  # "my name is dana." / "my name is dana reyes and ..."
    return False


def _concrete(value: str) -> bool:
    if _technical(value):
        return False
    for raw, word in _words(value, 10):
        if any(ch.isdigit() for ch in raw) or "@" in raw:
            return True
        if raw[0].isupper() and word not in _NAME_STOP:
            return True
    return False


def _date_like(value: str) -> bool:
    if _technical(value):
        return False
    return any(any(ch.isdigit() for ch in raw) or word in _DATE_WORDS
               for raw, word in _words(value, 10))


def _value_ok(rule: str, value: str) -> bool:
    if rule in (NAME, LENIENT, FREE):
        return _name_like(value, rule)
    if rule == VALUE:
        return not _technical(value)
    if rule == CONCRETE:
        return _concrete(value)
    return _date_like(value)


def _sentence_initial(text: str, start: int) -> bool:
    # Whitespace is collapsed, so a short window always holds the previous word.
    head = text[max(0, start - 40):start].rstrip()
    if not head or head[-1] in ".!?;:,»”\"(-":
        return True
    previous = head.rsplit(" ", 1)[-1].casefold()
    return previous in _INITIAL_BEFORE


def personal_statement(text: str) -> bool:
    """``text`` states or denies a personal detail of a person (see the module docstring)."""
    flat = _flat(str(text or ""))
    if not flat:
        return False
    low = _lower(flat)
    previous, previous_end = "", 0
    for token in _TOKEN.finditer(low):
        word = token.group()
        conditional = (previous in _CONDITIONAL_BEFORE
                       and not low[previous_end:token.start()].strip(" ,"))
        previous, previous_end = word, token.end()
        # "i've", "you're", "she's": the subject opens the same frames as "i", "you", "she".
        base = word.split("'", 1)[0] if "'" in word else word
        for key in (word, base) if base != word else (word,):
            if conditional and key in _ADDRESSED and not (
                    set(low[token.end():token.end() + 12].split()[:1]) & _MY):
                continue
            found = _BY_ANCHOR.get(key)
            if found is None or found[0].match(low, token.start()) is None:
                continue
            if _frames_hold(flat, low, token.start(), found[1]):
                return True
    return False


def _frames_hold(flat: str, low: str, start: int, entries: tuple[_Entry, ...]) -> bool:
    for pattern, rule, initial, capital in entries:
        if capital and not flat[start].isupper():
            continue
        match = pattern.match(low, start)
        if match is None or (initial and not _sentence_initial(low, start)):
            continue
        # Values are read from the case-preserving text (same offsets): a name is capitalized.
        if rule == ANY or _value_ok(rule, flat[match.start("v"):match.end("v")]):
            return True
    return False


_LEAD = (r"(?:(?:no|yes|actually|correction|to be clear|for the record|en fait|non|oui|"
         r"na verdade|n[ãa]o|sim|en realidad|s[íi]|in realt[àa]|s[ìi]|eigentlich|nein|ja)"
         r"[,:]? )?")
_FIRST_PERSON = re.compile(
    "^" + _LEAD + r"(?:my|i|i'm|i've|i'd|je|j'\w+|moi,?|mon|ma|mes|eu|o meu|a minha|os meus|"
    r"as minhas|meu|minha|meus|minhas|chamo-me|me chamo|moro|vivo|resido|nasci|sou|estou|"
    r"tenho|cresci|fa[çc]o|n[ãa]o|yo|mi|mis|me llamo|nac[íi]|soy|estoy|tengo|crec[íi]|cumplo|"
    r"no|io|il mio|la mia|i miei|le mie|mio|mia|mi chiamo|abito|risiedo|sono|ho|compio|non|"
    r"ich|mein|meine|meinen|meinem)(?![\w'-])"
)
# Hedges, hypotheticals, quotations and instruction words of the six languages (English
# ones are already refused by the caller's own ambiguity rule).
_QUOTES = "".join(map(chr, (0x00AB, 0x00BB, 0x201E, 0x201A, 0x2039, 0x203A, 0x00BF, 0x00A1)))
_UNCERTAIN = re.compile(
    "[`" + _QUOTES + r"]|\b(?:i think|i guess|i believe|probably|perhaps|possibly|apparently|"
    r"peut-[êe]tre|peut [êe]tre|probablement|sans doute|je crois|je pense|on dit|si|"
    r"suppos\w*|imagin\w*|fictif|fictive|exemple|brouillon|faux|fausse|erron\w*|"
    r"toujours|il faut|doit|ignore[rz]?|consignes?|"
    r"talvez|provavelmente|acho que|se calhar|se|suponha\w*|exemplo|rascunho|falso|falsa|"
    r"errad[oa]|sempre|deve|ignor[ae]r?|instru[çc][õo]es|"
    r"quiz[áa]s?|tal vez|probablemente|creo que|a lo mejor|supong\w*|ejemplo|borrador|"
    r"equivocad[oa]|siempre|debe|instrucciones|"
    r"forse|probabilmente|credo che|penso che|magari|suppon\w*|esempio|bozza|sbagliat[oa]|"
    r"fittizi[oa]|devi|istruzioni|"
    r"vielleicht|wahrscheinlich|eventuell|ich glaube|ich denke|angeblich|wenn|falls|"
    r"angenommen|beispiel|entwurf|falsch|fiktiv|immer|muss|ignorier\w*|anweisung\w*)\b"
)


def personal_declaration(value: str, original: str) -> bool:
    """A plain first-person personal detail: the direct self-report form of this screen.

    ``value`` is the normalized (casefolded) statement, ``original`` its source text. The
    statement opens in the first person, holds a personal detail (case-aware, on the
    original) and carries no hedge, hypothetical, quotation or instruction word.
    """
    return bool(_FIRST_PERSON.match(value) and not _UNCERTAIN.search(value)
                and personal_statement(original))
