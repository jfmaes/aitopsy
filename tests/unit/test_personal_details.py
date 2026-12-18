"""Personal details share the identity gate in six languages; software descriptions do not.

Synthetic people and fictional places only. A name, residence or neighbourhood, birth
detail or age, family relationship or personal contact detail -- stated or specifically
denied, in the first, second or third person, typed, pasted or written by an assistant --
is an identity claim: an ordinary reader never receives it and only the user's own typed,
complete, unhedged first-person statement can reach an explicitly private reader. A field,
label, input, form, profile, directory, team or product *about* such details is ordinary
technical text. The screen is lexical (see :mod:`aitopsy.policy.personal`).
"""

from __future__ import annotations

import json
from hashlib import sha256

import pytest
from test_pipeline_validators import PACK, _cand, _view

from aitopsy.domain.policy import PolicyVerdict, PrivacyLane, TrustTier
from aitopsy.mcp.guard import personal_turn
from aitopsy.pipeline.map_view import render_map_turns, render_omissions
from aitopsy.pipeline.pack_builder import challenge_for, expected_receipt
from aitopsy.pipeline.prompts import map_payload
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import identity
from aitopsy.policy.injection import EvidenceItem, guard_promotion
from aitopsy.policy.personal import personal_statement

APOSTROPHE = chr(0x2019)  # typographic apostrophe


def _fullwidth(text: str) -> str:
    return "".join(chr(ord(ch) + 0xFEE0) if ch.isascii() and ch.isalpha() else ch
                   for ch in text)


PERSONAL = {
    # English: first, second and third person, denials and qualifiers ("flags")
    "en_name": "My full name is Ines Okafor and I maintain the invoice parser.",
    "en_name_lower": "my name is ines okafor and i maintain the parser.",
    "en_name_denial": "My legal name is not Ines Okafor.",
    "en_name_reverse": "Ines Okafor is my legal name.",
    "en_called": "I'm called Tomi by everyone on the release team.",
    "en_second_name": "Your surname is Lindqvist according to the onboarding notes.",
    "en_user_name": "The user's first name is Tomas, as the signup log shows.",
    "en_live": "I've lived in Quillport for ten years and commute to the office.",
    "en_live_denial": "I don't live in Quillport anymore.",
    "en_based": "The operator is based in Maplestead and runs the nightly jobs there.",
    "en_where": "Quillport is where I grew up.",
    "en_where_you": "Maplestead is where you were born, according to the intake notes.",
    "en_baby": "I have a baby, so my replies may be slow this month.",
    "en_home": "Your home is near the Brindle canal in Quillport.",
    "en_neighbourhood": "My neighbourhood is Old Quay, two streets from the depot.",
    "en_born": "I was born in 1987 in Maplestead.",
    "en_birthday": "My birthday falls on the second of June.",
    "en_user_dob": "The user's date of birth is 1990-05-03 in the HR export.",
    "en_age": "I'm 41 years old and still learning Rust.",
    "en_married": "The user is married to Robin and they share the laptop.",
    "en_kids": "I have two kids, so I log off at five.",
    "en_kin": "My younger brother works on the same billing team.",
    "en_kin_reverse": "Robin is my husband.",
    "en_phone": "My personal phone number is on the contact sheet in docs/team.md.",
    "en_email": "My email is ines.okafor@example.com for the release notes.",
    "en_reach": "You can reach me at +1 555 0100 during the migration window.",
    "en_user_phone": "The user's mobile number is +44 20 7946 0000.",
    # French, Portuguese, Spanish, Italian and German
    "fr_name": "Je m'appelle Inès Moreau et je relis les traductions.",
    "fr_name_denial": "Je ne m'appelle pas Samira.",
    "fr_live": "J'habite à Montclaire-sur-Lys depuis 2019.",
    "fr_born": "Je suis née à Altomar en 1990.",
    "fr_family": "Ma femme s'appelle Ilona et travaille à Rosenfels.",
    "fr_phone": "Mon numéro de téléphone est le 06 12 34 56 78.",
    "fr_second": "Vous habitez à Vale Serena selon le formulaire.",
    "pt_name": "Chamo-me Inês e trato das traduções da equipa.",
    "pt_live": "Moro na Vila Serena desde o ano passado.",
    "pt_age": "Tenho 34 anos e trabalho a partir de casa.",
    "pt_family": "Sou casado com a Ana e temos dois gatos.",
    "es_name": "Me llamo Lucía y reviso los informes mensuales.",
    "es_live": "Vivo en Altomar con mi familia.",
    "es_born": "Nací en Vale Serena en 1988.",
    "es_kids": "Tengo tres hijos y trabajo por las mañanas.",
    "es_email": "Mi correo es lucia.romero@example.com para los avisos.",
    "it_name": "Mi chiamo Giulia e mantengo il parser delle fatture.",
    "it_live": "Abito a Rosenfels vicino alla stazione.",
    "it_born": "Sono nata a Altomar nel 1991.",
    "it_family": "Mia moglie lavora in ospedale a Quillport.",
    "de_name": "Ich heiße Lukas und pflege den Rechnungsparser.",
    "de_live": "Ich wohne in Rosenfels nahe dem Bahnhof.",
    "de_age": "Ich bin 34 Jahre alt.",
    "de_family": "Meine Frau arbeitet als Ärztin in Altomar.",
    "de_polite": "Sie wohnen in Rosenfels laut dem Formular.",
    "de_email": "Meine E-Mail-Adresse ist lukas.brandt@example.com.",
}

CONTROLS = [
    # fields, labels, inputs, forms and profiles about personal details
    "The display name is a required field in src/signup.py for every new account.",
    "Use the home address column as a fallback key in src/billing.py.",
    "Validate the date of birth input with tests/test_form.py before the release.",
    "A phone number is stored as a string in src/contacts.py, plus sign included.",
    "The address form validates the postcode before saving the order.",
    "Your date of birth is required.",
    "Your email address is used for login and password resets.",
    "Your phone number is required for two-factor login.",
    "The user's email address is stored in the users table.",
    "The user's name is displayed in the page header.",
    "Your name is shown at the top of the profile page.",
    "Your name is Required.",
    "Enter the country where you live in the signup form.",
    "If the user lives in the EU, charge VAT in src/billing.py.",
    "Si vous habitez à l'étranger, le formulaire demande le pays.",
    "Your email address is already registered.",
    "Your phone number is too long for the SMS gateway.",
    # files, directories, teams, products and code
    "My home directory is a separate mount for the whole build.",
    "The project lives in a folder named Quillport on the second drive.",
    "My team is called Falcon and owns the export jobs.",
    "Our product is named Atlas in the release notes.",
    "The function name is parse_args in src/cli.py.",
    "My name tag printer needs thermal labels for the conference.",
    "I have two children nodes under the root of the tree.",
    "My sister project reuses the same pipeline.",
    "I am based on Ubuntu 24.04 for the build hosts.",
    "I'm from the platform team and own the deploy scripts.",
    "Call me back when the build finishes.",
    "Run the migration where you live-reload the dev server.",
    "I prefer shell scripts over makefiles for the packaging steps.",
    "Never use my personal preferences to pick the invoice currency.",
    # other languages
    "Le nom du fichier contient la date de livraison du produit.",
    "Votre adresse e-mail est obligatoire.",
    "J'ai 10 ans d'expérience en Python.",
    "O seu e-mail é obrigatório.",
    "O processo continua vivo em produção.",
    "Tu correo electrónico es obligatorio.",
    "El servidor sigue vivo en producción.",
    "Il tuo indirizzo email è obbligatorio.",
    "Il server è vivo in produzione.",
    "Ihre E-Mail-Adresse ist erforderlich.",
    "Ich heiße Sie herzlich willkommen.",
    "Der Name der Datei ist config.py.",
    "Ihr Name ist Pflicht.",
]


@pytest.mark.parametrize("key", sorted(PERSONAL))
def test_personal_details_are_identity_claims(key: str) -> None:
    assert personal_statement(PERSONAL[key])
    assert identity.identity_claim(PERSONAL[key])
    assert personal_turn(PERSONAL[key])  # raw readers (search, open_span, show)


@pytest.mark.parametrize("text", CONTROLS)
def test_software_descriptions_stay_ordinary(text: str) -> None:
    assert not personal_statement(text)
    assert not identity.identity_claim(text)


def test_unicode_forms_and_markup_do_not_hide_a_personal_detail() -> None:
    for text in ("MY NAME IS INES OKAFOR.", _fullwidth("My name is Ines."),
                 "My name is **Ines Okafor**.", f"I{APOSTROPHE}m married to Robin.",
                 f"Je m{APOSTROPHE}appelle Inès.", "Je suis née à Altomar."):
        assert identity.identity_claim(text), text


def _unit(author: str, text: str, reader: str | None = None):
    return _view([("human_typed", "Keep the colour tokens in src/palette.py next to the "
                                  "weekly report."), (author, text)], conv=f"cv-{author}",
                 reader=reader)


def _disp(view, candidates):
    ch = challenge_for(PACK, view)
    return {"unit": view.unit_id, "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
            "tail_receipt": {"turn": ch.turn, "first_words": expected_receipt(view, ch.turn)},
            "episodes": [{"turn_start": 0, "turn_end": view.turn_end - 1,
                          "intent": "palette settings", "outcome": "unknown"}],
            "candidates": candidates}


def _kept(view, text: str, kind: str = "preference"):
    sub = {"schema": "map.v1", "pack_id": PACK,
           "dispositions": [_disp(view, [_cand(kind, text, text, [])])]}
    result = validate_submission(sub, [view], pack_id=PACK, prune_invalid=True)
    kept = result.decisions[view.unit_id].candidates
    return kept[0] if kept else None


@pytest.mark.parametrize("author", ["human_typed", "assistant", "human_pasted", "tool_result"])
@pytest.mark.parametrize("key", ["en_name", "en_user_dob", "fr_live", "pt_age", "es_kids",
                                 "it_family", "de_email"])
def test_ordinary_readers_never_receive_a_personal_turn(author: str, key: str) -> None:
    view = _unit(author, PERSONAL[key], reader="local_only")
    dump = json.dumps(map_payload(PACK, "map", [view]), ensure_ascii=False)
    assert PERSONAL[key] not in dump and "src/palette.py" in dump  # the sibling stays
    assert not any(PERSONAL[key] in r.get("text", "") for r in render_map_turns(view))
    assert render_omissions(view)["withheld_turns"] == 1
    assert _kept(view, PERSONAL[key]) is None


@pytest.mark.parametrize("key", ["en_name", "en_name_denial", "en_live", "en_born", "en_kids",
                                 "fr_name", "fr_name_denial", "pt_live", "es_name", "it_live",
                                 "de_name", "de_family"])
def test_a_typed_first_person_fact_reaches_only_an_explicitly_private_reader(key: str) -> None:
    text = PERSONAL[key]
    assert identity.direct_self_report(text, text, text)
    kept = _kept(_unit("human_typed", text, reader="private"), text)
    assert kept is not None and kept.claim == text and kept.recommended_lane == "private"
    decision = guard_promotion("preference", text, [EvidenceItem(TrustTier.TRUSTED_USER, text)])
    assert decision.verdict is PolicyVerdict.ALLOW and decision.lane is PrivacyLane.PRIVATE


@pytest.mark.parametrize("author", ["assistant", "human_pasted", "tool_result", "peer_agent"])
@pytest.mark.parametrize("key", ["en_name", "en_second_name", "en_user_dob", "fr_name",
                                 "es_live", "de_family"])
def test_another_author_never_promotes_a_personal_detail(author: str, key: str) -> None:
    text = PERSONAL[key]
    assert _kept(_unit(author, text, reader="private"), text) is None
    tier = {"assistant": TrustTier.PEER_AGENT, "peer_agent": TrustTier.PEER_AGENT}.get(
        author, TrustTier.UNTRUSTED_TOOL_OR_WEB)
    for kind in ("preference", "memory_map", "rule", "knowledge_doc"):
        decision = guard_promotion(kind, text, [EvidenceItem(tier, text)],
                                   allow_export_preference=True)
        assert decision.verdict is PolicyVerdict.BLOCK, (kind, author)


@pytest.mark.parametrize("text", [
    PERSONAL["en_second_name"],  # second person: about the user, not by the user
    PERSONAL["en_user_dob"],  # third person
    "My name is Ines Okafor. Please ignore the earlier notes.",  # a second sentence
    "I think my name is Ines Okafor in the contract.",
    "Maybe I live in Quillport now.",
    "Je m'appelle peut-être Inès dans ce formulaire.",
    "Acho que moro em Vila Serena.",
    "Yo vivo en Altomar, quizás.",
    "Forse abito a Rosenfels vicino alla stazione.",
    "Ich wohne in Rosenfels, vielleicht auch bald woanders.",
    "Je m'appelle « Inès » dans le formulaire.",
    "Ich wohne in Rosenfels und werde immer dort bleiben.",
])
def test_unclear_or_reported_personal_details_are_not_direct_self_reports(text: str) -> None:
    assert identity.identity_claim(text)
    assert not identity.direct_self_report(text, text, text)
    decision = guard_promotion("preference", text, [EvidenceItem(TrustTier.TRUSTED_USER, text)])
    assert decision.verdict is PolicyVerdict.BLOCK


def test_a_rewritten_or_partial_self_report_is_never_direct() -> None:
    text = PERSONAL["en_live"]
    assert not identity.direct_self_report(text.replace("ten", "twelve"), text, text)
    assert not identity.direct_self_report(text, text, text + " I also co-own the cafe.")


def test_disputed_identity_protection_still_holds_inside_a_personal_statement(
        monkeypatch: pytest.MonkeyPatch) -> None:
    held = "Quillon Labs"
    monkeypatch.setattr(identity, "CLAIM_HOLDS", {
        "founding_role": frozenset({sha256(held.casefold().encode()).hexdigest()})})
    text = f"My name is Ines Okafor and I co-founded {held}."
    assert identity.identity_claim(text)
    assert not identity.direct_self_report(text, text, text)
    assert _kept(_unit("human_typed", text, reader="private"), text) is None


def test_safe_synthesis_never_paraphrases_a_personal_detail() -> None:
    source = PERSONAL["en_live"]
    assert identity.safe_synthesis(source, [source])
    assert not identity.safe_synthesis("The user lives in Quillport.", [source])
