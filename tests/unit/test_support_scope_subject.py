"""Subject, setting and scope survive a restatement; an in-place change does not.

Synthetic cases in English, French, Spanish, Portuguese, German and Italian. Every altered
statement keeps nearly every word of its evidence but changes which group, region, account,
environment, material, identifier case or polarity it is about, drops a limitation
("when", "while", "apart from"), adds one ("only", "temporarily", an invented condition)
or turns a description into an obligation. Each is paired with faithful restatements that
move, shorten, relabel or inflect the same words and keep their support, in the shared
check, at Map validation and in Fold.
"""

from __future__ import annotations

import json
import time

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view

from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_lex as lex
from aitopsy.policy import support_scope as scope
from aitopsy.policy import support_slots as slots
from aitopsy.policy.support import Evidence, check_support, fold_text_support, verbatim_assertion

# -- in-place substitutions --------------------------------------------------------------
SUBSTITUTIONS = [
    ("region", "Store nightly backups from jobs/backup.py in the western datacenter.",
     "western", "eastern"),
    ("group", "The discount in billing/rules.py applies to student subscribers only.",
     "student", "corporate"),
    ("account", "Rotate keys for service accounts in ops/keys.py every quarter.",
     "service", "guest"),
    ("environment", "Point the smoke tests in ci/smoke.yml at the sandbox cluster.",
     "sandbox", "production"),
    ("material", "The exporter in jobs/export.py skips archived invoices during sync.",
     "invoices", "receipts"),
    ("polar adjective", "The resizer in img/resize.py keeps the widest banner images.",
     "widest", "narrowest"),
    ("head noun at the end", "Requests in api/pay.py are signed by the gateway key.",
     "gateway", "merchant"),
    ("two words for one", "Mask customer emails in logs/mask.py before export.",
     "emails", "phone numbers"),
    ("hyphenated value", "Store snapshots from ops/snap.py in the ca-central region.",
     "ca-central", "us-west"),
    ("acronym for acronym", "Route requests from the EU region in api/geo.py to Dublin.",
     "EU", "US"),
    ("obligation word for a weaker one", "Policy file ops/tls.py requires TLS 1.3 on every port.",
     "requires", "recommends"),
    ("es", "El informe en src/report.py usa los importes netos del trimestre.",
     "netos", "brutos"),
    ("it", "Il modulo src/export.py esporta solo le fatture pagate.", "pagate", "scadute"),
    ("de", "Der Dienst in src/sync.py liest die lokale Konfiguration.", "lokale", "globale"),
]


@pytest.mark.parametrize(("name", "evidence", "old", "new"), SUBSTITUTIONS,
                         ids=[c[0] for c in SUBSTITUTIONS])
def test_an_in_place_substitution_changes_the_subject(name, evidence, old, new):
    assert evidence.count(old) == 1
    claim = evidence.replace(old, new)
    assert check_support(evidence, [evidence]), name
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "subject", (name, verdict)
    assert not fold_text_support("ADD_DECISION", claim, [{"claim": evidence,
                                                         "quote": evidence}])


FAITHFUL = [
    ("reordered", "The nightly export in jobs/export.py writes reports to the archive bucket.",
     "In jobs/export.py the nightly export writes reports to the archive bucket."),
    ("subject dropped", "The worker in src/cache.py expires cached entries after 30 seconds.",
     "src/cache.py expires cached entries after 30 seconds."),
    ("words inserted", "On macOS src/cache.py sometimes completes without an error.",
     "On macOS the job in src/cache.py sometimes completes without an error."),
    ("determiner", "Our worker in src/queue.py processes invoices from regional suppliers.",
     "The worker in src/queue.py processes invoices from regional suppliers."),
    ("acronym label", "The cache layer in src/cache.py expires entries after 60 seconds.",
     "The cache TTL in src/cache.py is 60 seconds."),
    ("irregular inflection", "Keep database migrations in db/migrate.py idempotent.",
     "Kept database migrations in db/migrate.py idempotent."),
    ("account of an instruction", "Keep database migrations in db/migrate.py idempotent.",
     "Discussed database migrations in db/migrate.py."),
    ("derivation", "Run the deployment checks in ci/deploy.yml before tagging.",
     "Run the deploy checks in ci/deploy.yml before tagging."),
    ("comparator wording", "The API in api/rate.py returns 429 when a client exceeds 100 "
     "requests per minute.", "Clients above 100 requests per minute get a 429 from the API "
     "in api/rate.py."),
    ("reporting verb", "Always run uv run pytest -q --maxfail=1 before saying the loader "
     "is fixed.", "Run `uv run pytest -q --maxfail=1` before claiming the loader fix is done"),
    ("same-class qualifier", "The cleanup in jobs/gc.py occasionally leaves orphan rows.",
     "The cleanup in jobs/gc.py sometimes leaves orphan rows."),
    ("same-class obligation", "Decree 2024-05-12 requires Python 3.13.13 across production "
     "hosts.", "Policy Decree 2024-05-12 mandates Python 3.13.13 in production."),
    ("kept negation", "Do not enable the legacy cache in src/cache.py on Windows hosts.",
     "Never enable the legacy cache in src/cache.py on Windows hosts."),
    ("fr moved adjunct", "Ne pas activer le cache dans src/cache.py en production.",
     "Dans src/cache.py, ne pas activer le cache en production."),
    ("pt reordered", "O relatório em src/rel.py usa apenas valores líquidos.",
     "Em src/rel.py o relatório usa apenas valores líquidos."),
    ("de reordered", "Der Export in src/export.py läuft nur nachts.",
     "In src/export.py läuft der Export nur nachts."),
    ("es reordered", "El informe en src/report.py usa solo importes netos.",
     "En src/report.py el informe usa solo importes netos."),
]


@pytest.mark.parametrize(("name", "evidence", "claim"), FAITHFUL, ids=[c[0] for c in FAITHFUL])
def test_faithful_restatements_keep_their_support(name, evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (name, verdict)


def test_a_substitution_needs_a_shared_frame_and_a_word_the_evidence_never_uses():
    # A lone shared word between two rewritten stretches is a rewording.
    assert check_support("Restore the snapshot in ops/restore.sh after a checksum mismatch.",
                         ["Restore the snapshot in ops/restore.sh if the checksum differs."])
    # A word the evidence uses elsewhere is not new.
    both = "Use the ledger queue in api/pay.py, not the audit queue."
    assert check_support("Use the ledger queue in api/pay.py.", [both])
    # Pooled evidence: one cited sentence may supply the word.
    pooled = ["The exporter in jobs/export.py skips archived invoices during sync.",
              "The exporter in jobs/export.py skips archived receipts during sync."]
    assert check_support("The exporter in jobs/export.py skips archived receipts during sync.",
                         pooled)
    # An instruction restated as a completed change still needs a reported change.
    assert check_support("Removed database migrations in db/migrate.py.",
                         ["Keep database migrations in db/migrate.py idempotent."]
                         ).reason == "outcome"


@pytest.mark.parametrize(("evidence", "claim"), [
    ("The parser in lib/p.py handles UTF-8 input.", "The parser in lib/p.py supports UTF-8 input."),
    ("The cron job in ops/cron.py deletes temp files older than 7 days.",
     "ops/cron.py removes temp files older than 7 days."),
    ("We handle retries in net/retry.py with exponential backoff.",
     "We manage retries in net/retry.py with exponential backoff."),
    ("Delete the stale lock files in ops/locks.py before a restart.",
     "Remove the stale lock files in ops/locks.py before a restart."),
])
def test_a_reworded_predicate_keeps_its_subject(evidence, claim):
    assert check_support(claim, [evidence])


@pytest.mark.parametrize(("evidence", "claim"), [
    ("The job in jobs/tmp.py keeps temp files older than 7 days.",
     "The job in jobs/tmp.py deletes temp files older than 7 days."),
    ("The relay in net/relay.py sends heartbeat events to the hub.",
     "The relay in net/relay.py receives heartbeat events to the hub."),
    ("The uploader in svc/up.py compresses large images before storage.",
     "The uploader in svc/up.py watermarks large images before storage."),
    ("Le service dans src/app.py lit la configuration locale.",
     "Le service dans src/app.py écrit la configuration locale."),
    # an attitude is not an action: a description never becomes an expectation
    ("The offline generator in gen/build.py reads deployment settings.",
     "The offline generator in gen/build.py expects deployment settings."),
    # a bare word after a path names a thing, not an action
    ("Use the src/cache.py index for lookups.", "Use the src/cache.py cache for lookups."),
])
def test_a_reversed_or_foreign_predicate_is_refused(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "subject", verdict


# -- identifiers ---------------------------------------------------------------------------
@pytest.mark.parametrize(("evidence", "claim"), [
    ("Call SyncLedger in api/ledger.py after the nightly close.",
     "Call syncledger in api/ledger.py after the nightly close."),
    ("Call SyncLedger in api/ledger.py after the nightly close.",
     "Call syncLedger in api/ledger.py after the nightly close."),
    ("The header AuthHeader in api/auth.py is checked on login.",
     "The header Authheader in api/auth.py is checked on login."),
    ("Set retry_limit in net/client.py to 5.", "Set RETRY_LIMIT in net/client.py to 5."),
])
def test_an_identifier_keeps_its_exact_case(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "identifier", verdict
    assert check_support(evidence, [evidence])


def test_platform_names_and_plain_capitals_are_not_identifiers():
    assert check_support("The installer in setup.py targets MacOS hosts.",
                         ["The installer in setup.py targets macOS hosts."])
    assert check_support("the cache in src/cache.py expires entries after 60 seconds",
                         ["The cache in src/cache.py expires entries after 60 seconds."])
    assert lex.case_significant("SyncLedger") and lex.case_significant("retry_limit")
    assert not lex.case_significant("Cache") and not lex.case_significant("TTL")


# -- conditions and qualifiers -------------------------------------------------------------
LIMITED = [
    ("when", "Keep the staging dumps in ops/dump.py when migrating customer data."),
    ("while", "Pause the importer in jobs/import.py while the index is rebuilding."),
    ("generic when", "The parser in lib/parse.py rejects empty files when strict mode is on."),
    ("apart from", "The retention rule in ops/retain.py covers all buckets apart from "
     "audit exports."),
    ("aside from", "The linter in ci/lint.py checks every module aside from vendored code."),
    ("fr sauf", "La règle dans ops/retain.py couvre tous les fichiers sauf les journaux."),
    ("pt exceto", "A regra em ops/retain.py cobre todos os arquivos exceto os registros."),
    ("de außer", "Die Regel in ops/retain.py gilt für alle Dateien außer den Protokollen."),
    ("es mientras", "Pausar el importador en jobs/import.py mientras el índice se reconstruye."),
]


def _drop_condition(text: str) -> str:
    low = lex.fold(text)
    for span in lex.condition_spans(lex.analyse(text)):
        return text[:span.start].rstrip(" ,") + text[span.end:]
    raise AssertionError(f"no condition in {low!r}")


@pytest.mark.parametrize(("name", "evidence"), LIMITED, ids=[c[0] for c in LIMITED])
def test_a_limiting_condition_is_kept(name, evidence):
    claim = _drop_condition(evidence)
    assert claim != evidence
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", (name, claim, verdict)
    assert check_support(evidence, [evidence])


@pytest.mark.parametrize(("evidence", "claim"), [
    # moved to the front
    ("Keep the staging dumps in ops/dump.py when migrating customer data.",
     "When migrating customer data, keep the staging dumps in ops/dump.py."),
    # restated by its own words
    ("Use a 30 second timeout in src/cache.py when opening the database connection.",
     "Set the database connection timeout in src/cache.py to 30 seconds."),
    # a past "when" only dates the event
    ("The build failed when I pushed the release tag in ci/build.yml.",
     "The build in ci/build.yml failed."),
    ("Yesterday the cache in svc/cache.py was cleared while we were deploying.",
     "The cache in svc/cache.py was cleared."),
    # an exception kept with another marker
    ("Exports in jobs/export.py are compressed apart from the audit logs.",
     "Exports in jobs/export.py are compressed, except for the audit logs."),
    # a courtesy is no condition
    ("Rebuild the index in search/index.py when needed.", "Rebuild the index in search/index.py."),
    # "if X" restated as "only if X"
    ("Restore the snapshot in ops/restore.sh if the checksum differs.",
     "Restore the snapshot in ops/restore.sh only if the checksum differs."),
])
def test_a_kept_moved_or_dated_condition_keeps_support(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert verdict, (claim, verdict)


def test_a_chronological_aside_is_told_from_a_limitation():
    def aside(text: str) -> bool:
        sent = lex.analyse(text)
        (span,) = [s for s in lex.condition_spans(sent) if s.cls == "plain"]
        return scope.chronological_aside(sent, span.start, span.end)

    assert aside("The build failed when I pushed the release tag.")
    assert aside("The import timed out while we were migrating.")
    assert not aside("Keep the build cache when switching to a release branch.")
    assert not aside("The import fails when the file is deleted.")
    assert not aside("Use TLS when deployed to production.")
    assert not aside("Retain the log while the migration is in progress.")


@pytest.mark.parametrize(("evidence", "claim", "detail"), [
    ("Use the cache in src/cache.py for reads.",
     "Use the cache in src/cache.py only for reads.", "only"),
    ("The sync job in jobs/sync.py completes without errors.",
     "The sync job in jobs/sync.py sometimes completes without errors.", "partial"),
    ("Retry uploads in net/up.py.", "Temporarily retry uploads in net/up.py.", "temporary"),
    ("Disable the legacy endpoint in api/v1.py.",
     "Permanently disable the legacy endpoint in api/v1.py.", "permanent"),
    ("Le service dans src/app.py utilise le cache local.",
     "Le service dans src/app.py utilise uniquement le cache local.", "only"),
])
def test_a_fact_is_not_a_qualified_summary(evidence, claim, detail):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", verdict
    assert detail in verdict.detail
    # and the other way round: a limited statement is not a plain fact ("permanently"
    # only opposes "temporarily" and may be dropped)
    expected = None if detail == "permanent" else "condition"
    assert check_support(evidence, [claim]).reason == expected


def test_an_invented_condition_is_unsupported():
    verdict = check_support("Keep the build cache in ci/cache.py when switching to a release "
                            "branch.", ["Keep the build cache in ci/cache.py."])
    assert not verdict and verdict.reason == "condition"
    assert check_support("When switching to a release branch, keep the build cache in "
                         "ci/cache.py.",
                         ["Switching to a release branch keeps the build cache in ci/cache.py."])


@pytest.mark.parametrize(("evidence", "claim"), [
    ("Le service dans src/app.py utilise uniquement le cache local.",
     "Le service dans src/app.py utilise le cache local."),
    ("O relatório em src/rel.py usa apenas valores líquidos.",
     "O relatório em src/rel.py usa valores líquidos."),
    ("Der Export in src/export.py läuft nur nachts.",
     "Der Export in src/export.py läuft immer nachts."),
    ("Desactivar los reintentos en net/up.py temporalmente.",
     "Desactivar los reintentos en net/up.py permanentemente."),
    ("Il backup in ops/backup.py gira a volte di notte.",
     "Il backup in ops/backup.py gira sempre di notte."),
])
def test_multilingual_qualifiers_are_kept_and_never_reversed(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "condition", verdict
    assert check_support(evidence, [evidence])


# -- mood ------------------------------------------------------------------------------------
@pytest.mark.parametrize(("evidence", "claim"), [
    ("The offline generator in gen/build.py reads deployment settings from the repository.",
     "The offline generator in gen/build.py requires deployment settings from the repository."),
    ("A stale lease in src/lease.py is a lease whose heartbeat is older than 30 seconds.",
     "A stale lease in src/lease.py must have a heartbeat older than 30 seconds."),
    ("Le générateur dans gen/build.py lit la configuration du dépôt.",
     "Le générateur dans gen/build.py exige la configuration du dépôt."),
])
def test_a_description_does_not_ground_an_obligation(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason in ("modality", "subject"), verdict


def test_instructions_and_rules_may_still_be_restated():
    assert check_support("Use Redis for the cache, not Memcached",
                         ["We use Redis for caching, not Memcached."])
    assert check_support("The cache timeout in src/cache.py must be 30 seconds.",
                         ["Set the cache timeout in src/cache.py to 30 seconds."])


# -- polarity --------------------------------------------------------------------------------
@pytest.mark.parametrize(("evidence", "claim"), [
    ("Send invoices to the billing queue in src/q.py with a signature.",
     "Send invoices to the billing queue in src/q.py without a signature."),
    ("Turn off the debug toolbar in web/settings.py for production.",
     "Turn on the debug toolbar in web/settings.py for production."),
    ("The policy in src/policy.py applies to all imports.",
     "The policy in src/policy.py applies to some imports."),
    ("Los pedidos en src/q.py se envían con autorización.",
     "Los pedidos en src/q.py se envían sin autorización."),
    ("Ne pas activer le cache dans src/cache.py.", "Activer le cache dans src/cache.py."),
    ("Não ativar o cache em src/cache.py.", "Ativar o cache em src/cache.py."),
    ("Das Caching in src/cache.py nicht aktivieren.", "Das Caching in src/cache.py aktivieren."),
    ("Non attivare la cache in src/cache.py.", "Attivare la cache in src/cache.py."),
])
def test_a_reversed_statement_is_refused(evidence, claim):
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == "polarity", verdict
    assert check_support(evidence, [evidence])


def test_negative_concord_negates_once():
    def negated(text: str, word: str) -> bool:
        sent = lex.analyse(text)
        return next(n for t, n in zip(sent.tokens, sent.negated, strict=True) if t.text == word)

    assert negated("Ne pas activer le cache.", "cache")
    assert negated("Le service ne démarre jamais le cache.", "cache")
    assert negated("C'est pas le cache.", "cache")
    assert negated("No uses nunca la caché.", "caché")
    assert negated("Não use nada do cache.", "cache")
    assert not negated("Le service démarre le cache.", "cache")
    # negation words are not content: "pas" adds no shared word to a restatement
    assert lex.analyse("Ne pas activer le cache.").stems() == {"activer", lex.stem("cache")}


# -- lexical helpers ---------------------------------------------------------------------------
def test_words_keep_their_letters_and_offsets():
    sent = lex.analyse("A regra cobre a autorização außer Protokollen.")
    assert {"autorização", "außer".casefold()} <= {t.text for t in sent.tokens}
    text = "Straße außer İstanbul"
    assert len(lex.fold(text)) == len(text)
    (span,) = lex.condition_spans(lex.analyse("Die Regel gilt außer für Protokolle."))
    assert span.cls == "neg" and "protokoll" in span.cond


def test_multilingual_qualifier_classes():
    def classes(text: str) -> set[str]:
        return {q.cls for q in scope.qualifiers(lex.analyse(text))}

    assert classes("Le service utilise seulement le cache.") == {"only"}
    assert classes("O job falha às vezes.") == {"partial"}
    assert classes("Der Job läuft immer.") == {"always"}
    assert classes("Il job gira per sempre.") == {"permanent"}
    assert classes("Desactivar temporalmente los reintentos.") == {"temporary"}
    assert not classes("Non seulement le cache mais aussi le disque.")
    assert classes("Der Job läuft nicht immer.") == {"partial"}


def test_slot_alignment_reports_the_replaced_words():
    unit = lex.analyse("Route requests to the eastern datacenter.")
    sent = lex.analyse("Route requests to the western datacenter.")
    found = slots.substitution(unit, sent, cited=slots.Vocabulary.of([sent]),
                               stated=slots.Vocabulary.of([unit]))
    assert found == ("eastern", "western")
    assert slots.polar_edit(lex.analyse("Ship it with a signature."),
                            lex.analyse("Ship it without a signature.")) is not None
    assert slots.polar_edit(lex.analyse("Never ship it unsigned."),
                            lex.analyse("Do not ship it unsigned.")) is None


# -- whole flow ---------------------------------------------------------------------------------
def _map(text: str, claim: str):
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, ["src/lease.py"])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _fold(text: str, quote: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=quote, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps(["src/lease.py"]),
                src_lane="local_only", bucket="general_dev", correction=None,
                project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


DEFINITION = ("A stale lease in src/lease.py is a lease whose heartbeat is older than "
              "30 seconds.")


@pytest.mark.parametrize(("claim", "kept", "reason"), [
    (DEFINITION, True, None),
    ("In src/lease.py a stale lease is a lease whose heartbeat is older than 30 seconds.",
     True, None),
    ("A stale lease in src/lease.py must have a heartbeat older than 30 seconds.",
     False, "support.modality"),
    ("A stale lease in src/lease.py is a lease whose token is older than 30 seconds.",
     False, "support.subject"),
    ("A stale lease in src/lease.py is a lease whose heartbeat is older than 30 seconds "
     "when the cluster is degraded.", False, "support.condition"),
])
def test_a_definition_keeps_its_meaning_through_map_fold_and_verification(claim, kept, reason):
    candidate, reasons = _map(DEFINITION, claim)
    assert (candidate is not None) is kept, reasons
    if not kept:
        assert reason in reasons, reasons
    rows = [{"claim": DEFINITION, "quote": DEFINITION}]
    assert bool(fold_text_support("ADD_DECISION", claim, rows)) is kept
    # A proposed Fold text must also keep the claim's word order (fold_semantics), so only
    # the verbatim definition is a valid proposal; every altered text is refused.
    assert _fold(claim, DEFINITION) is (claim == DEFINITION)
    assert verbatim_assertion(claim, [Evidence(DEFINITION)]) is (claim == DEFINITION)


def test_alignment_cost_stays_bounded_on_long_sentences():
    words = " ".join(f"item{i} value{i}" for i in range(120))
    evidence = f"The loader in src/load.py reads {words} from the western bucket."
    claim = f"The loader in src/load.py reads {words} from the eastern bucket."
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(claim, [evidence]).reason == "subject"
        assert check_support(evidence, [evidence])
    assert time.perf_counter() - start < 5.0
