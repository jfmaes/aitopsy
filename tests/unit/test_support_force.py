"""Choices, strength, quantifiers and position survive Map, Fold and verification.

A statement may keep every content word of its evidence and still change what it asks or
reports: "or" for "and", "must" for "should", "all" for "most" or "one", "last" for
"first". Each pair below is an unseen synthetic variation of ordinary technical guidance
(no fixture vocabulary is special): the changed meaning is refused by the shared support
check (Map, proposed Fold texts) and never folded as a duplicate, while harmless
restatements (a sibling fact left out, a correlative dropped, members reordered, "one"
as "a") keep their support. Synthetic data only; nothing reads a real home or service.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_pipeline_validators import PACK, _cand, _disposition, _view
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_semantics import (
    Relation,
    force,
    merge_conflicts,
    relation,
    signature,
    text_preserves,
)
from aitopsy.pipeline.validators import validate_submission
from aitopsy.policy import support_force as sf
from aitopsy.policy import support_lex as lex
from aitopsy.policy.support import Evidence, check_support, fold_text_support

ANCHOR = "src/cache.py"

# (evidence, statement, reason) -- the statement changes the evidence's choice, strength,
# quantifier or position, and nothing else, so the force reading decides the reason.
SHIFTED = [
    # choices
    ("Deploy the hotfix in src/cache.py to staging or production after review.",
     "Deploy the hotfix in src/cache.py to staging and production after review.",
     "condition"),
    ("The exporter in src/cache.py writes CSV and Parquet files for each tenant.",
     "The exporter in src/cache.py writes CSV or Parquet files for each tenant.",
     "condition"),
    ("Archive the src/cache.py logs only when disk usage and queue depth exceed the limit.",
     "Archive the src/cache.py logs only when disk usage or queue depth exceed the limit.",
     "condition"),
    ("Use both gzip and zstd for the src/cache.py snapshots.",
     "Use either gzip or zstd for the src/cache.py snapshots.", "condition"),
    ("Do not cache tokens or cookies in src/cache.py.",
     "Do not cache tokens and cookies in src/cache.py.", "condition"),
    ("The exporter in src/cache.py writes CSV, JSON and Parquet files for each tenant.",
     "The exporter in src/cache.py writes CSV or JSON files for each tenant.", "condition"),
    # obligation and permission
    ("Reviewers should sign the release notes in src/cache.py before tagging.",
     "Reviewers must sign the release notes in src/cache.py before tagging.", "modality"),
    ("Reviewers must sign the release notes in src/cache.py before tagging.",
     "Reviewers should sign the release notes in src/cache.py before tagging.", "modality"),
    ("Contributors can skip the slow suite in src/cache.py on draft branches.",
     "Contributors should skip the slow suite in src/cache.py on draft branches.",
     "modality"),
    # quantifiers
    ("The scheduler in src/cache.py retries most failed uploads overnight.",
     "The scheduler in src/cache.py retries all failed uploads overnight.", "condition"),
    ("Keep one backup copy of src/cache.py per region.",
     "Keep all backup copies of src/cache.py per region.", "condition"),
    ("Several workers in src/cache.py share the cache directory.",
     "Each worker in src/cache.py shares the cache directory.", "condition"),
    ("A reviewer in src/cache.py can approve any pending change.",
     "A reviewer in src/cache.py can approve all pending changes.", "condition"),
    ("Retain 2 receipts per order in src/cache.py.",
     "Retain all receipts per order in src/cache.py.", "condition"),
    ("One of the four checks in src/cache.py passed.",
     "Most checks in src/cache.py passed.", "condition"),
    # position, where the evidence also uses the new word about something else
    ("Run the first migration in src/cache.py before the final smoke test.",
     "Run the final migration in src/cache.py before the final smoke test.", "direction"),
    ("Load the last snapshot in src/cache.py after the first restart.",
     "Load the first snapshot in src/cache.py after the first restart.", "direction"),
    # other languages, read with their own words
    ("O exportador em src/cache.py gera ficheiros CSV e JSON.",
     "O exportador em src/cache.py gera ficheiros CSV ou JSON.", "condition"),
    ("Le module src/cache.py exporte les rapports et les journaux.",
     "Le module src/cache.py exporte les rapports ou les journaux.", "condition"),
    ("Il file src/cache.py accetta XML o JSON.",
     "Il file src/cache.py accetta XML e JSON.", "condition"),
    ("Il modulo src/cache.py esporta i report o i log.",
     "Il modulo src/cache.py esporta i report e i log.", "condition"),
    ("El conversor en src/cache.py permite lectura y escritura.",
     "El conversor en src/cache.py permite lectura o escritura.", "condition"),
    # The in-place substitution check already reads "oder" (a content word) for "und".
    ("Die Datei src/cache.py schreibt CSV und JSON.",
     "Die Datei src/cache.py schreibt CSV oder JSON.", "subject"),
]

# (evidence, statement, reason) -- an alternative, gate or limitation left out or added.
OMITTED = [
    ("Back up src/cache.py to the primary or secondary bucket every night.",
     "Back up src/cache.py to the primary bucket every night.", "condition"),
    ("Store the src/cache.py exports in S3 or GCS for the archive.",
     "Store the src/cache.py exports in S3 for the archive.", "condition"),
    ("Promote the src/cache.py build only if lint and tests pass.",
     "Promote the src/cache.py build only if tests pass.", "condition"),
    ("Accept only CSV and TSV uploads in src/cache.py.",
     "Accept only CSV uploads in src/cache.py.", "condition"),
    ("Most dashboards in src/cache.py refresh hourly.",
     "Dashboards in src/cache.py refresh hourly.", "condition"),
    ("The bridge in src/cache.py is enabled for some customer workspaces.",
     "The bridge in src/cache.py is enabled for customer workspaces.", "condition"),
    ("Keep one backup copy of src/cache.py per region.",
     "Keep backup copies of src/cache.py per region.", "condition"),
    ("The cleanup job in src/cache.py removes stale locks.",
     "The cleanup job in src/cache.py removes most stale locks.", "condition"),
    ("The importer in src/cache.py may skip empty rows.",
     "The importer in src/cache.py skips empty rows.", "modality"),
    ("Operators may skip catalog validation in src/cache.py before publishing.",
     "Skip catalog validation in src/cache.py before publishing.", "modality"),
    ("You can delete interim files from src/cache.py after the invoice is generated.",
     "Delete interim files from src/cache.py after the invoice is generated.", "modality"),
    ("You may enable extra telemetry in src/cache.py if the owner agrees.",
     "If the owner agrees, enable extra telemetry in src/cache.py.", "modality"),
    ("It is optional to retry the ledger update in src/cache.py during import.",
     "Retry the ledger update in src/cache.py during import.", "modality"),
    ("The exporter in src/cache.py must sign every archive.",
     "The exporter in src/cache.py signs every archive.", "modality"),
    ("Rotate the src/cache.py keys every month.",
     "You may rotate the src/cache.py keys every month.", "modality"),
]

# (evidence, statement) -- unrelated information is not borrowed from another sentence.
BORROWED = [
    ("Windows agents for src/cache.py are slow. Run the smoke tests for src/cache.py on "
     "Linux.", "Run the smoke tests for src/cache.py on Linux or Windows."),
    ("Staging must use the warm cache. Production may skip the warm cache in src/cache.py.",
     "Production must skip the warm cache in src/cache.py."),
    ("Most reports in src/cache.py are small. The exporter in src/cache.py compresses all "
     "reports.", "The exporter in src/cache.py compresses most reports."),
    ("Run lint for src/cache.py. Ship src/cache.py only if the tests pass.",
     "Ship src/cache.py only if lint and the tests pass."),
]

# (evidence, statement) -- harmless restatements keep their support.
KEPT = [
    ("The bridge in src/cache.py accepts legacy reports and saves the originals.",
     "The bridge in src/cache.py saves the originals."),
    ("Use src/cache.py for this release and let operators choose XML or JSON.",
     "Use src/cache.py for this release."),
    ("Use either CSV or JSON for the daily export in src/cache.py.",
     "Use CSV or JSON for the daily export in src/cache.py."),
    ("Both the regional and local validators in src/cache.py log verification errors.",
     "The local validators in src/cache.py log verification errors."),
    ("Run the smoke tests for src/cache.py on Linux or Windows before release.",
     "Run the smoke tests for src/cache.py on Windows or Linux before release."),
    ("Never deploy src/cache.py on Fridays or holidays.", "Never deploy src/cache.py on Fridays."),
    ("Do not run lint and tests for src/cache.py on release branches.",
     "Do not run lint for src/cache.py on release branches."),
    ("Before release, run the checks in src/cache.py on Linux, macOS or Windows.",
     "Before release, run the checks in src/cache.py on Linux, macOS, or Windows."),
    ("The operator should check the logging settings in src/cache.py before deployment.",
     "Check the logging settings in src/cache.py before deployment."),
    ("Keep one backup copy of src/cache.py per region.",
     "Keep a backup copy of src/cache.py per region."),
    ("Keep one backup copy of src/cache.py per region.",
     "Keep 1 backup copy of src/cache.py per region."),
    ("Keep at most three source files in src/cache.py for each report.",
     "Keep at most three source files in src/cache.py for every report."),
    ("Most jobs in src/cache.py finish within 5 minutes.",
     "In src/cache.py most jobs finish within 5 minutes."),
    ("Three of the four checks in src/cache.py passed.", "Most checks in src/cache.py passed."),
    ("In src/cache.py the parser checks passed, but the exporter checks failed.",
     "In src/cache.py some checks passed and some failed."),
    ("The compatibility flag in src/cache.py is optional for the legacy importer.",
     "For the legacy importer, the compatibility flag in src/cache.py is optional."),
    ("Use Python 3.13 or newer for src/cache.py.", "Use Python 3.13 or later for src/cache.py."),
    ("Restart the worker in src/cache.py if necessary.", "Restart the worker in src/cache.py."),
    ("Run the tests in src/cache.py first, then the linters.",
     "In src/cache.py, run the tests first, then the linters."),
    ("Le service dans src/cache.py accepte les formats CSV ou XML.",
     "Dans src/cache.py, le service accepte les formats CSV ou XML."),
    ("Run the parser tests for src/cache.py and deploy the exporter.",
     "Run the parser tests for src/cache.py."),
    ("The exporter in src/cache.py writes CSV, JSON and Parquet files for each tenant.",
     "The exporter in src/cache.py writes CSV and JSON files for each tenant."),
    ("We had to restart the worker in src/cache.py after the upgrade.",
     "We restarted the worker in src/cache.py after the upgrade."),
]


def _map(text: str, claim: str):
    view = _view([("human_typed", text)])
    disp = _disposition(view, [_cand("knowledge_doc", claim, text, [ANCHOR])])
    result = validate_submission({"schema": "map.v1", "pack_id": PACK, "dispositions": [disp]},
                                 [view], pack_id=PACK)
    kept = result.decisions[view.unit_id].candidates
    return (kept[0] if kept else None), {v.get("reason") for v in result.violations}


def _proposed(text: str, quote: str) -> bool:
    ref = "fixture:0-0#0-10@12345678"
    cand = dict(kind="knowledge_doc", claim=quote, quote=quote, span_ref=ref,
                candidate_id="k", anchors_json=json.dumps([ANCHOR]), src_lane="local_only",
                bucket="general_dev", correction=None, project_key="alpha")
    ops = [dict(kind="ADD_DECISION", candidate_ids=["k"], text=text, span_refs=[ref])]
    return bool(valid_proposal(ops, [cand], [], []))


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


# -- support, Map and proposed Fold --------------------------------------------------------
@pytest.mark.parametrize(("evidence", "claim", "reason"), SHIFTED + OMITTED)
def test_a_changed_choice_strength_quantifier_or_position_is_refused(evidence, claim, reason):
    assert check_support(evidence, [evidence]), evidence  # the evidence supports itself
    verdict = check_support(claim, [evidence])
    assert not verdict and verdict.reason == reason, verdict
    kept, reasons = _map(evidence, claim)
    assert kept is None and f"support.{reason}" in reasons, reasons
    faithful, _ = _map(evidence, evidence)
    assert faithful is not None and faithful.claim == evidence
    rows = [{"claim": evidence, "quote": evidence}]
    assert not fold_text_support("ADD_DECISION", claim, rows)
    assert not _proposed(claim, evidence) and _proposed(evidence, evidence)


@pytest.mark.parametrize(("evidence", "claim"), BORROWED)
def test_unrelated_information_is_not_borrowed_from_another_sentence(evidence, claim):
    assert not check_support(claim, [evidence]), claim
    assert _map(evidence, claim)[0] is None


@pytest.mark.parametrize(("evidence", "claim"), KEPT)
def test_harmless_restatements_keep_their_support(evidence, claim):
    assert check_support(claim, [evidence]), check_support(claim, [evidence]).describe()
    kept, reasons = _map(evidence, claim)
    assert kept is not None, reasons
    assert fold_text_support("ADD_DECISION", claim, [{"claim": evidence, "quote": evidence}])


def test_a_clipped_quote_cannot_shed_an_alternative():
    turn = "Before release, run the smoke tests for src/cache.py on Linux or Windows."
    quote = "run the smoke tests for src/cache.py on Linux"
    item = Evidence(quote, context=turn, offset=turn.index(quote))
    claim = "Run the smoke tests for src/cache.py on Linux."
    assert check_support(claim, [item]).reason == "condition"
    whole = Evidence(turn[16:], context=turn, offset=16)
    assert check_support("Run the smoke tests for src/cache.py on Linux or Windows.", [whole])


def test_the_force_check_runs_last_and_keeps_known_reasons():
    # Existing readings still name the defect they always named.
    evidence = "The linter in src/cache.py flags some unused imports."
    assert check_support("The linter in src/cache.py flags all unused imports.",
                         [evidence]).reason == "polarity"
    assert check_support("The audit flag in src/cache.py is mandatory for release builds.",
                         ["The audit flag in src/cache.py is recommended for release builds."]
                         ).reason == "modality"
    assert check_support("Keep backups of src/cache.py on two nodes.",
                         ["Keep backups of src/cache.py on three nodes."]).reason == "literal"


# -- deterministic Fold --------------------------------------------------------------------
UPDATED = [  # the same rule with another strength, choice or frequency
    ("Run the smoke tests for src/cache.py on Linux or Windows before release.",
     "Run the smoke tests for src/cache.py on Linux and Windows before release."),
    ("Reviewers should sign the release notes in src/cache.py before tagging.",
     "Reviewers must sign the release notes in src/cache.py before tagging."),
    ("Operators may rotate the src/cache.py keys during the maintenance window.",
     "Operators must rotate the src/cache.py keys during the maintenance window."),
    ("Contributors can skip the slow suite in src/cache.py on draft branches.",
     "Contributors must skip the slow suite in src/cache.py on draft branches."),
    ("The cache in src/cache.py usually expires after the nightly import.",
     "The cache in src/cache.py always expires after the nightly import."),
    ("Run the nightly export in src/cache.py only if billing and inventory are ready.",
     "Run the nightly export in src/cache.py only if billing or inventory are ready."),
]
SEPARATE = [  # another position, or an alternative or limitation only one of them holds
    ("The first worker in src/cache.py always starts before the last health probe.",
     "The last worker in src/cache.py always starts before the last health probe."),
    ("Before every release, run the smoke tests for src/cache.py on Linux or Windows.",
     "Before every release, run the smoke tests for src/cache.py on Linux."),
    ("Rotate the src/cache.py audit files only on the primary node every night.",
     "Rotate the src/cache.py audit files on the primary node every night."),
]
SAME = [
    ("Use either CSV or JSON for the daily export in src/cache.py.",
     "Use CSV or JSON for the daily export in src/cache.py."),
    ("Use both gzip and zstd for the src/cache.py snapshots.",
     "Use gzip and zstd for the src/cache.py snapshots."),
    ("Both the regional and local validators in src/cache.py log verification errors.",
     "The regional and local validators in src/cache.py log verification errors."),
    ("Most jobs in src/cache.py finish within 5 minutes.",
     "In src/cache.py most jobs finish within 5 minutes."),
    ("Keep at most 3 replicas of src/cache.py running in the cluster.",
     "Keep <= 3 replicas of src/cache.py running in the cluster."),
    ("Run ruff check before commit.", "Always run ruff check before committing."),
]


@pytest.mark.parametrize(("old", "new"), UPDATED)
def test_a_changed_strength_choice_or_frequency_is_an_update(old, new):
    assert _both(old, new) == (Relation.UPDATE, Relation.UPDATE)
    assert force(signature(old), signature(new))
    assert merge_conflicts([old, new])
    assert not text_preserves(new, [old], [old]) and text_preserves(old, [old], [old])


@pytest.mark.parametrize(("old", "new"), SEPARATE)
def test_another_position_or_a_dropped_alternative_stays_distinct(old, new):
    assert _both(old, new) == (Relation.DISTINCT, Relation.DISTINCT)
    assert not text_preserves(new, [old], [old])


@pytest.mark.parametrize(("old", "new"), SAME)
def test_harmless_rewordings_stay_the_same_fact(old, new):
    assert _both(old, new) == (Relation.SAME, Relation.SAME)
    assert not force(signature(old), signature(new))


PROJECT = "proj-force-12345678"


@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 48, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str) -> None:
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,'r1',?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only','general_dev')",
        (f"k{idx:05d}", conv, claim, claim, ref, json.dumps([ANCHOR]), PROJECT,
         f"2026-03-01T00:00:{idx:02d}Z"),
    )


def _active(db: sqlite3.Connection) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE'"))


@pytest.mark.parametrize("propose", [None, lambda _request: None])
@pytest.mark.parametrize(("old", "new"), UPDATED[:3])
def test_the_later_strength_or_choice_becomes_current(seeded, propose, old, new):
    db, convs = seeded
    _add(db, 0, convs[0], old)
    _add(db, 1, convs[1], new)
    db.commit()
    assert fold_run(db, "r1", propose=propose)["ops"] == {"ADD_DECISION": 1, "SUPERSEDE": 1}
    assert _active(db) == [new]


@pytest.mark.parametrize(("old", "new"), SEPARATE)
def test_another_position_or_a_narrower_choice_is_kept_beside_the_first(seeded, old, new):
    db, convs = seeded
    _add(db, 0, convs[0], old)
    _add(db, 1, convs[1], new)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 2}
    assert _active(db) == sorted([old, new])


def test_a_harmless_rewording_still_folds_into_the_decision(seeded):
    db, convs = seeded
    old, new = SAME[0]
    _add(db, 0, convs[0], old)
    _add(db, 1, convs[1], new)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1}
    assert _active(db) == [old]


# -- the reader ----------------------------------------------------------------------------
def _groups(text: str) -> list[tuple[str, tuple[str, ...], bool]]:
    return [(g.cls, g.words, g.bound) for g in sf.groups(lex.analyse(text))]


def _marks(text: str) -> list[tuple[str, str, str]]:
    return [(m.family, m.cls, m.word) for m in sf.marks(lex.analyse(text))]


def test_coordinations_are_read_with_their_members_and_class():
    assert _groups("Run the checks on Linux, macOS, or Windows.") == [
        ("or", ("Linux", "macOS", "Windows"), False)]
    assert _groups("Use both gzip and zstd for snapshots.") == [("and", ("gzip", "zstd"), False)]
    assert _groups("Never deploy on Fridays or holidays.") == [
        ("nor", ("Fridays", "holidays"), False)]
    assert _groups("Ship it only if lint and tests pass.") == [("and", ("lint", "tests"), True)]
    assert _groups("Use CSV and/or JSON for exports.") == [("or", ("CSV", "JSON"), False)]
    # The Portuguese article is no "or"; the Italian "or" between names is.
    assert _groups("O conversor aceita o ficheiro XML.") == []
    assert _groups("Il file accetta XML o JSON.") == [("or", ("XML", "JSON"), False)]
    # A bound of a value is compared with the value, not as a choice.
    assert _groups("Use Python 3.13 or newer for builds.") == []
    # German "noch" ("still") is no "nor" and never changes the class of a real list.
    assert _groups("Der Dienst braucht noch Tests und Dokumentation.") == [
        ("and", ("Tests", "Dokumentation"), False)]


def test_at_most_and_superlatives_are_not_the_majority_quantifier():
    assert ("quantifier", "most", "most") not in _marks("Keep at most three files per report.")
    assert _marks("Restore the most recent backup.") == []
    assert _marks("The job most of the time finishes early.") == []  # a qualifier
    assert ("quantifier", "most", "most") in _marks("The job exports most regional workspaces.")
    assert ("quantifier", "most", "meisten") in _marks("Der Dienst prüft die meisten Berichte.")


def test_modals_quantifiers_and_positions_are_classed():
    assert [m[:2] for m in _marks("Operators have to rotate the keys.")] == [("modal", "must")]
    assert _marks("We had to rotate the keys.") == []  # a past necessity, not a rule
    assert [m[:2] for m in _marks("Le service doit valider les formats.")] == [("modal", "must")]
    assert [m[:2] for m in _marks("El servicio debería validar los formatos.")] == [
        ("modal", "should")]
    assert [m[:2] for m in _marks("The flag is optional for importers.")] == [("modal", "may")]
    assert [m[:2] for m in _marks("Restart the worker if necessary.")] == []  # a courtesy
    assert [m[:2] for m in _marks("Retain one receipt from each order.")] == [
        ("quantifier", "one"), ("quantifier", "all")]
    assert [m[:2] for m in _marks("Run the first stage, then the last check.")] == [
        ("position", "first"), ("position", "last")]
    assert [m[:2] for m in _marks("At first the job failed.")] == []


def test_a_count_names_only_the_part_it_is():
    evidence = "Four of the four checks in src/cache.py passed."
    assert check_support("All checks in src/cache.py passed.", [evidence])
    assert not check_support("All checks in src/cache.py passed.",
                             ["Three of the four checks in src/cache.py passed."])
    assert check_support("Some checks in src/cache.py passed.",
                         ["Two of the four checks in src/cache.py passed."])


def test_statement_shifts_are_symmetric_and_report_their_words():
    a = "Reviewers should sign the release notes in src/cache.py before tagging."
    b = a.replace("should", "must")
    assert sf.statement_shifts(a, b) == sf.statement_shifts(b, a)
    assert {s.words for s in sf.statement_shifts(a, b)} == {("must", "should"), ("should", "must")}
    assert sf.statement_shifts(a, a) == ()


def test_the_force_reading_stays_bounded_on_long_sentences():
    items = ", ".join(f"item{i}" for i in range(150))
    evidence = f"The loader in src/cache.py must read {items} or the archive for most imports."
    claim = evidence.replace("must", "should")
    start = time.perf_counter()
    for _ in range(3):
        assert check_support(claim, [evidence]).reason == "modality"
        assert check_support(evidence, [evidence])
        assert relation(signature(evidence), signature(claim)) is Relation.UPDATE
    assert time.perf_counter() - start < 5.0
