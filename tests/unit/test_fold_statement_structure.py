"""Later, incompatible statements about one subject become current (synthetic data only).

Two statements may share every word and value yet say different things: swapped source
and target, assignment values exchanged between roles, negation moved from one scope to
another, a reversed precedence, a changed rate unit or comparison qualifier, a changed
certainty. Those pairs are ``UPDATE`` (the latest becomes current) on every Fold path:
deterministic, accelerated prefix, full and partial model proposals, legacy multi-bullet
records. True paraphrases stay ``SAME``; parallel instructions about different settings,
roles, names, paths, cases or scripts stay ``DISTINCT``; plain English statements are
reduced exactly as before; an assistant still never overrides a typed instruction and an
older statement imported late never replaces a newer one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_semantics import (
    Relation,
    merge_conflicts,
    relation,
    restructured,
    signature,
    text_preserves,
)

PROJECT = "proj-demo-12345678"

# Pairs of statements, each verbatim and true in its own turn, about one subject.
CHANGED = [
    ("Use src/cache.py to convert the guide from Markdown to HTML before publishing.",
     "Use src/cache.py to convert the guide from HTML to Markdown before publishing."),
    ("Copy the nightly dump in src/cache.py from staging to the archive bucket.",
     "Copy the nightly dump in src/cache.py from the archive bucket to staging."),
    ("In src/cache.py read a.csv as input and write b.csv as output for imports.",
     "In src/cache.py read b.csv as input and write a.csv as output for imports."),
    ("In src/cache.py set format=json for export and format=csv for import.",
     "In src/cache.py set format=csv for export and format=json for import."),
    ("Set level=debug for workers and level=warn for the scheduler in src/cache.py.",
     "Set level=warn for workers and level=debug for the scheduler in src/cache.py."),
    ("In src/cache.py enable tracing for reads but disable tracing for writes.",
     "In src/cache.py disable tracing for reads but enable tracing for writes."),
    ("In src/cache.py cache the reports but not the invoices for this tenant.",
     "In src/cache.py cache the invoices but not the reports for this tenant."),
    ("Assign the reviewer role to alice and the owner role to bob in src/cache.py.",
     "Assign the reviewer role to bob and the owner role to alice in src/cache.py."),
    ("Prefer tabs over spaces when src/cache.py formats generated modules.",
     "Prefer spaces over tabs when src/cache.py formats generated modules."),
    ("In src/cache.py run the schema checks, then rebuild the search index.",
     "In src/cache.py rebuild the search index, then run the schema checks."),
    ("Throttle src/cache.py exports to 40 batches per hour for the tenant.",
     "Throttle src/cache.py exports to 40 batches per minute for the tenant."),
    ("Rotate the src/cache.py audit files every day for the archive.",
     "Rotate the src/cache.py audit files every week for the archive."),
    ("Limit src/cache.py uploads to 40 files/hour for the shared tenant.",
     "Limit src/cache.py uploads to 40 files/minute for the shared tenant."),
    ("Build src/cache.py with Node 20 or later for the release images.",
     "Build src/cache.py with Node 20 or earlier for the release images."),
    ("Keep at least 3 replicas of src/cache.py running in the cluster.",
     "Keep at most 3 replicas of src/cache.py running in the cluster."),
    ("The cache stall in src/cache.py comes from the lock ordering in the loader.",
     "The cache stall in src/cache.py probably comes from the lock ordering in the loader."),
    ("We could shard the queue in src/cache.py for the customer imports.",
     "We shard the queue in src/cache.py for the customer imports."),
    ("Should we shard the queue in src/cache.py for the customer imports?",
     "We should shard the queue in src/cache.py for the customer imports."),
]
PARAPHRASES = [
    ("Copy the nightly dump in src/cache.py from staging to the archive bucket.",
     "Copy the nightly dump in src/cache.py to the archive bucket from staging."),
    ("In src/cache.py read a.csv as input and write b.csv as output for imports.",
     "In src/cache.py write b.csv as output and read a.csv as input for imports."),
    ("In src/cache.py enable tracing for reads but disable tracing for writes.",
     "In src/cache.py disable tracing for writes but enable tracing for reads."),
    ("Deploy the api to staging and the worker to production with src/cache.py.",
     "Deploy the worker to production and the api to staging with src/cache.py."),
    ("Run lint and tests for src/cache.py before merging the branch.",
     "Run tests and lint for src/cache.py before merging the branch."),
    ("Do not run lint and tests for src/cache.py on release branches.",
     "Do not run tests and lint for src/cache.py on release branches."),
    ("Never run migrations in CI for src/cache.py during the freeze.",
     "In CI, never run migrations for src/cache.py during the freeze."),
    ("Run the tests with pytest in CI for src/cache.py nightly.",
     "Run the tests in CI with pytest for src/cache.py nightly."),
    ("Throttle src/cache.py exports to 40 batches per hour for the tenant.",
     "Throttle src/cache.py exports to 40 batches every hour for the tenant."),
    ("Keep at most 3 replicas of src/cache.py running in the cluster.",
     "Keep <= 3 replicas of src/cache.py running in the cluster."),
    ("Build src/cache.py with Node 20 or later for the release images.",
     "Build src/cache.py with Node 20+ for the release images."),
    ("Run ruff check before commit.", "Always run ruff check before committing."),
    ("Do the schema migrations before the release in src/cache.py.",
     "Always do the schema migrations before the release in src/cache.py."),
]
DISTINCT = [
    ("Set the reader timeout in src/cache.py to 30 seconds for imports.",
     "Set the writer timeout in src/cache.py to 30 seconds for imports."),
    ("In src/cache.py set input_format=json for the customer import step.",
     "In src/cache.py set output_format=json for the customer import step."),
    ("Set mode=fast for local reporting in src/cache.py today.",
     "Set mode=safe for deployment in src/cache.py today."),
    ("Cache the imported records in src/Cache.py until the next session starts.",
     "Cache the imported records in src/cache.py until the next session starts."),
    ("Import the catalog keys from src/cache.py under prefix BatchId for bulk loads.",
     "Import the catalog keys from src/cache.py under prefix batchId for bulk loads."),
    ("Keep the 請求書 columns in src/cache.py after verifying the daily import totals.",
     "Keep the 注文確認 columns in src/cache.py after verifying the daily import totals."),
    ("Validate the cafe field in src/cache.py before exporting the daily order details.",
     "Validate the café field in src/cache.py before exporting the daily order details."),
    # The same word in Cyrillic, and with a Latin look-alike first letter.
    ("Use the \u041a\u0432\u043e\u0442\u0430 parser in src/cache.py for the regional reports.",
     "Use the K\u0432\u043e\u0442\u0430 parser in src/cache.py for the regional reports."),
    ("Keep the default timeout in src/cache.py at 30 seconds for the staging environment.",
     "Keep the default timeout in src/cache.py at 45 seconds for the production environment."),
]


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


@pytest.mark.parametrize(("old", "new"), CHANGED)
def test_incompatible_restatements_are_updates(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.UPDATE, Relation.UPDATE)


@pytest.mark.parametrize(("old", "new"), PARAPHRASES)
def test_true_paraphrases_stay_the_same_fact(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.SAME, Relation.SAME)


@pytest.mark.parametrize(("old", "new"), DISTINCT)
def test_parallel_settings_names_cases_and_scripts_stay_distinct(old: str, new: str) -> None:
    assert _both(old, new) == (Relation.DISTINCT, Relation.DISTINCT)


def test_values_bind_qualifiers_rates_and_assigned_words() -> None:
    assert signature("Keep at most 18 workers in src/cache.py.").values == ("<=18",)
    assert signature("Keep ≤ 18 workers in src/cache.py.").values == ("<=18",)
    assert signature("Use Python 3.13 or newer in src/cache.py.").values == (">=3.13",)
    assert signature("Use Python 3.13+ in src/cache.py.").values == (">=3.13",)
    assert signature("Run src/cache.py with v3.9 or older.").values == ("<=3.9",)
    assert signature("Limit src/cache.py to 100 requests per minute.").values == ("100", "/min")
    assert signature("Limit src/cache.py to 40 calls/hour.").values == ("40", "/h")
    assigned = signature("In src/cache.py set format=json for export.")
    assert assigned.values == ("=json",) and "format" in assigned.frame
    assert "json" not in assigned.frame  # the value, not the subject
    # Booleans, number words and directions keep their own reading.
    assert signature("Set cache_enabled = true in src/cache.py.").values == ("true",)
    # A rate needs a time unit: "per user" names a different subject.
    assert signature("Allow 5 retries per user in src/cache.py.").values == ("5",)


@pytest.mark.parametrize("delimiter", ['"', "'", "`", "“”"])
def test_literal_options_keep_case_but_named_columns_are_subjects(delimiter: str) -> None:
    def quoted(value: str) -> str:
        return delimiter[0] + value + delimiter[-1]

    mode = f"Set the export mode to {quoted('Compact')} in src/orders.py."
    for next_mode in ("compact", "extended"):
        assert _both(mode, mode.replace("Compact", next_mode)) == (Relation.UPDATE,) * 2
    field = f"Keep the {quoted('postal_code')} field in src/orders.py."
    assert _both(field, field.replace("postal_code", "street_name")) == (Relation.DISTINCT,) * 2
    path = f"Validate {quoted('cfg/first.toml')} via src/orders.py before the next release."
    assert _both(path, path.replace("first", "second")) == (Relation.DISTINCT,) * 2


def test_assigned_values_can_differ_only_in_case() -> None:
    a = "Use dataset=Test for the finance export in src/orders.py."
    assert _both(a, a.replace("=Test", "=test")) == (Relation.UPDATE,) * 2
    b = "Use the customer's defaults for the export after the manager's approval."
    assert _both(b, b.replace("defaults", "templates")) == (Relation.DISTINCT,) * 2


def test_unicode_words_are_kept_and_compared_exactly() -> None:
    a = signature("Keep the 請求書 columns in src/cache.py after the daily import.")
    b = signature("Keep the 注文確認 columns in src/cache.py after the daily import.")
    assert "請求書" in a.frame and "注文確認" in b.frame
    composed = "Validate the café field in src/cache.py before export."
    assert relation(signature(composed),
                    signature(unicodedata.normalize("NFD", composed))) is Relation.SAME
    assert "café" in signature(composed).frame
    assert "données" in signature("Exporter les données depuis src/cache.py.").frame
    # Non-ASCII identifiers and paths keep their exact case and spelling.
    assert "src/Café.py" in signature("Load src/Café.py before the export.").frame
    assert _both("Load src/Café.py before the export.", "Load src/café.py before the export.") == (
        Relation.DISTINCT, Relation.DISTINCT)
    assert {"größe_max", "ΔT"} <= signature("Set größe_max and ΔT in src/cache.py.").frame
    # A number between words written without spaces is a value of its own.
    old, new = "タイムアウトを30秒に設定 src/cache.py", "タイムアウトを60秒に設定 src/cache.py"
    assert signature(old).values == ("30",)
    assert _both(old, new) == (Relation.UPDATE, Relation.UPDATE)


TIMEOUT = ("Set database connection pool timeout inside src/cache.py to {} seconds before "
           "retrying failed requests during automated staging deployments under load.")
ENGLISH = [
    TIMEOUT.format(30), TIMEOUT.format(60), TIMEOUT.format(-30),
    *(f"Check subsystem{u} with src/p{u}.py before publishing package{u} after integration "
      f"job{u} completes." for u in ("a1b2c3", "d4e5f6")),
    *(f"Validate the field_{u} column in src/catalog.py before saving the daily order export."
      for u in ("a1b2c3", "d4e5f6")),
    "Run ruff check before commit.",
    "Always run ruff check before committing.",
    "In src/cache.py use 30 seconds for reads and 60 seconds for writes.",
    "All cache tests in src/cache.py passed.",
    "All cache tests in src/cache.py failed.",
    "Import keys under prefix BatchId in src/cache.py.",
    "Set pool timeout in src/cache.py to 30 seconds.",
    "Set retry limit in src/cache.py to 5 attempts.",
    "Set cache size in src/cache.py to 256 MB.",
    "Rotate event journals in src/buffer.py after successful export.",
    "Publish the changelog using docs/template.md for each release.",
    "Keep module m7x in src/m7x.py behind feature flag f7x always.",
    "The cache rebuild in src/cache.py is flaky during concurrent initialization.",
    "The cache rebuild in src/cache.py was fixed by sorting rows before initialization.",
    "Never enable the local cache in src/cache.py before loading the first module.",
    "Cache the imported records in src/Cache.py until the next session starts.",
    "Use the --dry-run flag for src/cache.py when previewing a migration.",
    "The src/cache.py parser accepts version v3.9 until the new release.",
    'Use mode "preserve" for existing files in src/cache.py on export.',
    "Start src/cache.py at 09:30 and finish the nightly cache job at 11:15.",
    "Set the discount cap in src/cache.py to 25% for early orders.",
    "The service in src/cache.py retries three times before returning an error.",
    "Keep the queue length in src/cache.py below the limit during cold startup.",
    "Use the limit check total <= 200 in src/cache.py for this batch.",
    "For imported records src/cache.py requires cache_enabled = true in the import profile.",
    "Translate the meeting notes in src/cache.py from Spanish to Dutch before publishing.",
    "Store the audit report in src/ledger.py after the invoice validation has finished.",
    "We did not merge changes to src/cache.py before the feature freeze.",
    "Call cache_reset() from src/cache.py after the import operation finishes.",
    "Remember to enable retries in src/cache.py before the staging deployment.",
]


def test_plain_english_statements_reduce_exactly_as_before() -> None:
    """Pinned digest of every field the previous release computed for these statements."""
    rows = []
    for text in ENGLISH:
        s = signature(text)
        rows.append([s.norm, list(s.values), sorted(s.frame), sorted(s.anchors), s.polarity,
                     [list(b) for b in s.bindings], list(s.order)])
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    assert digest == "166725706cb1e55783ef49296ba916444646573bc9d746152173637c7623dd07"


def test_structure_is_read_only_for_otherwise_identical_statements() -> None:
    a, b = signature(CHANGED[0][0]), signature(CHANGED[0][1])
    assert restructured(a, b) and restructured(b, a)
    assert not restructured(a, a)
    # A changed literal is decided by the values alone (no structural reading needed).
    assert relation(signature(TIMEOUT.format(30)), signature(TIMEOUT.format(60))) is (
        Relation.UPDATE)


def test_model_text_cannot_swap_roles_drop_qualifiers_or_certainty() -> None:
    for claim, wrong in [
        CHANGED[0], CHANGED[3], CHANGED[5],
        ("Use Python 3.13 or newer with src/cache.py for local reporting.",
         "Use Python 3.13 with src/cache.py for local reporting."),
        ("Limit src/cache.py to 100 requests per minute in the normal profile.",
         "Limit src/cache.py to 100 requests in the normal profile."),
        ("In src/cache.py set format=json for the customer export.",
         "In src/cache.py set format for the customer export."),
        ("The cache stall in src/cache.py probably comes from the lock ordering.",
         "The cache stall in src/cache.py comes from the lock ordering."),
    ]:
        assert text_preserves(claim, [claim], [claim]), claim
        assert not text_preserves(wrong, [claim], [claim]), wrong
    assert merge_conflicts(list(CHANGED[0]))
    assert not merge_conflicts(list(PARAPHRASES[0]))


# -- every Fold path ----------------------------------------------------------------------
@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 48, state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        yield db, convs


def _add(db: sqlite3.Connection, idx: int, conv: str, claim: str, *, run: str = "r1",
         ts: str | None = None) -> str:
    cid = f"k{idx:05d}"
    ref = SpanRef.from_text(conv, 0, 0, claim, 0, len(claim)).format()
    db.execute(
        "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
        "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, bucket) "
        "VALUES (?,?,?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only','general_dev')",
        (cid, run, conv, claim, claim, ref, json.dumps(["src/cache.py"]), PROJECT,
         ts or f"2026-03-01T00:{idx // 60:02d}:{idx % 60:02d}Z"),
    )
    return cid


def _new_run(db: sqlite3.Connection, run: str, convs: list[str]) -> None:
    ledger.create_run(db, run)
    db.execute("BEGIN")
    db.execute("PRAGMA defer_foreign_keys = ON")
    for table in ("chat_ledger", "segment_ledger"):
        for conv in convs:
            db.execute(f"UPDATE {table} SET run_id = ? WHERE conv_id = ?", (run, conv))


def _active(db: sqlite3.Connection) -> list[str]:
    return sorted(r[0] for r in db.execute(
        "SELECT statement FROM decision_records WHERE status = 'ACTIVE'"))


def _log(db: sqlite3.Connection) -> str:
    rows = [tuple(r) for r in db.execute(
        "SELECT seq, op_kind, target_id, new_id, payload_json FROM project_folds ORDER BY seq")]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


UNRELATED = "Rotate the event journals in src/cache.py after each successful nightly export."


@pytest.mark.parametrize("propose", [None, lambda _request: None])
@pytest.mark.parametrize(("old", "new"), CHANGED[:6])
def test_latest_of_two_incompatible_statements_becomes_current(
    seeded: tuple[sqlite3.Connection, list[str]], propose: Callable[..., Any] | None,
    old: str, new: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], old)
    _add(db, 1, convs[1], UNRELATED)
    _add(db, 2, convs[2], new)
    db.commit()
    assert fold_run(db, "r1", propose=propose)["ops"] == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert _active(db) == sorted([new, UNRELATED])


@pytest.mark.parametrize(("old", "new"), CHANGED[:6])
def test_an_older_statement_imported_late_never_replaces_the_newer(
    seeded: tuple[sqlite3.Connection, list[str]], old: str, new: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], new, ts="2026-03-02T00:00:00Z")
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], old, run="r2", ts="2026-03-01T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"NOOP": 1}
    reason = db.execute("SELECT json_extract(payload_json, '$.reason'), target_id "
                        "FROM project_folds WHERE run_id = 'r2'").fetchone()
    assert tuple(reason) == ("stale_restatement", None)
    assert _active(db) == [new]


def test_an_assistant_swap_never_overrides_a_typed_instruction(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    old, new = CHANGED[1]
    db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (convs[1],))
    _add(db, 0, convs[0], old)
    _add(db, 1, convs[1], new)  # the assistant states the reverse direction
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1}
    reason = db.execute("SELECT json_extract(payload_json, '$.reason') FROM project_folds "
                        "WHERE op_kind = 'NOOP'").fetchone()[0]
    assert reason == "unconfirmed_contradiction"
    assert _active(db) == [old]


@pytest.mark.parametrize(("first", "second"), PARAPHRASES[:5])
def test_a_true_paraphrase_folds_into_the_existing_decision(
    seeded: tuple[sqlite3.Connection, list[str]], first: str, second: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], first)
    _add(db, 1, convs[1], second)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1}
    assert _active(db) == [first]


@pytest.mark.parametrize(("first", "second"), DISTINCT[:6])
def test_parallel_statements_both_stay_current(
    seeded: tuple[sqlite3.Connection, list[str]], first: str, second: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], first)
    _add(db, 1, convs[1], second)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 2}
    assert _active(db) == sorted([first, second])


def test_legacy_multi_fact_record_rewrites_only_the_reversed_line(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    old, new = CHANGED[0]
    first = "Rotate event journals in src/buffer.py after successful export."
    third = "Publish the changelog using docs/template.md for each release."
    legacy = "\n".join(f"- {t}" for t in (first, old, third))
    refs = [SpanRef.from_text(convs[0], 0, 0, t, 0, len(t)).format() for t in (first, old, third)]
    db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
               "span_refs_json, created_at) VALUES ('dr_legacy', ?, ?, ?, 'then')",
               (PROJECT, legacy, json.dumps(refs)))
    db.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
               "payload_json, created_at) VALUES (?, 0, 'r1', 'ADD_DECISION', 'dr_legacy', ?, "
               "'then')", (PROJECT, json.dumps({"candidate_ids": ["old"], "span_refs": refs,
                                                "text": legacy, "floor_lane": "local_only",
                                                "buckets": ["general_dev"],
                                                "kind_group": "synthesis"})))
    _new_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], new, run="r2", ts="2026-03-05T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}
    (statement,) = _active(db)
    assert statement == "\n".join(f"- {t}" for t in (first, new, third))


def _decision_with(request: dict[str, Any], needle: str) -> str | None:
    return next((d["decision_id"] for d in request["decisions"] if d["statement"] == needle),
                None)


@pytest.mark.parametrize("proposal", ["NOOP", "ADD", "swapped_text", "merge"])
def test_model_cannot_keep_a_reversed_statement_as_a_duplicate_or_a_rival(
    seeded: tuple[sqlite3.Connection, list[str]], proposal: str,
) -> None:
    db, convs = seeded
    old, new = CHANGED[3]
    _add(db, 0, convs[0], old)
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[1], convs[2]])
    cid = _add(db, 1, convs[1], new, run="r2", ts="2026-03-09T00:00:00Z")
    twin = _add(db, 2, convs[2], old, run="r2", ts="2026-03-09T00:00:01Z")
    db.commit()

    def propose(request: dict[str, Any]) -> list[Any]:
        target = _decision_with(request, old)
        if proposal == "NOOP":
            return [{"kind": "NOOP", "candidate_ids": [cid], "target_id": target},
                    {"kind": "SUPERSEDE", "candidate_ids": [twin], "target_id": target,
                     "text": old}]
        if proposal == "ADD":
            return [{"kind": "ADD_DECISION", "candidate_ids": [cid], "text": new}]
        if proposal == "swapped_text":
            return [{"kind": "SUPERSEDE", "candidate_ids": [cid], "target_id": target,
                     "text": old}]
        return [{"kind": "SUPERSEDE", "candidate_ids": [cid, twin], "target_id": target,
                 "text": new}]

    ops = fold_run(db, "r2", propose=propose)["ops"]
    assert ops == {"SUPERSEDE": 2}  # each candidate folded deterministically, in order
    assert _active(db) == [old]  # the latest statement (the switch back) is current


def test_model_supersede_of_a_reversal_is_accepted(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    old, new = CHANGED[5]
    _add(db, 0, convs[0], old)
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[1]])
    cid = _add(db, 1, convs[1], new, run="r2", ts="2026-03-09T00:00:00Z")
    db.commit()
    seen: list[dict[str, Any]] = []

    def propose(request: dict[str, Any]) -> list[Any]:
        seen.append(request)
        return [{"kind": "SUPERSEDE", "candidate_ids": [cid],
                 "target_id": _decision_with(request, old), "text": new}]

    assert fold_run(db, "r2", propose=propose)["ops"] == {"SUPERSEDE": 1}
    assert seen and _active(db) == [new]


def test_partial_proposal_keeps_valid_ops_and_folds_the_reversal(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    old, new = CHANGED[1]
    a = _add(db, 0, convs[0], old)
    b = _add(db, 1, convs[1], UNRELATED)
    c = _add(db, 2, convs[2], new)
    db.commit()

    def propose(request: dict[str, Any]) -> list[Any]:
        return [{"kind": "ADD_DECISION", "candidate_ids": [a], "text": old},
                {"kind": "ADD_DECISION", "candidate_ids": [b], "text": UNRELATED},
                {"kind": "ADD_DECISION", "candidate_ids": [c], "text": new}]  # a rival

    assert fold_run(db, "r1", propose=propose)["ops"] == {"ADD_DECISION": 2, "SUPERSEDE": 1}
    assert _active(db) == sorted([new, UNRELATED])


def test_prefix_and_deterministic_paths_write_the_same_log(tmp_path: Path) -> None:
    logs = []
    for name, propose in (("det", None), ("fast", lambda _request: None)):
        with contextlib.ExitStack() as stack:
            db = stack.enter_context(contextlib.closing(open_board(tmp_path / f"{name}.sqlite")))
            proj = stack.enter_context(contextlib.closing(
                open_projection(tmp_path / f"{name}-p.sqlite")))
            db.execute("BEGIN")
            convs = _seed_board(db, proj, "2026-03-01", 40, state="MAPPED_SIGNAL",
                                project_key=PROJECT)
            for i in range(40):
                pair = CHANGED[i % len(CHANGED)]
                if i % 5 == 0:
                    text = pair[(i // 5) % 2]
                elif i % 5 == 1:
                    text = PARAPHRASES[i % len(PARAPHRASES)][i % 2]
                else:
                    text = f"Keep module m{i}x in src/m{i}x.py behind feature flag f{i}x always."
                _add(db, i, convs[i], text)
            db.commit()
            fold_run(db, "r1", propose=propose)
            logs.append(_log(db))
    assert logs[0] == logs[1]


def test_valid_proposal_never_merges_a_statement_with_its_reversal() -> None:
    old, new = CHANGED[0]
    cands = [{"candidate_id": cid, "claim": text, "quote": text, "span_ref": f"c{cid}:0-0#0-1@00",
              "kind": "knowledge_doc", "bucket": "general_dev", "src_lane": "local_only",
              "anchors_json": '["src/cache.py"]', "project_key": PROJECT}
             for cid, text in (("a", old), ("b", new))]
    merged = [{"kind": "ADD_DECISION", "candidate_ids": ["a", "b"], "text": new}]
    assert valid_proposal(merged, cands, [], []) is None
