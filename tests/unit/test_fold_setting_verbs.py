"""A setting corrected with another generic verb replaces the earlier value (synthetic data).

"Configure the delay ... to 10 minutes" / "Define the delay ... to 25 minutes", "is
configured to" / "is specified to", "uses a delay of" / "applies a delay of": the generic
verb that introduces a setting's value is not part of its subject, in any inflection and at
any statement length. The later value supersedes the earlier one on every Fold path and the
same value restated with another verb is one fact. Two facts stay apart when the same words
are nouns or modifiers ("the run count", "the configured timeout"), when the verb is the
statement itself ("Run the migration"), when no subject is named ("Set it to 10"), or when
the path, scope, label, action or subject differs. Common words in a long sentence
cannot conceal a substitution. The subject index still finds every related decision. An
assistant's or a backfilled restatement still never replaces a typed or newer decision.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import random
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import fold_semantics as fs
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import valid_proposal
from aitopsy.pipeline.fold_index import FoldIndex
from aitopsy.pipeline.fold_semantics import Relation, relation, signature

PROJECT = "proj-demo-12345678"

# (statement, verb, another verb): one setting introduced by another generic verb.
REWORDED = [
    ("Configure the nightly stock export transfer retry delay in src/stock.py to 10 minutes "
     "in staging.", "Configure", "Define"),
    ("Set the stock export delay in src/stock.py to 10 minutes.", "Set", "Keep"),
    ("Configure the src/stock.py stock delay to 10 minutes.", "Configure", "Set"),
    ("The stock export delay in src/stock.py is configured to 10 minutes.", "configured",
     "specified"),
    ("The stock export delay in src/stock.py was configured to 10 minutes.", "configured",
     "defined"),
    ("The stock export job in src/stock.py uses a delay of 10 minutes.", "uses", "applies"),
    ("Specify the stock delivery delay in src/stock.py as 10 minutes.", "Specify", "Configure"),
    ("Keep the src/stock.py delay at 10 minutes for orders.", "Keep", "Set"),
    ("Set the src/app.py delay to 10 minutes.", "Set", "Keep"),
    ("Configure weekly imports in src/config.py for 10 minutes.", "Configure", "Set"),
    ("The queue in src/retry.py is configured to 10 minutes.", "configured", "specified"),
    ("We configured the retry delay in src/retry.py to 10 minutes.", "configured", "set"),
    ("Please define the retry delay in src/retry.py as 10 minutes.", "define", "specify"),
    ("In src/retry.py, configure the retry delay to 10 minutes.", "configure", "keep"),
    ("The retry delay in src/retry.py should be configured to 10 minutes.", "configured",
     "kept"),
    ("Retry policy. Configure the delay in src/retry.py to 10 minutes.", "Configure",
     "Define"),
    ("The importer in src/retry.py defines a retry delay of 10 minutes.", "defines",
     "configures"),
    ("Configuring the retry delay in src/retry.py to 10 minutes.", "Configuring", "Defining"),
    ("The importer in src/retry.py is using a retry delay of 10 minutes.", "using",
     "applying"),
    ("The retry delay in src/retry.py is kept at 10 minutes.", "kept", "set"),
    ("Apply a 10% discount cap in src/cart.py for early orders.", "Apply", "Set"),
    ("Configure retry_backoff_ms = 10 in src/retry.py unless offline_mode is enabled.",
     "Configure", "Set"),
    ("Configure max_workers to 10 when batching is active.", "Configure", "Set"),
    ("Set transfer priority to 10 if workers are busy.", "Set", "Define"),
    ("Apply retry limit 10 while the network is unavailable.", "Apply", "Set"),
]
# Pairs that must stay two facts, the verb swapped as well where there is one.
CONTROLS = {
    "nested_noun": ("Set count for shard 3 is 10.", "Use count for shard 3 is 25."),
    "conditional_path": (
        "Configure delay to 10 in src/a.py when batching is active.",
        "Set delay to 25 in src/b.py when batching is active.",
    ),
    "different_condition": (
        "Configure concurrency to 10 when batching is active.",
        "Set concurrency to 25 when streaming is active.",
    ),
    "different_limit": (
        "Configure retry_delay to 10 if batching is active.",
        "Set retry_count to 25 if batching is active.",
    ),
    "subject": ("Configure the stock delay in src/stock.py to 10 minutes.",
                "Define the receipt delay in src/stock.py to 25 minutes."),
    "path": ("Set the stock delay in src/stock.py to 10 minutes.",
             "Keep the stock delay in src/stocks.py to 25 minutes."),
    "path_case": ("Set the stock delay in src/stock.py to 10 minutes.",
                  "Configure the stock delay in src/Stock.py to 25 minutes."),
    "country": ("Keep the export delay in src/stock.py at 10 minutes in Portugal.",
                "Set the export delay in src/stock.py at 25 minutes in Germany."),
    "region": ("Configure the retry delay in src/stock.py to 10 minutes for EU customers.",
               "Define the retry delay in src/stock.py to 25 minutes for US customers."),
    "environment": ("Set the stock delay in src/stock.py to 10 minutes in staging.",
                    "Configure the stock delay in src/stock.py to 25 minutes in production."),
    "period": ("Configure the nightly retry delay in src/stock.py to 10 minutes.",
               "Define the weekly retry delay in src/stock.py to 25 minutes."),
    "days": ("The invoice lookup delay in src/stock.py is configured to 10 minutes on "
             "weekdays.",
             "The invoice lookup delay in src/stock.py is set to 25 minutes on weekends."),
    "date": ("Keep the weekly report delay in src/stock.py at 10 minutes on Monday.",
             "Set the weekly report delay in src/stock.py at 25 minutes on Friday."),
    "actor": ("Set the stock approver timeout in src/stock.py to 10 minutes.",
              "Configure the stock auditor timeout in src/stock.py to 25 minutes."),
    "team": ("Configure the retry delay in src/stock.py to 10 minutes for the billing team.",
             "Set the retry delay in src/stock.py to 25 minutes for the support team."),
    "routing": ("Keep the stock upload delay in src/stock.py at 10 minutes in the primary "
                "region.",
                "Set the stock upload delay in src/stock.py at 25 minutes in the secondary "
                "region."),
    "label": ("Configure the fast profile delay in src/stock.py to 10 minutes.",
              "Define the slow profile delay in src/stock.py to 25 minutes."),
    # The same words as nouns or modifiers, not as the verb that introduces the value.
    "noun": ("The run count for the service in src/stock.py is 10.",
             "The set count for the service in src/stock.py is 25."),
    "heading_noun": ("Run count for the export in src/stock.py is 10.",
                     "Set count for the export in src/stock.py is 25."),
    "modifier": ("The configured timeout for nightly billing exports in src/stock.py is 30 "
                 "seconds.",
                 "The default timeout for nightly billing exports in src/stock.py is 60 "
                 "seconds."),
    "adjective": ("The used disk space alert in src/mon.py fires at 80% on nightly runs.",
                  "The free disk space alert in src/mon.py fires at 90% on nightly runs."),
    "short_adjective": ("The used memory limit in src/mon.py is 10 GB.",
                        "The free memory limit in src/mon.py is 25 GB."),
    "compound": ("Use the test set in data/eval.csv with 500 rows.",
                 "Use the test split in data/eval.csv with 800 rows."),
    "title": ("Settings page timeout in src/ui.py is 10 seconds.",
              "Setup page timeout in src/ui.py is 25 seconds."),
    # Another action: a verb outside the generic ones, or one that performs an action.
    "delete": ("Configure the nightly stock export transfer job in src/stock.py for staging "
               "warehouses at 10 minutes.",
               "Delete the nightly stock export transfer job in src/stock.py for staging "
               "warehouses at 25 minutes."),
    "consume": ("Use the records in lib/review.py after the weekly export.",
                "Delete the records in lib/review.py after the weekly export."),
    "perform": ("Run the backup in src/db.py for 10 minutes.",
                "Keep the backup in src/db.py for 25 days."),
    # No value is assigned (the verb is what is said) or no subject is named.
    "no_value": ("Run the migration in src/db.py.", "Keep the migration in src/db.py."),
    "no_value_new": ("Configure the migration in src/db.py.",
                     "Define the migration in src/db.py."),
    "direction_only": ("Run lint before the tests in ci/check.yml.",
                       "Keep lint after the tests in ci/check.yml."),
    "no_subject": ("Set it to 10 minutes.", "Keep it at 25 minutes."),
    "verbs_only": ("Keep it running.", "Set it running."),
}
# The same value restated with another verb: one fact.
RESTATED = [
    ("Configure max_workers to 10 when batching is active.",
     "Set max_workers to 10 when batching is active."),
    ("Configure the retry delay in src/retry.py to 10 minutes.",
     "Set the retry delay in src/retry.py to 10 minutes."),
    ("The retry delay in src/retry.py is configured to 10 minutes.",
     "The retry delay in src/retry.py is set to 10 minutes."),
    ("The stock export job in src/stock.py uses a delay of 10 minutes.",
     "The stock export job in src/stock.py applies a delay of 10 minutes."),
    ("Specify the stock delivery delay in src/stock.py as 10 minutes.",
     "Define the stock delivery delay in src/stock.py as 10 minutes."),
]
# Earlier glue: the raw word list the previous release compared frames against.
_EARLIER_GLUE = frozenset({"set", "configure", "use", "run", "apply", "specify", "define",
                           "put", "make", "keep"})


def _both(a: str, b: str) -> tuple[Relation, Relation]:
    return relation(signature(a), signature(b)), relation(signature(b), signature(a))


def _corrected(text: str, verb: str, other: str) -> str:
    assert text.count(verb) == 1 and text.count("10") == 1, text
    return text.replace(verb, other).replace("10", "25")


@pytest.mark.parametrize(("text", "verb", "other"), REWORDED)
def test_a_value_set_with_another_generic_verb_updates_the_setting(
    text: str, verb: str, other: str,
) -> None:
    assert _both(text, _corrected(text, verb, other)) == (Relation.UPDATE,) * 2
    # The same correction without the verb swap was already an update.
    assert _both(text, text.replace("10", "25")) == (Relation.UPDATE,) * 2


@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_other_paths_scopes_labels_actions_and_nouns_stay_distinct(case: str) -> None:
    first, second = CONTROLS[case]
    assert _both(first, second) == (Relation.DISTINCT,) * 2, case


@pytest.mark.parametrize(
    ("text", "left", "right"),
    [
        ("The nightly billing export run count in src/jobs.py is 10 during batch processing.",
         "run count", "set count"),
        ("Set the nightly billing export run count in src/jobs.py to 10 during processing.",
         "run count", "set count"),
        ("The nightly scoring test set in src/jobs.py covers 10 separate regional catalogs.",
         "test set", "test split"),
        ("The nightly pricing service permits 10 running containers in src/jobs.py for review.",
         "running containers", "stopped containers"),
        ("Use the payment export results in src/jobs.py for the weekly audit of supplier totals.",
         "Use", "Discard"),
        ("Keep the weekly invoice export in src/jobs.py until the accounting team has signed off.",
         "Keep", "Delete"),
        ("Run the payment migration in src/jobs.py before the weekly audit of supplier totals.",
         "Run", "Keep"),
    ],
)
def test_shared_context_does_not_hide_a_different_subject_or_action(
    text: str, left: str, right: str,
) -> None:
    other = text.replace(left, right).replace("10", "25")
    assert _both(text, other) == (Relation.DISTINCT,) * 2


@pytest.mark.parametrize(("first", "second"), RESTATED)
def test_a_value_restated_with_another_verb_is_the_same_fact(first: str, second: str) -> None:
    assert _both(first, second) == (Relation.SAME,) * 2


def test_a_reversal_with_another_verb_updates_the_setting() -> None:
    first = "Set the retry delay in src/retry.py to 10 minutes."
    second = "Do not keep the retry delay in src/retry.py to 10 minutes."
    assert signature(first).polarity != signature(second).polarity
    assert _both(first, second) == (Relation.UPDATE,) * 2


def test_generic_verbs_cover_every_inflection_but_no_noun() -> None:
    for word in ("configure", "configures", "configured", "configuring", "define",
                 "defines", "defined", "defining", "set", "sets", "setting", "keep", "keeps",
                 "kept", "keeping", "specify", "specifies", "specified", "applies", "applied",
                 "using", "used", "makes", "made", "making"):
        assert fs.stem(word) in fs.GLUE, word
    for noun in ("settings", "configuration", "definition", "specification", "usage", "user",
                 "application", "runner", "setup", "config"):
        assert fs.stem(noun) not in fs.GLUE, noun
    # Where a generic word is the verb and where it names the subject.
    assert signature("Configure the delay in src/a.py to 10 minutes.").verbs == {"configur"}
    assert signature("The delay in src/a.py is configured to 10 minutes.").verbs == {
        "configur"}
    assert signature("The job in src/a.py uses a delay of 10 minutes.").verbs == {"use"}
    for noun in ("The run count in src/a.py is 10.", "Run count in src/a.py is 10.",
                 "The configured timeout in src/a.py is 10 seconds.",
                 "Allow 10 runs per day in src/a.py.", "The nightly run takes 10 minutes."):
        assert not signature(noun).verbs & {"run", "configur"}, noun


def _earlier_same_subject(a: fs.Signature, b: fs.Signature, threshold: float) -> bool:
    if a.frame == b.frame:
        return True
    substituted = bool((a.frame - b.frame) - _EARLIER_GLUE) and bool(
        (b.frame - a.frame) - _EARLIER_GLUE)
    shared, union = len(a.frame & b.frame), len(a.frame | b.frame)
    return not substituted and shared / union >= threshold


def _corpus(seed: int, count: int) -> list[str]:
    """Statements with generic words as verbs, nouns and modifiers, some sharing values."""
    rng = random.Random(seed)
    verbs = ["Set", "Configure", "Define", "Keep", "Specify", "Apply", "Use", "Run", "Put"]
    forms = ["is configured to", "is set to", "was defined as", "is kept at", "uses",
             "applies", "runs", "is specified as", "defines", "configures", "keeps using"]
    subjects = ["the retry delay", "the stock export delay", "the run count", "the set size",
                "the configured timeout", "the used memory limit", "the test set",
                "the upload timeout", "the nightly run"]
    places = ["src/stock.py", "src/retry.py", "src/Stock.py"]
    scopes = ["", " in staging", " in production", " for EU customers", " on weekdays"]
    values = ["10 minutes", "25 minutes", "30 seconds", "4 workers", "8 workers", ""]
    out = []
    for _ in range(count):
        subject, place = rng.choice(subjects), rng.choice(places)
        scope, value = rng.choice(scopes), rng.choice(values)
        if rng.random() < 0.5:
            text = f"{rng.choice(verbs)} {subject} in {place} to {value}{scope}."
        else:
            text = f"{subject.capitalize()} in {place} {rng.choice(forms)} {value}{scope}."
        out.append(" ".join(text.split()).replace(" .", "."))
    return out


@pytest.mark.parametrize("seed", [11, 12])
def test_unpaired_substitutions_distinguish_subjects_and_other_matches_stay_stable(
    seed: int,
) -> None:
    texts = _corpus(seed, 90)
    checked = swapped = 0
    for i, one in enumerate(texts):
        a = signature(one)
        for two in texts[i + 1:]:
            b = signature(two)
            if fs._swaps(a, b) or fs._swaps(b, a):
                swapped += 1
                continue
            checked += 1
            for threshold in (0.75, 0.8):
                matched = fs.same_subject(a, b, threshold=threshold)
                if a.frame - b.frame and b.frame - a.frame:
                    assert not matched, (one, two)
                else:
                    assert matched == _earlier_same_subject(a, b, threshold), (one, two)
            assert fs.material_change(a, b) == (
                (a.exact, a.polarity, a.exact_bindings) != (b.exact, b.polarity,
                                                             b.exact_bindings)), (one, two)
    assert checked > 1000 and swapped > 50


def _related_by_scan(index: FoldIndex, live: list[str], text: str) -> list[str]:
    sig = signature(text)
    hits = sorted((e for e in (index.entry(d) for d in live) if e is not None),
                  key=lambda e: e.pos, reverse=True)
    return [e.did for e in hits if any(relation(sig, s) is not Relation.DISTINCT
                                       for s in e.subs)]


def _related_by_index(index: FoldIndex, text: str) -> list[str]:
    sig = signature(text)
    return [e.did for e in index.related(sig)
            if any(relation(sig, s) is not Relation.DISTINCT for s in e.subs)]


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_the_subject_index_finds_every_decision_a_reworded_setting_relates_to(
    seed: int,
) -> None:
    texts = _corpus(seed, 220)
    index = FoldIndex()
    live = []
    for i, text in enumerate(texts):
        index.add(f"d{i}", text)
        live.append(f"d{i}")
    rng = random.Random(seed)
    for did in rng.sample(live, 40):
        index.remove(did)
        live.remove(did)
    related = 0
    for text in _corpus(seed + 50, 120) + [_corrected(t, v, o) for t, v, o in REWORDED]:
        found = _related_by_index(index, text)
        assert found == _related_by_scan(index, live, text), text
        related += bool(found)
    assert related > 60
    probe = FoldIndex()
    probe.add("old", REWORDED[0][0])
    assert [e.did for e in probe.related(signature(_corrected(*REWORDED[0])))] == ["old"]


# -- every Fold path ----------------------------------------------------------------------
@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, list[str]]]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / "board.sqlite")))
        proj = stack.enter_context(contextlib.closing(open_projection(tmp_path / "p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", 24, state="MAPPED_SIGNAL",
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
        (cid, run, conv, claim, claim, ref, json.dumps(["src/stock.py"]), PROJECT,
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


def _reason(db: sqlite3.Connection, run: str) -> tuple[Any, ...]:
    return tuple(db.execute("SELECT json_extract(payload_json, '$.reason'), target_id FROM "
                            "project_folds WHERE run_id = ? AND op_kind = 'NOOP'",
                            (run,)).fetchone())


SIBLING = "The importer in src/orders.py requires the original order date before pricing."
CASES = [REWORDED[i] for i in (0, 1, 3, 5, 6, 7)]


@pytest.mark.parametrize("propose", [None, lambda _request: None])
@pytest.mark.parametrize(("text", "verb", "other"), CASES)
def test_a_reworded_correction_supersedes_across_two_runs(
    seeded: tuple[sqlite3.Connection, list[str]], propose: Callable[..., Any] | None,
    text: str, verb: str, other: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], text)
    _add(db, 1, convs[0], SIBLING)
    db.commit()
    assert fold_run(db, "r1", propose=propose)["ops"] == {"ADD_DECISION": 2}
    new = _corrected(text, verb, other)
    _new_run(db, "r2", [convs[1]])
    _add(db, 2, convs[1], new, run="r2", ts="2026-03-05T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2", propose=propose)["ops"] == {"SUPERSEDE": 1}
    assert _active(db) == sorted([new, SIBLING])


@pytest.mark.parametrize(("text", "verb", "other"), CASES)
def test_an_older_reworded_value_imported_late_never_replaces_the_newer(
    seeded: tuple[sqlite3.Connection, list[str]], text: str, verb: str, other: str,
) -> None:
    db, convs = seeded
    new = _corrected(text, verb, other)
    _add(db, 0, convs[0], new, ts="2026-03-02T00:00:00Z")
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], text, run="r2", ts="2026-03-01T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"NOOP": 1}
    assert _reason(db, "r2") == ("stale_restatement", None)
    assert _active(db) == [new]


def test_an_assistant_rewording_never_overrides_a_typed_setting(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    text, verb, other = REWORDED[0]
    db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (convs[1],))
    _add(db, 0, convs[0], text)
    _add(db, 1, convs[1], _corrected(text, verb, other))
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1}
    assert _reason(db, "r1") == ("unconfirmed_contradiction", None)
    assert _active(db) == [text]


@pytest.mark.parametrize(("first", "second"), RESTATED)
def test_a_value_restated_with_another_verb_folds_into_the_decision(
    seeded: tuple[sqlite3.Connection, list[str]], first: str, second: str,
) -> None:
    db, convs = seeded
    _add(db, 0, convs[0], first)
    _add(db, 1, convs[1], second)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 1, "NOOP": 1}
    assert _active(db) == [first]


@pytest.mark.parametrize("case", ["noun", "modifier", "environment", "label", "delete",
                                  "no_value", "no_subject", "perform"])
def test_controls_stay_two_current_decisions(
    seeded: tuple[sqlite3.Connection, list[str]], case: str,
) -> None:
    db, convs = seeded
    first, second = CONTROLS[case]
    _add(db, 0, convs[0], first)
    _add(db, 1, convs[1], second)
    db.commit()
    assert fold_run(db, "r1")["ops"] == {"ADD_DECISION": 2}
    assert _active(db) == sorted([first, second])


def test_a_legacy_record_rewrites_only_the_reworded_line(
    seeded: tuple[sqlite3.Connection, list[str]],
) -> None:
    db, convs = seeded
    text, verb, other = REWORDED[3]
    first = "Rotate event journals in src/buffer.py after successful export."
    third = "Publish the changelog using docs/template.md for each release."
    legacy = "\n".join(f"- {t}" for t in (first, text, third))
    refs = [SpanRef.from_text(convs[0], 0, 0, t, 0, len(t)).format() for t in (first, text,
                                                                               third)]
    db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
               "span_refs_json, created_at) VALUES ('dr_legacy', ?, ?, ?, 'then')",
               (PROJECT, legacy, json.dumps(refs)))
    db.execute("INSERT INTO project_folds (project_key, seq, run_id, op_kind, new_id, "
               "payload_json, created_at) VALUES (?, 0, 'r1', 'ADD_DECISION', 'dr_legacy', ?, "
               "'then')", (PROJECT, json.dumps({"candidate_ids": ["old"], "span_refs": refs,
                                                "text": legacy, "floor_lane": "local_only",
                                                "buckets": ["general_dev"],
                                                "kind_group": "synthesis"})))
    new = _corrected(text, verb, other)
    _new_run(db, "r2", [convs[1]])
    _add(db, 1, convs[1], new, run="r2", ts="2026-03-05T00:00:00Z")
    db.commit()
    assert fold_run(db, "r2")["ops"] == {"SUPERSEDE": 1}
    assert _active(db) == ["\n".join(f"- {t}" for t in (first, new, third))]


def _decision_with(request: dict[str, Any], needle: str) -> str | None:
    return next((d["decision_id"] for d in request["decisions"] if d["statement"] == needle),
                None)


@pytest.mark.parametrize("proposal", ["NOOP", "ADD", "stale_text"])
def test_a_model_cannot_keep_the_old_value_beside_or_inside_a_reworded_correction(
    seeded: tuple[sqlite3.Connection, list[str]], proposal: str,
) -> None:
    db, convs = seeded
    text, verb, other = REWORDED[0]
    new = _corrected(text, verb, other)
    _add(db, 0, convs[0], text)
    db.commit()
    fold_run(db, "r1")
    _new_run(db, "r2", [convs[1]])
    cid = _add(db, 1, convs[1], new, run="r2", ts="2026-03-09T00:00:00Z")
    db.commit()
    seen: list[dict[str, Any]] = []

    def propose(request: dict[str, Any]) -> list[Any]:
        seen.append(request)
        target = _decision_with(request, text)
        if proposal == "NOOP":
            return [{"kind": "NOOP", "candidate_ids": [cid], "target_id": target}]
        if proposal == "ADD":
            return [{"kind": "ADD_DECISION", "candidate_ids": [cid], "text": new}]
        return [{"kind": "SUPERSEDE", "candidate_ids": [cid], "target_id": target,
                 "text": text}]

    assert fold_run(db, "r2", propose=propose)["ops"] == {"SUPERSEDE": 1}
    assert seen and _active(db) == [new]


def test_a_proposal_never_merges_a_setting_with_its_reworded_correction() -> None:
    text, verb, other = REWORDED[3]
    new = _corrected(text, verb, other)
    cands = [{"candidate_id": cid, "claim": claim, "quote": claim,
              "span_ref": f"c{cid}:0-0#0-1@00", "kind": "knowledge_doc",
              "bucket": "general_dev", "src_lane": "local_only",
              "anchors_json": '["src/stock.py"]', "project_key": PROJECT}
             for cid, claim in (("a", text), ("b", new))]
    merged = [{"kind": "ADD_DECISION", "candidate_ids": ["a", "b"], "text": new}]
    assert valid_proposal(merged, cands, [], []) is None


def _log(db: sqlite3.Connection) -> str:
    rows = [tuple(r) for r in db.execute(
        "SELECT seq, op_kind, target_id, new_id, payload_json FROM project_folds ORDER BY seq")]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_the_fold_log_matches_a_brute_force_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts = [*_corpus(31, 160)]
    for i, (text, verb, other) in enumerate(REWORDED):
        texts.insert(5 * i, text)
        texts.insert(5 * i + 3, _corrected(text, verb, other))
    texts.extend(t for pair in CONTROLS.values() for t in pair)

    def fold(name: str) -> tuple[dict[str, int], str]:
        with contextlib.ExitStack() as stack:
            db = stack.enter_context(contextlib.closing(open_board(tmp_path / f"{name}.db")))
            proj = stack.enter_context(contextlib.closing(
                open_projection(tmp_path / f"{name}-p.db")))
            db.execute("BEGIN")
            convs = _seed_board(db, proj, "2026-03-01", len(texts), state="MAPPED_SIGNAL",
                                project_key=PROJECT)
            for idx, (conv, text) in enumerate(zip(convs, texts, strict=True)):
                _add(db, idx, conv, text, ts=f"2026-03-01T{idx // 3600:02d}:"
                     f"{idx // 60 % 60:02d}:{idx % 60:02d}Z")
            db.commit()
            return fold_run(db, "r1")["ops"], _log(db)

    ops, indexed = fold("indexed")
    with monkeypatch.context() as patch:
        patch.setattr(FoldIndex, "_subject_matches", lambda self, sig: set(self._entries))
        brute_ops, brute = fold("brute")
    assert ops == brute_ops and indexed == brute
    assert ops["SUPERSEDE"] >= len(REWORDED) and ops["ADD_DECISION"] >= len(CONTROLS)
