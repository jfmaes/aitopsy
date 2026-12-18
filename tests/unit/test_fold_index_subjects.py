"""The active-decision subject index finds every related decision and scans no others.

:meth:`FoldIndex.related` must return a superset of the decisions a full scan relates to a
candidate (``SAME``/``UPDATE`` on any bullet), most recent first, for every object
operation (add, remove, clone, copy-on-write span merges), explicit cues, repeated common
words, glue-only and empty frames, multi-bullet records and non-English words. The Fold
log it produces is identical to a brute-force scan, and a project of 1,500 template
statements that differ in one identifier plus 1,500 ordinary statements costs a few
postings per candidate instead of a quadratic scan. Synthetic data only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import fold_fastpath, fold_index
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_index import FoldIndex
from aitopsy.pipeline.fold_semantics import Relation, relation, signature

PROJECT = "proj-demo-12345678"
COMMON = ["validate", "column", "export", "daily", "order", "saving", "report", "cache",
          "import", "nightly", "queue", "worker"]
GLUE = ["set", "use", "run", "keep", "apply", "put", "specify"]
RARE = ["field_a1", "field_b2", "src/catalog.py", "src/Catalog.py", "BatchId", "batchId",
        "請求書", "注文確認", "café", "cafe", "Квота"]
VALUES = ["30 seconds", "60 seconds", "per minute", "per hour", "format=json", "format=csv",
          "at most 3", "at least 3", "before", "after", "passed", "failed"]
MARKERS = ["from", "to", "for", "in", "as", "and", "but", "never", "not"]


def _statement(rng: random.Random, base: list[str]) -> str:
    words = list(base)
    for _ in range(rng.randrange(3)):  # elaborate or drop a word: near-duplicates
        if words and rng.random() < 0.4:
            words.pop(rng.randrange(len(words)))
        else:
            words.insert(rng.randrange(len(words) + 1),
                         rng.choice(COMMON + GLUE + RARE + VALUES + MARKERS))
    if rng.random() < 0.3:
        i, j = rng.randrange(len(words) or 1), rng.randrange(len(words) or 1)
        if words:
            words[i], words[j] = words[j], words[i]
    return (" ".join(words) + ".").capitalize() if words else ""


def _corpus(seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    bases = [[rng.choice(pool) for pool in (GLUE, COMMON, COMMON, RARE, VALUES, MARKERS,
                                             COMMON)] for _ in range(12)]
    out = []
    for i in range(count):
        roll = rng.random()
        if roll < 0.05:
            out.append(rng.choice(["", "Keep it running.", "Set it.", "Use them and run."]))
        elif roll < 0.12:
            parts = [_statement(rng, rng.choice(bases)) for _ in range(rng.randrange(2, 4))]
            out.append("\n".join(f"- {p}" for p in parts if p) or "x")
        else:
            out.append(_statement(rng, rng.choice(bases)) or f"Note {i} on src/m{i}.py.")
    return out


def _related_by_scan(index: FoldIndex, live: list[str], text: str) -> list[str]:
    sig = signature(text)
    hits = [index.entry(d) for d in live]
    hits = sorted((e for e in hits if e is not None), key=lambda e: e.pos, reverse=True)
    return [e.did for e in hits if any(relation(sig, s) is not Relation.DISTINCT
                                       for s in e.subs)]


def _related_by_index(index: FoldIndex, text: str, **kw: Any) -> list[str]:
    found = index.related(signature(text), **kw)
    assert [e.pos for e in found] == sorted((e.pos for e in found), reverse=True)
    assert len({e.did for e in found}) == len(found)
    sig = signature(text)
    return [e.did for e in found if any(relation(sig, s) is not Relation.DISTINCT
                                        for s in e.subs)]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_index_finds_every_related_decision_through_every_object_operation(seed: int) -> None:
    texts = _corpus(seed, 240)
    queries = _corpus(seed + 100, 160) + texts[:40]
    index = FoldIndex()
    live: list[str] = []
    for i, text in enumerate(texts):
        index.add(f"d{i}", text, [f"ref{i}"])
        live.append(f"d{i}")
    twin = index.clone()
    twin_live = list(live)
    rng = random.Random(seed)
    for did in rng.sample(live, 60):  # remove from the original only
        index.remove(did)
        live.remove(did)
    for i in range(240, 280):  # add to the clone only, re-adding some ids
        did = f"d{rng.randrange(300)}"
        twin.add(did, texts[i % len(texts)] + " Again.", [f"ref{i}"])
        if did in twin_live:
            twin_live.remove(did)
        twin_live.append(did)
    for did in twin_live[:20]:
        twin.merge_spans(did, [f"merged-{did}"])  # copy-on-write: the original is unchanged
    for ix, alive in ((index, live), (twin, twin_live)):
        for text in queries:
            assert _related_by_index(ix, text) == _related_by_scan(ix, alive, text), text


def test_cues_and_everything_search_beyond_the_subject() -> None:
    index = FoldIndex()
    for i, text in enumerate(_corpus(7, 120)):
        index.add(f"d{i}", text)
    sig = signature("Stop using the catalog loader in src/catalog.py for exports.")
    found = {e.did for e in index.related(sig, cue=True, cue_anchors=["src/catalog.py"])}
    anchored = {d for d in (f"d{i}" for i in range(120))
                if "src/catalog.py" in (index.entry(d).tokens if index.entry(d) else ())}
    assert anchored <= found and anchored
    assert {e.did for e in index.related(sig, everything=True)} == {f"d{i}" for i in range(120)}


def test_multi_bullet_records_relate_through_any_bullet() -> None:
    index = FoldIndex()
    legacy = "\n".join(["- Rotate event journals in src/buffer.py after successful export.",
                        "- Set pool timeout in src/cache.py to 30 seconds.",
                        "- Publish the changelog using docs/template.md for each release."])
    index.add("legacy", legacy)
    for i in range(50):
        index.add(f"t{i}", f"Validate the field_{i:04d} column in src/catalog.py daily.")
    hits = index.related(signature("Set pool timeout in src/cache.py to 60 seconds."))
    assert [e.did for e in hits] == ["legacy"]
    assert index.related(signature("Validate the field_0007 column in src/catalog.py daily."))
    assert [e.did for e in index.related(signature(""))] == []


def _counting(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count relation calls in the folder and every posting the index actually scans."""
    counts = {"compared": 0, "scanned": 0}
    real_relation, real_get = fold_fastpath.relation, fold_index._Postings.get

    def compared(a: Any, b: Any) -> Relation:
        counts["compared"] += 1
        return real_relation(a, b)

    def scanned(self: Any, key: Any) -> Any:
        got = real_get(self, key)
        counts["scanned"] += len(got)
        return got

    monkeypatch.setattr(fold_fastpath, "relation", compared)
    monkeypatch.setattr(fold_index._Postings, "get", scanned)
    return counts


def _fold(tmp_path: Path, name: str, texts: list[str], *,
          propose: Callable[..., Any] | None = None) -> tuple[dict[str, int], str, float]:
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(open_board(tmp_path / f"{name}.sqlite")))
        proj = stack.enter_context(contextlib.closing(
            open_projection(tmp_path / f"{name}-p.sqlite")))
        db.execute("BEGIN")
        convs = _seed_board(db, proj, "2026-03-01", len(texts), state="MAPPED_SIGNAL",
                            project_key=PROJECT)
        db.execute("BEGIN")
        for idx, (conv, text) in enumerate(zip(convs, texts, strict=True)):
            ref = SpanRef.from_text(conv, 0, 0, text, 0, len(text)).format()
            db.execute(
                "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, "
                "claim, quote, span_ref, anchors_json, project_key, ts, created_at, "
                "recommended_lane, bucket) VALUES (?,'r1',?,0,'knowledge_doc',?,?,?,?,?,?,"
                "'now','local_only','general_dev')",
                (f"i{idx:06d}", conv, text, text, ref, json.dumps(["src/catalog.py"]), PROJECT,
                 f"{idx:06d}"))
        db.commit()
        start = time.perf_counter()
        ops = fold_run(db, "r1", propose=propose)["ops"]
        wall = time.perf_counter() - start
        rows = [tuple(r) for r in db.execute(
            "SELECT seq, op_kind, target_id, new_id, payload_json FROM project_folds "
            "ORDER BY seq")]
        return ops, hashlib.sha256(json.dumps(rows).encode()).hexdigest(), wall


def _mixed(similar: int, ordinary: int) -> list[str]:
    out = []
    for i in range(max(similar, ordinary)):
        u = hashlib.sha256(str(i).encode()).hexdigest()[:10]
        if i < similar:
            out.append(f"Validate the field_{u} column in src/catalog.py before saving the "
                       "daily order export.")
        if i < ordinary:
            out.append(f"Check subsystem{u} with src/p{u}.py before publishing package{u} "
                       f"after integration job{u} completes.")
        if i % 25 == 0:  # updates, reversals, repeats and paraphrases among them
            out.append(f"Set the catalog export timeout in src/catalog.py to {30 + i} seconds.")
            out.append(["Copy the catalog dump in src/catalog.py from staging to the archive.",
                        "Copy the catalog dump in src/catalog.py from the archive to staging.",
                        "Copy the catalog dump in src/catalog.py to the archive from staging.",
                        ][i % 3])
            out.append("Validate the column in src/catalog.py before saving the daily order "
                       "export.")
    return out


@pytest.mark.parametrize("propose", [None, lambda _request: None])
def test_fold_log_is_identical_to_a_brute_force_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, propose: Callable[..., Any] | None,
) -> None:
    texts = _mixed(240, 240)
    ops, indexed, _ = _fold(tmp_path, "indexed", texts, propose=propose)
    with monkeypatch.context() as patch:
        patch.setattr(FoldIndex, "_subject_matches", lambda self, sig: set(self._entries))
        brute_ops, brute, _ = _fold(tmp_path, "brute", texts, propose=propose)
    assert ops == brute_ops and indexed == brute
    assert ops["SUPERSEDE"] >= 10 and ops["NOOP"] >= 1 and ops["ADD_DECISION"] >= 480


def test_template_statements_scale_without_quadratic_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = _counting(monkeypatch)
    texts = _mixed(1500, 1500)
    ops, _digest, wall = _fold(tmp_path, "scale", texts)
    n = len(texts)
    assert ops["ADD_DECISION"] >= 3000
    # A scan would compare ~n^2/2 = 4.7 million pairs; related decisions are found from a
    # few postings each, so both counts stay linear in the number of candidates.
    assert counts["compared"] <= 4 * n, counts
    assert counts["scanned"] <= 40 * n, counts
    assert wall < 30.0


def test_glue_only_and_empty_frames_relate_only_to_their_kind() -> None:
    index = FoldIndex()
    index.add("empty", "")
    index.add("glue", "Keep it running.")
    index.add("words", "Keep the catalog running smoothly.")
    assert [e.did for e in index.related(signature(""))] == ["empty"]
    got = [e.did for e in index.related(signature("Keep running."))
           if relation(signature("Keep running."), e.subs[0]) is not Relation.DISTINCT]
    assert got == ["glue"]
