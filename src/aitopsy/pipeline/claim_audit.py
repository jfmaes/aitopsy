"""Review projected turns, accepted candidates and compiled chat artifacts offline.

Counts are evidence diagnostics, not truth judgments. Terms are positional so
neither operator queries nor source text enter reports. Load one conversation at
a time and retain only the source category of turns cited by candidates/artifacts.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from aitopsy.board.objects import ObjectStore
from aitopsy.board.suppressions import evidence_ranges, has_suppressions
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import InvariantError, UsageError
from aitopsy.evidence.projection_history import check_binding, load_pin
from aitopsy.paths import AppPaths
from aitopsy.policy.identity import direct_self_report, identity_claim
from aitopsy.policy.restricted import matcher_for


def _turns(
    proj: sqlite3.Connection,
    conv: str,
    record: sqlite3.Row,
) -> Iterator[tuple[int, str, str, str]]:
    if record["pin_hash"]:
        header, turns = load_pin(proj, record["pin_hash"])
        check_binding(header, record, conv)
        for idx, turn in turns.items():
            yield idx, turn["author_kind"], turn["message_kind"], turn["text"]
        return
    for row in proj.execute(
        "SELECT turn_index,author_kind,message_kind,text,span_ref,source_revision "
        "FROM projection_turns WHERE conv_id=? ORDER BY turn_index",
        (conv,),
    ):
        if record["rev"] is not None and record["rev"] != row["source_revision"]:
            raise InvariantError("unpinned evidence changed since the selected run")
        ref = SpanRef.parse(row["span_ref"])
        if (ref.conv_id != conv or ref.turn_start != row[0] or ref.turn_end != row[0]
                or not ref.verify(row["text"])):
            raise InvariantError("projected evidence digest mismatch")
        yield row[0], row[1], row[2] or "text", row[3]


def _category(kinds: set[str]) -> str:
    if kinds == {"assistant.thinking"}:
        return "thinking_only"
    authors = {kind.partition(".")[0] for kind in kinds}
    if authors == {"human_typed"}:
        return "typed_only"
    if "human_typed" in authors:
        return "mixed_typed"
    if "human_pasted" in authors:
        return "pasted"
    return "no_human"


def _matches(terms: list[str], text: str) -> Iterator[int]:
    if terms:
        folded = text.casefold()
        for index, term in enumerate(terms):
            if term in folded:
                yield index


_NEGATIVE = re.compile(
    r"\b(?:not|no|never|didn['\u2019]t|isn['\u2019]t|incorrect|wrong|false|untrue|mistake|"
    r"fabricat\w+|hall?ucinat\w+|misattribut\w+|incorrectly|retract\w*|debunk\w*)\b", re.I
)


def _screen(text: str, term: str, role: str) -> str:
    """Classify a small window around the first hit. These are review cues only."""
    folded = text.casefold()
    start = folded.find(term)
    sample = folded[max(0, start - 150):start + len(term) + 150]
    if _NEGATIVE.search(sample):
        return "negation_or_warning"
    if "?" in sample:
        return "question"
    if role == "human_typed.text" and direct_self_report(text, text, text):
        return "typed_declaration"
    if identity_claim(sample):
        return "identity_language"
    return "mention"


def _note(
    reports: list[dict[str, Any]], terms: list[str], text: str, key: str, first: set[int],
    *, harness: str | None = None,
) -> None:
    for index in _matches(terms, text):
        report = reports[index]
        report["mentions"][key] += 1
        if harness is not None:
            report["harnesses"][harness] += 1
        if index not in first:
            report["first_in_chat"][key] += 1
            first.add(index)
        report["context"][f"{key}/{_screen(text, terms[index], key)}"] += 1


def _span_kinds(sources: dict[int, str], span: SpanRef) -> set[str]:
    if span.turn_end - span.turn_start + 1 > len(sources):
        return set()
    try:
        return {sources[t] for t in range(span.turn_start, span.turn_end + 1)}
    except KeyError:
        return set()


def _report(native: bool = False) -> dict[str, Any]:
    common = {"mentions": Counter(), "first_in_chat": Counter(), "context": Counter()}
    if native:
        return common
    return {**common, "harnesses": Counter(), "candidates": Counter(), "artifacts": Counter(),
            "active_ids": []}


def audit_run(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    paths: AppPaths,
    config: AitopsyConfig,
    run_id: str,
    harness: str | None,
    terms: list[str],
    limit: int,
) -> dict[str, Any]:
    matcher = matcher_for(config)
    excluded = evidence_ranges(conn)
    reports = [_report() for _ in terms]
    counts: Counter[str] = Counter()
    by_author: Counter[str] = Counter()
    by_candidate: Counter[str] = Counter()
    by_artifact: Counter[str] = Counter()
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='run_evidence_pins' AND type='table'"
    ).fetchone():
        raise UsageError("claim review needs schema 007 or newer. No migration was performed.")
    records = conn.execute(
        "SELECT c.conv_id,COALESCE(c.harness,s.adapter_id) AS harness,c.project_key AS live_key,"
        "p.pin_hash,p.project_key,p.source_revision,p.privacy_lane,p.turn_count,"
        "MIN(l.source_rev) AS rev,MAX(l.source_rev) AS last_rev,"
        "group_concat(l.turn_start||':'||l.turn_end) AS mapped "
        "FROM segment_ledger l JOIN conversations c ON l.conv_id=c.conv_id "
        "JOIN source_stores s ON s.store_id=c.store_id "
        "LEFT JOIN run_evidence_pins p ON l.run_id=p.run_id AND c.conv_id=p.conv_id "
        "WHERE l.run_id=? AND l.state IN ('MAPPED_SIGNAL','MAPPED_NO_SIGNAL') "
        "AND (? IS NULL OR COALESCE(c.harness,s.adapter_id)=?) GROUP BY c.conv_id "
        "ORDER BY c.conv_id", (run_id, harness, harness),
    )
    # Stream one conversation's candidates at a time even on pre-index boards.
    candidates = iter(conn.execute(
        "SELECT c.conv_id,c.claim,c.quote,c.span_ref,c.rationale FROM candidates c "
        "JOIN conversations v ON c.conv_id=v.conv_id JOIN source_stores s ON s.store_id=v.store_id "
        "WHERE c.run_id=? AND (? IS NULL OR COALESCE(v.harness,s.adapter_id)=?) "
        "ORDER BY c.conv_id,c.candidate_id", (run_id, harness, harness),
    ))
    candidate = next(candidates, None)
    references: dict[str, list[tuple[str, SpanRef]]] = defaultdict(list)
    art_kinds: dict[str, set[str]] = defaultdict(set)
    refs_expected: Counter[str] = Counter()
    refs_seen: Counter[str] = Counter()
    for aid, ref in conn.execute(
        "SELECT e.artifact_id,e.span_ref FROM artifact_evidence e JOIN artifacts a "
        "ON a.artifact_id=e.artifact_id WHERE a.run_id=? AND e.verified=1",
        (run_id,),
    ):
        span = SpanRef.parse(ref)
        references[span.conv_id].append((aid, span))
        refs_expected[aid] += 1
    for row in records:
        conv = row["conv_id"]
        blocked = excluded.get(conv, ())
        if (matcher.match_key(row["live_key"]) or matcher.match_key(row["project_key"])
                or (-1, -1) in blocked):
            counts["excluded"] += 1
            continue
        if row["rev"] != row["last_rev"]:
            raise InvariantError("inconsistent evidence revisions within a conversation")
        ranges = sorted(tuple(map(int, x.split(":"))) for x in row["mapped"].split(","))
        current = 0
        sources: dict[int, str] = {}
        first: set[int] = set()
        for idx, author, kind, text in _turns(proj, conv, row):
            while current < len(ranges) and ranges[current][1] <= idx:
                current += 1
            if (current == len(ranges) or idx < ranges[current][0]
                    or any(lo <= idx <= hi for lo, hi in blocked)):
                counts["excluded_turns"] += 1
                continue
            key = f"{author}.{kind}"
            sources[idx] = key
            by_author[key] += 1
            _note(reports, terms, text, key, first, harness=row["harness"])
        if not sources:
            counts["excluded"] += 1
            continue
        counts["conversations"] += 1
        counts["pinned"] += int(bool(row["pin_hash"]))
        while candidate is not None and candidate["conv_id"] <= conv:
            cand, candidate = candidate, next(candidates, None)
            if cand["conv_id"] != conv:
                continue
            span = SpanRef.parse(cand["span_ref"])
            kinds = _span_kinds(sources, span) if span.conv_id == conv else set()
            if not kinds:
                counts["excluded_candidates"] += 1
                continue
            category = _category(kinds)
            by_candidate[category] += 1
            combined = "\n".join((cand["claim"], cand["quote"], cand["rationale"] or ""))
            for index in _matches(terms, combined):
                reports[index]["candidates"][category] += 1
        for aid, span in references.get(conv, ()):
            kinds = _span_kinds(sources, span)
            if kinds:
                art_kinds[aid].update(kinds)
                refs_seen[aid] += 1
    store = ObjectStore(conn, paths.objects_dir)
    allowed = (
        "AND NOT EXISTS (SELECT 1 FROM artifact_suppressions s WHERE s.target_kind='artifact' "
        "AND s.target_id=a.artifact_id AND s.reason='TIER0_COMPLIANCE') "
        if has_suppressions(conn) else ""
    )
    for aid, status, title, digest, project in conn.execute(
        "SELECT a.artifact_id,a.status,a.title,a.body_hash,a.project_key FROM artifacts a "
        f"WHERE a.run_id=? {allowed}ORDER BY a.artifact_id", (run_id,),
    ):
        if not refs_seen[aid] or refs_seen[aid] != refs_expected[aid] or matcher.match_key(project):
            continue
        active = status in ("VERIFIED", "PUBLISHED")
        if active:
            by_artifact[_category(art_kinds[aid])] += 1
        if terms:
            for index in _matches(terms, title + "\n" + store.get_text(digest)):
                reports[index]["artifacts"][status] += 1
                ids = reports[index]["active_ids"]
                if active and len(ids) < limit:
                    ids.append(aid)
    return {
        "run_id": run_id,
        "conversations": counts["conversations"],
        "pinned": counts["pinned"],
        "excluded": counts["excluded"],
        "excluded_turns": counts["excluded_turns"],
        "excluded_candidates": counts["excluded_candidates"],
        "turns": by_author.total(),
        "by_author": by_author,
        "candidates_by_evidence": by_candidate,
        "active_artifacts_by_evidence": by_artifact,
        "terms": reports,
    }


def _signature(paths: list[Path]) -> dict[Path, tuple[int, int, int]]:
    return {p: (st.st_ino, st.st_mtime_ns, st.st_size) for p in paths if p.is_file()
            for st in (p.stat(),)}


def _timestamp(value: str | None) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(value or "")
    except (TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo is not None else None


def audit_transcripts(
    config: AitopsyConfig, roots: list[str], terms: list[str], *, before: str | None = None,
) -> dict[str, Any]:
    """Count eligible records in current files. Discard changed logs and never emit content."""
    from aitopsy.discovery.roots import PathFilter
    from aitopsy.evidence.authorship import MessageEnvelope, classify
    from aitopsy.policy.restricted import TOOL_PATH_SHARE
    from aitopsy.sources.antigravity_transcript import read_transcript_files

    cutoff = _timestamp(before)
    if before is not None and cutoff is None:
        raise UsageError("--before requires an ISO-8601 timestamp with timezone")
    matcher = matcher_for(config)
    paths = PathFilter(exclude=tuple(config.sources.exclude), restricted=matcher)
    reports = [_report(True) for _ in terms]
    seen: set[Path] = set()
    counts: Counter[str] = Counter()
    authors: Counter[str] = Counter()
    workspaces: dict[str, bool] = {}
    for raw in roots:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir() or paths.excludes(root):
            raise UsageError("supply an eligible Antigravity brain directory")
        for log in sorted(root.glob("*/.system_generated/logs")):
            current = log.resolve()
            if current in seen or current != log or paths.excludes(log):
                continue
            seen.add(current)
            files = [log / "transcript.jsonl", log / "transcript_full.jsonl"]
            local: Counter[str] = Counter()
            hits = [_report(True) for _ in terms]
            first: set[int] = set()
            bearing = restricted = undated = late = 0
            blocked = False
            try:
                signature = _signature(files)
                if not signature or any(f.is_symlink() or paths.excludes(f) for f in signature):
                    continue
                compact, full = (f if f in signature else None for f in files)
                for record in read_transcript_files(files[0].name, compact, files[1].name, full):
                    meta, text = record["meta"], record["text"]
                    cwd = meta.get("cwd")
                    if cwd and cwd not in workspaces:
                        workspaces[cwd] = paths.excludes(cwd) or bool(matcher.workspace_reason(cwd))
                    if cwd and workspaces[cwd]:
                        blocked = True
                        break
                    author = record["author"]
                    if author == "tool_call":
                        mentions, denied = matcher.restricted_paths(text)
                        bearing += int(mentions > 0)
                        restricted += int(denied > 0)
                    if cutoff:
                        stamp = _timestamp(record["ts"])
                        if stamp is None:
                            undated += 1
                            continue
                        if stamp >= cutoff:
                            late += 1
                            continue
                    if record["role"] == "user":
                        result = classify(MessageEnvelope("user", text, meta))
                        author = result.author.value
                        text = result.visible_text(text)
                    if not text.strip():
                        continue
                    key = f"{author}.{record['kind']}"
                    local[key] += 1
                    _note(hits, terms, text, key, first)
                if blocked or (bearing and restricted / bearing >= TOOL_PATH_SHARE):
                    counts["excluded"] += 1
                    continue
                if signature != _signature(files) or any(f.is_symlink() for f in files):
                    counts["changed"] += 1
                    continue
            except OSError:
                counts["changed"] += 1
                continue
            counts["undated"] += undated
            counts["after_cutoff"] += late
            if not local:
                counts["empty"] += 1
                continue
            counts["conversations"] += 1
            authors.update(local)
            for report, hit in zip(reports, hits, strict=True):
                for key, values in hit.items():
                    report[key].update(values)
    return {
        "source": "antigravity_transcripts",
        "conversations": counts["conversations"],
        "excluded": counts["excluded"],
        "changed": counts["changed"],
        "empty": counts["empty"],
        "undated": counts["undated"],
        "after_cutoff": counts["after_cutoff"],
        "turns": authors.total(),
        "by_author": authors,
        "terms": reports,
    }
