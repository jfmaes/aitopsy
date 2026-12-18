"""Recheck immutable, single-turn evidence after folding and before redelivery.

Grounding has two independent parts. :func:`cited_span` proves the bytes: the ref
resolves, digest-checks and is a quotable single turn. :func:`statement_support` proves
the wording: the generated statement keeps the values, polarity and outcome of what it
cites (:mod:`aitopsy.policy.support`). The compiler, rollups, re-enveloping and every
delivery run both, so an old queued envelope is held when its wording or its tier no
longer holds up. :func:`review_artifact` also holds a document whose citation repeats a
withdrawn turn of its own chat, live or in the version its run pinned
(:func:`withdrawn_repeat`), so a write queued before a withdrawal never reaches a sink.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from aitopsy.board import liveness_store as lstore
from aitopsy.board.suppressions import SuppressionIndex, artifact_evidence_refs
from aitopsy.config import AitopsyConfig
from aitopsy.domain.evidence import AuthorKind
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import AitopsyError, PolicyBlockedError
from aitopsy.evidence.authorship import peer_marker
from aitopsy.evidence.projection import ResolvedSpan
from aitopsy.evidence.projection_history import pin_row, pinned_turn_range, resolve_run_span
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.evidence.withdrawn_repeats import Repeats, proofs
from aitopsy.policy.identity import direct_self_report, hosts, identity_claim, safe_synthesis
from aitopsy.policy.pii import sanitize
from aitopsy.policy.support import (
    FOLLOWUP_TURNS,
    SUPPORTED,
    Evidence,
    SupportVerdict,
    check_support,
    reply_contests,
    withdrawn_by_followup,
)
from aitopsy.policy.support_tags import restore_labels, split_episode_tag


def quotable(span: ResolvedSpan) -> bool:
    return (
        len(span.author_kinds) == 1
        and span.author_kinds[0]
        not in (AuthorKind.SYSTEM, AuthorKind.HARNESS_INJECTED, AuthorKind.TOOL_CALL)
        and "thinking" not in span.message_kinds and "meta" not in span.message_kinds
    )


def cited_span(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection,
    run_id: str,
    ref: str,
    project: str | None,
) -> ResolvedSpan:
    span = resolve_run_span(conn, proj, run_id, ref, project_key=project, lane=PrivacyLane.PRIVATE)
    if not quotable(span):
        kind = "thinking" if "thinking" in span.message_kinds else (
            "multi_turn" if len(span.author_kinds) != 1 else "source")
        raise PolicyBlockedError("unsupported evidence type", details={"rule": f"grounding.{kind}"})
    # Older workers could quote an assistant immediately contradicted by the
    # user, or a typed instruction its author withdrew in the next typed message.
    # Only turns of this very same frozen version can disqualify it.
    conv = span.span_ref.conv_id
    nxt = span.span_ref.turn_end + 1
    pin = pin_row(conn, run_id, conv)
    if pin is not None and nxt < int(pin[4]):
        if span.author_kinds == (AuthorKind.HUMAN_TYPED,):
            later = pinned_turn_range(proj, str(pin[0]), nxt,
                                      min(nxt + FOLLOWUP_TURNS, int(pin[4])) - 1,
                                      binding=(pin, conv))
            if withdrawn_by_followup(span.text, [
                    (r["author_kind"], r["message_kind"], r["text"]) for r in later]):
                raise PolicyBlockedError("its author withdrew the cited instruction",
                                         details={"rule": "grounding.contested"})
        else:
            replies = pinned_turn_range(proj, str(pin[0]), nxt, nxt, binding=(pin, conv))
            if (replies and replies[0]["author_kind"] == AuthorKind.HUMAN_TYPED.value
                    and replies[0]["message_kind"] == "text"
                    and reply_contests(replies[0]["text"], span.context or span.text)):
                raise PolicyBlockedError("a typed correction disputes the cited turn",
                                         details={"rule": "grounding.contested"})
    return span


def typed_profile(text: str, spans: Sequence[ResolvedSpan]) -> bool:
    """A trusted label or a short clause cut from a longer prompt is insufficient."""
    return bool(spans) and all(
        span.complete_turn
        and span.author_kinds == (AuthorKind.HUMAN_TYPED,)
        and span.message_kinds == ("text",)
        and not peer_marker(span.text)
        and direct_self_report(text, span.text, span.text)
        for span in spans
    )


def span_evidence(span: ResolvedSpan) -> Evidence:
    """A verified span as support evidence: the excerpt plus its complete turn."""
    context = getattr(span, "context", "") or None
    authors = span.author_kinds
    return Evidence(
        span.text, context=context,
        offset=span.span_ref.char_start if context else None,
        author=authors[0].value if len(authors) == 1 else None,
    )


def checked_text(text: str, spans: Sequence[ResolvedSpan]) -> str:
    """Rendered ``text`` as its cited spans prove it was written, for checking only.

    The renderer defuses a literal label (``[human_verified`` reads ``(human_verified``);
    only an opening bound to a bracket of a cited excerpt or turn is restored
    (:func:`~aitopsy.policy.support_tags.restore_labels`). Rendered bytes never change.
    """
    return restore_labels(text, (t for span in spans
                                 for t in (span.text, getattr(span, "context", None)) if t))


def statement_support(statement: str, spans: Sequence[ResolvedSpan], *,
                      summary: bool = False) -> SupportVerdict:
    """Whether ``statement`` keeps the values, polarity and outcome of its ``spans``."""
    return check_support(statement, [span_evidence(span) for span in spans], summary=summary)


def grounded_statement(statement: str, spans: Sequence[ResolvedSpan]) -> bool:
    """Profile facts need a verbatim typed self-report; all else needs lexical support.

    Callers resolve and verify every cited span first (the compiler counts a missing
    span as ``unverified`` before asking). With no spans at all only the historical
    host rule applies, so this function never upgrades an unresolved citation.
    """
    if identity_claim(statement) or any(identity_claim(span.text) for span in spans):
        return typed_profile(statement, spans)
    if not safe_synthesis(statement, (span.text for span in spans)):
        return False
    return not spans or statement_support(statement, spans).supported


def artifact_tier(aid: str, title: str, body: str, spans: Sequence[ResolvedSpan]) -> str:
    """Honest tier of a compiled artifact: delivery review and re-envelope agree on it.

    Memory maps summarise and are never ``human_verified``; a profile document keeps the
    typed self-report tier (it is rendered verbatim); every other document is graded on
    the statement it renders (:func:`aitopsy.pipeline.provenance.evidence_tier`).
    """
    from aitopsy.pipeline import provenance

    tier = provenance.chat_tier(a for span in spans for a in span.author_kinds)
    if aid.startswith("ar_mm_"):
        return "chat_extract" if tier == "human_verified" else tier
    if identity_claim(title + "\n" + body) or any(identity_claim(s.text) for s in spans):
        return tier
    return provenance.evidence_tier(provenance.body_statement(body), spans)


def body_support(
    body: str, spans: Sequence[ResolvedSpan], *, memory_map: bool, bucket: str | None = None,
) -> SupportVerdict:
    """Re-check every synthesized line of a compiled body against its verified spans.

    A decision artifact's statement and rationale bullets are checked against all of
    its spans. A memory map's episode bullets must each be supported by one span, and
    its decision bullets by the spans together. Boilerplate lines carry no claim.
    """
    return _body_review(body, spans, memory_map=memory_map, bucket=bucket)[0]


_MAP_COUNT_RE = re.compile(r"Episodes distilled: \d{1,6}(?: of \d{1,6})?"
                           r"(?: \(bucket: (?P<name>.+)\))?")


def map_line_claim(line: str, *, bucket: str | None = None) -> str | None:
    """What a memory map's episode-section ``line`` claims (``None``: renderer boilerplate).

    The renderer writes the episode count and ``- [outcome/task] gist`` bullets. Only that
    exact tag, with a known outcome and task class, is the renderer's and is left out;
    any other line of the section, bulleted or not, is synthesized text to support.
    """
    count = _MAP_COUNT_RE.fullmatch(line.strip())
    if count:
        # A configured bucket may contain spaces or punctuation. Bind its entire
        # value to the draft or saved artifact. A standalone check without that
        # binding accepts only the older, short identifier form.
        name = count["name"]
        if name is None or (name == bucket and name.isprintable()):
            return None
        if bucket is None and re.fullmatch(r"[\w.:-]{1,64}", name):
            return None
    tagged = split_episode_tag(line)
    return tagged[1] if tagged else line


def _body_review(
    body: str, spans: Sequence[ResolvedSpan], *, memory_map: bool, bucket: str | None = None,
) -> tuple[SupportVerdict, str]:
    """Keep the first failing section so review can distinguish claims from explanations."""
    from aitopsy.pipeline import provenance

    sections = provenance.body_sections(body)
    evidence = [span_evidence(span) for span in spans]
    if memory_map:
        for key, single in (("", True), ("key decisions", False)):
            for raw in sections.get(key, []):
                line = map_line_claim(raw, bucket=bucket) if single else raw
                if line is None:
                    continue
                line = checked_text(line, spans)
                if single:
                    verdict = check_support(line, [])
                    for item in evidence:
                        verdict = check_support(line, [item], summary=True)
                        if verdict:
                            break
                else:
                    verdict = check_support(line, evidence)
                if not verdict:
                    return verdict, "summary"
        return SUPPORTED, ""
    statement = "\n".join(sections.get("", []))
    if not statement.strip():
        return SupportVerdict(False, "unrelated"), "statement"
    verdict = check_support(checked_text(statement, spans), evidence)
    if not verdict:
        return verdict, "statement"
    for line in sections.get("thinking & rationale", []):
        verdict = check_support(checked_text(line, spans), evidence)
        if not verdict:
            return verdict, "rationale"
    return SUPPORTED, ""


def withdrawn_repeat(conn: sqlite3.Connection, proj: sqlite3.Connection | None,
                     run_id: str | None, spans: Sequence[ResolvedSpan],
                     repeats: Callable[[str], Repeats]) -> str | None:
    """Why a resolved citation repeats withdrawn text of its own chat (``None``: none does).

    ``repeat``: a cited turn holds the complete text of a withdrawn turn of the same
    conversation, or its excerpt overlaps a suppressed citation, at current
    positions or in the version ``run_id`` pinned
    (:meth:`~aitopsy.evidence.withdrawn_repeats.Repeats.withholds_cited`, compared with the
    digest of each span's complete resolved turn). ``unproven``: what was withdrawn there
    cannot be proven (a damaged digest, an unreadable store or frozen version), so the
    conversation is withheld. ``repeats`` answers for one request; a conversation without
    a withdrawal reads nothing.
    """
    for span in spans:
        ref = span.span_ref
        held = repeats(ref.conv_id)
        if held.empty:
            continue
        if held.refused or not span.context:
            return "unproven"
        try:
            if held.withholds_cited(conn, proj, run_id, ref, [text_digest(span.context)]):
                return "repeat"
        except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
            return "unproven"
    return None


def profile_render_issue(
    conn: sqlite3.Connection, project: str | None, refs: list[str], spans: Sequence[ResolvedSpan],
    title: str, body: str, lane: PrivacyLane, *, config: AitopsyConfig | None = None,
    sent: Mapping[str, Any] | None = None, restamping: bool = False,
) -> str | None:
    """Recreate the entire private document from resolved evidence.

    I18 checks the stored attribution and wording even when a later withdrawal
    has blocked the document. Delivery separately checks the current holds.
    """
    from aitopsy.pipeline import delivery, provenance
    from aitopsy.pipeline.compile import render_body

    if not spans or lane is not PrivacyLane.PRIVATE or not typed_profile(spans[0].text, spans):
        return "profile"
    date, harness = provenance.evidence_context(conn, refs, spans=spans)
    prov = provenance.Provenance("human_verified", project, date, harness)
    san_kw, _ = delivery.scrub_kwargs(config or AitopsyConfig(), lane)
    statement = provenance.neutralize(sanitize(spans[0].text, **san_kw).text)
    expected = provenance.statement_title(statement, prov)
    pulled = [(ref, statement) for ref in refs]
    header = sanitize(prov.header(), **san_kw).text
    if restamping:
        # Only a byte-equivalent older document may acquire a verified stamp.
        _, evidence = provenance.split_body(body)
        title = provenance.stamp_title(title, prov)
        body = provenance.restamp_body(body, title, header, evidence=evidence)
    elif sent is not None and sent != {
        k: v for k, v in prov.as_dict().items() if v is not None
    }:
        return "attribution"
    if title != expected or body.rstrip() != render_body(
        expected, statement, pulled, header=header
    ).rstrip():
        return "profile_render"
    return None


def review_artifact(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection | None,
    aid: str,
    title: str,
    body: str,
    lane: PrivacyLane,
    *,
    config: AitopsyConfig | None = None,
    envelope: Mapping[str, Any] | None = None,
    suppressed: SuppressionIndex | None = None,
    restamping: bool = False,
    repeats: Callable[[str], Repeats] | None = None,
) -> list[ResolvedSpan]:
    """Re-establish support for old envelopes without trusting model-supplied labels.

    Unrelated programmatic sink traffic has no board evidence. It may never mint
    a profile. A personal statement must match the compiler's full document,
    including the title and evidence, not merely a sentence somewhere inside it.

    Withdrawals hold first (``grounding.suppressed``): the suppression index, then each
    resolved citation's same-chat repeats of withdrawn text, live or in the version the
    artifact's run pinned (:func:`withdrawn_repeat`; ``details.withdrawal`` is ``repeat``
    or ``unproven``). ``repeats`` is the caller's per-request proof of a conversation's
    repeats (default: proven here from ``suppressed``, once per conversation of this call).
    """
    from aitopsy.pipeline import classification, provenance

    row = conn.execute(
        "SELECT * FROM artifacts WHERE artifact_id=?", (aid,)
    ).fetchone()
    refs = artifact_evidence_refs(conn, aid) if row else []
    profile = identity_claim(title + "\n" + body)
    def hold(reason: str, **extra: str) -> PolicyBlockedError:
        return PolicyBlockedError("chat evidence needs review before delivery",
                                  details={"rule": f"grounding.{reason}", **extra})

    sent = (envelope or {}).get("provenance") or {}
    if not isinstance(sent, Mapping) or sent.get("source_type") == "canonical_doc":
        raise hold("authority")
    if row and row["status"] == "RETRACTED":
        raise hold("retracted")
    if not row or not refs:
        if profile or sent.get("source_type") == "human_verified" or (row and row["run_id"]):
            raise hold("no_evidence")
        return []
    if row["status"] not in ("VERIFIED", "PUBLISHED") or proj is None:
        raise hold("missing_projection")
    if (row["title"] != title or row["body_hash"] != hashlib.sha256(body.encode()).hexdigest()
            or (envelope is not None and any(envelope.get(k) != row[k]
                for k in ("project_key", "bucket", "kind", "version")))):
        raise hold("stale_envelope")
    sidx = suppressed or SuppressionIndex.load(conn)
    if (sidx.blocks_target("artifact", aid) or sidx.blocks_evidence(refs)
            or lstore.is_retracted(conn, row["project_key"], "artifact", aid)):
        raise hold("suppressed")
    try:
        spans = [cited_span(conn, proj, row["run_id"], ref, row["project_key"]) for ref in refs]
    except (AitopsyError, ValueError, KeyError) as exc:
        rule = exc.details.get("rule") if isinstance(exc, AitopsyError) else None
        if rule in ("grounding.thinking", "grounding.multi_turn", "grounding.source",
                    "grounding.contested"):
            raise
        raise hold("unresolved") from exc
    why = withdrawn_repeat(conn, proj, row["run_id"], spans,
                           repeats or proofs(conn, proj, sidx.ranges, sidx.span_refs))
    if why is not None:
        raise hold("suppressed", withdrawal=why)
    if any(span.privacy_lane.rank > lane.rank for span in spans):
        raise hold("lane")
    if lane is not PrivacyLane.PRIVATE:
        current = classification.current_lane(
            conn, config or AitopsyConfig(), refs, row["project_key"], lane, row["bucket"]
        )
        if current.rank > lane.rank:
            raise hold("lane")
    memory_map = aid.startswith("ar_mm_")
    profile_doc = profile or any(identity_claim(s.text) for s in spans)
    # Authorship is not verification: a paraphrase of typed turns is chat_extract.
    tier = artifact_tier(aid, title, body, spans)
    if envelope is not None:
        claimed = sent.get("source_type") if sent else None
        if claimed and claimed != tier:
            if not (claimed == "chat_extract" and tier == "human_verified"):
                raise hold("tier")
            tier = claimed  # an understated label is honest and is never upgraded here
        if any(f"[{other} " in title or f"[Provenance: source_type={other} " in body
               for other in provenance.TIERS if other != tier):
            raise hold("tier")
    if profile_doc:
        issue = profile_render_issue(
            conn, row["project_key"], refs, spans, title, body, lane, config=config,
            sent=sent if envelope is not None else None, restamping=restamping,
        )
        if issue:
            raise hold(issue)
    else:
        # Legacy summaries and headings can also have fabricated links. Check the
        # whole document so adding an "Evidence" heading cannot hide an invention.
        source_hosts = {name for span in spans for name in hosts(span.text)}
        source_hosts.update(hosts(str(row["project_key"] or "")))
        if not hosts(title + "\n" + body).issubset(source_hosts):
            raise hold("uncited_host")
        # Queued and older envelopes are re-read too: a changed value, a dropped
        # negation or an unsupported result never reaches a sink.
        verdict, section = _body_review(body, spans, memory_map=memory_map, bucket=row["bucket"])
        if not verdict:
            raise hold("unsupported", support=str(verdict.reason), section=section)
    return spans
