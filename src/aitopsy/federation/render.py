"""Canonical-document rendering: provenance stamping, CSS tokens, SVG summaries, registry cards.

Every rendered document is Markdown whose H1 and every H2 carry a chunk-surviving
provenance line::

    [Provenance: source_type=canonical_doc | repo=<slug> | path=<rel_path>
     | commit=<sha8> | date=<YYYY-MM-DD>]      (one line in the rendered document)

so any chunk a retriever returns still says where it came from. Untrusted text can never
spoof a stamp (provenance-looking literals are neutralized first).

* ``css_tokens``: a ``selector | token | value`` table of every custom property plus the
  verbatim stylesheet;
* ``svg``: a strict stdlib XML parse (any ``<!DOCTYPE`` / ``<!ENTITY`` is refused before
  parsing) reduced to viewBox, size, titles, gradients/stops, colour counts, element
  counts and the SHA-256 of the file -- never a raw path coordinate;
* ``registry``: a hand-maintained project registry split into one card per project plus a
  portfolio summary. Sections whose heading names a *confidential* term are hard-stripped
  with all their children, as is every remaining line that names one, and cards marked
  ``RESTRICTED`` are dropped; ``STATUS`` values feed the inactive-project set.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET  # DTD/ENTITY input is refused before parsing
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from aitopsy.federation.manifest import SourceSpec
from aitopsy.federation.sources import SourceDoc, slug
from aitopsy.pipeline.provenance import neutralize
from aitopsy.policy.restricted import RestrictedMatcher

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_BLOCK_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_CSS_DECL_RE = re.compile(r"(--[A-Za-z0-9_-]+)\s*:\s*([^;]+);")
_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla)\([^)]*\)")
_FIELD_RE = re.compile(r"^\s*[-*]?\s*\*\*(?P<key>[A-Z][A-Z /_-]{1,30}):\*\*\s*(?P<value>.*)$")
_RESTRICTED_MARK_RE = re.compile(r"\bRESTRICTED\b")


@dataclass(slots=True)
class RenderedDoc:
    doc_key: str
    title: str
    content: str
    source: SourceDoc
    bucket: str
    aliases: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    redactions: int = 0

    @property
    def spec(self) -> SourceSpec:
        return self.source.spec


def provenance_header(source: SourceDoc) -> str:
    commit = (source.git_commit or "")[:8] or "none"
    return (f"[Provenance: source_type=canonical_doc | repo={source.repo_slug} | "
            f"path={source.rel_path} | commit={commit} | date={source.date or 'unknown'}]")


def stamp_sections(markdown: str, header: str, fallback_title: str) -> str:
    """Neutralize spoofs, ensure an H1, and place ``header`` under the H1 and every H2."""
    lines = [neutralize(line) for line in markdown.splitlines()]
    out: list[str] = []
    fenced = False
    has_h1 = any(ln.startswith("# ") for ln in lines)
    if not has_h1:
        out += [f"# {fallback_title}", "", header, ""]
    for line in lines:
        if _FENCE_RE.match(line):
            fenced = not fenced
            out.append(line)
            continue
        out.append(line)
        if not fenced and (line.startswith("# ") or line.startswith("## ")):
            out += ["", header, ""]
    return "\n".join(out).strip() + "\n"


def _frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    fields = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            fields[key.strip().lower()] = value.strip().strip("\"'")
    return fields, text[match.end():]


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or None
    return None


def _title(source: SourceDoc, heading: str | None) -> str:
    base = (heading or PurePosixPath(source.rel_path).name).replace(": ", " - ")
    month = (source.date or "")[:7] or "undated"
    return f"[canonical_doc {month}] {base} ({source.repo_slug}/{source.rel_path})"[:480]


def _decode(source: SourceDoc) -> str:
    return source.content.decode("utf-8", errors="replace").replace("\r\n", "\n")


def render_markdown(source: SourceDoc) -> RenderedDoc:
    fields, body = _frontmatter(_decode(source))
    heading = _first_heading(body) or fields.get("title")
    content = stamp_sections(body, provenance_header(source),
                             heading or PurePosixPath(source.rel_path).name)
    return RenderedDoc(source.doc_key, _title(source, heading), content, source,
                       source.spec.bucket)


def render_text(source: SourceDoc) -> RenderedDoc:
    name = PurePosixPath(source.rel_path).name
    content = "\n".join([f"# {name}", "", provenance_header(source), "", "```text",
                         neutralize(_decode(source)).rstrip(), "```", ""])
    return RenderedDoc(source.doc_key, _title(source, name), content, source, source.spec.bucket)


def css_tokens(css: str) -> list[tuple[str, str, str]]:
    """``(selector, token, value)`` for every custom property declaration."""
    rows: list[tuple[str, str, str]] = []
    for selector, body in _CSS_BLOCK_RE.findall(_CSS_COMMENT_RE.sub("", css)):
        sel = " ".join(selector.split()).split("}")[-1].strip()
        for token, value in _CSS_DECL_RE.findall(body):
            rows.append((sel, token, " ".join(value.split())))
    return rows


def render_css_tokens(source: SourceDoc) -> RenderedDoc:
    css = _decode(source)
    name = PurePosixPath(source.rel_path).name
    header = provenance_header(source)
    table = ["| selector | token | value |", "| --- | --- | --- |"]
    table += [f"| `{s}` | `{t}` | `{v}` |" for s, t, v in css_tokens(css)]
    content = "\n".join([
        f"# Design tokens ({name})", "", header, "",
        "## Token table", "", header, "", *table, "",
        "## Verbatim stylesheet", "", header, "", "```css", neutralize(css).rstrip(), "```", "",
    ])
    return RenderedDoc(source.doc_key, _title(source, f"Design tokens ({name})"), content,
                       source, source.spec.bucket)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _norm_color(value: str) -> str | None:
    text = value.strip().lower()
    if text in ("", "none", "transparent", "currentcolor", "inherit") or text.startswith("url("):
        return None
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        return "#" + "".join(ch * 2 for ch in text[1:])
    return text if _COLOR_RE.fullmatch(text) or re.fullmatch(r"[a-z]+", text) else None


def svg_summary(data: bytes) -> dict[str, Any]:
    """Structural summary of an SVG (refuses DTD/entity declarations, never coordinates)."""
    text = data.decode("utf-8")
    lowered = text.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise ValueError("SVG with DOCTYPE/ENTITY declarations is refused")
    try:
        root = ET.fromstring(text)  # DTD/ENTITY declarations were refused above
    except ET.ParseError as exc:
        raise ValueError("malformed SVG document") from exc
    if _local(root.tag) != "svg":
        raise ValueError("not an SVG document")
    colors: Counter[str] = Counter()
    elements: Counter[str] = Counter()
    gradients: list[dict[str, Any]] = []
    titles: list[str] = []
    for el in root.iter():
        tag = _local(el.tag)
        elements[tag] += 1
        style = dict(
            (k.strip(), v.strip()) for k, _, v in
            (d.partition(":") for d in str(el.attrib.get("style", "")).split(";")) if k.strip()
        )
        for key in ("fill", "stroke", "stop-color", "color", "flood-color"):
            raw = el.attrib.get(key) or style.get(key)
            color = _norm_color(str(raw)) if raw else None
            if color:
                colors[color] += 1
        if tag in ("title", "desc", "text", "tspan") and (el.text or "").strip():
            titles.append(" ".join(str(el.text).split())[:160])
        if tag in ("linearGradient", "radialGradient"):
            stops = [{"offset": s.attrib.get("offset"),
                      "color": _norm_color(str(s.attrib.get("stop-color", ""))),
                      "opacity": s.attrib.get("stop-opacity")}
                     for s in el if _local(s.tag) == "stop"]
            gradients.append({"id": el.attrib.get("id"), "type": tag, "stops": stops})
    return {
        "viewBox": root.attrib.get("viewBox"), "width": root.attrib.get("width"),
        "height": root.attrib.get("height"), "titles": titles[:12],
        "gradients": gradients[:12], "colors": dict(colors.most_common(24)),
        "elements": dict(sorted(elements.items())),
        "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
    }


def render_svg(source: SourceDoc) -> RenderedDoc:
    info = svg_summary(source.content)
    name = PurePosixPath(source.rel_path).name
    header = provenance_header(source)
    lines = [f"# SVG asset {name}", "", header, "", "## Summary", "", header, "",
             f"- viewBox: `{info['viewBox']}`", f"- size: `{info['width']}` x `{info['height']}`",
             f"- sha256: `{info['sha256']}` ({info['bytes']} bytes)"]
    lines += [f"- text: {neutralize(t)}" for t in info["titles"]]
    lines += ["", "## Colours", "", header, ""]
    lines += [f"- `{c}` x{n}" for c, n in info["colors"].items()]
    lines += ["", "## Gradients", "", header, ""]
    for grad in info["gradients"]:
        stops = ", ".join(f"{s['offset']}={s['color']}" for s in grad["stops"])
        lines.append(f"- `{grad['id']}` ({grad['type']}): {stops}")
    lines += ["", "## Elements", "", header, ""]
    lines += [f"- `{tag}` x{n}" for tag, n in info["elements"].items()]
    return RenderedDoc(source.doc_key, _title(source, f"SVG asset {name}"),
                       "\n".join(lines).strip() + "\n", source, source.spec.bucket,
                       metadata={"svg_sha256": info["sha256"]})


# -- registry -------------------------------------------------------------------------
@dataclass(slots=True)
class RegistryCard:
    name: str
    group: str
    path: str
    lines: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    dropped: int = 0

    @property
    def status(self) -> str:
        return self.fields.get("STATUS", "")


@dataclass(slots=True)
class Registry:
    intro: list[str]
    cards: list[RegistryCard]
    stripped_sections: int = 0
    stripped_lines: int = 0


def parse_registry(text: str, matcher: RestrictedMatcher) -> Registry:
    """Cards per ``### name — path`` heading; confidential sections hard-stripped."""
    body = _COMMENT_RE.sub("", text)
    reg = Registry(intro=[], cards=[])
    group, card = "", None
    skip_group = skip_card = False
    for line in body.splitlines():
        if line.startswith("## ") and not line.startswith("### "):
            group = line[3:].strip()
            skip_group = matcher.confidential_hit(group)
            reg.stripped_sections += int(skip_group)
            card, skip_card = None, False
            continue
        if line.startswith("### "):
            card, skip_card = None, skip_group or matcher.confidential_hit(line)
            if skip_card:
                reg.stripped_sections += int(not skip_group)
                continue
            name, _, path = line[4:].partition(" — ")
            card = RegistryCard(name.strip(), group, path.strip())
            reg.cards.append(card)
            continue
        if skip_group or skip_card or line.startswith("# "):
            continue
        if matcher.confidential_hit(line):
            reg.stripped_lines += 1
            if card is not None:
                card.dropped += 1
            continue
        target = card.lines if card is not None else reg.intro
        target.append(line)
        match = _FIELD_RE.match(line)
        if card is not None and match:
            card.fields[match["key"].strip()] = match["value"].strip()
    kept = [c for c in reg.cards if not any(_RESTRICTED_MARK_RE.search(ln) for ln in c.lines)]
    reg.stripped_sections += len(reg.cards) - len(kept)
    reg.cards = kept
    return reg


def inactive_projects(reg: Registry, statuses: tuple[str, ...]) -> set[str]:
    wanted = tuple(s.lower() for s in statuses if s)
    if not wanted:
        return set()
    joined = "|".join(re.escape(w) for w in wanted)
    neg_re = re.compile(rf"\b(?:not|never|non)[-\s]+(?:{joined})\b")
    word_res = [re.compile(rf"\b{re.escape(w)}\b") for w in wanted]
    out: set[str] = set()
    for card in reg.cards:
        cleaned = neg_re.sub("", card.status.lower())
        if any(rx.search(cleaned) for rx in word_res):
            out.add(slug(card.name))
    return out


def render_registry(source: SourceDoc, matcher: RestrictedMatcher) -> list[RenderedDoc]:
    reg = parse_registry(_decode(source), matcher)
    spec, header = source.spec, provenance_header(source)
    inactive = inactive_projects(reg, spec.skip_registry_status)
    docs: list[RenderedDoc] = []
    rows = ["| project | group | status | purpose |", "| --- | --- | --- | --- |"]
    for card in reg.cards:
        purpose = card.fields.get("PURPOSE", "").replace("|", "/")[:160]
        rows.append(f"| {card.name} | {card.group} | {card.status or 'active'} | {purpose} |")
        if slug(card.name) in inactive:
            continue
        content = "\n".join([f"# {card.name}", "", header, "", f"Registry group: {card.group}",
                             "", *[neutralize(ln) for ln in card.lines]]).strip() + "\n"
        bucket = spec.bucket_by_card.get(card.name) or spec.bucket_by_group.get(card.group) \
            or spec.bucket
        docs.append(RenderedDoc(
            f"registry/{slug(card.name)}", _title(source, f"{card.name} registry card"),
            content, source, bucket, aliases=tuple(spec.card_aliases.get(card.name, ())),
            metadata={"registry_card": card.name, "registry_group": card.group},
            redactions=card.dropped,
        ))
    portfolio = "\n".join([
        "# Project portfolio", "", header, "", *[neutralize(ln) for ln in reg.intro if ln.strip()],
        "", "## Projects", "", header, "", *rows, "",
    ])
    docs.append(RenderedDoc("registry/portfolio", _title(source, "Project portfolio"),
                            portfolio, source, spec.bucket, aliases=spec.aliases,
                            metadata={"registry_cards": len(reg.cards),
                                      "stripped_sections": reg.stripped_sections},
                            redactions=reg.stripped_sections + reg.stripped_lines))
    return docs


def parser_for(source: SourceDoc) -> str:
    if source.spec.parser != "auto":
        return source.spec.parser
    suffix = PurePosixPath(source.rel_path).suffix.lower()
    return {".md": "markdown", ".markdown": "markdown", ".css": "css_tokens",
            ".svg": "svg"}.get(suffix, "text")


def render(source: SourceDoc, matcher: RestrictedMatcher) -> list[RenderedDoc]:
    """Rendered canonical documents for one collected source document."""
    kind = parser_for(source)
    if kind == "registry":
        return render_registry(source, matcher)
    renderer = {"css_tokens": render_css_tokens, "svg": render_svg,
                "markdown": render_markdown}.get(kind, render_text)
    doc = renderer(source)
    doc.aliases = source.spec.aliases  # curated per source; capped by the engine
    return [doc]


__all__ = [
    "Registry",
    "RegistryCard",
    "RenderedDoc",
    "css_tokens",
    "inactive_projects",
    "parse_registry",
    "parser_for",
    "provenance_header",
    "render",
    "stamp_sections",
    "svg_summary",
]
