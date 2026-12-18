"""Shared actuator plumbing: strict unified diffs, content hashes, managed blocks.

``FilePatch`` carries only a unified diff plus base/new SHA-256 hashes, so the apply
engine reconstructs the new content by applying the diff strictly (every context and
removed line must match) and then re-verifies ``new_hash``.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass

from aitopsy.domain.change import FilePatch, PatchOp, PatchSet
from aitopsy.domain.utilization import ActuatorId
from aitopsy.errors import InvariantError

NO_EOL = "\\ No newline at end of file\n"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only, keeping terminators (unlike ``str.splitlines``)."""
    if not text:
        return []
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def make_diff(old: str | None, new: str | None, target: str) -> str:
    src = "/dev/null" if old is None else f"a/{target}"
    dst = "/dev/null" if new is None else f"b/{target}"
    out: list[str] = []
    for line in difflib.unified_diff(split_lines(old or ""), split_lines(new or ""), src, dst):
        out.append(line if line.endswith("\n") else line + "\n" + NO_EOL)
    return "".join(out)


def apply_diff(old: str, diff: str) -> str:
    """Apply ``diff`` to ``old`` strictly; raise :class:`InvariantError` on any mismatch."""
    src = split_lines(old)
    lines = split_lines(diff)
    out: list[str] = []
    pos = i = 0
    while i < len(lines):
        match = _HUNK_RE.match(lines[i])
        if match is None:
            i += 1
            continue
        old_start, old_len = int(match[1]), int(match[2] if match[2] is not None else 1)
        new_len = int(match[4] if match[4] is not None else 1)
        i += 1
        body: list[list[str]] = []
        seen_old = seen_new = 0
        while i < len(lines) and (seen_old < old_len or seen_new < new_len):
            line = lines[i]
            tag, text = line[:1], line[1:]
            if tag == "\\":
                body[-1][1] = body[-1][1].rstrip("\n")
            elif tag in (" ", "-", "+"):
                body.append([tag, text])
                seen_old += tag != "+"
                seen_new += tag != "-"
            else:
                raise InvariantError(f"malformed hunk line: {line!r}")
            i += 1
        if i < len(lines) and lines[i].startswith("\\"):
            body[-1][1] = body[-1][1].rstrip("\n")
            i += 1
        start = old_start - 1 if old_len else old_start
        if start < pos or start > len(src):
            raise InvariantError("hunk start out of order or beyond end of file")
        out.extend(src[pos:start])
        pos = start
        for tag, text in body:
            if tag in (" ", "-"):
                if pos >= len(src) or src[pos] != text:
                    raise InvariantError(f"diff context mismatch at line {pos + 1}")
                pos += 1
            if tag in (" ", "+"):
                out.append(text)
    out.extend(src[pos:])
    return "".join(out)


def file_patch(target: str, old: str | None, new: str | None) -> FilePatch:
    if old is None and new is None:
        raise ValueError("file_patch needs old or new content")
    op = PatchOp.CREATE if old is None else PatchOp.DELETE if new is None else PatchOp.MODIFY
    return FilePatch(
        target=target,
        op=op,
        base_hash=None if old is None else sha256_text(old),
        new_hash=None if new is None else sha256_text(new),
        unified_diff=make_diff(old, new, target),
    )


def build_patch_set(
    proposal_id: str, patches: tuple[FilePatch, ...], context_token_delta: int = 0
) -> PatchSet:
    digest = hashlib.sha256(proposal_id.encode())
    for patch in patches:
        digest.update(patch.target.encode() + b"\0" + patch.unified_diff.encode())
    return PatchSet(
        patch_set_id=f"ps-{digest.hexdigest()[:16]}",
        proposal_id=proposal_id,
        patches=patches,
        context_token_delta=context_token_delta,
    )


def managed_markers(block_id: str) -> tuple[str, str]:
    return f"<!-- aitopsy:begin {block_id} -->", f"<!-- aitopsy:end {block_id} -->"


def read_managed_block(text: str, block_id: str) -> str | None:
    begin, end = managed_markers(block_id)
    start = text.find(begin)
    stop = text.find(end, start + 1) if start >= 0 else -1
    if start < 0 or stop < 0:
        return None
    return text[start + len(begin) : stop].strip("\n")


def upsert_managed_block(text: str, block_id: str, body: str) -> str:
    """Replace (or append) the aitopsy-managed block, leaving user text untouched."""
    begin, end = managed_markers(block_id)
    block = f"{begin}\n{body.rstrip(chr(10))}\n{end}\n" if body.strip() else ""
    start = text.find(begin)
    stop = text.find(end, start + 1) if start >= 0 else -1
    if start >= 0 and stop >= 0:
        tail = text[stop + len(end) :]
        return text[:start] + block + (tail[1:] if tail.startswith("\n") else tail)
    if not block:
        return text
    sep = "" if not text or text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
    return text + sep + block


def estimate_tokens(text: str) -> int:
    return (len(text) + 3) // 4


@dataclass(frozen=True, slots=True)
class CompiledPatch:
    """Actuator output: the target actuator, its PatchSet, and human-facing notes."""

    actuator: ActuatorId
    patch_set: PatchSet
    notes: tuple[str, ...] = ()


__all__ = [
    "CompiledPatch",
    "apply_diff",
    "build_patch_set",
    "estimate_tokens",
    "file_patch",
    "make_diff",
    "managed_markers",
    "read_managed_block",
    "sha256_text",
    "split_lines",
    "upsert_managed_block",
]
