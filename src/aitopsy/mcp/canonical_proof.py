"""Prove a Markdown copy of a canonical document against its committed source (read-only).

A Markdown vault note and its index are both editable, so neither can prove that a
canonical note still shows what was federated. The proof re-reads the authorized
record instead: the committed blob named by the ``canonical_docs`` row (``git cat-file``;
the working-tree file only for a document federated from the working tree), which must
hash to the recorded ``blob_hash``; it then renders that blob exactly as
``federate-specs`` does (renderer chosen by file type, registry cards by their
``registry/`` key, the current restricted matcher and the row's lane for scrubbing) and
requires the note's title and body to be identical. Any edit, a changed source or a
renderer this proof cannot reproduce fails closed (the document is withheld, never shown
altered). It runs only for canonical answers about to be returned, so a query reads at
most a page of committed blobs.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig
from aitopsy.domain.policy import PrivacyLane


def _strip_confidential(text: str, matcher: Any) -> str:
    """``federate-specs``' line rule: a line naming a confidential term is dropped."""
    kept = [line for line in text.splitlines() if not matcher.confidential_hit(line)]
    return "\n".join(kept) + ("\n" if text.endswith("\n") else "")


def _commit_date(workspace: str, commit: str, rel: str) -> str | None:
    from aitopsy.federation.sources import _git  # the federation's hardened git runner

    out = _git(Path(workspace), "log", "-1", "--format=%cs", commit, "--", rel)
    if out is None:
        return None
    return str(out).strip() or None


def source_bytes(row: sqlite3.Row) -> bytes | None:
    """The committed (or recorded working-tree) source, only if it still hashes to the row."""
    from aitopsy.federation.sources import read_committed, read_worktree_file

    workspace, rel, commit = row["workspace"], row["rel_path"], row["git_commit"]
    if not workspace or not rel:
        return None
    data = (read_committed(str(workspace), str(commit), str(rel)) if commit
            else read_worktree_file(str(workspace), str(rel)))
    if data is None or hashlib.sha256(data).hexdigest() != row["blob_hash"]:
        return None
    return data


def rendered_matches(row: sqlite3.Row, title: str, body: str, front: dict[str, Any],
                     config: AitopsyConfig) -> bool:
    """The note's ``title``/``body`` equal a fresh rendering of the row's committed source."""
    from aitopsy.federation.manifest import SourceSpec
    from aitopsy.federation.render import render
    from aitopsy.federation.sources import SourceDoc
    from aitopsy.pipeline import delivery
    from aitopsy.policy.pii import sanitize
    from aitopsy.policy.restricted import matcher_for

    data = source_bytes(row)
    if data is None:
        return False
    commit, rel = row["git_commit"], str(row["rel_path"])
    date = (_commit_date(str(row["workspace"]), str(commit), rel) if commit
            else front.get("evidence_date"))
    doc_key = str(row["doc_key"])
    spec = SourceSpec(index=0, parser="registry" if doc_key.startswith("registry/") else "auto")
    source = SourceDoc(f"{row['repo_slug']}/{rel}", str(row["repo_slug"]), rel, data, spec,
                       str(commit) if commit else None, str(date) if date else None,
                       "git" if commit else "file", row["project_key"], str(row["workspace"]))
    matcher = matcher_for(config)
    lane = PrivacyLane(str(row["lane"]))
    san_kw, _ = delivery.scrub_kwargs(config, lane)
    for rendered in render(source, matcher):
        if rendered.doc_key != doc_key:
            continue
        content = _strip_confidential(sanitize(rendered.content, **san_kw).text, matcher)
        want = sanitize(rendered.title, **san_kw).text
        return want == title and content.rstrip() == body.rstrip()
    return False


__all__ = ["rendered_matches", "source_bytes"]
