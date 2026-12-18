"""Zero-dependency default sink: deterministic Obsidian/Git-friendly Markdown files.

Each document becomes ``<root>/<kind>/<slug>-<key10>.md`` with YAML frontmatter
(JSON-quoted scalars, sorted keys, no timestamps) so re-delivery is byte-stable.
``<root>/.aitopsy/index.json`` maps delivery keys to paths, content hashes and the
written file hash; :mod:`aitopsy.sinks.vault_index` serializes writers across clients
and journals every change before a note is touched (``batch_save()`` coalesces the
index rewrites of a whole sync into one).

The sink overwrites or deletes a file only with positive ownership -- the index proves it
wrote exactly those bytes (``file_hash``) -- or when the file already holds exactly the
bytes it would write. Everything else belongs to the user:

* a note edited since it was written is never clobbered: the new version lands next to it
  as ``*.incoming.md`` and the receipt is ``REJECTED`` (``user_edit_conflict``); a sidecar
  the user edited is kept as well (``incoming_kept_user_edit``), and a retract leaves the
  edited note in place (``kept_user_edit``);
* when a new title moves a note, existing content at the new path is never overwritten
  (``REJECTED``, ``path_conflict``); the previous note is removed only after the new one
  is written and journaled, and is registered as an orphan if removing it fails;
* notes known only from the files themselves (the index was lost) or from a board
  receipt are *unproven*: never overwritten or deleted, adopted when byte-identical
  (``ownership_unproven`` otherwise), and a retract that would leave one live raises
  instead of confirming absence;
* links, special files and paths that would leave the vault are never written through,
  treated as documents or deleted.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from aitopsy.config import AitopsyConfig, SinkConfig
from aitopsy.domain.backend import (
    LookupMatch,
    ReceiptStatus,
    SinkCapabilities,
    SinkReceipt,
    VerifyResult,
)
from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import SinkError
from aitopsy.paths import AppPaths
from aitopsy.sinks.registry import (
    doc_body,
    document_hash,
    expand,
    receipt,
    safe_key,
)
from aitopsy.sinks.vault_index import INDEX_VERSION as INDEX_VERSION  # re-exported
from aitopsy.sinks.vault_index import (
    OBSERVED,
    RECEIPT,
    Seen,
    Txn,
    classify,
    digest,
    note_identity,
    proven,
    safe_rel,
    vault_store,
    write_atomic,
)

_SLUG = re.compile(r"[^a-z0-9]+")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FRONTMATTER_HASH = re.compile(r'^content_hash: "([0-9a-f]{64})"$', re.MULTILINE)

Entry = dict[str, Any]


def slugify(text: str, limit: int = 60) -> str:
    return _SLUG.sub("-", text.lower()).strip("-")[:limit].strip("-") or "doc"


def atomic_write_text(path: Path, text: str) -> None:
    """Every vault file (notes, sidecars, the index) is written through this name."""
    write_atomic(path, text)


def _write(path: Path, text: str) -> None:
    atomic_write_text(path, text)  # looked up per call, so a fixture can intercept writes


def provenance_tags(document: dict[str, Any]) -> list[str]:
    """``source_type:``/``evidence_date:``/``harness:`` tags from an envelope's provenance."""
    prov = document.get("provenance") if isinstance(document.get("provenance"), dict) else {}
    return [f"{k}:{prov[k]}" for k in ("source_type", "evidence_date", "harness") if prov.get(k)]


def render_markdown(delivery_key: str, document: dict[str, Any], content_hash: str) -> str:
    title = str(document.get("title") or "Untitled")
    meta = document.get("meta") if isinstance(document.get("meta"), dict) else {}
    prov = document.get("provenance") if isinstance(document.get("provenance"), dict) else {}
    tags = [*(meta.get("tags") if isinstance(meta.get("tags"), list) else ()),
            *provenance_tags(document)]
    front: dict[str, Any] = {
        "aitopsy_delivery_key": delivery_key,
        "artifact_id": document.get("artifact_id"),
        "content_hash": content_hash,
        "kind": document.get("kind"),
        "lane": document.get("lane"),
        "title": title,
        "tags": list(dict.fromkeys(tags)) or None,
        "source_type": prov.get("source_type"),
        "evidence_date": prov.get("evidence_date"),
        "harness": prov.get("harness"),
        "provenance_project": prov.get("project"),
    }
    if prov.get("source_type") == "canonical_doc":
        front["aliases"] = meta.get("aliases")
    lines = ["---"]
    for key in sorted(front):
        if front[key] is not None:
            lines.append(f"{key}: {json.dumps(front[key], ensure_ascii=False)}")
    body = doc_body(document).rstrip()
    lines += ["---", ""]
    if body.partition("\n")[0].strip() != f"# {title}":
        lines += [f"# {title}", ""]
    lines += [body, ""]
    return "\n".join(lines)


def _incoming_path(rel: str) -> str:
    return (rel[: -len(".md")] if rel.endswith(".md") else rel) + ".incoming.md"


def _without(entry: Entry, *names: str) -> Entry:
    return {k: v for k, v in entry.items() if k not in names}


class MarkdownVaultSink:
    capabilities = SinkCapabilities(
        upsert=True,
        retract=True,
        readback=True,
        lanes=(PrivacyLane.LOCAL_ONLY, PrivacyLane.PRIVATE),
    )

    def __init__(self, root: str | Path, *, sink_id: str = "markdown_vault") -> None:
        self.root = expand(root)
        self.sink_id = sink_id
        self._store = vault_store(self.root, _write)  # no file is touched until a write
        self._hints: dict[str, tuple[str, str | None]] = {}
        self._depth = 0
        self._wrote = False  # a write was attempted inside the current batch
        self._depth_lock = threading.Lock()

    @classmethod
    def from_config(
        cls, sink: SinkConfig, paths: AppPaths, config: AitopsyConfig | None = None
    ) -> MarkdownVaultSink:
        root = sink.destination or str(paths.state_dir / "vault")
        return cls(root, sink_id=str(sink.options.get("sink_id") or sink.kind))

    @property
    def index_path(self) -> Path:
        return self.root / ".aitopsy" / "index.json"

    # -- batching ----------------------------------------------------------------------------
    @contextlib.contextmanager
    def batch_save(self) -> Iterator[None]:
        """Fold the index once when the outermost batch closes instead of after every write.

        Every acknowledged write is journaled before its receipt is returned, so an abrupt
        exit inside a batch loses nothing. A failed final flush raises (attached as a note
        when another error is already propagating).
        """
        with self._depth_lock:
            self._depth += 1
        try:
            yield
        except BaseException as exc:
            if self._leave_batch():
                try:
                    self._store.flush()
                except Exception as flush:
                    exc.add_note(f"vault index flush also failed: {flush}")
            raise
        if self._leave_batch():
            self._store.flush()

    def _leave_batch(self) -> bool:
        """Leave one level; ``True`` when this closed the outermost batch that wrote."""
        with self._depth_lock:
            self._depth -= 1
            if self._depth:
                return False
            wrote, self._wrote = self._wrote, False
            return wrote

    def _batching(self) -> bool:
        """Whether a write runs inside a batch (and note that the batch wrote)."""
        with self._depth_lock:
            if self._depth:
                self._wrote = True
            return self._depth > 0

    def hydrate_index(self, delivery_key: str, remote_id: str | None,
                      content_hash: str | None = None) -> bool:
        """Remember the board's last receipted path for a key this vault does not index.

        Only a hint, used inside the next write of that key: a file still at that path that
        names the key is registered as an unproven entry, so a withdrawal can never report
        absence while it is live and it is never overwritten unless byte-identical.
        """
        safe_key(delivery_key)
        rel = safe_rel(remote_id)
        if rel is None or self._store.view().get(delivery_key) is not None:
            return False
        chash = content_hash if isinstance(content_hash, str) and _HEX64.match(
            content_hash) else None
        self._hints[delivery_key] = (rel, chash)
        return True

    # -- KnowledgeSink ------------------------------------------------------------------------
    def upsert(self, delivery_key: str, document: dict[str, Any]) -> SinkReceipt:
        safe_key(delivery_key)
        chash = document_hash(document)
        kind = slugify(str(document.get("kind") or "knowledge_doc"), 40)
        title = str(document.get("title") or "untitled")
        rel = f"{kind}/{slugify(title)}-{delivery_key[:10]}.md"
        text = render_markdown(delivery_key, document, chash)
        fresh: Entry = {"artifact_id": document.get("artifact_id"), "content_hash": chash,
                        "file_hash": digest(text.encode("utf-8")), "path": rel}
        with self._store.transaction(batched=self._batching()) as txn:
            entry = self._entry(txn, delivery_key)
            if entry is None:
                return self._first(txn, delivery_key, fresh, text)
            return self._update(txn, delivery_key, entry, fresh, text)

    def retract(self, delivery_key: str) -> SinkReceipt:
        safe_key(delivery_key)
        with self._store.transaction(batched=self._batching()) as txn:
            entry = self._entry(txn, delivery_key)
            if entry is None:  # the index (with every journaled change) is the ledger
                return receipt(self.sink_id, delivery_key, ReceiptStatus.RETRACTED,
                               absent=True)
            return self._withdraw(txn, delivery_key, entry)

    def lookup(self, delivery_key: str) -> LookupMatch | None:
        entry = self._store.view().get(delivery_key)
        if entry is None or not self._store.is_file(entry.get("path")):
            return None
        return LookupMatch(delivery_key, str(entry["path"]), entry.get("content_hash"))

    def verify(self, delivery_keys: Sequence[str]) -> VerifyResult:
        entries = self._store.view()
        missing: list[str] = []
        mismatched: list[str] = []
        for key in delivery_keys:
            entry = entries.get(key)
            if entry is None:
                missing.append(key)
                continue
            seen = self._store.inspect(entry.get("path"))
            if seen.state == "missing":
                # a withdrawal is only confirmed once no generated copy of it is left
                left = any(self._store.inspect(o.get("path")).state != "missing"
                           for o in self._orphans(entry))
                (mismatched if left else missing).append(key)
                continue
            found = (_FRONTMATTER_HASH.search(seen.data.decode("utf-8", errors="replace"))
                     if seen.data is not None else None)
            if (classify(seen, entry.get("file_hash"), proven(entry)) != "owned"
                    or found is None or found.group(1) != entry.get("content_hash")):
                mismatched.append(key)
        return VerifyResult(
            self.sink_id,
            ok=not missing and not mismatched,
            checked=len(delivery_keys),
            missing=tuple(missing),
            mismatched=tuple(mismatched),
        )

    # -- ownership ----------------------------------------------------------------------------
    @staticmethod
    def _orphans(entry: Entry) -> list[Entry]:
        return [o for o in entry.get("orphans") or () if isinstance(o, dict)]

    def _entry(self, txn: Txn, key: str) -> Entry | None:
        """The key's entry, or one registered (unproven) from the board's receipt hint."""
        hint = self._hints.pop(key, None)
        entry = txn.get(key)
        if entry is not None or hint is None:
            return entry
        rel, chash = hint
        seen = self._store.inspect(rel)
        ident = note_identity(seen.data) if seen.state == "file" and seen.data else None
        if ident is None or ident[0] != key:
            return None  # nothing (or someone else's file) is there: absent
        entry = {"artifact_id": ident[2], "content_hash": chash or ident[1],
                 "file_hash": None, "path": rel, "proof": RECEIPT}
        txn.set(key, entry)
        return entry

    def _first(self, txn: Txn, key: str, fresh: Entry, text: str) -> SinkReceipt:
        """A key the vault does not know yet."""
        rel = fresh["path"]
        target = self._store.inspect(rel)
        if target.state == "missing":
            self._write(txn, key, fresh, rel, text)
            return self._committed(key, fresh)
        if target.state == "file" and target.sha == fresh["file_hash"]:
            txn.set(key, fresh)  # exactly what this sink would write: provably its own
            return self._committed(key, fresh, adopted=True)
        ident = note_identity(target.data) if target.state == "file" and target.data else None
        if ident is not None and ident[0] == key:  # an unindexed copy of this very delivery
            entry: Entry = {"artifact_id": ident[2], "content_hash": ident[1],
                            "file_hash": None, "path": rel, "proof": OBSERVED}
            txn.set(key, entry)
            return self._conflict(txn, key, entry, "unproven", text)
        return receipt(self.sink_id, key, ReceiptStatus.REJECTED, None, None,
                       reason="path_conflict", conflict=rel)

    def _update(self, txn: Txn, key: str, entry: Entry, fresh: Entry,
                text: str) -> SinkReceipt:
        rel, current = fresh["path"], entry.get("path")
        seen = self._store.inspect(current)
        if current == rel and seen.sha == fresh["file_hash"]:
            return self._identical(txn, key, entry, fresh)
        state = classify(seen, entry.get("file_hash"), proven(entry))
        if state in ("edited", "unproven", "foreign"):
            return self._conflict(txn, key, entry, state, text, seen)
        adopt = False
        if rel != current:
            target = self._store.inspect(rel)
            if target.state == "file" and target.sha == fresh["file_hash"]:
                adopt = True
            elif target.state != "missing" and not self._owned_orphan(entry, rel, target):
                return receipt(self.sink_id, key, ReceiptStatus.REJECTED, current,
                               entry.get("content_hash"), reason="path_conflict", conflict=rel)
        after, kept = self._carry(entry, fresh, state)
        if adopt:
            txn.set(key, after)
        else:
            self._write(txn, key, after, rel, text)
        pending = self._sweep(txn, key, kept)
        detail: dict[str, Any] = {}
        if rel != current:
            detail["replaced"] = current
        if adopt:
            detail["adopted"] = True
        return self._committed(key, fresh, pending=pending, kept=kept, **detail)

    def _identical(self, txn: Txn, key: str, entry: Entry, fresh: Entry) -> SinkReceipt:
        """The note already holds exactly the bytes this version renders to."""
        after, kept = self._carry(entry, fresh, "owned")
        changed = after != entry
        if changed:
            txn.set(key, after)
        pending = self._sweep(txn, key, kept)
        detail = {"adopted": True} if not proven(entry) or entry.get(
            "file_hash") != fresh["file_hash"] else {}
        return self._committed(key, fresh, pending=pending, kept=kept,
                               unchanged=not changed, **detail)

    @staticmethod
    def _owned_orphan(entry: Entry, rel: str, seen: Seen) -> bool:
        return any(o.get("path") == rel and isinstance(o.get("file_hash"), str)
                   and seen.sha == o["file_hash"] for o in MarkdownVaultSink._orphans(entry))

    def _carry(self, entry: Entry, fresh: Entry, state: str) -> tuple[Entry, list[str]]:
        """The entry after ``fresh`` is in place: the files it retires become orphans.

        The previous note (when it moves) and an earlier sidecar are removed after the new
        note is journaled, and only while they still hold the bytes this sink wrote; a
        sidecar the user edited is left alone and reported.
        """
        rel = fresh["path"]
        orphans = [o for o in self._orphans(entry) if o.get("path") != rel]
        current = entry.get("path")
        if state == "owned" and current != rel:
            orphans.append({"file_hash": entry.get("file_hash"), "path": current})
        kept: list[str] = []
        side = entry.get("incoming")
        if isinstance(side, dict) and side.get("path") != rel:
            seen = self._store.inspect(side.get("path"))
            if seen.state == "file" and isinstance(side.get("file_hash"), str) \
                    and seen.sha == side["file_hash"]:
                orphans.append({"file_hash": side["file_hash"], "path": side["path"]})
            elif seen.state == "file":
                kept.append(str(side.get("path")))
        after = dict(fresh)
        if orphans:
            after["orphans"] = orphans
        return after, kept

    def _sweep(self, txn: Txn, key: str, kept: list[str]) -> list[str]:
        """Remove retired files that still hold this sink's bytes; report what is left."""
        entry = txn.get(key)
        if entry is None or "orphans" not in entry:
            return []
        left: list[Entry] = []
        pending: list[str] = []
        for item in self._orphans(entry):
            seen = self._store.inspect(item.get("path"))
            state = classify(seen, item.get("file_hash"), isinstance(item.get("file_hash"), str))
            if state == "owned":
                try:
                    self._store.remove_file(str(item["path"]))
                    continue
                except OSError:
                    state = "unproven"  # still there: stays registered
            if state == "unproven" or seen.unsafe:
                left.append(item)
                pending.append(str(item.get("path")))
            elif state != "missing":
                kept.append(str(item.get("path")))  # edited since, or replaced by a link
        if left != entry.get("orphans"):
            txn.set(key, {**entry, "orphans": left} if left else _without(entry, "orphans"))
        return pending

    def _write(self, txn: Txn, key: str, after: Entry, rel: str, text: str) -> None:
        """Journal the intent durably, then write; the outcome is journaled either way."""
        txn.begin(key, after, writes=[(rel, digest(text.encode("utf-8")))])
        try:
            self._store.write_file(rel, text)
        except BaseException:
            txn.abort(key)
            raise
        txn.commit(key)

    def _conflict(self, txn: Txn, key: str, entry: Entry, state: str, text: str,
                  seen: Seen | None = None) -> SinkReceipt:
        """Keep the current note; offer the new version beside it as ``*.incoming.md``."""
        reason = "user_edit_conflict" if state == "edited" else "ownership_unproven"
        detail: dict[str, Any] = {"reason": reason}
        current = safe_rel(entry.get("path"))
        if current is not None and (seen is None or seen.state != "foreign"):
            side = _incoming_path(current)
            data = text.encode("utf-8")
            mark = {"file_hash": digest(data), "path": side}
            have = self._store.inspect(side)
            known = entry.get("incoming") if isinstance(entry.get("incoming"), dict) else {}
            ours = (have.state == "file" and known.get("path") == side
                    and isinstance(known.get("file_hash"), str)
                    and have.sha == known["file_hash"])
            if have.state == "file" and have.sha == mark["file_hash"]:
                if known != mark:
                    txn.set(key, {**entry, "incoming": mark})
                detail["incoming"] = side
            elif have.state == "missing" or ours:
                self._write(txn, key, {**entry, "incoming": mark}, side, text)
                detail["incoming"] = side
            elif have.state == "file":
                detail["incoming"] = side
                detail["incoming_kept_user_edit"] = True
        else:
            detail["foreign"] = True
        return receipt(self.sink_id, key, ReceiptStatus.REJECTED, entry.get("path"),
                       entry.get("content_hash"), **detail)

    def _withdraw(self, txn: Txn, key: str, entry: Entry) -> SinkReceipt:
        files = [(entry.get("path"), entry.get("file_hash"), proven(entry))]
        files += [(o.get("path"), o.get("file_hash"), isinstance(o.get("file_hash"), str))
                  for o in self._orphans(entry)]
        remove: list[tuple[str, str]] = []
        kept: list[str] = []
        blocked: list[str] = []
        for rel, sha, is_proven in files:
            seen = self._store.inspect(rel)
            state = classify(seen, sha, is_proven)
            if state == "owned":
                remove.append((str(rel), str(sha)))
            elif state == "unproven" or seen.unsafe:
                blocked.append(str(rel))
            elif state != "missing":
                kept.append(str(rel))  # the user's now: edited, or replaced by a link
        if blocked:
            raise SinkError(
                "the withdrawal cannot be confirmed: the vault still holds a note this sink "
                "cannot prove it wrote. Remove or merge it by hand (or restore "
                ".aitopsy/index.json), then retry",
                details={"reason": "ownership_unproven", "paths": blocked})
        side = entry.get("incoming")
        if isinstance(side, dict):
            seen = self._store.inspect(side.get("path"))
            if seen.state == "file" and isinstance(side.get("file_hash"), str) \
                    and seen.sha == side["file_hash"]:
                remove.append((str(side["path"]), side["file_hash"]))
            elif seen.state == "file":
                kept.append(str(side.get("path")))
        if remove:
            txn.begin(key, None, deletes=remove)
            done: list[str] = []
            try:
                for rel, _sha in remove:
                    self._store.remove_file(rel)
                    done.append(rel)
            except BaseException:
                txn.abort(key)
                txn.set(key, self._residual(entry, done))
                raise
            txn.commit(key)
        else:
            txn.set(key, None)
        extra = {"kept": kept} if kept else {}
        return receipt(self.sink_id, key, ReceiptStatus.RETRACTED, entry.get("path"),
                       entry.get("content_hash"), kept_user_edit=entry.get("path") in kept,
                       **extra)

    def _residual(self, entry: Entry, removed: list[str]) -> Entry:
        """What a partly failed withdrawal leaves registered (so it is never confirmed)."""
        left = _without(entry, "incoming", "orphans")
        orphans = [o for o in self._orphans(entry) if o.get("path") not in removed]
        side = entry.get("incoming")
        if isinstance(side, dict) and side.get("path") not in removed:
            left["incoming"] = side
        if orphans:
            left["orphans"] = orphans
        return left

    def _committed(self, key: str, fresh: Entry, *, pending: list[str] | None = None,
                   kept: list[str] | None = None, **detail: Any) -> SinkReceipt:
        if pending:
            detail["orphans_pending"] = pending
        if kept:
            detail["kept"] = kept
        return receipt(self.sink_id, key, ReceiptStatus.COMMITTED, fresh["path"],
                       fresh["content_hash"], **detail)


__all__ = ["MarkdownVaultSink", "provenance_tags", "render_markdown", "slugify"]
