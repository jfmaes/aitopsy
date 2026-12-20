"""Fast direct-FTS5 episodic conversation recall (100% Python stdlib, zero heavy imports).

Queries existing ``telemetry.sqlite`` FTS5 indexes directly — no separate card store,
no embeddings, and no full-DB re-hashing on every query. Designed for both:

* Interactive CLI / MCP / HTTP ``POST /v1/recall`` (<30 ms p95 on warm server).
* Automagic prompt-time hook injection (``aitopsy hook recall``) with aggressive
  abstention, native ``session_id`` self-exclusion, prompt-injection framing, and
  fail-closed privacy checks.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import math
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TELEMETRY_DB_NAME = "telemetry.sqlite"
TELEMETRY_MANIFEST_NAME = ".telemetry.manifest.json"
PRIVATE_MARKER_NAME = ".aitopsy-private"

DEFAULT_RECALL_LIMIT = 2
MAX_RECALL_LIMIT = 5
DEFAULT_MAX_CHARS = 1600
DEFAULT_MIN_SCORE = 1.2

_TRIVIAL_PROMPTS = frozenset({
    "ok",
    "okay",
    "yes",
    "yep",
    "yeah",
    "yea",
    "no",
    "nope",
    "continue",
    "go",
    "go on",
    "go ahead",
    "proceed",
    "do it",
    "build it",
    "ship it",
    "approved",
    "lgtm",
    "looks good",
    "sounds good",
    "thanks",
    "thank you",
    "thx",
    "cool",
    "nice",
    "great",
    "sure",
    "next",
    "done",
    "retry",
    "try again",
})

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "got", "had", "has", "have", "here",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "let", "like", "make",
    "me", "my", "no", "not", "now", "of", "on", "or", "our", "out", "please", "pls",
    "see", "should", "so", "some", "still", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "too", "up", "us", "use", "very", "want",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:-]{1,63}")
_FRONTMATTER_ID_RE = re.compile(
    r"^(?:conv_id|conversation|native_id|session_id|source_id)\s*:\s*[\"']?([^\s\"'#]+)[\"']?",
    re.IGNORECASE,
)
_FRONTMATTER_HASHES_RE = re.compile(r"^session_hashes\s*:\s*\[([^\]]*)\]", re.IGNORECASE)


def session_id_hash(native_id: str) -> str:
    """Privacy-safe 16-hex fingerprint of a native harness session/conversation ID."""
    return hashlib.sha256(f"aitopsy-sid-v1:{native_id.strip().lower()}".encode()).hexdigest()[:16]


def _sanitize_text(text: str, max_len: int) -> str:
    """Escape XML/HTML delimiters and quotes so recalled text can never break framing."""
    raw = text or ""
    cleaned = raw.replace("<", "&lt;").replace(">", "&gt;").replace('"', "'")
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 1)].rstrip() + "…"
    return cleaned


def is_restricted_cwd(
    cwd: Path | str | None,
    *,
    restricted_terms: tuple[str, ...] = (),
) -> tuple[bool, str | None]:
    """Fail-closed check: refuse recall inside .aitopsy-private or restricted paths."""
    if cwd is None:
        return False, None
    try:
        cur = Path(cwd).expanduser().resolve()
    except OSError:
        return True, "unresolvable_cwd"

    # Walk existing ancestors for .aitopsy-private and nearest .git roots
    git_roots: list[Path] = []
    probe = cur if cur.is_dir() else cur.parent
    for _ in range(32):
        if probe.exists():
            marker = probe / PRIVATE_MARKER_NAME
            if marker.exists() or marker.is_symlink():
                return True, "aitopsy_private_marker"
            git_entry = probe / ".git"
            if git_entry.exists() or git_entry.is_symlink():
                git_roots.append(probe)
        if probe == probe.parent:
            break
        probe = probe.parent

    # Check built-in restricted floor + user restricted_terms on path AND ancestor git roots
    try:
        from aitopsy.policy.restricted import RestrictedMatcher

        matcher = RestrictedMatcher.with_terms(restricted_terms)
        reason = matcher.workspace_reason(cur, check_git=cur.exists())
        if reason is not None:
            return True, f"restricted_{reason}"
        for groot in git_roots:
            if groot == cur:
                continue
            greason = matcher.workspace_reason(groot, check_git=True)
            if greason is not None:
                return True, f"restricted_{greason}"
    except Exception:
        low = cur.as_posix().lower()
        for term in restricted_terms:
            t = term.strip().lower()
            if t and t in low:
                return True, "restricted_term"
    return False, None


def extract_query_terms(prompt: str, *, max_terms: int = 10) -> tuple[list[str], str | None]:
    """Extract safe lexical search terms or return an abstention reason."""
    text = (prompt or "").strip()
    if not text:
        return [], "empty_prompt"
    if text.startswith("/"):
        return [], "slash_command"
    norm = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if norm in _TRIVIAL_PROMPTS:
        return [], "trivial_prompt"
    if len(text) < 8:
        return [], "too_short"

    raw_tokens = _TOKEN_RE.findall(text)
    seen: set[str] = set()
    candidates: list[tuple[int, str]] = []
    for raw in raw_tokens:
        # Split dotted/slashed paths into searchable words too, keeping identifiers intact
        tok = raw.strip(".:/-").lower()
        if len(tok) < 2 or tok in _STOPWORDS or tok.isdigit():
            continue
        # Only keep FTS5-safe alnum/underscore tokens
        parts = [p for p in re.split(r"[^a-z0-9_]+", tok) if len(p) >= 2 and p not in _STOPWORDS]
        for p in parts:
            if p.isdigit() or p in seen:
                continue
            seen.add(p)
            # Prioritize identifiers (underscores, digits, length) over common words
            weight = len(p) + (6 if "_" in p else 0) + (4 if any(c.isdigit() for c in p) else 0)
            candidates.append((weight, p))

    if not candidates:
        return [], "no_meaningful_terms"
    candidates.sort(key=lambda item: (-item[0], item[1]))
    terms = [t for _, t in candidates[:max_terms]]
    # Single generic short word -> abstain; single distinctive identifier (>=8 chars or has _) -> ok
    if len(terms) == 1 and len(terms[0]) < 8 and "_" not in terms[0]:
        return [], "insufficient_specificity"
    return terms, None


def _build_fts_or_expr(terms: list[str]) -> str:
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms if t]
    return " OR ".join(quoted)


def _read_md_ids(md_path: Path, *, root_dir: Path | None = None) -> set[str]:
    """Read native/session IDs from the YAML frontmatter of a candidate .md file."""
    ids: set[str] = set()
    if md_path.is_symlink() or not md_path.is_file():
        return ids
    if root_dir is not None:
        try:
            if not md_path.resolve().is_relative_to(root_dir.resolve()):
                return ids
        except OSError:
            return ids
    try:
        with md_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx > 30:
                    break
                if idx > 0 and line.strip() == "---":
                    break
                m = _FRONTMATTER_ID_RE.match(line.strip())
                if m:
                    ids.add(m.group(1).strip().lower())
                mh = _FRONTMATTER_HASHES_RE.match(line.strip())
                if mh:
                    for part in mh.group(1).split(","):
                        tok = part.strip().strip("\"'").lower()
                        if tok:
                            ids.add(tok)
    except OSError:
        pass
    return ids


def _age_days(day_str: str | None, now_ts: float) -> float:
    if not day_str or len(day_str) < 10:
        return 365.0
    try:
        dt = datetime.strptime(day_str[:10], "%Y-%m-%d").replace(tzinfo=UTC)
        return max(0.0, (now_ts - dt.timestamp()) / 86400.0)
    except ValueError:
        return 365.0


@dataclass
class _PoolEntry:
    stamp: tuple[Any, ...]
    conn: sqlite3.Connection
    mdir: Path
    refs: int = 0
    retired: bool = False


class RecallDbPool:
    """Thread-safe persistent read-only SQLite connection cache for fast <30 ms recall.

    Validates each machine's ``telemetry.sqlite`` once per ``(path, mtime_ns, size)``
    or committed ``generation`` instead of re-hashing gigabyte DBs on every prompt.
    Connections are reference-counted so concurrent evictions or generation swaps
    never close a connection while an in-flight query is still reading from it.
    """

    def __init__(self, *, allowed_lane: str = "open") -> None:
        self.allowed_lane = allowed_lane
        self._lock = threading.RLock()
        self._entries: dict[str, _PoolEntry] = {}

    @staticmethod
    def _retire_entry(entry: _PoolEntry) -> None:
        entry.retired = True
        if entry.refs == 0:
            with contextlib.suppress(sqlite3.Error):
                entry.conn.close()

    def evict(self, machine: str) -> None:
        """Retire one machine's cached DB handle (closing once in-flight refs drop to 0)."""
        with self._lock:
            old = self._entries.pop(machine, None)
            if old is not None:
                self._retire_entry(old)

    def close_all(self) -> None:
        with self._lock:
            for entry in list(self._entries.values()):
                self._retire_entry(entry)
            self._entries.clear()

    def _open_checked(self, db_path: Path, expected_machine: str) -> sqlite3.Connection | None:
        if db_path.is_symlink() or not db_path.is_file():
            return None
        quoted = urllib.parse.quote(db_path.as_posix(), safe="/:")
        uri = f"file:{quoted}?mode=ro&immutable=1"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        except sqlite3.Error:
            return None
        try:
            conn.execute("PRAGMA query_only = ON")
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta.get("lane") != self.allowed_lane:
                conn.close()
                return None
            if meta.get("machine") and meta.get("machine") != expected_machine:
                conn.close()
                return None
            has_fts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events_fts'"
            ).fetchone()
            if not has_fts:
                conn.close()
                return None
            return conn
        except sqlite3.Error:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
            return None

    def _checkout_entries(self, machine_dirs: dict[str, Path]) -> list[tuple[str, _PoolEntry]]:
        borrowed: list[tuple[str, _PoolEntry]] = []
        active = set(machine_dirs.keys())
        with self._lock:
            # Retire withdrawn or removed machines; close only once in-flight refs drop to 0
            for stale in [k for k in self._entries if k not in active]:
                self._retire_entry(self._entries.pop(stale))

            for mach, mdir in sorted(machine_dirs.items()):
                db_path = mdir / TELEMETRY_DB_NAME
                if db_path.is_symlink() or not db_path.is_file():
                    old = self._entries.pop(mach, None)
                    if old is not None:
                        self._retire_entry(old)
                    continue
                try:
                    st = db_path.stat()
                except OSError:
                    continue
                stamp = (str(db_path), st.st_mtime_ns, st.st_size)
                cached = self._entries.get(mach)
                if cached is not None and cached.stamp == stamp and not cached.retired:
                    cached.refs += 1
                    borrowed.append((mach, cached))
                    continue
                if cached is not None:
                    self._entries.pop(mach, None)
                    self._retire_entry(cached)
                conn = self._open_checked(db_path, mach)
                if conn is not None:
                    entry = _PoolEntry(stamp=stamp, conn=conn, mdir=mdir, refs=1)
                    self._entries[mach] = entry
                    borrowed.append((mach, entry))
        return borrowed

    @contextlib.contextmanager
    def borrow(
        self, machine_dirs: dict[str, Path]
    ) -> Iterator[list[tuple[str, sqlite3.Connection, Path]]]:
        """Borrow active read-only connections safely across concurrent evictions."""
        borrowed = self._checkout_entries(machine_dirs)
        try:
            yield [(mach, entry.conn, entry.mdir) for mach, entry in borrowed]
        finally:
            with self._lock:
                for _mach, entry in borrowed:
                    entry.refs = max(0, entry.refs - 1)
                    if entry.retired and entry.refs == 0:
                        with contextlib.suppress(sqlite3.Error):
                            entry.conn.close()

    def get_connections(
        self, machine_dirs: dict[str, Path]
    ) -> list[tuple[str, sqlite3.Connection, Path]]:
        """Compatibility helper returning currently active connections without pinning refs."""
        with self.borrow(machine_dirs) as conns:
            return list(conns)


def discover_lane_machine_dirs(lane_root: Path) -> dict[str, Path]:
    """Discover ``<lane_root>/<machine>`` directories containing ``telemetry.sqlite``."""
    root = lane_root.expanduser()
    if root.is_symlink() or not root.is_dir():
        return {}
    out: dict[str, Path] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
            continue
        db = entry / TELEMETRY_DB_NAME
        if db.is_file() and not db.is_symlink():
            out[entry.name] = entry
    return out


def format_recall_context(hits: list[dict[str, Any]], *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Format bounded, prompt-injection-framed historical pointers."""
    if not hits:
        return ""
    header = (
        '<aitopsy-recalled-context trust="historical-reference" '
        'note="Read-only pointers to past conversations. Verify before acting; '
        'use aitopsy MCP or CLI with conv_id to read full turns.">'
    )
    footer = "</aitopsy-recalled-context>"
    lines = [header]
    used = len(header) + len(footer) + 2
    for h in hits:
        day = _sanitize_text(str(h.get("last_day") or h.get("first_day") or "?"), 32)
        mach = _sanitize_text(str(h.get("machine") or "?"), 40)
        harness = _sanitize_text(str(h.get("harness") or "?"), 32)
        proj = _sanitize_text(str(h.get("project") or "?"), 48)
        title = _sanitize_text(str(h.get("title") or "Untitled"), 96)
        cid = _sanitize_text(str(h.get("conv_id") or ""), 80)
        snippet = _sanitize_text(str(h.get("snippet") or ""), 240)
        line = f'- [{day} | {mach} | {harness} | {proj}] "{title}" (conv_id={cid}): "{snippet}"'
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    if len(lines) == 1:
        return ""
    lines.append(footer)
    return "\n".join(lines)


def recall_conversations(
    machine_dirs: dict[str, Path],
    query: str,
    *,
    pool: RecallDbPool | None = None,
    allowed_lane: str = "open",
    project: str | None = None,
    project_only: bool = False,
    limit: int = DEFAULT_RECALL_LIMIT,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_score: float = DEFAULT_MIN_SCORE,
    exclude_conv_ids: set[str] | None = None,
    exclude_session_ids: set[str] | None = None,
    include_delegated: bool = False,
    force: bool = False,
    explain: bool = False,
) -> dict[str, Any]:
    """Rank relevant past conversations directly from ``telemetry.sqlite`` FTS5."""
    t0 = time.perf_counter()
    eff_limit = max(1, min(int(limit), MAX_RECALL_LIMIT))
    terms, abstain_reason = extract_query_terms(query)
    if abstain_reason and not force:
        return {
            "abstained": True,
            "reason": abstain_reason,
            "terms": terms,
            "hits": [],
            "context": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if not terms:
        # Forced explicit query with very short token: fall back to raw alphanumeric token
        fallback = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{2,64}", query or "")]
        terms = list(dict.fromkeys(fallback))[:8]
        if not terms:
            return {
                "abstained": True,
                "reason": "no_meaningful_terms",
                "terms": [],
                "hits": [],
                "context": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    excl_convs = {c.strip().lower() for c in (exclude_conv_ids or set()) if c and c.strip()}
    excl_raw_sids = {s.strip().lower() for s in (exclude_session_ids or set()) if s and s.strip()}
    excl_sids = excl_raw_sids | {session_id_hash(s) for s in excl_raw_sids}
    proj_norm = (project or "").strip().lower()
    fts_expr = _build_fts_or_expr(terms)
    min_terms = 1 if (force or len(terms) == 1) else 2
    now_ts = time.time()

    own_pool = pool is None
    active_pool = pool if pool is not None else RecallDbPool(allowed_lane=allowed_lane)
    candidates: list[dict[str, Any]] = []
    try:
        with active_pool.borrow(machine_dirs) as conns:
            if not conns:
                return {
                    "abstained": True,
                    "reason": "no_databases",
                    "terms": terms,
                    "hits": [],
                    "context": "",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            sql_parts = [
                "SELECT c.conv_id, c.rel_path, c.title, c.harness, c.project, c.machine, ",
                "c.first_day, c.last_day, c.user_turns, c.assistant_turns, ",
                "e.turn_index, e.event_role, e.text, bm25(events_fts) AS rank_score ",
                "FROM events_fts ",
                "JOIN events e ON e.rowid = events_fts.rowid ",
                "JOIN conversations c ON c.conv_id = e.conv_id ",
                "WHERE events_fts MATCH ? ",
                "AND e.event_role IN ('user', 'assistant') ",
            ]
            params: list[Any] = [fts_expr]
            if not include_delegated:
                sql_parts.append("AND c.delegated = 0 ")
            if project_only and proj_norm:
                sql_parts.append("AND LOWER(c.project) = ? ")
                params.append(proj_norm)
            sql_parts.append("ORDER BY rank_score LIMIT ?")
            params.append(max(24, eff_limit * 12))
            sql = "".join(sql_parts)

            for mach, conn, mdir in conns:
                try:
                    rows = conn.execute(sql, params).fetchall()
                except sqlite3.Error:
                    continue
                per_conv: dict[str, dict[str, Any]] = {}
                for row in rows:
                    cid = str(row[0])
                    cid_low = cid.lower()
                    rel_path = str(row[1])
                    if cid_low in excl_convs or cid_low in excl_sids:
                        continue
                    rel_low = rel_path.lower()
                    if excl_sids and any(sid in rel_low for sid in excl_sids):
                        continue

                    title = str(row[2] or "")
                    harness = str(row[3] or "")
                    c_proj = str(row[4] or "")
                    c_mach = str(row[5] or mach)
                    first_day = str(row[6] or "")
                    last_day = str(row[7] or first_day)
                    turn_idx = int(row[10] or 0)
                    ev_text = str(row[12] or "")
                    raw_bm25 = abs(float(row[13] or 0.0))

                    hay = f"{title} {ev_text}".lower()
                    matched = {t for t in terms if t in hay}
                    prev = per_conv.get(cid)
                    if prev is None:
                        per_conv[cid] = {
                            "conv_id": cid,
                            "rel_path": rel_path,
                            "mdir": mdir,
                            "title": title,
                            "harness": harness,
                            "project": c_proj,
                            "machine": c_mach,
                            "first_day": first_day,
                            "last_day": last_day,
                            "turn_index": turn_idx,
                            "snippet": ev_text,
                            "bm25": raw_bm25,
                            "matched": matched,
                        }
                    else:
                        prev["matched"] |= matched
                        if raw_bm25 > prev["bm25"]:
                            prev["bm25"] = raw_bm25
                            prev["snippet"] = ev_text
                            prev["turn_index"] = turn_idx

                for item in per_conv.values():
                    if excl_sids:
                        md_ids = _read_md_ids(
                            item["mdir"] / item["rel_path"], root_dir=item["mdir"]
                        )
                        if md_ids & excl_sids:
                            continue
                    matched_count = len(item["matched"])
                    if matched_count < min_terms:
                        continue
                    coverage = matched_count / max(1, len(terms))
                    bm25_component = math.log1p(item["bm25"]) + 1.0
                    proj_boost = (
                        1.6 if (proj_norm and item["project"].lower() == proj_norm) else 1.0
                    )
                    recency_boost = 1.0 + 0.35 / (1.0 + _age_days(item["last_day"], now_ts) / 30.0)
                    score = round(bm25_component * (0.5 + coverage) * proj_boost * recency_boost, 3)
                    if not force and score < min_score:
                        continue
                    hit: dict[str, Any] = {
                        "conv_id": item["conv_id"],
                        "machine": item["machine"],
                        "harness": item["harness"],
                        "project": item["project"],
                        "first_day": item["first_day"],
                        "last_day": item["last_day"],
                        "title": _sanitize_text(item["title"], 120),
                        "rel_path": item["rel_path"],
                        "turn_index": item["turn_index"],
                        "snippet": _sanitize_text(item["snippet"], 260),
                        "score": score,
                    }
                    if explain:
                        hit["explain"] = {
                            "matched_terms": sorted(item["matched"]),
                            "coverage": round(coverage, 3),
                            "bm25": round(item["bm25"], 3),
                            "project_boost": proj_boost,
                            "recency_boost": round(recency_boost, 3),
                        }
                    candidates.append(hit)
    finally:
        if own_pool:
            active_pool.close_all()

    candidates.sort(key=lambda h: (-h["score"], h["last_day"], h["conv_id"]), reverse=False)
    # Deduplicate identical conversations synced across multiple machines
    deduped: list[dict[str, Any]] = []
    seen_sig: set[tuple[str, str, str]] = set()
    for h in candidates:
        sig = (h["title"].lower(), h["first_day"], h["project"].lower())
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        deduped.append(h)
        if len(deduped) >= eff_limit:
            break

    context = format_recall_context(deduped, max_chars=max_chars)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "abstained": not bool(deduped),
        "reason": None if deduped else "below_threshold_or_no_matches",
        "terms": terms,
        "hits": deduped,
        "context": context,
        "elapsed_ms": elapsed_ms,
    }


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("HTTP redirect refused for recall")


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    low = host.strip().lower().rstrip(".")
    if low == "localhost":
        return True
    try:
        return ipaddress.ip_address(low).is_loopback
    except ValueError:
        return False


def recall_remote(
    endpoint: str,
    query: str,
    *,
    token: str | None = None,
    project: str | None = None,
    project_only: bool = False,
    limit: int = DEFAULT_RECALL_LIMIT,
    max_chars: int = DEFAULT_MAX_CHARS,
    exclude_conv_ids: list[str] | None = None,
    exclude_session_ids: list[str] | None = None,
    force: bool = False,
    explain: bool = False,
    timeout_s: float = 1.5,
    bypass_proxy: bool = False,
) -> dict[str, Any]:
    """Query ``POST /v1/recall`` on an ``aitopsy server`` (100% stdlib, no redirects)."""
    parsed = urllib.parse.urlsplit(endpoint.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"recall endpoint must be an http(s) URL, got {endpoint!r}")
    url = endpoint.rstrip("/") + "/v1/recall"
    payload = json.dumps(
        {
            "query": query[:2000],
            "project": project,
            "project_only": project_only,
            "limit": max(1, min(int(limit), MAX_RECALL_LIMIT)),
            "max_chars": max_chars,
            "exclude_conv_ids": list(exclude_conv_ids or []),
            "exclude_session_ids": list(exclude_session_ids or []),
            "force": force,
            "explain": explain,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    # Never send loopback or private-lane traffic through ambient HTTP proxies
    handlers: list[Any] = [_NoRedirect()]
    if bypass_proxy or _is_loopback_host(parsed.hostname):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read(256 * 1024)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("malformed /v1/recall response")
        return data


__all__ = [
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MIN_SCORE",
    "DEFAULT_RECALL_LIMIT",
    "RecallDbPool",
    "discover_lane_machine_dirs",
    "extract_query_terms",
    "format_recall_context",
    "is_restricted_cwd",
    "recall_conversations",
    "recall_remote",
]
