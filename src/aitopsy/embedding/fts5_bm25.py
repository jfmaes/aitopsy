"""Zero-dependency lexical embedder: hashed TF-IDF projected into a dense vector.

Every token (and its character trigrams, at half weight) is hashed with BLAKE2b
into one of ``dimensions`` signed buckets, weighted ``(1 + ln tf) * idf`` and
L2-normalized. The output depends only on the text, the dimension count, and an
optional fitted IDF table, so vectors are reproducible across machines and runs.
:func:`lexical_search` adds SQLite FTS5 BM25 ranking for offline retrieval.

Search matching uses its own word rules (:func:`search_terms`, :func:`fts5_match`), so
the embedder's :func:`tokenize` -- and with it every stored vector -- never changes.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from aitopsy.domain.policy import PrivacyLane

EMBEDDER_VERSION = "fts5_bm25.v1"
_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Embedder tokens (ASCII words, ``_`` kept). Frozen: vectors depend on it."""
    return _TOKEN.findall(text.lower())


# -- search words ---------------------------------------------------------------------------
# A search word is a maximal run of letters, digits and combining marks, like the words of
# SQLite FTS5's ``unicode61`` tokenizer: ``_``, ``.``, ``/`` and ``-`` separate the
# components of identifiers and paths ("src/item_rollover.py" -> src, item, rollover,
# py), non-ASCII letters are words of their own ("café", "注文確認"), and case and Latin
# diacritics are folded on both sides of a comparison.
@functools.lru_cache(maxsize=1)
def _word_pattern() -> re.Pattern[str]:
    marks = "".join(
        re.escape(chr(c)) for c in range(0x300, 0x10000)
        if unicodedata.category(chr(c)).startswith("M")
    )
    return re.compile(rf"[^\W_](?:[^\W_]|[{marks}])*")


def fold(text: str) -> str:
    """Lower case without combining marks (``"Café"`` -> ``"cafe"``); ASCII is a fast path."""
    low = text.lower()
    if low.isascii():
        return low
    return "".join(c for c in unicodedata.normalize("NFKD", low) if not unicodedata.combining(c))


def search_terms(text: str) -> list[str]:
    """Folded search words of ``text`` in order (repeats kept)."""
    return _word_pattern().findall(fold(text))


def fts5_match(text: str) -> str:
    """An FTS5 ``OR`` of every distinct search word, each quoted (no query syntax).

    Words are passed unfolded: FTS5 applies its own case and diacritic folding, so a
    query and a stored document always agree. ``""`` when the text has no words.
    """
    words = dict.fromkeys(_word_pattern().findall(text.lower()))
    return " OR ".join(f'"{w}"' for w in words)


def word_spans(text: str) -> Iterable[tuple[int, int, str]]:
    """``(start, end, folded word)`` over the original ``text`` (for snippets)."""
    for match in _word_pattern().finditer(text):
        yield match.start(), match.end(), fold(match.group())


def _features(text: str, char_ngrams: int) -> Counter[str]:
    feats: Counter[str] = Counter()
    for token in tokenize(text):
        feats[token] += 1
        if char_ngrams and len(token) > char_ngrams:
            padded = f"<{token}>"
            for i in range(len(padded) - char_ngrams + 1):
                feats["#" + padded[i : i + char_ngrams]] += 1
    return feats


def _bucket(feature: str, dimensions: int) -> tuple[int, float]:
    digest = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
    return digest % dimensions, (1.0 if (digest >> 63) & 1 else -1.0)


class Fts5Bm25Embedder:
    embedder_id = "fts5_bm25"
    lane = PrivacyLane.PRIVATE  # computed in-process; nothing ever leaves the machine

    def __init__(
        self,
        dimensions: int = 256,
        *,
        idf: Mapping[str, float] | None = None,
        char_ngrams: int = 3,
    ) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self.dimensions = dimensions
        self.char_ngrams = char_ngrams
        self.idf: dict[str, float] = dict(idf or {})

    def fit(self, corpus: Iterable[str]) -> Fts5Bm25Embedder:
        """Learn smoothed IDF weights from ``corpus`` (changes the fingerprint)."""
        df: Counter[str] = Counter()
        n = 0
        for text in corpus:
            n += 1
            df.update(set(_features(text, self.char_ngrams)))
        self.idf = {f: math.log((n + 1) / (c + 1)) + 1.0 for f, c in df.items()}
        return self

    def fingerprint(self) -> str:
        idf_digest = hashlib.sha256(
            json.dumps(sorted(self.idf.items()), separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        material = f"{EMBEDDER_VERSION}|{self.dimensions}|{self.char_ngrams}|{idf_digest}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for feature, tf in _features(text, self.char_ngrams).items():
            weight = (1.0 + math.log(tf)) * self.idf.get(feature, 1.0)
            if feature.startswith("#"):
                weight *= 0.5
            idx, sign = _bucket(feature, self.dimensions)
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [round(v / norm, 8) for v in vec] if norm else vec

    def embed(self, texts: Sequence[str], *, label: Any | None = None) -> list[list[float]]:
        """In-process (``PRIVATE`` lane): ``label`` is accepted for ABI parity only."""
        return [self.embed_one(t) for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def fts5_available() -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
        finally:
            conn.close()
    except sqlite3.OperationalError:
        return False
    return True


def fts5_query(text: str) -> str:
    """Quote every token so user text can never inject FTS5 query syntax."""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(tokenize(text)))


def lexical_search(
    query: str, documents: Sequence[str], top_k: int = 10
) -> list[tuple[int, float]]:
    """Rank ``documents`` for ``query`` with FTS5 BM25 (cosine fallback without FTS5)."""
    match = fts5_query(query)
    if not match or not documents:
        return []
    if not fts5_available():
        embedder = Fts5Bm25Embedder().fit(documents)
        q = embedder.embed_one(query)
        scored = [(i, cosine(q, embedder.embed_one(d))) for i, d in enumerate(documents)]
        return sorted((s for s in scored if s[1] > 0), key=lambda s: (-s[1], s[0]))[:top_k]
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
        conn.executemany(
            "INSERT INTO docs (rowid, body) VALUES (?, ?)",
            [(i + 1, d) for i, d in enumerate(documents)],
        )
        rows = conn.execute(
            "SELECT rowid, bm25(docs) FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), rowid "
            "LIMIT ?",
            (match, top_k),
        ).fetchall()
    finally:
        conn.close()
    return [(int(rowid) - 1, -float(score)) for rowid, score in rows]


__all__ = [
    "EMBEDDER_VERSION",
    "Fts5Bm25Embedder",
    "cosine",
    "fold",
    "fts5_available",
    "fts5_match",
    "fts5_query",
    "lexical_search",
    "search_terms",
    "tokenize",
    "word_spans",
]
