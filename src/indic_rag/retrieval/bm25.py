"""Okapi BM25 over chunks, written from scratch (no rank_bm25).

Why not a library: we need pre-filtering by metadata, deterministic tie-breaking,
a persisted format we control, and ~100 lines are easier to explain than a
dependency. Scale is tens of thousands of chunks, where a dict-of-postings index in
pure Python answers in a few milliseconds.

    score(q, d) = sum_t idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))        # never negative
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from indic_rag.chunking import Chunk, chunk_fingerprint
from indic_rag.retrieval.tokenize import tokenize
from indic_rag.retrieval.types import ChunkFilter, Hit

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
INDEX_FILE = "bm25.json.gz"


class StaleIndexError(RuntimeError):
    """The index was built from different chunks than the ones supplied."""


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunk_ids = [c.chunk_id for c in chunks]
        self.fingerprint = chunk_fingerprint(list(chunks))
        self._meta = [(c.regulator, c.doc_id, c.language, c.doc_type) for c in chunks]
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_len: list[int] = []
        for idx, chunk in enumerate(chunks):
            counts = Counter(tokenize(chunk.index_text))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((idx, tf))
        self._finalize()

    def _finalize(self) -> None:
        self.n_docs = len(self.chunk_ids)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

    # ----------------------------------------------------------------- search

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def _allowed(self, flt: ChunkFilter | None) -> set[int] | None:
        if flt is None or flt.is_empty:
            return None
        return {i for i, (reg, doc, lang, typ) in enumerate(self._meta)
                if (not flt.regulators or reg in flt.regulators)
                and (not flt.doc_ids or doc in flt.doc_ids)
                and (not flt.languages or lang in flt.languages)
                and (not flt.doc_types or typ in flt.doc_types)}

    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]:
        """Top-k chunks by BM25 score. Ties break on index order, so results are
        deterministic. Chunks with score 0 (no query term) are never returned."""
        terms = tokenize(query)
        if not terms or not self.n_docs or k <= 0:
            return []
        allowed = self._allowed(flt)
        scores: dict[int, float] = {}
        for term in dict.fromkeys(terms):  # unique, in query order (deterministic sums)
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for idx, tf in plist:
                if allowed is not None and idx not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(self.chunk_ids[i], s, rank, "bm25") for rank, (i, s) in enumerate(ranked, 1)]

    # ------------------------------------------------------------ persistence

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / INDEX_FILE
        payload = {
            "format": FORMAT_VERSION, "k1": self.k1, "b": self.b,
            "fingerprint": self.fingerprint, "chunk_ids": self.chunk_ids,
            "meta": self._meta, "doc_len": self.doc_len, "postings": self.postings,
        }
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, directory: Path, chunks: Sequence[Chunk] | None = None) -> BM25Index:
        """Load a saved index. If `chunks` is given, raise StaleIndexError when they
        differ from the ones the index was built from (re-chunked or re-parsed)."""
        path = directory / INDEX_FILE
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("format") != FORMAT_VERSION:
            raise StaleIndexError(f"unsupported BM25 index format {data.get('format')}")
        if chunks is not None and chunk_fingerprint(list(chunks)) != data["fingerprint"]:
            raise StaleIndexError("BM25 index does not match the current chunks; rebuild it")
        self = cls.__new__(cls)
        self.k1, self.b = data["k1"], data["b"]
        self.fingerprint = data["fingerprint"]
        self.chunk_ids = data["chunk_ids"]
        self._meta = [tuple(m) for m in data["meta"]]
        self.doc_len = data["doc_len"]
        self.postings = {t: [tuple(p) for p in pl] for t, pl in data["postings"].items()}
        self._finalize()
        return self
