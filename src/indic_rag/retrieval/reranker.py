"""Cross-encoder reranking of fused candidates.

A bi-encoder (dense) compares two independently computed vectors; a cross-encoder
reads query and passage *together*, which is far more accurate but costs one model
forward pass per (query, passage) pair -- so it only ever sees a short candidate list
from the hybrid retriever. Scores are sigmoid(logit) in [0, 1]; for bge-reranker-v2-m3
a clear match scores ~0.9+ and an unrelated passage ~0.0, which is what makes a
refusal threshold possible (see docs/DECISIONS.md D14).
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from indic_rag.chunking import Chunk
from indic_rag.retrieval.hybrid import Retriever
from indic_rag.retrieval.tokenize import tokenize
from indic_rag.retrieval.types import ChunkFilter, Hit

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to `query`, in [0, 1], higher = better."""
        ...


class OverlapReranker:
    """Deterministic fake for tests: share of query tokens present in the passage."""

    name = "overlap-fake"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(passages)
        return [len(q & set(tokenize(p))) / len(q) for p in passages]


class CrossEncoderReranker:
    """Local Hugging Face cross-encoder (default: BAAI/bge-reranker-v2-m3)."""

    def __init__(self, model_name: str, cache_folder: Path, *, batch_size: int = 8,
                 max_length: int = 512, device: str | None = None) -> None:
        self.name = model_name
        self.batch_size, self.max_length = batch_size, max_length
        self._cache_folder, self._device = str(cache_folder), device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker %s", self.name)
            self._model = CrossEncoder(self.name, cache_folder=self._cache_folder,
                                       device=self._device, max_length=self.max_length)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        # CrossEncoder.predict applies a sigmoid for single-logit models by default
        out = self._load().predict([(query, p) for p in passages], batch_size=self.batch_size,
                                   show_progress_bar=False)
        return [float(x) for x in out]


class ScoreCache:
    """SQLite cache of (reranker, query, passage) -> score. Reranker scores are
    deterministic and expensive (~0.5 s/pair on 4 CPUs), and evaluations repeat."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # the API answers from a thread pool; one connection, guarded by a lock
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS rr (key TEXT PRIMARY KEY, score REAL NOT NULL)")
        self._db.commit()

    @staticmethod
    def key(model: str, query: str, passage: str) -> str:
        return hashlib.sha256(f"{model}\x00{query}\x00{passage}".encode()).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            with self._lock:
                rows = self._db.execute(
                    f"SELECT key, score FROM rr WHERE key IN ({','.join('?' * len(part))})",
                    part).fetchall()
            out.update(rows)
        return out

    def put_many(self, items: dict[str, float]) -> None:
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO rr VALUES (?, ?)", list(items.items()))


class RerankedRetriever:
    """Wrap any retriever: fetch `candidates`, rescore with the cross-encoder, keep
    the best `k`. `Hit.score` becomes the reranker probability; `Hit.ranks` keeps the
    first-stage rank (key "first_stage") for tracing."""

    def __init__(self, base: Retriever, reranker: Reranker, chunks: Sequence[Chunk], *,
                 candidates: int = 10, cache: ScoreCache | None = None) -> None:
        self.base, self.reranker, self.candidates = base, reranker, candidates
        self._by_id = {c.chunk_id: c for c in chunks}
        self._cache = cache
        self.last_latency_ms = 0.0  # reranking time of the most recent call, for tracing

    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]:
        first = self.base.search(query, max(self.candidates, k), flt)[: self.candidates]
        if not first:
            return []
        started = time.perf_counter()
        passages = [self._by_id[h.chunk_id].index_text for h in first]
        scores = self._score(query, passages)
        self.last_latency_ms = (time.perf_counter() - started) * 1000
        order = sorted(range(len(first)), key=lambda i: (-scores[i], i))[:k]
        return [Hit(first[i].chunk_id, scores[i], rank, "rerank",
                    {**first[i].ranks, "first_stage": first[i].rank})
                for rank, i in enumerate(order, 1)]

    def _score(self, query: str, passages: list[str]) -> list[float]:
        if self._cache is None:
            return self.reranker.score(query, passages)
        keys = [ScoreCache.key(self.reranker.name, query, p) for p in passages]
        have = self._cache.get_many(keys)
        todo = [i for i, key in enumerate(keys) if key not in have]
        if todo:
            fresh = self.reranker.score(query, [passages[i] for i in todo])
            new = {keys[i]: s for i, s in zip(todo, fresh, strict=True)}
            self._cache.put_many(new)
            have.update(new)
        return [have[key] for key in keys]
