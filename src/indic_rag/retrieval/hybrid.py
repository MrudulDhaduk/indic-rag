"""Hybrid retrieval: fuse BM25 and dense rankings with Reciprocal Rank Fusion.

RRF scores a chunk by  sum_i  w_i / (k + rank_i)  over the rankings it appears in.
It uses only ranks, so it needs no score calibration between BM25 (unbounded) and
cosine similarity (-1..1) -- the reason it is the default fusion in hybrid search
engines. k=60 (Cormack et al., 2009) damps the head: with a small k, rank 1 would
dominate; with a large k, all ranks count nearly equally.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from indic_rag.retrieval.types import ChunkFilter, Hit

log = logging.getLogger(__name__)


class Retriever(Protocol):
    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]: ...


def rrf_fuse(rankings: Sequence[Sequence[Hit]], *, k: int = 60,
             weights: Sequence[float] | None = None, top_n: int | None = None,
             source: str = "hybrid") -> list[Hit]:
    """Fuse several ranked lists. Deterministic: ties go to the chunk with the best
    single-list rank, then to the earlier list holding it, then to chunk id."""
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    w = list(weights) if weights is not None else [1.0] * len(rankings)
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    first_list: dict[str, int] = {}
    ranks: dict[str, dict[str, int]] = {}
    for li, (ranking, weight) in enumerate(zip(rankings, w, strict=True)):
        for pos, hit in enumerate(ranking, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weight / (k + pos)
            if pos < best.get(hit.chunk_id, pos + 1):  # list holding the best rank wins ties
                best[hit.chunk_id], first_list[hit.chunk_id] = pos, li
            ranks.setdefault(hit.chunk_id, {})[hit.source or f"list{li}"] = pos
    order = sorted(scores, key=lambda c: (-scores[c], best[c], first_list[c], c))
    if top_n is not None:
        order = order[:top_n]
    return [Hit(c, scores[c], rank, source, ranks[c]) for rank, c in enumerate(order, 1)]


class HybridRetriever:
    """BM25 + dense, each over-fetched to `depth`, fused with RRF."""

    def __init__(self, bm25: Retriever, dense: Retriever, *, rrf_k: int = 60,
                 depth: int = 30, bm25_weight: float = 1.0, dense_weight: float = 1.0) -> None:
        self.bm25, self.dense = bm25, dense
        self.rrf_k, self.depth = rrf_k, depth
        self.weights = (bm25_weight, dense_weight)

    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]:
        depth = max(self.depth, k)
        sparse = self.bm25.search(query, depth, flt)
        dense = self.dense.search(query, depth, flt)
        # dense first: on exact ties the stronger retriever wins (it is the only one that
        # can cross languages, see docs/DECISIONS.md D13)
        bm25_w, dense_w = self.weights
        return rrf_fuse([dense, sparse], k=self.rrf_k, weights=(dense_w, bm25_w), top_n=k)
