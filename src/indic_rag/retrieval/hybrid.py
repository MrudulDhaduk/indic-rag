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


def interleave_fuse(rankings: Sequence[Sequence[Hit]], *, top_n: int | None = None,
                    source: str = "hybrid") -> list[Hit]:
    """Round-robin union: rank 1 of each list, then rank 2 of each, skipping duplicates.

    Used to pick the *candidate window* for a cross-encoder: when the next stage will
    re-order the window anyway, what matters is that the window contains the answer,
    and guaranteed slots for every retriever maximise that (RRF would let one noisy
    list push the other's good hits out of a short window).
    """
    out: list[Hit] = []
    seen: set[str] = set()
    ranks: dict[str, dict[str, int]] = {}
    for ranking in rankings:
        for pos, hit in enumerate(ranking, 1):
            ranks.setdefault(hit.chunk_id, {})[hit.source or "list"] = pos
    for pos in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if pos < len(ranking) and ranking[pos].chunk_id not in seen:
                seen.add(ranking[pos].chunk_id)
                out.append(ranking[pos])
    out = out[:top_n] if top_n is not None else out
    return [Hit(h.chunk_id, 1.0 / rank, rank, source, ranks[h.chunk_id])
            for rank, h in enumerate(out, 1)]


class HybridRetriever:
    """BM25 + dense, each over-fetched to `depth`, then fused.

    fusion="rrf" (default): Reciprocal Rank Fusion, the final ranking.
    fusion="interleave": round-robin union, for candidate generation before a reranker.
    """

    def __init__(self, bm25: Retriever, dense: Retriever, *, rrf_k: int = 60,
                 depth: int = 30, bm25_weight: float = 1.0, dense_weight: float = 1.0,
                 fusion: str = "rrf") -> None:
        if fusion not in ("rrf", "interleave"):
            raise ValueError("fusion must be 'rrf' or 'interleave'")
        self.bm25, self.dense = bm25, dense
        self.rrf_k, self.depth, self.fusion = rrf_k, depth, fusion
        self.weights = (bm25_weight, dense_weight)

    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]:
        depth = max(self.depth, k)
        sparse = self.bm25.search(query, depth, flt)
        dense = self.dense.search(query, depth, flt)
        if self.fusion == "interleave":
            return interleave_fuse([dense, sparse], top_n=k)
        # dense first: on exact ties the stronger retriever wins (it is the only one that
        # can cross languages, see docs/DECISIONS.md D13)
        bm25_w, dense_w = self.weights
        return rrf_fuse([dense, sparse], k=self.rrf_k, weights=(dense_w, bm25_w), top_n=k)
