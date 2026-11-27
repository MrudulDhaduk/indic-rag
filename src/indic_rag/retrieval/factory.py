"""Build a retriever by name from saved indexes (shared by the CLI, eval and API)."""

from __future__ import annotations

from collections.abc import Sequence

from indic_rag.chunking import Chunk
from indic_rag.config import Settings
from indic_rag.retrieval.bm25 import BM25Index
from indic_rag.retrieval.dense import DenseIndex
from indic_rag.retrieval.embedder import SentenceTransformerEmbedder
from indic_rag.retrieval.hybrid import HybridRetriever, Retriever
from indic_rag.retrieval.reranker import CrossEncoderReranker, RerankedRetriever, ScoreCache

# rerank = BM25 + dense -> cross-encoder; dense_rerank = dense -> cross-encoder.
# The answering default is settings.answer_mode (dense; see D19 for the ablation).
MODES = ("bm25", "dense", "hybrid", "rerank", "dense_rerank")


def make_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        settings.embedding_model, settings.models_dir,
        batch_size=settings.embedding_batch_size,
        max_seq_length=settings.embedding_max_seq_length,
        revision=settings.embedding_revision or None)


def load_retriever(settings: Settings, mode: str, chunks: Sequence[Chunk]) -> Retriever:
    """Load saved indexes, refusing stale ones (raises StaleIndexError /
    StaleDenseIndexError with the fix in the message)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    hybrid_modes = ("hybrid", "rerank")
    bm25 = BM25Index.load(settings.index_dir, chunks) if mode in ("bm25", *hybrid_modes) else None
    dense = (DenseIndex.load(settings.index_dir / "dense", make_embedder(settings), chunks)
             if mode != "bm25" else None)
    if mode == "bm25":
        return bm25  # type: ignore[return-value]
    if mode == "dense":
        return dense  # type: ignore[return-value]
    depth = max(settings.bm25_top_k, settings.dense_top_k)
    if mode == "hybrid":
        return HybridRetriever(bm25, dense, rrf_k=settings.rrf_k, depth=depth)  # type: ignore[arg-type]
    # the reranker re-orders its window, so the window is built for recall (D14)
    candidates = dense if mode == "dense_rerank" else HybridRetriever(
        bm25, dense, depth=depth, fusion="interleave")  # type: ignore[arg-type]
    reranker = CrossEncoderReranker(settings.reranker_model, settings.models_dir,
                                    batch_size=settings.reranker_batch_size,
                                    max_length=settings.reranker_max_length)
    return RerankedRetriever(candidates, reranker, chunks, candidates=settings.rerank_candidates,
                             cache=ScoreCache(settings.cache_dir / "rerank_scores.sqlite"))
