"""Assemble the answering pipeline from settings (shared by CLI, API and evaluation)."""

from __future__ import annotations

from indic_rag.answering.pipeline import AnswerConfig, AnswerPipeline
from indic_rag.chunking import load_chunks
from indic_rag.config import Settings
from indic_rag.llm import LLMClient, build_llm
from indic_rag.retrieval.factory import load_retriever
from indic_rag.tracing import TraceStore


def answer_config(settings: Settings) -> AnswerConfig:
    return AnswerConfig(refusal_threshold=settings.refusal_threshold,
                        min_source_score=settings.min_source_score,
                        context_chunks=settings.rerank_top_n,
                        strict_citations=settings.strict_citations,
                        decompose=settings.decompose_queries)


def build_pipeline(settings: Settings, *, mode: str | None = None,
                   llm: LLMClient | None = None) -> AnswerPipeline:
    chunks = load_chunks(settings.chunks_dir)
    if not chunks:
        raise RuntimeError("no chunks found; run `indic-rag chunk` and build the indexes first")
    return AnswerPipeline(retriever=load_retriever(settings, mode or settings.answer_mode, chunks),
                          llm=llm or build_llm(settings), chunks=chunks,
                          config=answer_config(settings),
                          tracer=trace_store(settings) if settings.trace_enabled else None)


def trace_store(settings: Settings) -> TraceStore:
    return TraceStore(settings.traces_dir, store_text=settings.trace_store_text)
