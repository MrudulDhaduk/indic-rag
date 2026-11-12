"""Grounded question answering with two-stage refusal and citation validation.

    question
      -> retrieve (hybrid candidates -> cross-encoder rerank)
      -> GATE 1  top reranker probability < threshold?        -> refuse (no LLM call)
      -> drop near-irrelevant sources, number the rest [1..n]
      -> LLM, JSON {"answerable", "answer"}
      -> GATE 2  model says not answerable?                    -> refuse
      -> validate citations against the cited chunks
            no valid [n]                                       -> refuse
            unsupported numbers and strict mode                -> refuse
      -> answered (with citations, warnings, validation details)

Gate 1 is only meaningful for reranker probabilities; for BM25/dense/RRF scores (used in
the evaluation baselines) it is skipped and recorded as such, so a baseline is never
silently gated on an uncalibrated scale.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from indic_rag.answering.prompt import REFUSAL_MESSAGES, ModelAnswer, build_request
from indic_rag.answering.validate import Validation, remove_invalid_refs, validate_answer
from indic_rag.chunking import Chunk
from indic_rag.ingest.clean import detect_language
from indic_rag.llm import LLMClient, LLMError, generate_json_full
from indic_rag.retrieval import ChunkFilter, Hit
from indic_rag.retrieval.hybrid import Retriever

log = logging.getLogger(__name__)

REFUSAL_REASONS = ("no_sources", "low_retrieval_confidence", "model_abstained",
                   "no_valid_citation", "unsupported_claim")


class Citation(BaseModel):
    n: int  # the [n] used in the answer text / prompt
    chunk_id: str
    doc_id: str
    title: str
    regulator: str
    page_start: int
    page_end: int
    source_url: str
    score: float  # retrieval score of this passage
    snippet: str  # opening of the passage, for the UI


class Answer(BaseModel):
    question: str
    language: str  # language of the answer ("en" | "hi")
    status: str  # "answered" | "refused" | "error"
    answer: str  # answer text with [n] markers, or the refusal message
    refusal_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)  # sources actually cited
    sources: list[Citation] = Field(default_factory=list)  # every passage shown to the LLM
    retrieved: list[Citation] = Field(default_factory=list)  # all hits, before filtering
    top_score: float = 0.0
    gate: dict = Field(default_factory=dict)  # gate-1 diagnostics
    warnings: list[str] = Field(default_factory=list)
    validation: dict = Field(default_factory=dict)
    error: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    llm: dict = Field(default_factory=dict)  # model, tokens, cached, attempts

    @property
    def answered(self) -> bool:
        return self.status == "answered"


@dataclass
class AnswerConfig:
    refusal_threshold: float | None = 0.3  # None disables gate 1
    min_source_score: float = 0.05
    context_chunks: int = 6
    strict_citations: bool = False
    max_output_tokens: int = 700


@dataclass
class AnswerPipeline:
    retriever: Retriever
    llm: LLMClient
    chunks: Sequence[Chunk]
    config: AnswerConfig = field(default_factory=AnswerConfig)

    def __post_init__(self) -> None:
        self._by_id = {c.chunk_id: c for c in self.chunks}

    # ----------------------------------------------------------------- answer

    def answer(self, question: str, *, flt: ChunkFilter | None = None,
               language: str | None = None) -> Answer:
        question = question.strip()
        lang = language if language in REFUSAL_MESSAGES else detect_language(question)
        timings: dict[str, float] = {}
        if not question:
            return Answer(question=question, language=lang, status="refused",
                          refusal_reason="no_sources", answer=REFUSAL_MESSAGES[lang])

        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.config.context_chunks, flt)
        timings["retrieve"] = _ms(t0)
        retrieved = [self._cite(i, h) for i, h in enumerate(hits, 1)]
        base = {"question": question, "language": lang, "retrieved": retrieved,
                "top_score": hits[0].score if hits else 0.0, "timings_ms": timings}
        if not hits:
            return self._refuse(base, "no_sources")

        reranked = hits[0].source == "rerank"
        threshold = self.config.refusal_threshold
        base["gate"] = {"applied": reranked and threshold is not None, "threshold": threshold,
                        "top_score": round(hits[0].score, 4), "score_source": hits[0].source}
        if base["gate"]["applied"] and hits[0].score < threshold:  # GATE 1
            return self._refuse(base, "low_retrieval_confidence")

        # keep the prompt free of passages the reranker judged irrelevant (always keep #1)
        kept = [h for i, h in enumerate(hits)
                if i == 0 or not reranked or h.score >= self.config.min_source_score]
        chunks = [self._by_id[h.chunk_id] for h in kept]
        base["sources"] = [self._cite(i, h) for i, h in enumerate(kept, 1)]

        request = build_request(question, chunks, lang,
                                max_output_tokens=self.config.max_output_tokens)
        t1 = time.perf_counter()
        try:
            parsed, responses = generate_json_full(self.llm, request, ModelAnswer)
        except LLMError as exc:  # includes LLMOutputError and rate-limit exhaustion
            log.warning("answer generation failed: %s", exc)
            timings["llm"] = _ms(t1)
            return Answer(**base, status="error", answer=REFUSAL_MESSAGES[lang],
                          error=f"{type(exc).__name__}: {str(exc)[:300]}")
        timings["llm"] = _ms(t1)
        base["llm"] = {
            "model": responses[-1].model, "calls": len(responses),
            "cached": all(r.cached for r in responses),
            "prompt_tokens": sum(r.prompt_tokens for r in responses),
            "completion_tokens": sum(r.completion_tokens for r in responses),
            "attempts": sum(r.attempts for r in responses)}

        if not parsed.answerable or not parsed.answer.strip():  # GATE 2
            return self._refuse(base, "model_abstained")

        raw = parsed.answer.strip()
        validation = validate_answer(raw, chunks, question)
        text = _tidy(remove_invalid_refs(raw, len(chunks)), lang)
        warnings = _warnings(validation)
        extra = {"warnings": warnings, "validation": validation.to_dict()}
        if not validation.has_valid_citation:
            return self._refuse(base, "no_valid_citation", **extra)
        if self.config.strict_citations and validation.unsupported_numbers:
            return self._refuse(base, "unsupported_claim", **extra)
        cited = [base["sources"][n - 1].model_copy() for n in validation.cited]
        log.info("answered lang=%s cited=%s warnings=%d top_score=%.3f", lang,
                 [c.chunk_id for c in cited], len(warnings), base["top_score"])
        return Answer(**base, status="answered", answer=text, citations=cited, **extra)

    # ---------------------------------------------------------------- helpers

    def _cite(self, n: int, hit: Hit) -> Citation:
        c = self._by_id[hit.chunk_id]
        return Citation(n=n, chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title,
                        regulator=c.regulator, page_start=c.page_start, page_end=c.page_end,
                        source_url=c.source_url, score=round(hit.score, 4),
                        snippet=c.text[:240])

    @staticmethod
    def _refuse(base: dict, reason: str, **extra) -> Answer:
        log.info("refused reason=%s top_score=%.3f", reason, base.get("top_score", 0.0))
        return Answer(**base, status="refused", refusal_reason=reason,
                      answer=REFUSAL_MESSAGES[base["language"]], **extra)


def _tidy(text: str, lang: str) -> str:
    """Cosmetic fixes for small-model output: a CJK full stop ("。") has been observed
    from gemini-3.5-flash-lite at the end of Hindi answers."""
    return text.replace("。", "।" if lang == "hi" else ".").strip()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _warnings(v: Validation) -> list[str]:
    out = []
    if v.invalid_refs:
        out.append(f"removed citations to non-existent sources: {v.invalid_refs}")
    if v.unsupported_numbers:
        out.append(f"numbers not found in the cited sources: {v.unsupported_numbers}")
    if v.weak_sentences:
        out.append(f"{len(v.weak_sentences)} sentence(s) weakly supported by their citation")
    if v.uncited_sentences:
        out.append(f"{len(v.uncited_sentences)} sentence(s) without a citation")
    return out
