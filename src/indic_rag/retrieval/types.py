"""Types shared by every retriever (BM25, dense, hybrid, reranked)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from indic_rag.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    rank: int  # 1-based position in the ranked list this hit came from
    source: str = ""  # which retriever produced it: "bm25" | "dense" | "hybrid" | "rerank"
    # per-retriever rank behind a fused hit, e.g. {"bm25": 3, "dense": 1}; for tracing
    ranks: Mapping[str, int] = field(default_factory=dict, compare=False, hash=False)


def chunk_meta(chunk: Chunk) -> tuple[str, str, str, str]:
    """The per-chunk fields a filter can test; stored inside every index."""
    return (chunk.regulator, chunk.doc_id, chunk.language, chunk.doc_type)


@dataclass(frozen=True)
class ChunkFilter:
    """Metadata constraints applied *before* ranking (pre-filter), so the top-k is
    always filled from eligible chunks. Empty field = no constraint."""

    regulators: frozenset[str] = field(default_factory=frozenset)
    doc_ids: frozenset[str] = field(default_factory=frozenset)
    languages: frozenset[str] = field(default_factory=frozenset)
    doc_types: frozenset[str] = field(default_factory=frozenset)
    exclude_doc_ids: frozenset[str] = field(default_factory=frozenset)  # negative filter

    @classmethod
    def of(cls, *, regulators=(), doc_ids=(), languages=(), doc_types=(),
           exclude_doc_ids=()) -> ChunkFilter:
        return cls(frozenset(regulators), frozenset(doc_ids), frozenset(languages),
                   frozenset(doc_types), frozenset(exclude_doc_ids))

    def matches(self, chunk: Chunk) -> bool:
        return ((not self.regulators or chunk.regulator in self.regulators)
                and (not self.doc_ids or chunk.doc_id in self.doc_ids)
                and (not self.languages or chunk.language in self.languages)
                and (not self.doc_types or chunk.doc_type in self.doc_types)
                and chunk.doc_id not in self.exclude_doc_ids)

    def allowed(self, meta: Sequence[tuple[str, str, str, str]]) -> set[int] | None:
        """Indexes whose (regulator, doc_id, language, doc_type) satisfy the filter;
        None means "no constraint" so callers can skip the membership test."""
        if self.is_empty:
            return None
        return {i for i, (reg, doc, lang, typ) in enumerate(meta)
                if (not self.regulators or reg in self.regulators)
                and (not self.doc_ids or doc in self.doc_ids)
                and (not self.languages or lang in self.languages)
                and (not self.doc_types or typ in self.doc_types)
                and doc not in self.exclude_doc_ids}

    @property
    def is_empty(self) -> bool:
        return not (self.regulators or self.doc_ids or self.languages or self.doc_types
                    or self.exclude_doc_ids)
