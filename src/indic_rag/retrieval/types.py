"""Types shared by every retriever (BM25, dense, hybrid, reranked)."""

from __future__ import annotations

from dataclasses import dataclass, field

from indic_rag.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    rank: int  # 1-based position in the ranked list this hit came from
    source: str = ""  # which retriever produced it: "bm25" | "dense" | "hybrid" | "rerank"


@dataclass(frozen=True)
class ChunkFilter:
    """Metadata constraints applied *before* ranking (pre-filter), so the top-k is
    always filled from eligible chunks. Empty field = no constraint."""

    regulators: frozenset[str] = field(default_factory=frozenset)
    doc_ids: frozenset[str] = field(default_factory=frozenset)
    languages: frozenset[str] = field(default_factory=frozenset)
    doc_types: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def of(cls, *, regulators=(), doc_ids=(), languages=(), doc_types=()) -> ChunkFilter:
        return cls(frozenset(regulators), frozenset(doc_ids), frozenset(languages),
                   frozenset(doc_types))

    def matches(self, chunk: Chunk) -> bool:
        return ((not self.regulators or chunk.regulator in self.regulators)
                and (not self.doc_ids or chunk.doc_id in self.doc_ids)
                and (not self.languages or chunk.language in self.languages)
                and (not self.doc_types or chunk.doc_type in self.doc_types))

    @property
    def is_empty(self) -> bool:
        return not (self.regulators or self.doc_ids or self.languages or self.doc_types)
