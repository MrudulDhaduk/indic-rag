"""Retrieval-only evaluation: does the right source come back, and how high?

A retrieved chunk is *relevant* to a case if it comes from a gold document and its
page span overlaps one of the gold pages (a gold source with no pages accepts any
page of that document). This is the unit the answer will be cited at, so retrieval
is scored on exactly what a citation would claim.

Metrics:  hit@k (any relevant chunk in the top k), recall@k (share of gold sources
covered), MRR (1 / rank of the first relevant chunk), averaged over answerable
cases; unanswerable cases are excluded here (they test refusal, see M10/M13).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from indic_rag.chunking import Chunk
from indic_rag.retrieval.types import ChunkFilter, Hit


class GoldSource(BaseModel):
    doc_id: str
    pages: list[int] = Field(default_factory=list)  # 1-based PDF pages; empty = any page


class RetrievalCase(BaseModel):
    id: str
    question: str
    language: str = "en"  # language of the question
    category: str = ""  # e.g. answerable_en | answerable_hi | cross_lingual | multi_hop
    gold: list[GoldSource]
    # documents hidden from retrieval for this case (e.g. the query's own source)
    exclude_docs: list[str] = Field(default_factory=list)


def load_cases(path: Path) -> list[RetrievalCase]:
    with path.open(encoding="utf-8") as fh:
        return [RetrievalCase(**json.loads(line)) for line in fh if line.strip()]


def is_relevant(chunk: Chunk, gold: Sequence[GoldSource]) -> int | None:
    """Index of the gold source this chunk satisfies, or None."""
    for i, g in enumerate(gold):
        if chunk.doc_id != g.doc_id:
            continue
        if not g.pages or any(chunk.page_start <= p <= chunk.page_end for p in g.pages):
            return i
    return None


def score_case(hits: Sequence[Hit], by_id: dict[str, Chunk], case: RetrievalCase,
               ks: Sequence[int]) -> dict[str, float]:
    first_rank: int | None = None
    covered_at: dict[int, int] = {}  # gold index -> first rank covering it
    for rank, hit in enumerate(hits, 1):
        gi = is_relevant(by_id[hit.chunk_id], case.gold)
        if gi is not None:
            first_rank = first_rank or rank
            covered_at.setdefault(gi, rank)
    out = {"mrr": 1.0 / first_rank if first_rank else 0.0}
    for k in ks:
        out[f"hit@{k}"] = float(first_rank is not None and first_rank <= k)
        out[f"recall@{k}"] = sum(r <= k for r in covered_at.values()) / len(case.gold)
    return out


SearchFn = Callable[[str, int, ChunkFilter | None], list[Hit]]


def evaluate_retrieval(search: SearchFn, cases: Sequence[RetrievalCase],
                       chunks: Sequence[Chunk], ks: Sequence[int] = (1, 3, 5, 10)) -> dict:
    """Run `search(question, k, filter)` for every case; returns overall + per-category means,
    latency percentiles and the ids of cases that missed at the largest k.

    Cases with no gold source (unanswerable ones in the golden set) are skipped: there is
    nothing to retrieve, and refusal is scored by the answer evaluation instead.
    """
    by_id = {c.chunk_id: c for c in chunks}
    kmax = max(ks)
    rows, latencies, misses = [], [], []
    skipped = [c.id for c in cases if not c.gold]  # unanswerable cases: nothing to retrieve
    for case in (c for c in cases if c.gold):
        t = time.perf_counter()
        flt = ChunkFilter.of(exclude_doc_ids=case.exclude_docs) if case.exclude_docs else None
        hits = search(case.question, kmax, flt)
        latencies.append((time.perf_counter() - t) * 1000)
        row = score_case(hits, by_id, case, ks)
        rows.append((case, row))
        if row[f"hit@{kmax}"] == 0:
            misses.append(case.id)

    def mean(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {}
        return {m: round(sum(r[m] for r in items) / len(items), 4) for m in items[0]}

    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for case, row in rows:
        groups[case.category or "all"].append(row)
    lat = sorted(latencies)
    return {
        "n": len(rows),
        "overall": mean([r for _, r in rows]),
        "by_category": {c: {"n": len(v), **mean(v)} for c, v in sorted(groups.items())},
        "latency_ms": {"p50": round(lat[len(lat) // 2], 1) if lat else 0,
                       "p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else 0},
        "missed_at_kmax": misses,
        "skipped_unanswerable": skipped,
    }
