"""Query decomposition for questions that need more than one passage.

The golden-set failure analysis (M13) showed that multi-hop questions fail at retrieval, not at
generation: for "who can charge more, an investment adviser or a research analyst?" one query
embeds near one of the two topics, and the other passage is not even in the top 20. Splitting
the question into one search query per fact, retrieving for each and merging the lists
round-robin gives every fact a slot in the prompt.

One extra (cached) LLM call per question. A single-topic question comes back unchanged and
then retrieval is exactly what it was without decomposition.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from indic_rag.llm import LLMClient, LLMDailyQuotaError, LLMError, LLMRequest, generate_json
from indic_rag.retrieval import ChunkFilter, Hit
from indic_rag.retrieval.hybrid import Retriever

log = logging.getLogger(__name__)

MAX_SUB_QUERIES = 3

DECOMPOSE_SYSTEM = """\
You prepare search queries for a question-answering system over Indian financial regulation \
(RBI and SEBI documents in English and Hindi).
- If the question asks about ONE thing, return it unchanged as the only query.
- If it needs several distinct facts (a comparison of two things, two different rules, a \
definition plus a limit, a rule plus where to complain), write one short standalone search \
query per fact, at most 3, each naming its subject explicitly.
- Keep the language of the question. Do not answer it and do not add facts.
Reply with JSON only: {"queries": ["..."]}"""

_SCHEMA = {"type": "object", "required": ["queries"],
           "properties": {"queries": {"type": "array", "items": {"type": "string"}}}}


class SubQueries(BaseModel):
    queries: list[str] = Field(default_factory=list)


def decompose(llm: LLMClient, question: str) -> list[str]:
    """Sub-queries for `question`, or [] when it is single-topic (or the call failed: then
    answering proceeds exactly as without decomposition). Only an exhausted daily quota
    propagates, so batch jobs can stop instead of producing degraded rows."""
    request = LLMRequest(prompt=f"QUESTION\n{question.strip()}", system=DECOMPOSE_SYSTEM,
                         temperature=0.0, max_output_tokens=200, json_schema=_SCHEMA,
                         tag="decompose")
    try:
        parsed = generate_json(llm, request, SubQueries)
    except LLMDailyQuotaError:
        raise
    except LLMError as exc:
        log.warning("query decomposition failed, using the question as is: %s", exc)
        return []
    seen = {question.strip().casefold()}
    subs = []
    for q in (q.strip() for q in parsed.queries):
        if q and q.casefold() not in seen:
            seen.add(q.casefold())
            subs.append(q)
    return subs[:MAX_SUB_QUERIES] if len(parsed.queries) > 1 else []


def multi_search(retriever: Retriever, queries: list[str], k: int,
                 flt: ChunkFilter | None = None) -> list[Hit]:
    """Retrieve for each query and merge round-robin (query 1's best, query 2's best, ...),
    skipping duplicates, until `k` hits. The first query is the original question, so its top
    hit stays first (gate 1 reads hits[0])."""
    lists = [retriever.search(q, k, flt) for q in queries]
    merged: list[Hit] = []
    seen: set[str] = set()
    for depth in range(k):
        for qi, hits in enumerate(lists):
            if depth < len(hits) and hits[depth].chunk_id not in seen and len(merged) < k:
                h = hits[depth]
                seen.add(h.chunk_id)
                merged.append(Hit(h.chunk_id, h.score, len(merged) + 1, h.source,
                                  {**h.ranks, "query": qi, "query_rank": depth + 1}))
    return merged
