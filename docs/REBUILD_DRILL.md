# REBUILD DRILL

Three components to rewrite from a blank file, without looking, until you can
do each in under an hour. Chosen because interviewers ask you to whiteboard
exactly these. Detailed specs (inputs, outputs, tests to pass) are added when
each component exists.

1. **Hybrid retrieval with Reciprocal Rank Fusion** (M7)
   - *Write from a blank file:* `rrf_fuse(rankings, k=60, weights=None, top_n=None)` and
     `HybridRetriever(bm25, dense).search(query, k, filter)`.
   - *Spec:* each ranking is a list of `Hit(chunk_id, score, rank)`. A chunk's fused score is
     `sum_i weight_i / (k + rank_i)` over the lists it appears in (rank is 1-based). Return
     `top_n` hits re-ranked 1..n, each remembering its per-list ranks. Over-fetch each
     retriever to `depth >= k` before fusing; pass the metadata filter to both retrievers.
   - *Edge cases you must handle:* chunk in only one list; empty lists; duplicate ids
     across lists; deterministic ties (best single rank, then earlier list, then id);
     `weights` length mismatch → `ValueError`.
   - *Check yourself against:* `tests/test_hybrid_eval.py` (hand-computed scores for two
     3-item lists: `a = 1/61 + 1/62`, `c = 1/63 + 1/61`).
   - *Be ready to explain:* why ranks and not scores (BM25 is unbounded, cosine is −1..1);
     what `k` does; when you would weight the lists; why fusion beats either list on
     the cross-lingual benchmark (numbers in README).
2. **Grounded answer + citation validation + refusal gate** (M10) — _spec pending_
3. **A RAGAS-style faithfulness metric with an LLM judge** (M13) — _spec pending_
