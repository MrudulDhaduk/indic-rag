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
2. **Grounded answer + citation validation + refusal gate** (M10)
   - *Write from a blank file:* `answer(question) -> Answer` given a `retriever.search(q, k)`
     returning hits with reranker probabilities, and an `llm.generate(prompt) -> str`.
   - *Spec:* refuse with reason `low_retrieval_confidence` (no LLM call) if the top score
     < 0.3; build a prompt of numbered fenced sources (title, page span, text); parse JSON
     `{answerable, answer}`; `answerable=false` → `model_abstained`; extract `[n]`, `[n, m]`,
     `[n][m]` markers; drop ones outside 1..N; no valid marker left → `no_valid_citation`;
     report multi-digit numbers (normalise `1,00,000`→`100000`, Devanagari digits) that occur
     in no *cited* source and not in the question; answer language = question script.
   - *Edge cases:* empty question; no hits; LLM raises → `status="error"` not an exception;
     invalid JSON → one repair attempt; a source containing `</source>`; numbered list
     markers ("1.") are not numeric claims.
   - *Check yourself against:* `tests/test_answering.py` (21 tests, incl. prompt injection
     and strict mode).
   - *Be ready to explain:* why two gates (D16 numbers: 20/25 vs 5/25), why gate 1 is
     skipped for uncalibrated baseline scores, what lexical validation cannot catch.
3. **A RAGAS-style faithfulness metric with an LLM judge** (M13) — _spec pending_
