# RESUME bullets

Three bullets with real, reproducible numbers (`eval/results/`, golden set of 100
hand-labelled questions).

- Built a bilingual (English/Hindi) RAG system over 37 RBI/SEBI regulatory PDFs (1,180 pages,
  Hindi OCR repair 72% → 98% word accuracy) with page-level citations and refusal: 0.91 answer
  correctness, 0.99 faithfulness and 23/25 unanswerable questions refused on a 100-question
  hand-labelled golden set.
- Ran a seven-arm ablation with paired bootstrap confidence intervals (in-repo RAGAS-style metrics
  plus a hand-audited LLM judge); it showed hybrid BM25 + cross-encoder reranking did not beat dense
  retrieval (hybrid context recall −0.09, outside noise), so shipped the simpler pipeline and
  measured query decomposition as the fix for multi-hop questions (6 → 7 of 11).
- Shipped it as a FastAPI service with a streaming UI in a non-root Docker image with build-time
  index/model verification and a CI smoke test; ~1.2 s p50 end-to-end on CPU at $0 (free-tier LLM
  behind a disk cache, retries, per-client rate limits and daily-quota handling).
