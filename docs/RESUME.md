# RESUME bullets

Three bullets with **real** metrics from `eval/results/` (golden set of 100 hand-labelled
questions). The third is still pending M15.

- Built a bilingual (English/Hindi) RAG system over 37 RBI/SEBI regulatory PDFs (1,180 pages)
  with page-level citations and refusal; on a 100-question hand-labelled set it reaches 0.91
  answer correctness and 0.99 faithfulness, and refuses 23 of 25 unanswerable questions.
- Designed a six-arm ablation with paired bootstrap confidence intervals (in-repo RAGAS-style
  metrics plus an audited LLM judge); it showed hybrid BM25 + reranking did not beat dense
  retrieval (context recall −0.09 for hybrid), so shipped the simpler pipeline and cut the
  per-query reranking cost.
- _pending M15:_ latency, cost (free tier) and deployment bullet.
