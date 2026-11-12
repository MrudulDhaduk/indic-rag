# indic-rag

Grounded question answering over **real, public Indian regulatory documents**
(RBI and SEBI circulars / master directions, English and Hindi).

> **Status: under construction.** See [PLAN.md](PLAN.md) for milestones and
> [PROGRESS.md](PROGRESS.md) for what is done. Eval numbers, the architecture
> diagram and the failure analysis land here as the milestones complete —
> nothing in this README is claimed before it is measured.

Planned pipeline: PDF → page-level parsing → page-aware chunks → BM25 + dense
(bge) hybrid retrieval with RRF → cross-encoder reranker → Gemini answer with
page-level citations → refusal when the sources don't contain the answer.

## Quick start (so far)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu   # ml = torch + sentence-transformers
cp .env.example .env        # add LLM_API_KEY (Gemini, free tier) — optional
indic-rag info
sudo apt-get install -y tesseract-ocr tesseract-ocr-hin   # only needed for `parse`
indic-rag download      # fetch the 37 public PDFs listed in data/manifest.json (see docs/CORPUS.md)
indic-rag parse         # page-level text -> data/parsed/ (Hindi pages via hybrid OCR)
indic-rag chunk         # page-aware chunks with metadata -> data/chunks/
indic-rag index-bm25    # sparse index -> data/index/
indic-rag index-dense   # bge-m3 embeddings (CPU, ~27 min once, resumable) -> data/index/dense/
indic-rag search "Is Aadhaar mandatory for KYC?" --k 3
indic-rag ask "क्या केवाईसी के लिए आधार संख्या अनिवार्य है?"   # cited answer, or a refusal
pytest
```

## Results so far

| What | Number | Source |
|---|---|---|
| Corpus | 37 PDFs, 1,180 pages (9 Hindi docs) | `data/manifest.json` |
| Hindi word accuracy, PDF text layer → hybrid OCR merge | 71.9% → **98.2%** | `eval/hindi_extraction.json` |
| Hindi number-token accuracy, OCR only → hybrid | 59.0% → **95.7%** | same |
| Chunks | 2,417; median 908 chars, max 1,699; every chunk cites a page span | `eval/chunk_report.json` |
| Hindi adjacent duplicate words after merge fix | 876 → 52 (of ~30k words) | `tests/test_ocr_merge.py` |
| Hindi chunks / FAQ entries paired EN↔HI | 310 / 196 | `eval/chunk_report.json` |
| Cross-lingual retrieval, hit@1 / MRR (392 FAQ-twin queries): BM25 | 0.010 / 0.012 | `eval/retrieval_xl_baseline.json` |
| … dense (bge-m3) | **0.880 / 0.921** | same |
| … hybrid RRF (see caveat in DECISIONS D13) | 0.281 / 0.445 | same |
| … interleaved candidates → bge-reranker-v2-m3 (131-case sample): hit@1 / MRR | **0.916 / 0.938** (dense on same sample: 0.885 / 0.924) | `eval/retrieval_xl_rerank_interleave.json` |
| Reranker top-score gate (dev): unanswerable refused / answerable wrongly refused at 0.5 | 92% / 5.3% | `eval/refusal_calibration_dev.json` |
| End-to-end smoke: unanswerable refused / answerable answered citing a gold doc | 25/25 (20 gate 1, 5 gate 2) / 17/17 | `eval/answer_smoke.json` |
| Golden set | 100 questions (32 EN, 18 HI, 14 cross-lingual, 11 multi-hop, 25 unanswerable), 29 documents | `eval/golden.jsonl` |
| Golden-set retrieval, hit@1 / hit@10: BM25 | 0.493 / 0.760 | `eval/golden_retrieval.json` |
| … dense (bge-m3) | **0.867** / 0.987 | same |
| … hybrid RRF | 0.680 / 0.933 | same |
| … hybrid + reranker | 0.800 / 0.987 | same |
