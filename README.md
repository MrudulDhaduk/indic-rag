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
pip install -e ".[dev]"
cp .env.example .env        # add LLM_API_KEY (Gemini, free tier) — optional
indic-rag info
sudo apt-get install -y tesseract-ocr tesseract-ocr-hin   # only needed for `parse`
indic-rag download      # fetch the 37 public PDFs listed in data/manifest.json (see docs/CORPUS.md)
indic-rag parse         # page-level text -> data/parsed/ (Hindi pages via hybrid OCR)
pytest
```

## Results so far

| What | Number | Source |
|---|---|---|
| Corpus | 37 PDFs, 1,180 pages (9 Hindi docs) | `data/manifest.json` |
| Hindi word accuracy, PDF text layer → hybrid OCR merge | 71.9% → **98.2%** | `eval/hindi_extraction.json` |
| Hindi number-token accuracy, OCR only → hybrid | 59.0% → **95.7%** | same |

