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
indic-rag download      # fetch the 37 public PDFs listed in data/manifest.json (see docs/CORPUS.md)
pytest
```
