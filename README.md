# indic-rag

Grounded question answering over **real, public Indian regulatory documents**
(RBI and SEBI circulars / master directions, English and Hindi).

> **Status: under construction.** See [PLAN.md](PLAN.md) for milestones and
> [PROGRESS.md](PROGRESS.md) for what is done. Eval numbers, the architecture
> diagram and the failure analysis land here as the milestones complete —
> nothing in this README is claimed before it is measured.

Pipeline: PDF → page-level parsing → page-aware chunks → dense retrieval (bge-m3) → Gemini
answer with page-level citations → refusal when the sources don't contain the answer.
BM25, hybrid RRF and a cross-encoder reranker with a pre-LLM refusal gate are built, tested and
selectable (`--mode`), but the golden-set ablation below showed they do not beat dense-only
retrieval on this corpus, so they are not the default.

## Golden-set evaluation (M13)

100 hand-labelled questions (75 answerable, 25 unanswerable), generator and judge
`gemini-3.5-flash-lite`, 95% bootstrap intervals in brackets. Full table, all six arms and paired
comparisons: [`eval/results/RESULTS.md`](eval/results/RESULTS.md); per-question rows:
`eval/results/*.jsonl`.

| Metric | Dense only (baseline, **shipped**) | BM25 + dense → reranker + gate 1 (planned final) | Difference (paired 95% CI) |
|---|---:|---:|---|
| Answer correctness, end-to-end (a refusal scores 0) | **0.913** [0.847, 0.973] | 0.873 [0.801, 0.941] | −0.040 [−0.089, 0.000] |
| Faithfulness (claims supported by the shown passages) | **0.993** | 0.973 | −0.020 [−0.056, 0.000] |
| Answer relevancy | 0.818 | 0.811 | −0.007 [−0.023, +0.007] |
| Citation precision / recall against gold pages | 0.868 / 0.978 | 0.859 / 0.970 | −0.009 [−0.060, +0.037] (precision) |
| Context precision / recall | 0.849 / 0.947 | 0.810 / 0.940 | −0.040 [−0.085, +0.003] (precision) |
| Answerable questions answered | 69 / 75 | 67 / 75 | |
| Unanswerable questions refused (refusal recall) | 23 / 25 | 24 / 25 | +0.040 [0.000, +0.136] |
| Refusal precision | 0.793 | 0.750 | −0.043 [−0.125, +0.014] |
| Generator LLM calls for 100 questions | 100 | 73 | |

**What the numbers say.** The pipeline I planned to ship did not beat the baseline: every
difference is inside the noise of a 100-question set, and most point the wrong way. So the
shipped default is the baseline. The ablation explains why:

- **BM25 hurts here.** Hybrid RRF vs dense: context recall −0.093 [−0.165, −0.032], context
  precision −0.145 [−0.223, −0.080], both outside noise. BM25 finds 0 of 14 cross-lingual
  questions at rank 1; fusing it with a dense retriever that is already strong mostly injects
  wrong candidates.
- **The reranker does not help.** hit@1 0.867 (dense) → 0.813 (dense → reranker); the loss is
  in cross-lingual questions (0.79 → 0.64), where the cross-encoder prefers a same-language
  distractor.
- **Gate 1 is a cost control, not a quality gain.** It stopped 22 of 25 unanswerable
  questions before any LLM call (27% fewer calls) and caught one more unsupported answer than
  the model's own abstention, but refused two plainly answerable questions whose correct
  passage scored 0.009 and 0.12 with the reranker.

### Failure analysis

- **Multi-hop is the weak spot: 6 of 11 answered.** In all five refusals only one of the two
  needed passages reached the prompt (context recall 0.73) and the model, correctly, declined
  to answer half a question. One retrieval query cannot serve two topics; query decomposition
  is the fix and is not built.
- **False premise leaks: 1 of 5.** "When did RBI issue the new ₹5,000 note?" is answered
  "in 1954" in every arm — a true sentence that accepts a false premise. Neither gate sees it.
- **Tangential evidence: 1 of 12 out-of-corpus questions answered** (digital-lending rules for
  loan service providers) from a passage that only mentions them.
- **One cross-lingual question is never retrieved** (`xl-en2hi-05`): the only answer is in a
  Hindi FAQ and an English master direction on a nearby topic outranks it.
- **A 10× numeric error in translation** (reranked arms): the Hindi source says ₹5,00,000
  (five lakh) and the English answer says ₹5,000,000. The judge caught it; the deterministic
  citation validator does not check numbers.
- **The judge is the same small model as the generator.** I checked 15 of its verdicts by hand:
  all 15 correctness verdicts were right, one faithfulness flag was over-strict, and one
  near-identical answer was graded "correct" in one arm and "partial" in another. Scores of
  0.97–0.99 mean "no error this judge can see", not "no error".
- **Three arms are not judged** (bm25, hybrid, dense → reranker): the free tier allows 500
  requests a day, so they carry label metrics only.

## Run it

```bash
indic-rag serve            # http://127.0.0.1:8000  (UI at /, API docs at /docs)
```

| Endpoint | What it does |
|---|---|
| `GET /` | single-page UI: ask in English or Hindi, sources appear while the model runs, `[n]` markers jump to the cited passage, each citation links to the PDF page |
| `POST /ask` | `{"question": "...", "regulator": "RBI"?, "language": "en"?}` → answer with page-level citations, or a refusal with a reason (`?debug=true` adds retrieval internals) |
| `POST /ask/stream` | the same as server-sent events: `start`, `sources`, `status`, `final` |
| `GET /search?q=&k=&mode=&regulator=&language=` | retrieval only, no LLM call |
| `GET /healthz` | `loading` / `ok` / `error`, chunk count, whether an LLM key is set |
| `GET /traces`, `/traces/{id}` | per-request traces; disabled unless `INDIC_RAG_API_ADMIN_TOKEN` is set, then needs `Authorization: Bearer <token>` |

Every response carries `X-Request-ID` (send your own to correlate), which is also in the logs and the trace.
Limits (all `INDIC_RAG_API_*`): 1,000-character questions, 10 requests per minute per client,
4 answers in flight. Behind a reverse proxy set `INDIC_RAG_API_TRUST_PROXY=true` so the limit
applies per visitor and not to the proxy.

## Docker and deployment

```bash
docker compose up --build        # http://localhost:8000 (set LLM_API_KEY in .env)
scripts/smoke_test.sh http://localhost:8000
HF_TOKEN=... scripts/deploy_hf_space.sh <user>/indic-rag   # Hugging Face Docker Space
```

The image ships a pre-built index bundle (14 MB, committed) and the bge-m3 weights, runs as a
non-root user and refuses to build if the weights do not reproduce the stored vectors
(`indic-rag verify-bundle`). CI builds it and smoke-tests it. Steps that need an account are in
[docs/TODO_FOR_ME.md](docs/TODO_FOR_ME.md).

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
indic-rag serve         # web UI + API on :8000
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
| Golden-set answers: correctness / faithfulness / refusal recall (dense, shipped) | **0.913 / 0.993 / 0.920** | `eval/results/RESULTS.md` |
