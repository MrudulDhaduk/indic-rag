# indic-rag

**Live demo:** https://indic-rag-2hxz52xk2a-uc.a.run.app (Google Cloud Run; the first request
after it has been idle takes 1–2 minutes while the model loads)

Grounded question answering over **37 public RBI and SEBI documents** (1,180 pages, English and
Hindi). Ask in either language; every answer cites the document **page** it came from, links to
that page of the official PDF, and the system **refuses** when the documents do not contain the
answer. Evaluated on a hand-labelled 100-question golden set with baseline-vs-final ablations,
bootstrap confidence intervals and an honest failure analysis.

**Stack:** Python 3.11 · bge-m3 embeddings + FAISS (local, CPU) · Gemini (`gemini-3.5-flash-lite`,
free tier, disk-cached) · FastAPI + server-sent events · a no-build single-page UI · Docker ·
Hugging Face Spaces config. 266 offline tests, no API key needed to run them.

## Results at a glance

| On the 100-question golden set (75 answerable, 25 unanswerable) | Shipped (dense) | + query decomposition (opt-in) |
|---|---:|---:|
| Answer correctness, end-to-end (a refusal scores 0) | **0.913** [0.847, 0.973] | 0.927 [0.868, 0.979] |
| Faithfulness (claims supported by the passages shown) | **0.993** | 0.993 |
| Citation recall / precision against gold pages | 0.978 / 0.868 | 0.957 / 0.852 |
| Unanswerable questions refused | **23 / 25** | 23 / 25 |
| Answerable questions wrongly refused | 6 / 75 | 5 / 75 |
| Multi-hop questions answered | 6 / 11 | 7 / 11 |
| LLM calls per question | 1 | 2 |

95% bootstrap intervals in brackets. Every arm, every metric and the paired comparisons are in
[`eval/results/RESULTS.md`](eval/results/RESULTS.md); one JSON row per question per arm is in
`eval/results/*.jsonl`. Latency on CPU: retrieval 160 ms p50, generation 1.06 s p50.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline build (indic-rag CLI)"]
    A[37 public RBI/SEBI PDFs<br/>manifest + sha256] --> B[Page-level parsing<br/>PyMuPDF + Tesseract hin merge]
    B --> C[Page-aware chunks<br/>2,417, each with a page span]
    C --> D[(BM25 index)]
    C --> E[(bge-m3 vectors<br/>FAISS flat)]
    E --> V{{verify-bundle<br/>fingerprints + re-embed check}}
  end
  subgraph Online["Request path (FastAPI)"]
    Q[Question<br/>English or Hindi] --> R[Rate limit, request id]
    R --> S[Optional: split multi-fact<br/>question into sub-queries]
    S --> T[Dense retrieval per query<br/>+ metadata filter, round-robin merge]
    E -.-> T
    T --> G[Gemini: JSON answer<br/>citing numbered sources]
    G --> H{Answerable?}
    H -- no --> X[Refusal with reason]
    H -- yes --> I[Citation + number validation]
    I -- no valid citation --> X
    I --> O[Answer with page-level<br/>citations and PDF links]
    O --> UI[SSE stream to the UI]
    X --> UI
    T -.-> TR[(JSONL trace<br/>per request)]
    I -.-> TR
  end
  D -. "selectable: bm25 / hybrid / reranker modes" .-> T
```

Retrieval modes `bm25`, `hybrid` (RRF), `rerank` (cross-encoder + pre-LLM refusal gate) and
`dense_rerank` are built, tested and selectable; the ablation below is why none is the default.

## What the evaluation showed

The plan was BM25 + dense hybrid retrieval with a cross-encoder reranker. The golden set said no:

| Change, compared with dense-only retrieval | Effect (paired 95% CI) | Verdict |
|---|---|---|
| Hybrid BM25 + dense (RRF) | context recall −0.093 [−0.165, −0.032], context precision −0.145 [−0.223, −0.080] | worse, outside noise |
| Hybrid → cross-encoder → refusal gate (the planned final) | correctness −0.040 [−0.089, 0.000], hit@1 0.867 → 0.800 | no better; 27% fewer LLM calls |
| Dense → cross-encoder | hit@1 0.867 → 0.813 (cross-lingual 0.79 → 0.64) | worse |
| Query decomposition for multi-fact questions | correctness +0.013 [0.000, +0.034]; multi-hop 6 → 7 of 11; no other question changed | small gain, 2× LLM calls |

- **Why BM25 hurts here:** it finds 0 of 14 cross-lingual questions at rank 1, so fusing it with a
  strong multilingual embedder mostly adds wrong candidates.
- **Why the reranker hurts:** on cross-lingual questions it prefers a same-language distractor
  over the correct passage in the other language.
- **Why decomposition is opt-in** (`INDIC_RAG_DECOMPOSE_QUERIES=true`): it fixed two multi-hop
  answers and changed nothing else (only 16 of 100 questions were split), but it doubles LLM calls
  and adds about a second. On a free tier of 500 requests a day shared by every visitor that is the
  wrong trade; with a paid key I would turn it on.

So the shipped system is the baseline. The evaluation is what kept a 2 GB reranker and an extra
second of CPU per query out of production.

## Failure analysis

- **Multi-hop: 6 of 11 answered (7 with decomposition).** In every failure the second passage is
  not in the top 20 for the whole question; the model then declines to answer half a question —
  correct behaviour on the wrong input. Decomposition retrieves it in 2 of 5 cases; the other three
  need passages the sub-queries still miss.
- **False premise: 1 of 5 leaks.** "When did RBI issue the new ₹5,000 note?" is answered "in
  1954" in every arm — a true sentence that accepts a false premise. Neither gate sees it.
- **Tangential evidence: 1 of 12 out-of-corpus questions answered** (digital-lending rules for
  loan service providers) from a passage that only mentions them.
- **One cross-lingual question is never retrieved** (`xl-en2hi-05`): its only answer is in a Hindi
  FAQ and an English master direction on a nearby topic outranks it.
- **Numbers.** In the reranked arms one answer turned the Hindi source's ₹5,00,000 into
  ₹5,000,000. The validator flags amounts absent from the cited passages, but only as a warning
  (strict mode refuses); the same review found the model sometimes emits literal `\u20b9`
  escapes, which garbled the check and the UI — now decoded before validation.
- **The judge is the same small model as the generator.** Two hand audits: 15 verdicts checked
  during the evaluation, and a 14-answer review sheet (`eval/judge_audit.jsonl`) graded by a second
  reviewer and the project owner, then a blind check by the owner (verdict given before seeing the
  judge's): 11/11 agreed. All correctness verdicts were upheld, but the
  faithfulness check wrongly flagged a supported claim (`mh-08`), one near-identical answer was
  graded differently in two arms, and a generator slip ("e₃" for "e₹") passed every check.
  0.99 means "no error this judge can see".
- **Small set.** 100 questions give about ±0.06 on correctness; 11 multi-hop and 5 false-premise
  questions are too few to rank fixes for those categories.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu
cp .env.example .env              # add LLM_API_KEY (Google AI Studio, free tier)
indic-rag verify-bundle           # downloads bge-m3 once (2.2 GB), checks it against the index
indic-rag serve                   # http://127.0.0.1:8000  (UI at /, API docs at /docs)
pytest                            # offline, no key needed
```

The chunks and indexes are committed (`data/chunks`, `data/index`, 14 MB), so no PDF download or
re-indexing is needed. To rebuild everything from the source PDFs:

```bash
sudo apt-get install -y tesseract-ocr tesseract-ocr-hin
indic-rag download && indic-rag parse && indic-rag chunk && indic-rag index-bm25 && indic-rag index-dense
```

Other commands: `indic-rag ask "…"`, `indic-rag search "…" --mode bm25`, `indic-rag trace <id>`,
`indic-rag eval --arms dense,rerank`, `indic-rag golden-check`.

### API

| Endpoint | What it does |
|---|---|
| `GET /` | single-page UI: sources appear while the model runs, `[n]` markers jump to the cited passage, citations link to the PDF page |
| `POST /ask` | `{"question": "...", "regulator": "RBI"?, "language": "en"?}` → answer with page-level citations, or a refusal with a reason |
| `POST /ask/stream` | the same as server-sent events: `start`, `sources`, `status`, `final` |
| `GET /search?q=&k=&mode=&regulator=&language=` | retrieval only, no LLM call |
| `GET /health` | `loading` / `ok` / `error`, chunk count, whether an LLM key is set (`/ready`: 503 until loaded) |
| `GET /traces`, `/traces/{id}` | per-request traces; off unless `INDIC_RAG_API_ADMIN_TOKEN` is set |

Every response carries `X-Request-ID`, which is also in the logs and the trace. Limits: 1,000-character
questions, 10 requests per minute per client, 4 answers in flight, `Retry-After` on 429/503.

### Docker and deployment

```bash
docker compose up --build                                 # http://localhost:8000
scripts/smoke_test.sh http://localhost:8000
deploy/cloudrun/deploy.sh <gcp-project-id>                   # Google Cloud Run (from Cloud Shell)
HF_TOKEN=... scripts/deploy_hf_space.sh <user>/indic-rag    # Hugging Face Docker Space (needs PRO)
```

The image (CPU, non-root, port 7860) bakes the pinned bge-m3 weights and refuses to build if they
do not reproduce the committed vectors. GitHub CI runs the tests, builds this image and smoke-tests
the running container on every push; deploying needs an account ([docs/TODO_FOR_ME.md](docs/TODO_FOR_ME.md)).

## Repository map

| Path | What |
|---|---|
| `src/indic_rag/corpus`, `ingest` | manifest + verified downloads; page-level parsing with a Hindi OCR merge |
| `src/indic_rag/chunking` | page-aware, structure-aware chunks |
| `src/indic_rag/retrieval` | BM25, dense (FAISS), RRF hybrid, cross-encoder reranker, metadata filters |
| `src/indic_rag/llm` | Gemini client: disk cache, retries with backoff, rate limit, daily-quota handling, mock |
| `src/indic_rag/answering` | prompt, query decomposition, refusal gates, citation and number validation |
| `src/indic_rag/evaluation` | golden-set checks, label metrics, LLM judge, bootstrap CIs, ablation runner |
| `src/indic_rag/api` | FastAPI app, rate limiter, static UI |
| `src/indic_rag/tracing.py`, `bundle.py` | per-request JSONL traces; data-bundle verification |
| `eval/` | golden set, retrieval benchmarks, results |
| `docs/` | [DECISIONS](docs/DECISIONS.md) (21 design records), [LEARN](docs/LEARN.md), [INTERVIEW_QA](docs/INTERVIEW_QA.md), [REBUILD_DRILL](docs/REBUILD_DRILL.md), [RESUME](docs/RESUME.md), [CORPUS](docs/CORPUS.md) |

## Component measurements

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
| Latency, uncached (dense, CPU): retrieval p50 / p90 · generation p50 / p90 | 160 / 240 ms · 1.06 / 1.68 s (459 first-attempt LLM calls) | `eval/results/dense.jsonl`, LLM disk cache |

## Limits and next steps

- Query decomposition on by default once the LLM budget allows; a false-premise check in the prompt.
- Numbers: make the amount check strict for amounts (refuse rather than warn).
- Scale: per-process rate limits and traces assume one container; a vector database, a shared
  limiter and an async LLM client are the path past a demo (see INTERVIEW_QA Q30).
- The golden set is 100 questions written by one person; a second annotator and more multi-hop
  cases would tighten every interval above.

Built only from public regulatory documents; not legal or financial advice.
