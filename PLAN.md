# PLAN — indic-rag

One milestone per session (roughly). Tick a box only when tests pass and the
work is committed and pushed to `build`.

- [x] **M1 — Scaffold.** pyproject, `src/indic_rag` package, typed settings,
      structured logging, CLI skeleton, pytest + ruff, GitHub Actions CI,
      `.gitignore`/`.env.example`, docs skeletons.
- [x] **M2 — Corpus.** `data/manifest.json` of ~30–40 public RBI/SEBI documents
      (≥5 Hindi), polite downloader with retries, checksums, resumability.
- [x] **M3 — Parsing.** Page-level PDF text extraction (PyMuPDF), cleaning
      (headers/footers, hyphenation, Unicode/Devanagari normalisation),
      language detection, parse-quality report; scanned pages flagged.
- [x] **M4 — Chunking.** Page-aware, structure-aware chunks with metadata
      (doc id, title, regulator, date, page span, language) → JSONL.
- [x] **M5 — BM25 index.** Sparse index with an Indic-aware tokenizer
      (Devanagari normalisation, no English-only stemming), persistence.
- [x] **M6 — Vector index.** Local multilingual embeddings (bge), batched +
      cached embedding, FAISS index, persistence.
- [x] **M7 — Hybrid retrieval.** Reciprocal Rank Fusion of BM25 + dense,
      metadata filters, retrieval-only metrics harness (hit@k, MRR).
- [x] **M8 — Reranker.** Local cross-encoder (bge-reranker) over fused
      candidates; latency budget + score calibration for refusal.
- [x] **M9 — LLM client.** google-genai wrapper: disk cache for every call,
      retry with exponential backoff on 429/5xx, rate limiter, mock backend.
- [x] **M10 — Grounded answering.** Prompt with numbered sources, page-level
      citations, citation validation, two-stage refusal (retrieval score
      gate + model abstention), Hindi/English answer language.
- [x] **M11 — Tracing.** Per-request trace (stage spans, latencies, retrieved
      ids, scores, prompt/response hashes, token counts) to JSONL; trace viewer
      endpoint; request ids in logs.
- [x] **M12 — Golden set.** 100 questions: answerable EN, answerable HI,
      cross-lingual, multi-hop-ish, and unanswerable; each with gold doc/page
      and reference answer. Validated against the corpus.
- [x] **M13 — Evaluation.** RAGAS-style metrics implemented in-repo
      (faithfulness, answer relevancy, context precision/recall, citation
      accuracy, refusal precision/recall). Baseline (dense-only, no rerank)
      vs final; ablation table; cached judge calls.
- [x] **M14 — API + UI.** FastAPI (`/ask`, `/search`, `/healthz`, `/traces`),
      streaming answer, simple single-page UI with clickable page citations.
- [ ] **M15 — Docker + deploy.** Dockerfile (CPU, non-root, models baked or
      cached), docker-compose, Hugging Face Spaces config, index build at
      image build time; smoke test in CI.
- [ ] **M16 — Final review.** README with Mermaid diagram + real eval numbers
      + failure analysis; finish all `/docs`; skeptical-interviewer review and
      fixes; write `DONE` on the first line of PROGRESS.md.

## Docs kept current throughout
`docs/LEARN.md`, `docs/DECISIONS.md`, `docs/INTERVIEW_QA.md`,
`docs/REBUILD_DRILL.md`, `docs/RESUME.md`, `docs/TODO_FOR_ME.md`
