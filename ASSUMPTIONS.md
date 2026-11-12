# ASSUMPTIONS

Choices made without asking, newest last. Each has a date and a reason.
Architecture-level trade-offs get a fuller write-up in `docs/DECISIONS.md`.

| # | Date | Assumption | Why |
|---|------|------------|-----|
| 1 | 2026-11-12 | All work happens on branch `build`, created from `main`; the auto-generated session branch is not used. | Standing rules say so explicitly. |
| 2 | 2026-11-12 | Python ≥ 3.11, `src/` layout, `pyproject.toml` + pip (no Poetry). | Lowest-friction for Docker and HF Spaces. |
| 3 | 2026-11-12 | 16 milestones instead of exactly 15 (the brief said "~15"). | Final review deserves its own session. |
| 4 | 2026-11-12 | Corpus target is ~30–40 PDFs (RBI master directions/circulars/FAQs, SEBI circulars/master circulars, ≥5 Hindi documents), not a full crawl. | Enough for a meaningful 100-question golden set while keeping CPU-only indexing and a free HF Space feasible. |
| 5 | 2026-11-12 | PDFs are not committed; only a manifest (URL, title, date, sha256) is. A script re-downloads them. | Repo size; documents are public and re-fetchable; checksums make drift detectable. |
| 6 | 2026-11-12 | Models: multilingual bge family (embedder `BAAI/bge-m3`, reranker `BAAI/bge-reranker-v2-m3`) as the default candidates, to be confirmed by measurement in M6/M8; a smaller fallback is kept configurable for the free CPU Space. | Corpus has Hindi; English-only bge models would fail on Devanagari. |
| 7 | 2026-11-12 | Vector store is FAISS (in-process, flat index). | Corpus is tens of thousands of chunks at most; exact search is fast and removes a service dependency. Scaling path is documented rather than built. |
| 8 | 2026-11-12 | RAGAS-style metrics are implemented in-repo with Gemini as the judge rather than importing the `ragas` package. | Full control over caching and rate limits on the free tier; also easier to explain in an interview. |
| 9 | 2026-11-12 | Tests never need the network or `LLM_API_KEY`; model/network tests are marked `slow` and skipped in CI. | CI must be deterministic and free. |
| 10 | 2026-11-12 | Hindi documents are RBI's Hindi FAQ PDFs (9 docs), not Hindi master directions. | RBI publishes Hindi directions only as HTML (no pages to cite); the FAQ PDFs are official, paginated and mostly have English twins for cross-lingual tests. |
| 11 | 2026-11-12 | Only commercial-bank versions of RBI's 2025 consolidated directions are included (not the near-identical SFB/NBFC/co-op variants). | Near-duplicate documents would make retrieval metrics ambiguous (several "correct" sources per question). |
| 12 | 2026-11-12 | The downloader sends a browser-like User-Agent with an `indic-rag` suffix and waits between requests. | rbi.org.in rejects default client UAs; rate is kept low out of politeness. |
| 13 | 2026-11-12 | Tesseract (`hin+eng`) is an accepted system dependency for ingestion only; serving never needs it. | It is the only local, free, deterministic way to recover the Hindi text; parsed output is cached so OCR runs once per document version. |
| 14 | 2026-11-12 | Cited page numbers are 1-based PDF page indexes, not printed page numbers. | Unambiguous, always available, and what PDF viewers' "go to page" uses. |
| 15 | 2026-11-12 | Tables are flattened to reading-order text for now. | Table-structure extraction is a rabbit hole; will be revisited only if failure analysis (M13/M16) shows table questions failing. |
| 16 | 2026-11-12 | In English RBI documents the Hindi letterhead on page 1 goes through the same hybrid OCR path (1 page per document). | One code path; cost is ~3 s per document, cached. |
| 17 | 2026-11-12 | Chunk sizes (target 1,100 / min 350 / max 1,700 chars, 160 overlap on intra-paragraph splits) are character-based, not token-based. | No tokenizer dependency at ingest; chars track tokens well enough for bge-m3 (8k window) and the reranker's 512 tokens; revisit with M7 hit@k. |
| 18 | 2026-11-12 | Numeric lines ("5. Notes …") count as headings only if ≤10 words, no comma, no final punctuation; roman-numeral sub-items "(i) …" are never headings. | Precision over recall: a missed heading costs a little context, a false heading splits a rule from its text. |
| 19 | 2026-11-12 | Chunks are regenerated every run (cheap, ~2 s) with no cache, and `data/chunks/` stays git-ignored; only `eval/chunk_report.json` is committed. | Deterministic and fast, so a cache would only add staleness bugs. |
| 20 | 2026-11-12 | BM25 uses k1=1.5, b=0.75 and stemming/stop-words on; no tuning yet. | Standard defaults; the first real tuning/ablation needs the M12 golden set. |
| 21 | 2026-11-12 | BM25 is implemented in-repo and persisted as gzip JSON (`data/index/bm25.json.gz`, 0.4 MB). | See D11; small corpus, no service dependency, fingerprint-checked. |
| 22 | 2026-11-12 | Dense retrieval runs `BAAI/bge-m3` on CPU through sentence-transformers + torch (CPU wheel); weights are cached in `models/` (git-ignored), vectors in `data/cache/embeddings.sqlite`, the index in `data/index/dense/`. | Reachable from this container; 27 min one-off cost is acceptable; `torch`/`sentence-transformers`/`faiss-cpu` are optional extras (`.[ml]`) so CI and the offline test-suite stay light. |
| 23 | 2026-11-12 | The FAISS index is rebuilt from `vectors.npy` at load instead of serialising FAISS's own format. | A flat index builds in milliseconds; avoids version coupling to FAISS's on-disk format. |
| 24 | 2026-11-12 | Default hybrid = RRF k=60, equal weights, dense-first tie-break, candidate depth 30 per retriever; final weights are decided on the M12 golden set, not on the cross-lingual FAQ benchmark. | The FAQ-twin benchmark counts only the twin as relevant, so it cannot fairly rank hybrid vs dense (D13). |
| 25 | 2026-11-12 | `eval/retrieval_xl_pairs.jsonl` is generated (not hand-labelled) from the six EN/HI FAQ twins by entry order; counts are asserted equal. | Free, exact gold for the cross-lingual claim; regenerate with `scripts/make_xl_pairs.py`. |
| 26 | 2026-11-12 | The reranker window is 10 candidates built by round-robin interleaving of dense and BM25 lists; the standalone "hybrid" mode stays RRF. | Window recall 0.98 vs 0.82 for RRF at the same size (D14); 10 pairs ≈ 5 s cold on CPU. |
| 27 | 2026-11-12 | Reranker scores are cached by (model, query, passage) in `data/cache/rerank_scores.sqlite`. | Deterministic and expensive; evaluations re-run often. |
| 28 | 2026-11-12 | `eval/unanswerable_dev.jsonl` (25 hand-written questions: 10 off-topic, 15 near-topic, 5 Hindi) is a calibration aid only, to be folded into the M12 golden set. | Enough to see the score gap, too small to tune the final threshold. |
| 29 | 2026-11-12 | LLM default is `gemini-3.5-flash-lite`, not the brief's example `gemini-2.5-flash`. | 2.5-flash is retired for new keys (404); 3.5-flash-lite was the only free-tier model that was both fast and free of hidden thinking tokens (D15). Setting: `INDIC_RAG_LLM_MODEL`. |
| 30 | 2026-11-12 | Live LLM calls happen only in `slow` tests, `indic-rag llm-check`, and (from M10) generation/eval runs; the key comes from the environment/.env. | Free-tier quota is small; offline tests use `MockLLM`. |
| 31 | 2026-11-12 | Gate-1 refusal threshold 0.3 on the top reranker probability; sources below 0.05 are not shown to the LLM; strict citation mode off. | Mid-point of the D14 operating range; final values tuned on the golden set (M13). |
| 32 | 2026-11-12 | The answer language follows the question's script (Devanagari ≥ 30% → Hindi), overridable per request. | Users expect replies in the language they asked in; the corpus supports both. |
| 33 | 2026-11-12 | One LLM call per question (plus at most one JSON-repair call); no online self-verification call. | Free-tier quota; faithfulness is measured offline by the M13 judge (D16). |
| 34 | 2026-11-12 | Traces are on by default, one JSONL file per UTC day under `data/traces/` (git-ignored), including question and answer text; `INDIC_RAG_TRACE_STORE_TEXT=false` keeps only a hash, `INDIC_RAG_TRACE_ENABLED=false` turns tracing off. | The corpus is public but real users' questions may not be; text is what makes a trace debuggable, so the privacy switch is explicit. |
| 35 | 2026-11-12 | Tracing is in-repo JSONL, not OpenTelemetry/Langfuse. | No new dependency or service; the span shape maps onto OTel if export is wanted later. |

