DONE

# PROGRESS

Newest entries first. (When the project is finished, the first line of this
file becomes `DONE`.)

## 2026-12-14 — Post-completion: deployment
- Hugging Face Docker Spaces now need a paid PRO plan, so the demo moves to Google Cloud Run:
  `deploy/cloudrun/{service.yaml,deploy.sh}`, `.gcloudignore`, `GET /readyz` (startup probe;
  CPU is throttled once a Cloud Run container counts as started), `severity` in JSON logs, D23,
  steps in `docs/TODO_FOR_ME.md`. Also `scripts/deploy_hf_space.py` (works from Windows) and
  two CI fixes; GitHub CI (tests + Docker build + smoke test) is green.

## 2026-11-27 — Session 8: final review (M16)
- **M16 done; project complete.** Reviewed the repository as a skeptical interviewer and fixed
  what that found:
  - **Multi-hop weakness addressed and measured.** Query decomposition
    (`answering/decompose.py`, D22): correctness 0.913 → 0.927 (+0.013 [0.000, +0.034]), multi-hop
    6 → 7 of 11, no other question changed; 2× LLM calls, so it ships opt-in.
  - **Bug: literal `\u20b9` escapes** in model answers showed in the UI and garbled the amount
    check; now decoded before validation.
  - **Wrong claim corrected:** the README said the validator does not check numbers; it does
    (as a warning).
  - **UI:** two passages from the same page now show as one citation.
  - **Docs:** final README (Mermaid diagram, results, ablation, failure analysis, run/deploy
    instructions), INTERVIEW_QA trimmed to 30 (20 more in `INTERVIEW_QA_MORE.md`) with stale
    answers updated, RESUME bullets with real numbers, D22, LEARN §15, ASSUMPTIONS 56-57.
  - **Latency measured** from 459 uncached generation calls: generation p50 1.06 s / p90 1.68 s;
    retrieval p50 160 ms.
- **Tests:** 266 passed, ruff clean. UI re-checked in Chromium (citation grouping).
- **Still needs the user** (`docs/TODO_FOR_ME.md`): Hugging Face login to deploy; optional
  re-check of a sample of judge verdicts. GitHub CI (tests + Docker build with baked model + smoke test) passes on `main`, after fixing two tests that assumed local files and the job's runner disk usage.

## 2026-11-27 — Session 7
- **M14 done.** `indic-rag serve` runs a FastAPI app (`src/indic_rag/api/`): `POST /ask`,
  `POST /ask/stream` (SSE: `start`, `sources`, `status`, `final`), `GET /search`, `GET /healthz`
  (`loading|ok|error`), `GET /traces[/id]` (admin token, off by default), and the single-page UI
  at `/` (no build step; sources show while the model runs, `[n]` markers jump to the passage,
  citations link to `source_url#page=N`). Request id in, in the logs and trace, out in
  `X-Request-ID`. Per-client sliding-window limit, concurrency cap, question length limit,
  `Retry-After` on 429/503. `AnswerPipeline.answer(on_stage=...)` is the new hook.
- **Verified for real, not only with stubs:** server started on the real index (2,417 chunks,
  ready in ~6 s), `/search`, `/ask` and `/ask/stream` answered English and Hindi questions with
  correct page citations, and a Chromium run drove the UI at desktop and phone width (answer,
  citations, highlight on `[n]` click, refusal path) with no console errors; screenshots read.
- **Bugs found on the way:** the reranker's SQLite score cache would have raised
  `ProgrammingError` from the API thread pool (now `check_same_thread=False` + a lock);
  adjacent citations `[1][3]` rendered as "13" (now separated); the access log lost the request
  id (logged after the context was reset).
- **Tests:** 252 pass (`tests/test_api.py` is new: readiness, answers, refusals, 503/429 paths,
  SSE order, slot release, rate limits and `X-Forwarded-For`, search, trace auth, CSP, no `innerHTML`).
- **M15 done (one step left to you: the Hugging Face login).** `Dockerfile` (multi-stage, CPU torch,
  uid 1000, port 7860, health check, `BAKE_MODEL` switch), `docker-compose.yml`, `.dockerignore`,
  `deploy/hf_space/README.md` (Space front matter), `scripts/deploy_hf_space.sh`,
  `scripts/smoke_test.sh`, and a `docker-smoke` CI job. The runtime bundle (chunks + indexes,
  14 MB) is now committed (D21); `indic-rag verify-bundle` ties it to the model weights, and the
  embedding revision is pinned. The app starts without an LLM key (`/ask` -> 503).
- **Verified here, with a real image:** built it (1.9 GB), ran it as uid 1000, `smoke_test.sh`
  passed (health, UI, English and Hindi search, `/ask` shape, `/traces` closed), the container
  reported healthy, `verify-bundle` inside it re-embedded 5 chunks with min cosine 1.00000, and a
  real question was answered with page citations through it.
- **Not verified, said plainly:** (1) the build with `BAKE_MODEL=1` (the default): this container's
  Docker uses the `vfs` storage driver and ran out of disk, so I built with `BAKE_MODEL=0` and
  mounted the local model read-only; the command that runs at build time is the same one I ran
  inside the container. (2) The `docker-smoke` CI job and (3) `deploy_hf_space.sh` have never
  run: the first needs a push to GitHub, the second your token (`docs/TODO_FOR_ME.md` item 3).
- **Disk incident:** the nested Docker daemon filled the volume; I deleted only the images,
  build cache and layers I had created, then confirmed free space. Nothing of yours was removed.
- **Carry into M16:** the answer cites the same page twice when two chunks of one page are used
  (dedupe citations by page in the UI); plus the earlier list (number check in the validator,
  false-premise prompt, trim INTERVIEW_QA to 30, README banner and Mermaid diagram).

## 2026-11-13 — Session 6, continued
- **M13 done.** All six arms ran on the golden set (`eval/results/*.jsonl`, `RESULTS.md`,
  `summary.json`); dense, rerank and rerank_nogate are judged, the other three carry label
  metrics only (A41). Dense baseline: correctness 0.913 [0.847, 0.973], faithfulness 0.993,
  relevancy 0.818, context precision/recall 0.849/0.947, refusal precision/recall
  0.793/0.920. Planned final (hybrid + reranker + gate 1): 0.873, 0.973, 0.811,
  0.810/0.940, 0.750/0.960 — no difference outside noise, most of them negative.
- **Decision (D19): ship dense-only.** `answer_mode` now defaults to `dense`; `ask` and
  `build_pipeline` read it; `dense_rerank` added as a retriever mode. Hybrid is
  significantly worse than dense on context precision and recall; the reranker lowers
  hit@1; gate 1 saves 27% of LLM calls but refuses two easy answerable questions.
- **Failure analysis written into the README:** multi-hop 6/11 answered (second passage
  not retrieved), one false-premise leak, one tangential-evidence leak, one cross-lingual
  question never retrieved, a 10× numeric translation error the validator cannot see.
- **Judge audit:** 15 dense verdicts checked by hand; 15/15 correctness calls agreed, one
  over-strict faithfulness flag, one cross-arm inconsistency. `docs/TODO_FOR_ME.md` item 2
  asks the user to repeat a sample.
- **Fixes on the way:** unjudged arms reported correctness 0.000 instead of n/a; a quota
  stop while upgrading an unjudged arm dropped its existing rows; every arm is now compared
  with the baseline in `RESULTS.md`. 221 tests pass, ruff clean.
- **Carry into M16:** number check in the citation validator (amounts in the answer must
  appear in a cited passage); false-premise instruction in the prompt; query decomposition
  if quota allows; trim INTERVIEW_QA from 44 to 30; README status banner and diagram.
- **Next:** M14 — FastAPI (`/ask`, `/search`, `/healthz`, `/traces`), streaming, single-page
  UI with clickable page citations. The default pipeline no longer needs the reranker
  model, which simplifies M15's image.

## 2026-11-12 — Session 6
- **M13 in progress (not ticked).** Evaluation harness is complete and tested:
  `evaluation/metrics.py` (label metrics, refusal precision/recall, percentile and paired
  bootstrap CIs), `evaluation/judge.py` (faithfulness with per-claim citation check,
  correctness vs the reference, answer relevancy by reverse questions), `evaluation/runner.py`
  (six arms: bm25, dense = baseline, hybrid, dense_rerank, rerank_nogate, rerank) and
  `indic-rag eval`. 219 tests pass, ruff clean.
- **Blocked by the free-tier daily quota, not by code.** `gemini-3.5-flash-lite` allows 500
  requests per day per project; one judged arm costs about 310 calls. The baseline arm (dense)
  is complete: correctness end-to-end 0.913, faithfulness 0.993, answer relevancy 0.818,
  context precision 0.849, context recall 0.947, refusal precision 0.793, refusal recall 0.920,
  2 unanswerable questions answered, 6 answerable refused. The final arm (rerank) has 65 of 100
  rows (`eval/results/rerank.jsonl`); `eval/results/RESULTS.md` is marked PARTIAL and its
  rerank column must not be quoted yet.
- **Made the run survive the quota.** (1) A 429 for the per-day quota now raises
  `LLMDailyQuotaError` at once instead of sleeping through ten retries (the killed run spent
  two hours doing that). (2) `indic-rag eval` is resumable: rows are saved after every case,
  complete rows are skipped on the next run, and cases blocked by the quota are left out rather
  than written as errors. (3) Bug found on the way: the retry code read the server's
  `retryDelay` hint from `exc.response_json`, an attribute the SDK does not have (it is
  `.details`), so the hint was never honoured in production; the test fake had the same wrong
  shape. Fixed, with a test against the real SDK exception class.
- **Baseline audit so far:** the 6 refused answerable cases are `xl-en2hi-05` (gold not
  retrieved) and five multi-hop cases where only half the evidence reached the context; the
  two answered unanswerable cases are `un-out-08` and `un-fp-05` (false premise). Judge scores
  near 0.99 look lenient and need the planned hand audit.
- **To finish M13 (next session, after the quota resets ~08:00 UTC):**
  1. `INDIC_RAG_LLM_REQUESTS_PER_MINUTE=10 indic-rag eval --arms rerank,rerank_nogate`
     (about 130 calls; rerank_nogate reuses rerank's cached calls).
  2. `INDIC_RAG_LLM_REQUESTS_PER_MINUTE=10 indic-rag eval --arms dense_rerank,hybrid,bm25 --no-judge`
     (300 calls; ablation arms get label and refusal metrics only, A41).
  3. Analysis with paired CIs, reranker decision and `answer_mode` wiring, gate-1 sweep, hand
     audit of judge verdicts, failure analysis, docs (README results, DECISIONS D19, LEARN 12,
     INTERVIEW_QA), tick M13.
  In a fresh container first rebuild data and indexes (see the setup notes in README.md).

## 2026-11-12 — Session 5
- **M12 done.** Golden set: 100 hand-written, hand-labelled questions in `eval/golden.jsonl`
  (32 answerable EN, 18 answerable HI, 14 cross-lingual, 11 multi-hop, 25 unanswerable; 29 of
  37 documents covered; every answerable case has gold doc + 1-based pages + a reference answer
  in the question's language). Written by reading each passage first (`scripts/dump_chunks.py`),
  never copying a source heading. `scripts/build_golden.py` is the editable source, the JSONL
  its output, and a test regenerates and diffs it. New `indic_rag/evaluation/golden.py`
  (`GoldenCase`, `validate_cases`, `golden_stats`) + `indic-rag golden-check`, which fails on a
  missing document, a page the document does not have, a missing/ wrong-language reference, an
  unanswerable case carrying gold, or duplicate ids/questions. `evaluate_retrieval` now skips
  cases with no gold (it previously divided by zero on them). 22 new tests; 203 pass.
- **Labels validated by running retrieval over them** (`eval/golden_retrieval.json`, all four
  retrievers over the 75 answerable cases). hit@1 / hit@10: BM25 0.493 / 0.760, dense **0.867 /
  0.987**, hybrid RRF 0.680 / 0.933, hybrid+rerank 0.800 / 0.987. Every case that no retriever
  found was inspected by hand; one survives as a genuine failure (`xl-en2hi-05`, an English
  question whose only answer is in the Hindi cheque FAQ, beaten by a topically close English
  master direction) and is kept deliberately.
- **Finding that M13 must settle:** the reranker *lowers* hit@1 on the golden set (0.800 vs
  0.867 for dense), and the loss is concentrated in cross-lingual cases (0.643 vs 0.786), the
  opposite of the FAQ-twin benchmark (rerank 0.916 vs dense 0.885). The twin benchmark asks a
  question that is a near-paraphrase of its own document — too easy and too narrow to justify
  the component. The M13 ablation should run on the golden set and include a dense-only arm;
  the two-stage gate's calibration depends on reranker scores, so dropping the reranker is not
  free (D14).
- **Also noted:** multi-hop recall@10 is only 0.73-0.77 even for dense/rerank — retrieving both
  sources is the weakest part of the pipeline.
- **Next:** M13 — RAGAS-style evaluation implemented in-repo (faithfulness, answer relevancy,
  context precision/recall, citation accuracy, refusal precision/recall), baseline (dense-only,
  no rerank) vs final, ablation table, cached judge calls, plus REBUILD_DRILL spec #3.

## 2026-11-12 — Session 4
- **M11 done.** `indic_rag/tracing.py`: `TraceStore` appends one JSON line per question to
  `data/traces/traces-YYYY-MM-DD.jsonl` (spans retrieve/gate/llm/validate with offsets,
  every retrieved passage with score + per-retriever ranks + `in_prompt`/`cited`, prompt and
  response hashes, tokens, cache hit, validation, status/refusal reason). `AnswerPipeline.answer()`
  now binds a request id to the logging contextvar (visible in every log line), stamps it on
  `Answer.request_id`, and records the trace; tracer errors are swallowed. `indic-rag ask`
  prints the request id; new `indic-rag trace [id|prefix] [--last N] [--json]`. Settings
  `trace_enabled`, `trace_store_text` (privacy switch). 12 new tests; live run verified
  (log lines carry the id, trace viewer renders). D17, ASSUMPTIONS 34-35, LEARN §10, Q36.
- **Next:** M12 golden set (100 questions: answerable EN / HI / cross-lingual / multi-hop /
  unanswerable, each with gold doc + page + reference answer, validated against the corpus).

## 2026-11-12 — Session 3
- **M10 done.** `indic_rag/answering/`: `AnswerPipeline` (retrieve → gate 1 on top reranker
  probability ≥ 0.3, skipped for uncalibrated baseline scores → drop sources < 0.05 → numbered
  fenced prompt → JSON `{answerable, answer}` → gate 2 model abstention → citation validation →
  `answered` / `refused(reason)` / `error`), `validate.py` (invalid/phantom `[n]` reported and
  stripped, no-citation refusal, multi-digit numbers absent from cited sources and question
  flagged — strict mode refuses; advisory weak/uncited sentences), `prompt.py` (sources as
  untrusted fenced data), `build_pipeline`, `indic-rag ask`. Reviewed and fixed the discarded
  M9-session draft first (invalid refs were stripped before validation so never reported;
  gate applied to non-probability scores; list markers/single digits/question numbers
  falsely flagged; no low-score source filtering).
- **Live findings:** `gemini-3.5-flash-lite` rejects `thinking_config` (400 INVALID_ARGUMENT —
  every first live call failed, cleanly, as `status=error`); it ends some Hindi sentences
  with "。" (normalised). Real 503s were retried transparently.
- **Smoke run** (`scripts/answer_smoke.py` → `eval/answer_smoke.json`, ~30 LLM calls, cached):
  25/25 unanswerable refused (20 at gate 1 without an LLM call, 5 near-topic traps — repo rate,
  current Governor, crypto, MF expense ratios, SBI minimum balance — at gate 2); 17/17
  answerable FAQ questions answered citing a gold document, 1 advisory warning. Caveats: tiny,
  and the answerable sample is English-only (Hindi checked by hand: EN↔HI both directions work).
- 159 tests pass (+slow), ruff clean. Docs: LEARN §9, DECISIONS D16, INTERVIEW_QA Q33–35 and
  renumbered (two milestones had both used Q7–8; now 35 questions — trim to the best 30 in M16),
  REBUILD_DRILL #2 spec, ASSUMPTIONS 31–33.
- **Next:** M11 — tracing: per-request trace (spans: retrieve/rerank/gate/llm/validate, latencies,
  retrieved ids + scores + per-retriever ranks, prompt/response hashes, tokens, cache hits,
  status/reason) appended to `data/traces/*.jsonl`; request ids via the existing contextvar;
  `indic-rag trace <id>`; a `/traces` endpoint comes with the API in M14. `Answer` already
  carries `timings_ms`, `gate`, `llm` and `retrieved` — reuse them rather than re-measure.

## 2026-11-12 — Session 2
- **M4 done.** `indic-rag chunk` → `data/chunks/<doc>.jsonl` (+ `eval/chunk_report.json`):
  2,411 chunks (304 Hindi) from 1,180 pages, median 909 chars, max 1,699, none
  lost (every parsed line appears in a chunk). Page-aware (a paragraph across a
  page break keeps both pages), heading-path breadcrumb in `index_text`, FAQ
  entries atomic (English `Q 8.`/`8.`, Hindi `प्रश्न 8.`/`प्र.8.`), TOC lines
  dropped. 19 new tests (55 total + 1 slow), ruff clean.
- **Bug found while eyeballing Hindi chunks:** the OCR merge duplicated words
  ("रह रह रहा", 876 adjacent repeats in 30k words). Fixed in `merge_words`
  (parser v4, re-parsed from the OCR cache in 9 s): 876 → 52. Regression test added.
- Docs updated: LEARN §3, DECISIONS D10, INTERVIEW_QA Q7–Q11, ASSUMPTIONS 17–19.
- **M5 done.** `indic-rag index-bm25` / `indic-rag search`: in-repo Okapi BM25
  (`retrieval/bm25.py`), script-aware tokenizer with Hindi nukta/chandrabindu/
  ZWJ/digit normalisation and separate light Hindi/English stemmers
  (`retrieval/tokenize.py`), pre-filters by regulator/doc/language/type,
  deterministic ties, gzip-JSON persistence guarded by a chunk fingerprint.
  2,411 chunks, 11k terms, 0.4 MB, builds in ~1 s. 19 new tests (74 total + 1
  slow), ruff clean. Hand-checked EN and HI queries (Aadhaar/KYC, ATM free
  transactions, cheque truncation): right chunk first for same-language queries;
  English "cheque truncation system" misses the Hindi-only FAQ — the
  cross-lingual gap M6 must close.
- **M6 done.** `indic-rag index-dense`: bge-m3 (1024-d, CPU) via sentence-transformers,
  vectors cached in SQLite keyed by `sha256(model, text)` (resumable; a re-chunk
  re-embedded only 22 changed chunks in 18 s), FAISS `IndexFlatIP` with ID-selector
  pre-filtering, model/fingerprint-checked persistence (`data/index/dense/`).
  First full embedding took ≈22 min on 4 vCPU. Fake `HashingEmbedder` keeps every test
  offline; a `slow` test confirms the real model matches "What is cheque truncation?"
  to the Hindi-only chunk. **Bug caught by a test:** an empty `EmbeddingCache` is falsy
  (`__len__`), so `if cache:` never wrote — fixed before it cost a second 22-min run.
- **M7 done.** `retrieval/hybrid.py` (RRF, dense-first ties, provenance in `Hit.ranks`),
  `retrieval/factory.py` (`load_retriever(mode)`), `indic-rag search --mode bm25|dense|hybrid`,
  `indic-rag eval-retrieval`, `evaluation/retrieval.py` (hit@k/recall@k/MRR at page level,
  per-category, latency, misses), negative filter `exclude_doc_ids`. Built a free
  cross-lingual benchmark from the six EN/HI FAQ twins: 392 cases
  (`eval/retrieval_xl_pairs.jsonl`). **Results:** BM25 hit@1 0.010; dense **0.880**
  (MRR 0.921); hybrid 0.281. Inspected the 172 hybrid "misses": they are legitimate
  same-topic English chunks the benchmark doesn't count, so hybrid vs dense is **not
  decided here** — the golden set (M12/M13) decides RRF weights (DECISIONS D13).
- **Also this session:** FAQ-marker detection tolerates OCR damage ("प्रश् न", "प्रशन",
  fused Q+A lines) → all 196 EN/HI FAQ entries pair up; chunks now 2,417.
  108 tests pass (+2 slow), ruff clean. Docs: LEARN §4–6, DECISIONS D11–D13,
  INTERVIEW_QA Q12–24, REBUILD_DRILL #1 spec, ASSUMPTIONS 20–25.
- **Env note:** the venv was made with `uv` — install with `uv pip install`; plain `pip`
  on PATH is the system one. `LLM_API_KEY` is present in the container environment.
  Hugging Face and the PyTorch CPU wheel index are reachable; torch, sentence-transformers,
  faiss-cpu are installed in `.venv`, bge-m3 weights are in `models/` (git-ignored).
  A fresh container must re-run: `indic-rag download && indic-rag parse && indic-rag chunk
  && indic-rag index-bm25 && indic-rag index-dense` (~35 min).
- **M8 done.** `retrieval/reranker.py`: `CrossEncoderReranker` (bge-reranker-v2-m3, sigmoid
  probabilities), disk `ScoreCache`, `RerankedRetriever` (window → rescore → top-k, keeps
  first-stage ranks for tracing); `interleave_fuse` for recall-oriented candidate windows;
  `indic-rag search/eval-retrieval --mode rerank`. Cost ≈ 0.5 s/pair on 4 CPUs → window of
  10 (~5 s cold, cached afterwards). 131-case sample: dense hit@1 0.885 → interleave+rerank
  **0.916** (MRR 0.938); a first attempt on RRF candidates stalled at 0.817 = the window's
  recall ceiling, which led to the interleave fix. Calibration (`scripts/calibrate_refusal.py`,
  `eval/refusal_calibration_dev.json`): answerable top-score median 0.994 vs unanswerable
  0.009; threshold 0.5 refuses 92% of unanswerable, wrongly refuses 5.3% of answerable;
  near-topic traps (Governor 0.82, repo rate 0.52) need the LLM-abstention stage (M10).
  Tests: 117 pass (+3 slow), ruff clean. Docs: LEARN §7, DECISIONS D14, Q25–28, A26–28.
- **M9 done.** `indic_rag/llm/`: `CachedLLM` (disk cache → rate limiter → backend),
  `GeminiClient` (google-genai; retries 408/425/429/5xx/timeouts with backoff+jitter and
  honours `retryDelay`; fails fast on 4xx; hard timeout; `truncated` flag for thinking-token
  `MAX_TOKENS`), `MockLLM`, `generate_json` (schema → validate → one repair), `build_llm`,
  `indic-rag llm-check`. **Model finding:** the brief's `gemini-2.5-flash` now 404s for new
  keys; measured alternatives (D15) and chose `gemini-3.5-flash-lite` (≈1 s, no hidden
  thinking; once 37 s — free-tier latency is erratic, hence timeouts + cache). Live smoke
  test passes (1 call). 22 new tests in `tests/test_llm.py`; 139 tests pass in total (+4 slow).
- **Next:** M10 — grounded answering: prompt with numbered sources, page-level citations,
  citation validation (every `[n]` must exist and the cited chunk must support the claim
  lexically), two-stage refusal (reranker score gate from D14 + model abstention), Hindi/
  English answer language following the question. Offline tests with `MockLLM`.

## 2026-11-12 — Session 1
- Created PLAN.md (16 milestones), ASSUMPTIONS.md,
  PROGRESS.md; branch `build` created from `main`.
- **M1 done.** Scaffold: `pyproject.toml`, `src/indic_rag` (`config.py`,
  `logging_utils.py`, `cli.py`), 6 offline tests passing, ruff clean, CI
  workflow, docs skeletons in `/docs`.
- **M2 done.** Corpus: 37 public PDFs (14 RBI directions, 6 EN + 9 HI RBI FAQs,
  3 SEBI master circulars, 5 SEBI circulars), 1,180 pages, 21 MB. Manifest with
  sha256 at `data/manifest.json`, listing in `docs/CORPUS.md`,
  `scripts/build_manifest.py` to regenerate, `indic-rag download` to fetch.
  13 tests pass.
- **Finding for M3 (important):** PyMuPDF text from the Hindi PDFs is corrupted —
  short-i matra precedes its consonant (`िदनांक` for `दिनांक`) and many
  conjuncts come out as unrelated code points (`माːर` for `मास्टर`, `प्रʲ` for
  `प्रश्न`) because the embedded fonts have broken ToUnicode maps. M3 must fix
  this (candidates: OCR the Hindi pages with Tesseract `hin`; or matra
  reordering + a per-font glyph repair table) and measure the result.
- **Next:** M3 — parsing. Start by quantifying the Hindi corruption, then pick
  the fix; `pymupdf` is installed in the venv but not yet in `pyproject.toml`.
- **M3 done.** Parsing: `indic-rag parse` → `data/parsed/<doc>.jsonl`, one
  cleaned record per page (1,180 pages, ~2.0 M chars, 0 failures, 0 empty).
  Hindi fix = hybrid text-layer + Tesseract merge (95 pages). Measured against
  RBI's HTML versions of 3 FAQs (`eval/hindi_extraction.json`): words 71.9% →
  98.2%, numbers 95.7% (text layer 99.4%, OCR-only 59.0%). OCR TSV cached under
  `data/cache/ocr/`; re-parse takes ~9 s. 36 tests (+1 slow) pass.
- **Environment note:** Tesseract is a system dependency
  (`apt-get update && apt-get install -y tesseract-ocr tesseract-ocr-hin`);
  the container is ephemeral, so a new session must reinstall it and re-run
  `indic-rag download && indic-rag parse` (~6 min, mostly OCR) before M4+.
  The Dockerfile (M15) must install it too.
- **Known limits to revisit:** tables are flattened to text (no structure);
  2 scanned pages are OCR-only; reference numbers glued to Devanagari can drop.
- **Next:** M4 — chunking over `data/parsed/*.jsonl` (page-aware, keep
  `प्रश्न/उत्तर` pairs together for FAQs, carry section headings).
- **Idea parked for M15:** committing `data/parsed/*.jsonl` (~2 MB of public
  text) would let the Docker image / HF Space build indexes without PDFs or
  Tesseract. Decide when writing the Dockerfile; record in DECISIONS.md.
