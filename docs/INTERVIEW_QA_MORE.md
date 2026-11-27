# More interview questions

Narrower follow-ups that did not make the main 30 ([INTERVIEW_QA.md](INTERVIEW_QA.md)).
Some describe the system as it was at that milestone (e.g. the reranker as the default).


## Foundations
**1. Why does the API key use `SecretStr`, and what does that actually protect against?**
It prevents accidental disclosure: `repr(settings)`, `model_dump()` in a debug
log, or a traceback that prints locals all show `**********`. It does not
protect against deliberate access (`get_secret_value()`), a memory dump, or
the key being baked into a Docker layer — which is why `.env` is git-ignored
and the Space gets the key as a runtime secret (`tests/test_config.py` asserts
the non-leak behaviour).

**2. Why a contextvar for the request id instead of passing it around?**
Every log line needs it, including ones emitted deep inside retrieval code
that shouldn't know about HTTP. Contextvars are per-task in asyncio and
copied into threads started via `asyncio.to_thread`, so concurrent requests
don't bleed into each other the way a module global would.


## Ingestion
**3. Why not just send the pages to a vision LLM?**
Cost and quota (free tier), non-determinism (a re-run could change the corpus
and silently invalidate gold labels), and hallucination risk on exactly the
tokens that matter — amounts, dates, section numbers. Tesseract + text layer is
deterministic, cached, and each source is used only where measured to be
reliable. A VLM would be my next experiment for table-heavy pages, evaluated
with the same script.

**4. How do you know a parsing change didn't make things worse?**
Three guards: unit tests on pure functions with real corrupted strings as
fixtures (`tests/test_clean.py`, `tests/test_ocr_merge.py`); the ground-truth
script, which gives word/number accuracy per method; and `parse_report.json`
(pages per method, empty pages, residual corruption per document) which is
diffable between runs. `PARSER_VERSION` invalidates the parse cache so stale
output can't mask a regression.


## Chunking
**5. Why prepend the title and section path before embedding but not in what you show the user?**
A chunk reading "No. The customer may submit it later." is meaningless to an
embedder; with "Master Direction – KYC > Chapter VI > A. CDD for individuals" in
front it is retrievable. But citations must be verbatim source text, so context
lives only in `index_text`.

**6. How do you stop numbered list items inside an FAQ answer being treated as new questions?**
A running-number guard: a bare `N.` line opens an entry only if N follows the
previous question number (or restarts at 1) *and* the line looks like a question
(a `?` early on, or short with no final period). Prefixed markers (`Q 8.`,
`प्रश्न 8.`, `प्र.8.`) are trusted. Covered by `test_chunking.py`.

**7. You found a bug in your own pipeline while chunking. Walk me through it.**
Reading Hindi chunks I saw "रह रह रहा" and "में में". Counting adjacent repeats
gave 876 in 30k Hindi words, nearly all function words. Root cause was in the OCR
merge: a clean text-layer word sitting slightly off its OCR twin counted as
"uncovered" and was re-added. I added a regression test, required the layer word
to be almost uncovered (<15%), bumped the parser version, re-ran from the OCR
cache (9 s): 876 → 52 repeats. Lesson: eyeball real output at every stage;
aggregate metrics (98% word accuracy) hid duplicates because the aligner
ignores insertions.


## Retrieval
**8. How did you handle Hindi in the sparse index?**
Whitespace splitting is wrong for Devanagari + punctuation + digits, so the
tokenizer splits by script, normalises Unicode (nukta, chandrabindu, zero-width
joiners, Devanagari digits), applies a light Hindi suffix stripper (so
`खाते/खाता/खातों` match) and *never* the English stemmer, plus small stop lists.
I demonstrated the limits instead of hiding them: BM25 can't bridge `KYC` and
`केवाईसी`, and for "cheque truncation system" (English) it can't find the Hindi-only
FAQ that answers it. That is a measured argument for the dense side.

**9. Why write BM25 yourself instead of using a library or Elasticsearch?**
I needed pre-filtering by regulator/language/doc, deterministic tie-breaking, a
versioned on-disk format that refuses a stale index, and tests on tiny
fixtures; that's ~100 lines. At this corpus size pure Python is milliseconds.
Past ~100k chunks I would move to OpenSearch (BM25 + kNN in one engine, shards,
real analyzers) — the retriever interface (`search(query, k, filter) -> Hit[]`)
is what the rest of the system depends on, so the swap is local.

**10. Your index was built last week and a document was re-parsed. How do you know it's stale?**
Each index stores a fingerprint (hash of all chunk ids + index texts). Loading
with the current chunks compares fingerprints and raises `StaleIndexError`;
the CLI/API refuses to serve a mismatched index rather than returning citations
that point at text that no longer exists.

**11. How do you apply metadata filters in vector search?**
Pre-filter. FAISS gets an ID selector so the scan only covers eligible chunks
and the top-k is full. Post-filtering the top-k throws away results and can
return nothing ("SEBI only" when the top-10 are all RBI). The cost of pre-filter
on flat search is nil; with HNSW it needs filter-aware traversal or a larger
`ef`, a known tuning problem in vector DBs.

**12. A bug you found with tests: the embedding cache silently never saved. How?**
`EmbeddingCache` defines `__len__`, so an *empty* cache is falsy and
`if cache:` skipped the write — the cache could never become non-empty. The unit
test "second call must not re-encode" failed; I noticed while a 27-minute
embedding job was already running, so I killed and restarted it with
`if cache is not None`. Lessons: never truth-test objects that define `__len__`
or `__bool__`; and write the resumability test *before* starting the long job.

**13. Your hybrid retriever scored *worse* than dense-only on your benchmark. What did you do?**
Looked at the failures instead of tuning blindly. 172 of 196 English→Hindi top-1
"misses" were English chunks on the same topic that BM25 promoted — KYC
directions, the exchange-of-notes circular — which are legitimate sources, but my
benchmark's gold was only the Hindi FAQ twin. So the metric was too narrow to
judge hybrid; it *is* valid for the claim "BM25 cannot cross languages and dense
can" (0.01 vs 0.88 hit@1). I wrote that into DECISIONS, kept equal-weight RRF as
the default, and deferred the weight decision to the golden-set ablation, where
every legitimate source is labelled. I also found a tie-break flaw — equal RRF
scores went to BM25 first — and changed it so the stronger retriever wins ties.

**14. How do you evaluate retrieval separately from generation, and why?**
Retrieval metrics (hit@k, recall@k, MRR at the *page* level) need no LLM, are
deterministic and free, and localise failures: if the gold page isn't in the top
10, no prompt can fix the answer; if it is but the answer is wrong, the problem
is generation or ranking. The eval harness scores `(doc, page-overlap)` because
that's what a citation claims.

**15. How would you create evaluation data without hand-labelling hundreds of questions?**
Exploit structure: the bilingual FAQ twins give 392 cross-lingual cases with
exact gold for free. For the golden set I'd combine LLM-generated questions from
sampled chunks (checked by a second pass and by me), hand-written multi-hop and
unanswerable questions, and always validate gold pages against the parsed text.
Caveat to state: generated questions leak wording from the chunk, which
flatters BM25 — so I also keep the paraphrased and cross-lingual slices.

**16. Your reranker made things worse at first (0.82 vs dense 0.89). What happened?**
The reranker was fine: it scored 0.817 when its window only contained the gold
chunk 0.824 of the time — it ordered what it was given nearly perfectly. The
bottleneck was the *window*: RRF let a noisy BM25 list crowd out good dense hits.
Round-robin interleaving gives each retriever guaranteed slots (window recall
0.82 → 0.98) and the reranked pipeline reached 0.916 hit@1, 0.938 MRR. Lesson:
measure window recall before blaming the reranker; in a two-stage system the
first stage's recall is the ceiling.

**17. The reranker adds 5 s of CPU latency. How would you cut it?**
In order of cheapness: shrink the window (the metrics say how far), cache pair
scores, run int8/ONNX quantised inference (~2×), batch by length, switch to a
smaller multilingual cross-encoder (~4×) and re-measure, or move reranking to a
GPU/serverless endpoint. And skip it when the first stage is already
confident (e.g. dense top-1 ≫ top-2) — a latency/quality trade-off I'd only adopt
if the golden-set numbers show no loss.


## LLM engineering
**18. The brief said gemini-2.5-flash; it returned 404. What did you do?**
Read the error (the model is retired for new users), listed the models the key can
use, and measured latency and behaviour per candidate rather than taking the
suggested replacement on faith: 3.8-flash took 153 s for "OK", 3.5-flash burns
tokens on hidden thinking and hits `MAX_TOKENS`, 3.5-flash-lite answered in ~1 s.
I made the model a setting, documented the measurement (D15), and added a
`truncated` flag so thinking-token truncation is detectable instead of silently
producing half answers.


## Evaluation data
**19. Your reranker improved the FAQ-twin benchmark but lowered hit@1 on the golden set. Which do you believe?**
Both, for different questions. On the 392 FAQ-twin queries the reranker lifted hit@1 from
0.885 to 0.916; on the golden set it moved hit@1 from 0.867 (dense) to 0.800, and the loss is
concentrated in cross-lingual cases (0.786 → 0.643). The twin benchmark asks the question in
the language of a document that is a near-paraphrase of it, which is where a cross-encoder is
strongest; the golden set asks natural questions whose answer may be in the other language,
where the cross-encoder scores a same-language distractor above a correct cross-language
passage. The honest conclusion is that one benchmark was too easy and too narrow to justify
the component on its own — which is why the final ablation runs on the golden set, and why the
first-stage recall (0.987 at k=10) matters more than the reranker's ordering.


## Serving
**20. What did you do about the trace endpoint exposing user questions?**
It is off unless an admin token is configured, requires a bearer token compared in constant
time, and returns 403 versus 401 so a misconfiguration is visible. Separately, a setting stores
only hashes of questions and answers. The corpus is public but the questions people type may
not be, which is why the default is closed rather than open with a warning.
