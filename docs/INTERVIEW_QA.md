# INTERVIEW Q&A

Target: 30 questions with strong answers, grounded in *this* codebase
(including scaling and debugging scenarios). Filled in as components land so
that every answer can point at real code and real numbers.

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
**3. How do you make document ingestion reliable against flaky government websites?**
Three layers in `corpus/download.py`: (1) classify errors — retry transport
errors, 429 and 5xx with exponential backoff + jitter, fail fast on 404;
(2) validate content, not status — the body must start with `%PDF-`, because
these sites return HTML "access denied" pages with HTTP 200; (3) make runs
idempotent — write to `*.part` then atomically rename, skip files whose sha256
matches the manifest. One bad document yields a `failed` result and a non-zero
exit code but never aborts the batch.

**4. A regulator silently replaces a PDF. What happens to your system?**
The manifest pins a sha256 per document. On the next download the status is
`changed` and a warning is logged. Downstream, that document's chunks must be
re-parsed and re-embedded (the index build is keyed by doc id + sha), and any
golden-set questions pointing at that document need their gold pages
re-validated, since page numbers can shift. In production I'd keep old
versions (regulatory answers are time-sensitive: "what was the rule in March?")
and add `effective_from/until` metadata.

**5. Your Hindi PDFs extracted as garbage. How did you find out, and what did you do?**
I looked at the output instead of trusting the library: `िदनांक … माːर … प्रʲ`
for `दिनांक … मास्टर … प्रश्न`. Root cause: the PDFs embed Nirmala UI subsets whose
ToUnicode maps are wrong for conjunct glyphs, and glyphs are stored in visual
order. I confirmed it was the files (PyMuPDF, pdfium and pdfminer all agree),
wrote a detector (`corruption_score`: IPA/Latin-Extended code points or a
word-initial dependent vowel), and routed only those pages to OCR. Plain OCR
fixed words (72% → 97%) but broke numbers (99% → 59%: "2016" read as "206"),
so I merge by bounding box — ASCII tokens from the text layer, Devanagari from
OCR — reaching 98.2% words and 95.7% numbers against RBI's own HTML version of
the same FAQs (`eval/hindi_extraction.json`).

**6. Why not just send the pages to a vision LLM?**
Cost and quota (free tier), non-determinism (a re-run could change the corpus
and silently invalidate gold labels), and hallucination risk on exactly the
tokens that matter — amounts, dates, section numbers. Tesseract + text layer is
deterministic, cached, and each source is used only where measured to be
reliable. A VLM would be my next experiment for table-heavy pages, evaluated
with the same script.

**7. How do you know a parsing change didn't make things worse?**
Three guards: unit tests on pure functions with real corrupted strings as
fixtures (`tests/test_clean.py`, `tests/test_ocr_merge.py`); the ground-truth
script, which gives word/number accuracy per method; and `parse_report.json`
(pages per method, empty pages, residual corruption per document) which is
diffable between runs. `PARSER_VERSION` invalidates the parse cache so stale
output can't mask a regression.

**8. (Debugging) A user says the answer cites page 12 but the text is on page 14. Where do you look?**
`page` is the 1-based PDF page index, not the printed page number, so first
check which one the user means (printed numbers often start after a cover/TOC).
If it is a real mismatch: open `data/parsed/<doc>.jsonl` at that page to see
whether text was attributed to the right page (page records are produced one
PDF page at a time, so this layer can't shift), then check the chunker's page
span for a chunk straddling a page break, then the citation validator.

## Chunking
**9. How did you chunk the documents, and why not fixed-size windows?**
Regulatory text is hierarchical (Chapter → section → numbered rule) and rules
are qualified by their neighbours, so I chunk on that structure: paragraphs are
the atoms, headings flush a chunk and are never left dangling at its end, FAQ
entries are atomic, and only an oversized paragraph is split (by sentence, with
a 160-char overlap). Each chunk keeps its page span and heading path. Fixed
windows would have cut mid-sentence and mixed unrelated FAQ answers, which hurts
both precision and citation accuracy. Size was set by inspection (median ~900
chars) and is a single config object to tune against hit@k in M7.

**10. A rule starts at the bottom of page 17 and ends on page 18. What does your citation say?**
Paragraphs are joined across page breaks (when the page ends mid-sentence and
the next starts lowercase/Devanagari, not with a marker), and each atom records
the pages its characters came from. The chunk therefore has `page_start=17,
page_end=18` and the answer cites "p. 17–18". When an oversized paragraph is
split, each sentence gets only the pages it actually touches.

**11. Why prepend the title and section path before embedding but not in what you show the user?**
A chunk reading "No. The customer may submit it later." is meaningless to an
embedder; with "Master Direction – KYC > Chapter VI > A. CDD for individuals" in
front it is retrievable. But citations must be verbatim source text, so context
lives only in `index_text`.

**12. How do you stop numbered list items inside an FAQ answer being treated as new questions?**
A running-number guard: a bare `N.` line opens an entry only if N follows the
previous question number (or restarts at 1) *and* the line looks like a question
(a `?` early on, or short with no final period). Prefixed markers (`Q 8.`,
`प्रश्न 8.`, `प्र.8.`) are trusted. Covered by `test_chunking.py`.

**13. You found a bug in your own pipeline while chunking. Walk me through it.**
Reading Hindi chunks I saw "रह रह रहा" and "में में". Counting adjacent repeats
gave 876 in 30k Hindi words, nearly all function words. Root cause was in the OCR
merge: a clean text-layer word sitting slightly off its OCR twin counted as
"uncovered" and was re-added. I added a regression test, required the layer word
to be almost uncovered (<15%), bumped the parser version, re-ran from the OCR
cache (9 s): 876 → 52 repeats. Lesson: eyeball real output at every stage;
aggregate metrics (98% word accuracy) hid duplicates because the aligner
ignores insertions.

## Retrieval
**14. Explain BM25 and when it beats embeddings.**
BM25 scores a chunk by summing, over query terms, idf × a saturating function of
term frequency, normalised by chunk length (k1 controls saturation, b length
normalisation). It wins when the answer hinges on an exact token — "Form 60",
"Regulation 18(9)", "₹50,000", a circular number — which a dense embedding
smears into "something about forms". It needs no model and is explainable
(you can print which terms contributed). It loses on paraphrase and across
languages, which is why this system fuses it with dense retrieval.

**15. How did you handle Hindi in the sparse index?**
Whitespace splitting is wrong for Devanagari + punctuation + digits, so the
tokenizer splits by script, normalises Unicode (nukta, chandrabindu, zero-width
joiners, Devanagari digits), applies a light Hindi suffix stripper (so
`खाते/खाता/खातों` match) and *never* the English stemmer, plus small stop lists.
I demonstrated the limits instead of hiding them: BM25 can't bridge `KYC` and
`केवाईसी`, and for "cheque truncation system" (English) it can't find the Hindi-only
FAQ that answers it. That is a measured argument for the dense side.

**16. Why write BM25 yourself instead of using a library or Elasticsearch?**
I needed pre-filtering by regulator/language/doc, deterministic tie-breaking, a
versioned on-disk format that refuses a stale index, and tests on tiny
fixtures; that's ~100 lines. At this corpus size pure Python is milliseconds.
Past ~100k chunks I would move to OpenSearch (BM25 + kNN in one engine, shards,
real analyzers) — the retriever interface (`search(query, k, filter) -> Hit[]`)
is what the rest of the system depends on, so the swap is local.

**17. Your index was built last week and a document was re-parsed. How do you know it's stale?**
Each index stores a fingerprint (hash of all chunk ids + index texts). Loading
with the current chunks compares fingerprints and raises `StaleIndexError`;
the CLI/API refuses to serve a mismatched index rather than returning citations
that point at text that no longer exists.

**18. Why bge-m3, and how did you decide that on a CPU-only budget?**
Requirement: one embedding space for Hindi and English, because the corpus mixes
both and I want English questions to find Hindi-only answers. Candidates were
multilingual-e5 (faster, weaker on Hindi/long text), LaBSE (not trained for
retrieval) and API embeddings (free-tier quota, non-reproducible). I measured
bge-m3 on the target CPU: 0.66 s/chunk, ~27 minutes for the corpus once,
cached — acceptable because indexing is offline and query latency is one
forward pass. If the HF Space were too slow I'd ship the ONNX/int8 export or
fall back to e5-small, and I'd decide it with the retrieval metrics, not by feel.

**19. FAISS flat vs HNSW vs a vector database?**
Flat is exact brute force: 2.4k × 1024 is ~2.5M multiply-adds per query, well
under a millisecond. HNSW or IVF make sense past ~10⁵–10⁶ vectors, trading a
little recall for sub-linear latency, and a vector DB (Qdrant, pgvector,
OpenSearch kNN) when you need persistence, concurrent writers, replication or
hybrid search in one engine. The interface (`search(query, k, filter)`) is the
same, so the swap is local. I would not pay operational cost for approximate
search I can't measure a benefit from.

**20. How do you apply metadata filters in vector search?**
Pre-filter. FAISS gets an ID selector so the scan only covers eligible chunks
and the top-k is full. Post-filtering the top-k throws away results and can
return nothing ("SEBI only" when the top-10 are all RBI). The cost of pre-filter
on flat search is nil; with HNSW it needs filter-aware traversal or a larger
`ef`, a known tuning problem in vector DBs.

**21. A bug you found with tests: the embedding cache silently never saved. How?**
`EmbeddingCache` defines `__len__`, so an *empty* cache is falsy and
`if cache:` skipped the write — the cache could never become non-empty. The unit
test "second call must not re-encode" failed; I noticed while a 27-minute
embedding job was already running, so I killed and restarted it with
`if cache is not None`. Lessons: never truth-test objects that define `__len__`
or `__bool__`; and write the resumability test *before* starting the long job.

**22. How would you serve this if the corpus grew 100× (250k chunks)?**
Embedding: GPU or batch job with the same content-hash cache so only changed
chunks re-embed. Index: HNSW/IVF-PQ in FAISS or a vector DB (memory: 250k × 1024
× 4 B = 1 GB flat; int8/PQ cuts 4–32×). Sparse side: OpenSearch instead of the
in-process BM25. Keep the pre-filter by regulator/doc type to shrink the search
space, shard by regulator, and keep the reranker's candidate count fixed so
latency doesn't grow with the corpus.

**23. Explain Reciprocal Rank Fusion and why you chose it over score fusion.**
Each retriever returns a ranked list; a chunk's fused score is Σ w/(k+rank) over
the lists it appears in. It needs no score calibration — BM25 scores are
unbounded and query-dependent, cosine similarities live in a narrow band — and
k=60 keeps one list's top rank from dominating. Score fusion (normalise, then add)
can beat RRF when you can tune weights, but normalisation is fragile for queries
with few matches. I made weights configurable and left the final choice to an
ablation on the golden set.

**24. Your hybrid retriever scored *worse* than dense-only on your benchmark. What did you do?**
Looked at the failures instead of tuning blindly. 172 of 196 English→Hindi top-1
"misses" were English chunks on the same topic that BM25 promoted — KYC
directions, the exchange-of-notes circular — which are legitimate sources, but my
benchmark's gold was only the Hindi FAQ twin. So the metric was too narrow to
judge hybrid; it *is* valid for the claim "BM25 cannot cross languages and dense
can" (0.01 vs 0.88 hit@1). I wrote that into DECISIONS, kept equal-weight RRF as
the default, and deferred the weight decision to the golden-set ablation, where
every legitimate source is labelled. I also found a tie-break flaw — equal RRF
scores went to BM25 first — and changed it so the stronger retriever wins ties.

**25. How do you evaluate retrieval separately from generation, and why?**
Retrieval metrics (hit@k, recall@k, MRR at the *page* level) need no LLM, are
deterministic and free, and localise failures: if the gold page isn't in the top
10, no prompt can fix the answer; if it is but the answer is wrong, the problem
is generation or ranking. The eval harness scores `(doc, page-overlap)` because
that's what a citation claims.

**26. How would you create evaluation data without hand-labelling hundreds of questions?**
Exploit structure: the bilingual FAQ twins give 392 cross-lingual cases with
exact gold for free. For the golden set I'd combine LLM-generated questions from
sampled chunks (checked by a second pass and by me), hand-written multi-hop and
unanswerable questions, and always validate gold pages against the parsed text.
Caveat to state: generated questions leak wording from the chunk, which
flatters BM25 — so I also keep the paraphrased and cross-lingual slices.

**27. Why a cross-encoder reranker, and what does it cost?**
The dense retriever compares two independently computed vectors; a cross-encoder
attends over query and passage jointly, so it can tell "Aadhaar is not mandatory"
from "Aadhaar is mandatory for subsidies" — the kind of distinction regulatory
questions turn on. The price is one forward pass per pair: 0.5 s per candidate on
4 CPU cores for bge-reranker-v2-m3. So it only sees a window of 10, results are
cached by (model, query, passage), and the window size is a config knob I'd tune
against latency SLOs and retrieval metrics.

**28. Your reranker made things worse at first (0.82 vs dense 0.89). What happened?**
The reranker was fine: it scored 0.817 when its window only contained the gold
chunk 0.824 of the time — it ordered what it was given nearly perfectly. The
bottleneck was the *window*: RRF let a noisy BM25 list crowd out good dense hits.
Round-robin interleaving gives each retriever guaranteed slots (window recall
0.82 → 0.98) and the reranked pipeline reached 0.916 hit@1, 0.938 MRR. Lesson:
measure window recall before blaming the reranker; in a two-stage system the
first stage's recall is the ceiling.

**29. How do you decide when the system should refuse to answer?**
Two stages. (1) A retrieval-confidence gate on the top reranker probability —
on my dev data, off-topic questions score ≈0.001 and answerable ones 0.99, so a
threshold of 0.2–0.5 refuses 80–92% of unanswerable queries at 3–5% false
refusals, before any LLM call. (2) The generator is instructed to say "not found
in the sources" and must cite; unsupported answers are caught by citation
validation. Near-topic traps ("Who is the current RBI Governor?" scored 0.82)
get through stage 1, which is why stage 2 exists. The threshold is tuned on the
golden set to hit a stated false-refusal budget, not picked by feel.

**30. The reranker adds 5 s of CPU latency. How would you cut it?**
In order of cheapness: shrink the window (the metrics say how far), cache pair
scores, run int8/ONNX quantised inference (~2×), batch by length, switch to a
smaller multilingual cross-encoder (~4×) and re-measure, or move reranking to a
GPU/serverless endpoint. And skip it when the first stage is already
confident (e.g. dense top-1 ≫ top-2) — a latency/quality trade-off I'd only adopt
if the golden-set numbers show no loss.

## LLM engineering
**31. How do you make LLM calls reliable and cheap on a free tier?**
Four layers in `indic_rag/llm`: a content-addressed disk cache (every distinct
request hits the API once, ever — evaluation reruns are free and bit-identical at
temperature 0); a sliding-window rate limiter that cache hits bypass; retry with
exponential backoff and jitter on exactly the retryable errors (429/5xx/timeouts),
honouring the server's `retryDelay`, and fast failure on 4xx; and a hard timeout
per request, because I measured the same prompt taking 1 s, 52 s and 153 s on
different models. Failures are typed (`LLMRateLimitError`, `LLMOutputError`) so
callers decide what to do — the API returns a 503 with a message, the evaluator
records the item as errored rather than aborting.

**32. The brief said gemini-2.5-flash; it returned 404. What did you do?**
Read the error (the model is retired for new users), listed the models the key can
use, and measured latency and behaviour per candidate rather than taking the
suggested replacement on faith: 3.8-flash took 153 s for "OK", 3.5-flash burns
tokens on hidden thinking and hits `MAX_TOKENS`, 3.5-flash-lite answered in ~1 s.
I made the model a setting, documented the measurement (D15), and added a
`truncated` flag so thinking-token truncation is detectable instead of silently
producing half answers.

## Answering
**33. Walk me through what happens between a question and a cited answer.**
Retrieve (hybrid candidates → cross-encoder rerank). Gate 1: if the best reranker
probability is under 0.3 we refuse without calling the LLM. Otherwise the top sources
(minus any the reranker scored < 0.05) go into a prompt as numbered, fenced
`<source>` blocks with title, regulator and page span; the model must reply with JSON
`{answerable, answer}` and cite every sentence `[n]`. Gate 2: `answerable=false` → refuse.
Then deterministic validation: phantom `[n]` are stripped and reported, an answer with
no valid citation is refused, and multi-digit numbers not present in the cited sources
are flagged. The response carries status, refusal reason, citations with page numbers
and URLs, all retrieved passages, gate diagnostics, warnings and timings.

**34. How do you know your citations are right, and what can't you catch?**
Cheap checks run on every answer: the cited source must exist, each sentence's content
words should mostly appear in the passage it cites (same script only), and every amount,
date or section number must appear in a cited passage. Those catch phantom citations and
wrong numbers — the costliest errors in regulation — at zero model cost. They can't catch
a fluent paraphrase that inverts meaning ("not mandatory" → "mandatory"), so the offline
evaluation adds an LLM-judge faithfulness score; I'd also log the advisory flags in
production and review the flagged answers.

**35. What stops a malicious document from hijacking the answer (prompt injection)?**
Defence in depth, not a promise: sources are fenced and the system prompt declares them
untrusted data; a document can't close its own fence; and the output is validated
independently of the model's claims — a citation to a source that wasn't shown is
stripped and an answer with no valid citation is refused. The residual risk is a
poisoned document that is itself retrieved and cited; the mitigation there is corpus
provenance (only official RBI/SEBI URLs with pinned sha256 in the manifest).

## Observability
**36. A user says "it gave me a wrong answer yesterday". How do you debug it?**
Every answer carries a request id that is in each log line and in a JSONL trace.
`indic-rag trace <id>` shows the question, stage timings, every retrieved passage with
its reranker score and per-retriever ranks (BM25 vs dense), which passages reached the
prompt, which were cited, the gate outcome, validation findings, and the prompt/response
hashes that locate the exact cached LLM call. That separates the failure classes in
minutes: gold passage not retrieved (retrieval), retrieved but cut (reranker/threshold),
in the prompt but misread (generation), or cited but unsupported (validation). Then I
add the case to the golden set so it can't regress silently.

## Evaluation data
**37. How did you build your evaluation set, and why not generate it with an LLM?**
100 questions, written by hand after reading the passage each one points at: 32 answerable
English, 18 Hindi, 14 cross-lingual, 11 multi-hop and 25 unanswerable, each with the gold
document, the 1-based pages and a reference answer in the question's language. I did generate
questions with a model for the 392-case cross-lingual retrieval benchmark, and that is the
right tool for scale, but generated questions borrow the chunk's own wording and their "gold"
is by construction the chunk they came from, so retrieval looks better than it is and no case
ever needs two documents. For the set that decides whether the system is good, I wrote the
questions in a user's words, never reusing the source's heading.

**38. How do you know the labels are right?**
Two layers. `indic-rag golden-check` is a hard gate: a gold document not in the corpus, a page
the document does not have, an answerable case with no reference answer, an unanswerable case
with gold, a Hindi question with an English reference, a duplicate id or question — all fail
the build. Then I ran all four retrievers over every answerable case and inspected each case
no retriever found, because that is either a bad label or a genuinely hard question. One
survived as a real failure (an English question whose only answer is in a Hindi FAQ, beaten by
a topically close English direction) and it stays in the set — a golden set you prune when it
embarrasses you stops measuring anything.

**39. Your reranker improved the FAQ-twin benchmark but lowered hit@1 on the golden set. Which do you believe?**
Both, for different questions. On the 392 FAQ-twin queries the reranker lifted hit@1 from
0.885 to 0.916; on the golden set it moved hit@1 from 0.867 (dense) to 0.800, and the loss is
concentrated in cross-lingual cases (0.786 → 0.643). The twin benchmark asks the question in
the language of a document that is a near-paraphrase of it, which is where a cross-encoder is
strongest; the golden set asks natural questions whose answer may be in the other language,
where the cross-encoder scores a same-language distractor above a correct cross-language
passage. The honest conclusion is that one benchmark was too easy and too narrow to justify
the component on its own — which is why the final ablation runs on the golden set, and why the
first-stage recall (0.987 at k=10) matters more than the reranker's ordering.

## Evaluation results
**40. Your final pipeline is just dense retrieval. Why did you build hybrid search and a reranker?**
Because I expected them to help and the only way to know was to measure. On a 100-question
hand-labelled set, dense-only scored 0.913 answer correctness and 0.993 faithfulness; hybrid
plus reranker plus a refusal gate scored 0.873 and 0.973, a difference inside the noise
(paired 95% interval −0.089 to 0.000). The ablation says why: BM25 finds none of the 14
cross-lingual questions at rank 1, so fusing it with a strong multilingual embedder mostly adds
wrong candidates (context recall −0.093, outside noise), and the cross-encoder prefers a
same-language distractor over a correct passage in the other language. I shipped the simpler
system and kept the others as modes with their measured trade-off.

**41. How do you evaluate a RAG system without trusting an LLM judge blindly?**
Three things. First, every metric that can be computed from labels is: context precision and
recall, citation precision and recall and refusal precision and recall all come from gold
pages, with no model involved. Second, the judged metrics (faithfulness, correctness,
relevancy) are narrow, structured questions with JSON output, and the judge for correctness
compares against a reference I wrote. Third, I hand-checked 15 verdicts: all 15 correctness
calls were right, one faithfulness flag was too strict, and one answer was graded differently
in two arms. I report that next to the scores, and I say that judge and generator are the
same model, so errors both share are invisible.

**42. Two systems score 0.91 and 0.87 on 100 questions. Is the first one better?**
Not on that evidence. The bootstrap interval on each score is about ±0.06. I use a paired
bootstrap — resample the same questions for both systems — which removes the variance that
comes from some questions being hard for everyone; the interval of the difference was
−0.089 to 0.000, which includes zero. To separate 4 points reliably I would need several
hundred questions.

**43. Where does your system fail?**
Multi-hop questions: 6 of 11 answered. In every refusal only one of the two needed passages
was retrieved, and the model declined to answer half a question — the right behaviour on the
wrong input. The fix is query decomposition. Second, a false-premise question ("when was the
new ₹5,000 note issued?") gets a true-but-misleading answer in every arm. Third, one answer
translated ₹5,00,000 as ₹5,000,000, which the citation validator cannot see because it checks
that citations exist, not that numbers match.

**44. Your evaluation hit a rate limit halfway. What did you change?**
The free tier allows 500 requests a day and a judged arm costs about 310. My retry logic
treated the daily-quota 429 like a per-minute one and slept through ten retries per call; a
run burned two hours that way. I now read the quota id from the error, raise a distinct error
without retrying, save a row after every question and skip finished rows on the next run. I
also found the code read the server's retry hint from an attribute the SDK does not have, so
the hint had never been honoured — the test double had the same wrong shape, which is why
tests passed. There is now a test against the real exception class.

## Serving
**45. Your API streams the answer. How, and why not token by token?**
Server-sent events by stage: `sources` as soon as retrieval finishes, a `status` when the model
starts, and `final` with the validated answer. The model returns a JSON envelope and I refuse any
draft without a valid citation, so token streaming would show text I might retract and cannot
stream a JSON field cleanly anyway. Showing the retrieved passages during the 1-9 s of
generation gives most of the perceived-latency benefit without that conflict.

**46. Your demo will sit on a public URL with one free-tier API key. What stops one visitor
from burning it?**
A per-client sliding-window limit (10 a minute), a cap of four concurrent answers with a queue
timeout, a 1,000-character question limit, and a distinct response when the LLM's daily quota is
spent (503 with `Retry-After`, shown to the user instead of a spinner). The client identity is
the socket address unless I run behind a trusted proxy, because `X-Forwarded-For` is
attacker-controlled otherwise. The limits are in memory and per process, so with several workers
the real limit multiplies; at that point I would move it to Redis or the gateway.

**47. What did you do about the trace endpoint exposing user questions?**
It is off unless an admin token is configured, requires a bearer token compared in constant
time, and returns 403 versus 401 so a misconfiguration is visible. Separately, a setting stores
only hashes of questions and answers. The corpus is public but the questions people type may
not be, which is why the default is closed rather than open with a warning.

**48. Why did you commit the search indexes to git? Isn't that an anti-pattern?**
Usually yes; here the build-time alternative is worse. Embedding 2,417 chunks on a CPU took 27
minutes and ingestion needs 37 PDFs from sites that rename files, plus OCR. A 14 MB bundle makes
the image build deterministic. The risk is drift between the bundle and the code, so I added a
check that ties them together: fingerprints for chunks versus indexes, and a re-embedding of five
chunks that must reproduce the stored vectors to cosine 0.995. It runs in the Docker build and in
a unit test, so a stale bundle fails before it ships. If the corpus grew past ~100 MB of vectors I
would move them to object storage and keep the verification.

**49. How do you know the model in production produces the same vectors as the one that built the index?**
A name check is not enough because a Hugging Face repo can change under the same name, so I pin
the commit and verify numerically: embed a few indexed chunks with the runtime model and compare
with the stored vectors. My measured minimum cosine is 1.00000. A wrong revision or tokenizer
change would show up as a visible drop, and the Docker build fails.

**50. What breaks first if this goes from a demo to real traffic?**
The shared LLM quota (500 requests a day on the free tier) well before CPU. Then in order: the
per-process rate limit and trace files, which assume one container; retrieval serialised behind a
lock, fine at a few requests a second but not at fifty; and the SSE endpoint holding a thread per
in-flight answer. The fixes are known: a paid key with batching and a cache, Redis or the gateway
for limits, a vector database with a read replica instead of an in-process FAISS index, and an
async LLM client so waiting costs a coroutine instead of a thread.
