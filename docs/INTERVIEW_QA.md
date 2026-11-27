# INTERVIEW Q&A

30 questions with answers grounded in *this* codebase and its measured numbers, including
scaling and debugging scenarios. Twenty more, on narrower topics, are in [INTERVIEW_QA_MORE.md](INTERVIEW_QA_MORE.md).


## Ingestion
**1. How do you make document ingestion reliable against flaky government websites?**
Three layers in `corpus/download.py`: (1) classify errors — retry transport
errors, 429 and 5xx with exponential backoff + jitter, fail fast on 404;
(2) validate content, not status — the body must start with `%PDF-`, because
these sites return HTML "access denied" pages with HTTP 200; (3) make runs
idempotent — write to `*.part` then atomically rename, skip files whose sha256
matches the manifest. One bad document yields a `failed` result and a non-zero
exit code but never aborts the batch.

**2. A regulator silently replaces a PDF. What happens to your system?**
The manifest pins a sha256 per document. On the next download the status is
`changed` and a warning is logged. Downstream, that document's chunks must be
re-parsed and re-embedded (the index build is keyed by doc id + sha), and any
golden-set questions pointing at that document need their gold pages
re-validated, since page numbers can shift. In production I'd keep old
versions (regulatory answers are time-sensitive: "what was the rule in March?")
and add `effective_from/until` metadata.

**3. Your Hindi PDFs extracted as garbage. How did you find out, and what did you do?**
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

**4. (Debugging) A user says the answer cites page 12 but the text is on page 14. Where do you look?**
`page` is the 1-based PDF page index, not the printed page number, so first
check which one the user means (printed numbers often start after a cover/TOC).
If it is a real mismatch: open `data/parsed/<doc>.jsonl` at that page to see
whether text was attributed to the right page (page records are produced one
PDF page at a time, so this layer can't shift), then check the chunker's page
span for a chunk straddling a page break, then the citation validator.


## Chunking
**5. How did you chunk the documents, and why not fixed-size windows?**
Regulatory text is hierarchical (Chapter → section → numbered rule) and rules
are qualified by their neighbours, so I chunk on that structure: paragraphs are
the atoms, headings flush a chunk and are never left dangling at its end, FAQ
entries are atomic, and only an oversized paragraph is split (by sentence, with
a 160-char overlap). Each chunk keeps its page span and heading path. Fixed
windows would have cut mid-sentence and mixed unrelated FAQ answers, which hurts
both precision and citation accuracy. Size was set by inspection (median ~900
chars) and is a single config object to tune against hit@k in M7.

**6. A rule starts at the bottom of page 17 and ends on page 18. What does your citation say?**
Paragraphs are joined across page breaks (when the page ends mid-sentence and
the next starts lowercase/Devanagari, not with a marker), and each atom records
the pages its characters came from. The chunk therefore has `page_start=17,
page_end=18` and the answer cites "p. 17–18". When an oversized paragraph is
split, each sentence gets only the pages it actually touches.


## Retrieval
**7. Explain BM25 and when it beats embeddings.**
BM25 scores a chunk by summing, over query terms, idf × a saturating function of
term frequency, normalised by chunk length (k1 controls saturation, b length
normalisation). It wins when the answer hinges on an exact token — "Form 60",
"Regulation 18(9)", "₹50,000", a circular number — which a dense embedding
smears into "something about forms". It needs no model and is explainable
(you can print which terms contributed). It loses on paraphrase and across
languages, which is why this system fuses it with dense retrieval.

**8. Why bge-m3, and how did you decide that on a CPU-only budget?**
Requirement: one embedding space for Hindi and English, because the corpus mixes
both and I want English questions to find Hindi-only answers. Candidates were
multilingual-e5 (faster, weaker on Hindi/long text), LaBSE (not trained for
retrieval) and API embeddings (free-tier quota, non-reproducible). I measured
bge-m3 on the target CPU: 0.66 s/chunk, ~27 minutes for the corpus once,
cached — acceptable because indexing is offline and query latency is one
forward pass. If the HF Space were too slow I'd ship the ONNX/int8 export or
fall back to e5-small, and I'd decide it with the retrieval metrics, not by feel.

**9. FAISS flat vs HNSW vs a vector database?**
Flat is exact brute force: 2.4k × 1024 is ~2.5M multiply-adds per query, well
under a millisecond. HNSW or IVF make sense past ~10⁵–10⁶ vectors, trading a
little recall for sub-linear latency, and a vector DB (Qdrant, pgvector,
OpenSearch kNN) when you need persistence, concurrent writers, replication or
hybrid search in one engine. The interface (`search(query, k, filter)`) is the
same, so the swap is local. I would not pay operational cost for approximate
search I can't measure a benefit from.

**10. How would you serve this if the corpus grew 100× (250k chunks)?**
Embedding: GPU or batch job with the same content-hash cache so only changed
chunks re-embed. Index: HNSW/IVF-PQ in FAISS or a vector DB (memory: 250k × 1024
× 4 B = 1 GB flat; int8/PQ cuts 4–32×). Sparse side: OpenSearch instead of the
in-process BM25. Keep the pre-filter by regulator/doc type to shrink the search
space, shard by regulator, and keep the reranker's candidate count fixed so
latency doesn't grow with the corpus.

**11. Explain Reciprocal Rank Fusion and why you chose it over score fusion.**
Each retriever returns a ranked list; a chunk's fused score is Σ w/(k+rank) over
the lists it appears in. It needs no score calibration — BM25 scores are
unbounded and query-dependent, cosine similarities live in a narrow band — and
k=60 keeps one list's top rank from dominating. Score fusion (normalise, then add)
can beat RRF when you can tune weights, but normalisation is fragile for queries
with few matches. I made weights configurable and left the final choice to an
ablation on the golden set.

**12. Why a cross-encoder reranker, and what does it cost?**
A bi-encoder compares two independently computed vectors; a cross-encoder reads query and
passage together, so it can in principle tell "Aadhaar is not mandatory" from "Aadhaar is
mandatory for subsidies". The price is one forward pass per pair, about 0.5 s per candidate on
4 CPU cores for bge-reranker-v2-m3, so it sees a window of 10, cached by (model, query,
passage). On my golden set it did not pay for itself: hit@1 fell from 0.867 to 0.813, mostly on
cross-lingual questions where it preferred a same-language distractor. So it is a selectable
mode, not the default, and the image does not even ship its weights.

**13. How do you decide when the system should refuse to answer?**
Three layers, and which ones run depends on the retriever. (1) With the reranker, a gate on the
top reranker probability: on a separate dev set off-topic questions scored about 0.001 and
answerable ones 0.99, and 0.3 refused most unanswerables before any LLM call. It only applies
to calibrated reranker scores, never to raw cosine or BM25 scores. (2) Always: the model must
return `answerable: false` when the passages do not answer, and must cite. (3) Always: an answer
with no valid citation is refused by deterministic validation. On the golden set the shipped
dense pipeline (layers 2 and 3) refused 23 of 25 unanswerable questions and wrongly refused 6
of 75 answerable ones. I kept the dev-calibrated threshold rather than retuning on the golden
set, because tuning on the test set would make the refusal numbers optimistic.

## LLM engineering
**14. How do you make LLM calls reliable and cheap on a free tier?**
Four layers in `indic_rag/llm`: a content-addressed disk cache (every distinct
request hits the API once, ever — evaluation reruns are free and bit-identical at
temperature 0); a sliding-window rate limiter that cache hits bypass; retry with
exponential backoff and jitter on exactly the retryable errors (429/5xx/timeouts),
honouring the server's `retryDelay`, and fast failure on 4xx; and a hard timeout
per request, because I measured the same prompt taking 1 s, 52 s and 153 s on
different models. Failures are typed (`LLMRateLimitError`, `LLMOutputError`) so
callers decide what to do — the API returns a 503 with a message, the evaluator
records the item as errored rather than aborting.


## Answering
**15. Walk me through what happens between a question and a cited answer.**
Optionally, one cheap LLM call splits a multi-fact question into sub-queries. Retrieval is
dense (bge-m3, FAISS flat, metadata pre-filter) over the question and each sub-query, merged
round-robin so every fact gets a slot; six passages go into a prompt as numbered, fenced
`<source>` blocks with title, regulator and page span. The model replies with JSON
`{answerable, answer}` and must cite every sentence `[n]`. `answerable=false` → refusal. Then
deterministic validation: phantom `[n]` are stripped and reported, an answer with no valid
citation is refused, amounts and dates absent from the cited passages are flagged. The response
carries status, refusal reason, citations with page numbers and PDF links, warnings, timings
and a request id that finds its trace. With the reranker mode a pre-LLM confidence gate sits
between retrieval and generation.

**16. How do you know your citations are right, and what can't you catch?**
Cheap checks run on every answer: the cited source must exist, each sentence's content
words should mostly appear in the passage it cites (same script only), and every amount,
date or section number must appear in a cited passage. Those catch phantom citations and
wrong numbers — the costliest errors in regulation — at zero model cost. They can't catch
a fluent paraphrase that inverts meaning ("not mandatory" → "mandatory"), so the offline
evaluation adds an LLM-judge faithfulness score; I'd also log the advisory flags in
production and review the flagged answers.

**17. What stops a malicious document from hijacking the answer (prompt injection)?**
Defence in depth, not a promise: sources are fenced and the system prompt declares them
untrusted data; a document can't close its own fence; and the output is validated
independently of the model's claims — a citation to a source that wasn't shown is
stripped and an answer with no valid citation is refused. The residual risk is a
poisoned document that is itself retrieved and cited; the mitigation there is corpus
provenance (only official RBI/SEBI URLs with pinned sha256 in the manifest).


## Observability
**18. A user says "it gave me a wrong answer yesterday". How do you debug it?**
Every answer carries a request id that is in each log line and in a JSONL trace.
`indic-rag trace <id>` shows the question, stage timings, every retrieved passage with
its reranker score and per-retriever ranks (BM25 vs dense), which passages reached the
prompt, which were cited, the gate outcome, validation findings, and the prompt/response
hashes that locate the exact cached LLM call. That separates the failure classes in
minutes: gold passage not retrieved (retrieval), retrieved but cut (reranker/threshold),
in the prompt but misread (generation), or cited but unsupported (validation). Then I
add the case to the golden set so it can't regress silently.


## Evaluation data
**19. How did you build your evaluation set, and why not generate it with an LLM?**
100 questions, written by hand after reading the passage each one points at: 32 answerable
English, 18 Hindi, 14 cross-lingual, 11 multi-hop and 25 unanswerable, each with the gold
document, the 1-based pages and a reference answer in the question's language. I did generate
questions with a model for the 392-case cross-lingual retrieval benchmark, and that is the
right tool for scale, but generated questions borrow the chunk's own wording and their "gold"
is by construction the chunk they came from, so retrieval looks better than it is and no case
ever needs two documents. For the set that decides whether the system is good, I wrote the
questions in a user's words, never reusing the source's heading.

**20. How do you know the labels are right?**
Two layers. `indic-rag golden-check` is a hard gate: a gold document not in the corpus, a page
the document does not have, an answerable case with no reference answer, an unanswerable case
with gold, a Hindi question with an English reference, a duplicate id or question — all fail
the build. Then I ran all four retrievers over every answerable case and inspected each case
no retriever found, because that is either a bad label or a genuinely hard question. One
survived as a real failure (an English question whose only answer is in a Hindi FAQ, beaten by
a topically close English direction) and it stays in the set — a golden set you prune when it
embarrasses you stops measuring anything.


## Evaluation results
**21. Your final pipeline is just dense retrieval. Why did you build hybrid search and a reranker?**
Because I expected them to help and the only way to know was to measure. On a 100-question
hand-labelled set, dense-only scored 0.913 answer correctness and 0.993 faithfulness; hybrid plus
reranker plus a refusal gate scored 0.873 and 0.973, a difference inside the noise (paired 95%
interval −0.089 to 0.000). The ablation says why: BM25 finds none of the 14 cross-lingual
questions at rank 1, so fusing it with a strong multilingual embedder mostly adds wrong candidates
(context recall −0.093, outside noise), and the cross-encoder prefers a same-language distractor
over a correct passage in the other language. I shipped the simpler system, kept the others as
modes, and spent the effort on the real weakness instead — multi-hop retrieval, via query
decomposition, which I also measured and shipped opt-in because of its cost.

**22. How do you evaluate a RAG system without trusting an LLM judge blindly?**
Three things. First, every metric that can be computed from labels is: context precision and
recall, citation precision and recall and refusal precision and recall all come from gold
pages, with no model involved. Second, the judged metrics (faithfulness, correctness,
relevancy) are narrow, structured questions with JSON output, and the judge for correctness
compares against a reference I wrote. Third, I hand-checked 15 verdicts: all 15 correctness
calls were right, one faithfulness flag was too strict, and one answer was graded differently
in two arms. I report that next to the scores, and I say that judge and generator are the
same model, so errors both share are invisible.

**23. Two systems score 0.91 and 0.87 on 100 questions. Is the first one better?**
Not on that evidence. The bootstrap interval on each score is about ±0.06. I use a paired
bootstrap — resample the same questions for both systems — which removes the variance that
comes from some questions being hard for everyone; the interval of the difference was
−0.089 to 0.000, which includes zero. To separate 4 points reliably I would need several
hundred questions.

**24. Where does your system fail?**
Multi-hop questions: 6 of 11 answered. In four of the five failures the second needed passage is
not in the top 20 for the whole question, so the model declines to answer half a question — the
right behaviour on the wrong input. I built query decomposition (one LLM call splits the question,
retrieval runs per fact, lists merge round-robin): it answered one more and fixed a partial, changed
nothing else, but doubles LLM calls, so it ships opt-in. Second, a false-premise question ("when
was the new ₹5,000 note issued?") gets a true-but-misleading answer in every arm. Third, one
reranked answer turned ₹5,00,000 into ₹5,000,000; the validator flags amounts missing from the
cited passage, but only as a warning, and the model's habit of writing literal `₹` escapes
had been garbling that check — fixed in the final review.

**25. Your evaluation hit a rate limit halfway. What did you change?**
The free tier allows 500 requests a day and a judged arm costs about 310. My retry logic
treated the daily-quota 429 like a per-minute one and slept through ten retries per call; a
run burned two hours that way. I now read the quota id from the error, raise a distinct error
without retrying, save a row after every question and skip finished rows on the next run. I
also found the code read the server's retry hint from an attribute the SDK does not have, so
the hint had never been honoured — the test double had the same wrong shape, which is why
tests passed. There is now a test against the real exception class.


## Serving
**26. Your API streams the answer. How, and why not token by token?**
Server-sent events by stage: `sources` as soon as retrieval finishes, a `status` when the model
starts, and `final` with the validated answer. The model returns a JSON envelope and I refuse any
draft without a valid citation, so token streaming would show text I might retract and cannot
stream a JSON field cleanly anyway. Showing the retrieved passages during the 1-9 s of
generation gives most of the perceived-latency benefit without that conflict.

**27. Your demo will sit on a public URL with one free-tier API key. What stops one visitor
from burning it?**
A per-client sliding-window limit (10 a minute), a cap of four concurrent answers with a queue
timeout, a 1,000-character question limit, and a distinct response when the LLM's daily quota is
spent (503 with `Retry-After`, shown to the user instead of a spinner). The client identity is
the socket address unless I run behind a trusted proxy, because `X-Forwarded-For` is
attacker-controlled otherwise. The limits are in memory and per process, so with several workers
the real limit multiplies; at that point I would move it to Redis or the gateway.

**28. Why did you commit the search indexes to git? Isn't that an anti-pattern?**
Usually yes; here the build-time alternative is worse. Embedding 2,417 chunks on a CPU took 27
minutes and ingestion needs 37 PDFs from sites that rename files, plus OCR. A 14 MB bundle makes
the image build deterministic. The risk is drift between the bundle and the code, so I added a
check that ties them together: fingerprints for chunks versus indexes, and a re-embedding of five
chunks that must reproduce the stored vectors to cosine 0.995. It runs in the Docker build and in
a unit test, so a stale bundle fails before it ships. If the corpus grew past ~100 MB of vectors I
would move them to object storage and keep the verification.

**29. How do you know the model in production produces the same vectors as the one that built the index?**
A name check is not enough because a Hugging Face repo can change under the same name, so I pin
the commit and verify numerically: embed a few indexed chunks with the runtime model and compare
with the stored vectors. My measured minimum cosine is 1.00000. A wrong revision or tokenizer
change would show up as a visible drop, and the Docker build fails.

**30. What breaks first if this goes from a demo to real traffic?**
The shared LLM quota (500 requests a day on the free tier) well before CPU. Then in order: the
per-process rate limit and trace files, which assume one container; retrieval serialised behind a
lock, fine at a few requests a second but not at fifty; and the SSE endpoint holding a thread per
in-flight answer. The fixes are known: a paid key with batching and a cache, Redis or the gateway
for limits, a vector database with a read replica instead of an in-process FAISS index, and an
async LLM client so waiting costs a coroutine instead of a thread.
