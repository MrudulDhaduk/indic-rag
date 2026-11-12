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
**7. How did you chunk the documents, and why not fixed-size windows?**
Regulatory text is hierarchical (Chapter → section → numbered rule) and rules
are qualified by their neighbours, so I chunk on that structure: paragraphs are
the atoms, headings flush a chunk and are never left dangling at its end, FAQ
entries are atomic, and only an oversized paragraph is split (by sentence, with
a 160-char overlap). Each chunk keeps its page span and heading path. Fixed
windows would have cut mid-sentence and mixed unrelated FAQ answers, which hurts
both precision and citation accuracy. Size was set by inspection (median ~900
chars) and is a single config object to tune against hit@k in M7.

**8. A rule starts at the bottom of page 17 and ends on page 18. What does your citation say?**
Paragraphs are joined across page breaks (when the page ends mid-sentence and
the next starts lowercase/Devanagari, not with a marker), and each atom records
the pages its characters came from. The chunk therefore has `page_start=17,
page_end=18` and the answer cites "p. 17–18". When an oversized paragraph is
split, each sentence gets only the pages it actually touches.

**9. Why prepend the title and section path before embedding but not in what you show the user?**
A chunk reading "No. The customer may submit it later." is meaningless to an
embedder; with "Master Direction – KYC > Chapter VI > A. CDD for individuals" in
front it is retrievable. But citations must be verbatim source text, so context
lives only in `index_text`.

**10. How do you stop numbered list items inside an FAQ answer being treated as new questions?**
A running-number guard: a bare `N.` line opens an entry only if N follows the
previous question number (or restarts at 1) *and* the line looks like a question
(a `?` early on, or short with no final period). Prefixed markers (`Q 8.`,
`प्रश्न 8.`, `प्र.8.`) are trusted. Covered by `test_chunking.py`.

**11. You found a bug in your own pipeline while chunking. Walk me through it.**
Reading Hindi chunks I saw "रह रह रहा" and "में में". Counting adjacent repeats
gave 876 in 30k Hindi words, nearly all function words. Root cause was in the OCR
merge: a clean text-layer word sitting slightly off its OCR twin counted as
"uncovered" and was re-added. I added a regression test, required the layer word
to be almost uncovered (<15%), bumped the parser version, re-ran from the OCR
cache (9 s): 876 → 52 repeats. Lesson: eyeball real output at every stage;
aggregate metrics (98% word accuracy) hid duplicates because the aligner
ignores insertions.

## Retrieval
**12. Explain BM25 and when it beats embeddings.**
BM25 scores a chunk by summing, over query terms, idf × a saturating function of
term frequency, normalised by chunk length (k1 controls saturation, b length
normalisation). It wins when the answer hinges on an exact token — "Form 60",
"Regulation 18(9)", "₹50,000", a circular number — which a dense embedding
smears into "something about forms". It needs no model and is explainable
(you can print which terms contributed). It loses on paraphrase and across
languages, which is why this system fuses it with dense retrieval.

**13. How did you handle Hindi in the sparse index?**
Whitespace splitting is wrong for Devanagari + punctuation + digits, so the
tokenizer splits by script, normalises Unicode (nukta, chandrabindu, zero-width
joiners, Devanagari digits), applies a light Hindi suffix stripper (so
`खाते/खाता/खातों` match) and *never* the English stemmer, plus small stop lists.
I demonstrated the limits instead of hiding them: BM25 can't bridge `KYC` and
`केवाईसी`, and for "cheque truncation system" (English) it can't find the Hindi-only
FAQ that answers it. That is a measured argument for the dense side.

**14. Why write BM25 yourself instead of using a library or Elasticsearch?**
I needed pre-filtering by regulator/language/doc, deterministic tie-breaking, a
versioned on-disk format that refuses a stale index, and tests on tiny
fixtures; that's ~100 lines. At this corpus size pure Python is milliseconds.
Past ~100k chunks I would move to OpenSearch (BM25 + kNN in one engine, shards,
real analyzers) — the retriever interface (`search(query, k, filter) -> Hit[]`)
is what the rest of the system depends on, so the swap is local.

**15. Your index was built last week and a document was re-parsed. How do you know it's stale?**
Each index stores a fingerprint (hash of all chunk ids + index texts). Loading
with the current chunks compares fingerprints and raises `StaleIndexError`;
the CLI/API refuses to serve a mismatched index rather than returning citations
that point at text that no longer exists.
