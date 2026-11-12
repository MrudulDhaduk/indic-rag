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

_(Questions 3–30 are added with the milestones they depend on.)_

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
