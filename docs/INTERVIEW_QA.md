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
