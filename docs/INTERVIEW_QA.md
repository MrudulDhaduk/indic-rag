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
