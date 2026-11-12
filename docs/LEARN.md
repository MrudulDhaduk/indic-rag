# LEARN — concepts in study order

Read top to bottom. Each concept names the file where it lives so you can
read the code right after the idea. Sections are added as milestones land.

## 0. Project plumbing (M1)
| Concept | What to understand | File |
|---|---|---|
| 12-factor config | All tunables come from env vars; one typed `Settings` object; secrets as `SecretStr` so they can't leak via `repr`/logs. | `src/indic_rag/config.py` |
| Structured logging | JSON lines in prod, request id carried in a `contextvar` so async/threads don't mix requests up; joins logs to traces. | `src/indic_rag/logging_utils.py` |
| Lazy CLI | Heavy imports inside commands; why `--help` must stay fast. | `src/indic_rag/cli.py` |
| Offline tests | Tests never touch network/LLM; `slow` marker for the rest. | `pyproject.toml`, `tests/` |

## 1. Corpus acquisition (M2)
| Concept | What to understand | File |
|---|---|---|
| Manifest as source of truth | Why the *list* of documents is versioned (id, URL, sha256) but the PDFs are not; ids are stable slugs reused in citations and the golden set. | `src/indic_rag/corpus/manifest.py`, `data/manifest.json` |
| Idempotent, verifying downloads | Retry only what is retryable (429/5xx/transport), never 404; magic-byte check because servers return HTML error pages with HTTP 200; atomic rename so a crash never leaves a half file; sha256 drift detection. | `src/indic_rag/corpus/download.py` |
| Exponential backoff with jitter | Why jitter matters (thundering herd) and why there is a max wait. Same pattern is reused for Gemini 429s later. | `fetch_pdf()` in `download.py` |
| Testing I/O without the network | `httpx.MockTransport` lets tests script 429-then-200, 404 and HTML-instead-of-PDF. | `tests/test_corpus.py` |
| Devanagari PDFs are not "just text" | Text extracted from the Hindi PDFs has reordered matras and wrong glyph→Unicode mappings. Discovered here, solved in M3. | `PROGRESS.md` (M2 note) |
