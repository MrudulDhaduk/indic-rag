# CLAUDE.md — indic-rag

Portfolio project for AI engineer interviews (India, 2026): production RAG
over real public Indian regulatory documents (RBI/SEBI circulars; some Hindi).
Hybrid BM25 + vector search, reranker, page-level citations, refuses when the
answer isn't in the sources, RAGAS-style eval on a 100-question golden set,
tracing, FastAPI + simple UI, Docker, deploy config for Hugging Face Spaces.

## STANDING RULES

- Always work on branch `build`. At session start: git fetch, check out
  `build` (create it from main if missing), read PLAN.md, PROGRESS.md and
  ASSUMPTIONS.md, then continue from the first unchecked milestone.
- Never stop to ask me questions. Make the most reasonable choice, record
  it in ASSUMPTIONS.md, and keep going.
- After each milestone: run tests, commit with a clear message, tick it in
  PLAN.md, add a dated note to PROGRESS.md, and push to origin `build`.
- If something needs me (GPU, account, paid key, deployment login), do not
  block: write exact steps in docs/TODO_FOR_ME.md, mock or stub it, move on.
- LLM_API_KEY is a Google Gemini API key (Google AI Studio free tier).
  Use the google-genai library and a free-tier model such as
  gemini-2.5-flash. Never print or commit the key; keep .env in .gitignore.
- Free-tier limits are tight: keep eval runs small (<=100 examples), cache
  every LLM response on disk, add retries with backoff on 429 errors, and
  use local open-source embedding and reranker models (e.g. bge from
  Hugging Face) instead of paid APIs.
- Use only public documents; no private or personal data.
- Quality bar: tests, error handling + retries, logging/tracing, Dockerfile,
  README with a Mermaid architecture diagram, real eval numbers (baseline
  vs final), and an honest failure-analysis section.
- Keep these updated in /docs as you go: LEARN.md (concepts in study order,
  with the file where each lives), DECISIONS.md (choices, alternatives,
  why), INTERVIEW_QA.md (30 likely questions with strong answers, incl.
  scaling and debugging scenarios), REBUILD_DRILL.md (3 components I
  should rewrite myself), RESUME.md (3 bullets with real metrics).
- Final milestone: review the whole repo as a skeptical interviewer, fix
  weak spots, then put DONE on the first line of PROGRESS.md.
- If PROGRESS.md already starts with DONE, make no changes and end.

## Working notes (for future sessions)

- **End every session** by telling the user which model and thinking/effort
  level to use for the next session (based on the next milestone's difficulty),
  and record the same recommendation in the PROGRESS.md entry.

- **Commit messages carry no `Co-Authored-By` lines** (the user asked for them removed from
  history and not to be added again). Do not add attribution trailers of any kind to commits.

- System deps (ingestion only): `apt-get update && apt-get install -y tesseract-ocr tesseract-ocr-hin`.
- Rebuild data in a fresh container: `indic-rag download && indic-rag parse` (~6 min).
- Setup: `pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu` (inside a uv venv use `uv pip install`; `pip` on PATH may be the system one); tests: `pytest -q`; lint: `ruff check .`
- Package lives in `src/indic_rag/`; CLI entry point is `indic-rag`.
- Heavy artefacts (PDFs, parsed text, model weights, LLM cache, traces) live under
  `data/` and are git-ignored, except `data/manifest.json`, the golden set,
  committed eval reports, and the runtime bundle `data/chunks/` + `data/index/`
  (committed for the Docker image, docs/DECISIONS.md D21).
- Tests must run offline and without `LLM_API_KEY` (mock the LLM, use tiny
  fixtures). Anything needing network/models is marked `@pytest.mark.slow`.
