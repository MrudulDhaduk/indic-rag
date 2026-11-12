# DECISIONS

Format: **choice** — alternatives considered — why. Newest last.

## D1. `src/` layout + pyproject + pip (M1)
- **Alternatives:** flat layout; Poetry/uv-only lockfiles.
- **Why:** `src/` layout stops tests from importing the un-installed package
  by accident; plain pip is what Docker and Hugging Face Spaces use natively.

## D2. pydantic-settings for config (M1)
- **Alternatives:** YAML config files, Hydra, raw `os.environ`.
- **Why:** env vars are the deployment interface on Spaces/Docker; typed
  validation fails fast at start-up; `SecretStr` keeps the Gemini key out of
  logs. YAML/Hydra add a second source of truth for a project this size.

## D3. Stdlib logging with a JSON formatter (M1)
- **Alternatives:** structlog, loguru.
- **Why:** zero dependencies, works with uvicorn's loggers, and the only
  features needed are JSON output and a request-id contextvar.
