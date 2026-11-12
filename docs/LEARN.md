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
