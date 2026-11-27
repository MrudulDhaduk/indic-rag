"""Google Gemini backend (google-genai SDK) with retries and hard timeouts.

Failure handling, because the free tier is small and sometimes slow:
  * 408/429/5xx, timeouts and transport errors are retried with exponential backoff +
    jitter; a 429 that carries a server `retryDelay` waits at least that long.
  * a 429 for the *daily* quota is not retried: it raises LLMDailyQuotaError at once, so a
    batch job can stop and resume the next day instead of sleeping through its retries.
  * 400/401/403/404 are never retried (a retry cannot fix them) and surface at once.
  * every request has a hard timeout (observed: the same trivial prompt took 1 s on one
    model and 153 s on another).
  * thinking models spend `max_output_tokens` on hidden thoughts; a MAX_TOKENS finish is
    reported via `LLMResponse.truncated` so callers (and the cache) can react.
The API key is held as a SecretStr and is never logged.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import SecretStr
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from indic_rag.llm.base import (
    LLMDailyQuotaError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
)

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
_RETRY_DELAY = re.compile(r"(\d+(?:\.\d+)?)\s*s")


def _status(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _body(exc: BaseException) -> dict:
    """Parsed error body. google-genai's APIError keeps it in `.details`."""
    body = getattr(exc, "details", None)
    return body if isinstance(body, dict) else {}


def is_daily_quota(exc: BaseException) -> bool:
    """A 429 for the per-day quota (free tier: N requests per model per day). Unlike the
    per-minute limit it does not clear for hours, so backing off inside a run only burns
    time. Gemini names the quota in `QuotaFailure.violations[].quotaId`
    (e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier)."""
    if _status(exc) != 429:
        return False
    details = (_body(exc).get("error") or {}).get("details") or []
    ids = [str(v.get("quotaId", "")) for d in details if isinstance(d, dict)
           for v in d.get("violations") or [] if isinstance(v, dict)]
    return any("PerDay" in q for q in ids) or "PerDay" in str(exc)


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError | TimeoutError):
        return True
    return _status(exc) in RETRYABLE_STATUS and not is_daily_quota(exc)


def retry_after_seconds(exc: BaseException) -> float | None:
    """Server-suggested delay from a 429 body (`RetryInfo.retryDelay`, e.g. "13s")."""
    for detail in (_body(exc).get("error") or {}).get("details") or []:
        delay = detail.get("retryDelay") if isinstance(detail, dict) else None
        if isinstance(delay, str) and (m := _RETRY_DELAY.fullmatch(delay.strip())):
            return float(m.group(1))
    return None


class GeminiClient:
    def __init__(self, api_key: SecretStr | str, model: str, *, timeout_s: float = 60.0,
                 max_retries: int = 6, sleep: Callable[[float], None] = time.sleep,
                 client: Any = None) -> None:
        self.model = model
        self.timeout_s, self.max_retries, self._sleep = timeout_s, max_retries, sleep
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if client is None:
            if not key:
                raise LLMUnavailableError("LLM_API_KEY is not set")
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key,
                                  http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self._client = client

    # -- request mapping ---------------------------------------------------

    def _config(self, req: LLMRequest):
        from google.genai import types

        kwargs: dict[str, Any] = {"temperature": req.temperature,
                                  "max_output_tokens": req.max_output_tokens}
        if req.system:
            kwargs["system_instruction"] = req.system
        if req.json_schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_json_schema"] = req.json_schema
        if req.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=req.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    def _call(self, req: LLMRequest):
        return self._client.models.generate_content(
            model=self.model, contents=req.prompt, config=self._config(req))

    # -- public --------------------------------------------------------------

    def generate(self, request: LLMRequest) -> LLMResponse:
        attempts = 0

        def wait(retry_state) -> float:
            exp = wait_exponential_jitter(initial=2.0, max=60.0)(retry_state)
            hinted = retry_after_seconds(retry_state.outcome.exception()) or 0.0
            return max(exp, hinted + 0.5)

        retrying = Retrying(
            stop=stop_after_attempt(self.max_retries), wait=wait, sleep=self._sleep,
            retry=retry_if_exception(is_retryable), reraise=True,
            before_sleep=lambda rs: log.warning(
                "gemini retry %d/%d after %s (status=%s)", rs.attempt_number, self.max_retries,
                type(rs.outcome.exception()).__name__, _status(rs.outcome.exception())))
        started = time.perf_counter()
        try:
            for attempt in retrying:
                with attempt:
                    attempts += 1
                    raw = self._call(request)
        except Exception as exc:
            status = _status(exc)
            if is_daily_quota(exc):
                hint = retry_after_seconds(exc)
                raise LLMDailyQuotaError(
                    "Gemini daily request quota exhausted"
                    + (f" (resets in about {hint / 3600:.1f} h)" if hint else "")) from exc
            if status == 429:
                raise LLMRateLimitError(
                    f"Gemini quota exhausted after {attempts} attempts") from exc
            if is_retryable(exc):
                raise LLMError(f"Gemini unavailable after {attempts} attempts: "
                               f"{type(exc).__name__} {status or ''}") from exc
            raise LLMError(f"Gemini request failed ({type(exc).__name__}, status={status}): "
                           f"{str(exc)[:300]}") from exc
        return self._to_response(raw, attempts, (time.perf_counter() - started) * 1000)

    def _to_response(self, raw: Any, attempts: int, latency_ms: float) -> LLMResponse:
        usage = getattr(raw, "usage_metadata", None)
        candidates = getattr(raw, "candidates", None) or []
        finish = str(getattr(candidates[0], "finish_reason", "")) if candidates else "NO_CANDIDATE"
        try:
            text = raw.text or ""
        except (ValueError, AttributeError):  # blocked / empty candidate
            text = ""
        return LLMResponse(
            text=text, model=self.model, attempts=attempts, latency_ms=round(latency_ms, 1),
            finish_reason=finish.rsplit(".", 1)[-1],
            prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            completion_tokens=int((getattr(usage, "candidates_token_count", 0) or 0)
                                  + (getattr(usage, "thoughts_token_count", 0) or 0)))
