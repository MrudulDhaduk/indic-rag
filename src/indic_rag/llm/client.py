"""The client the rest of the app uses: cache + rate limit + stats around any backend,
plus structured-output helpers."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from indic_rag.config import Settings
from indic_rag.llm.base import (
    LLMClient,
    LLMOutputError,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
)
from indic_rag.llm.cache import DiskCache, cache_key
from indic_rag.llm.gemini import GeminiClient
from indic_rag.llm.mock import MockLLM
from indic_rag.llm.ratelimit import RateLimiter

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMStats:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0  # extra attempts beyond the first
    rate_limit_wait_s: float = 0.0


class CachedLLM:
    """generate(): disk cache -> rate limiter -> backend. Cache hits are free and do
    not touch the limiter. Truncated or empty responses are returned but not cached."""

    def __init__(self, backend: LLMClient, cache: DiskCache | None = None,
                 limiter: RateLimiter | None = None) -> None:
        self.backend, self.cache, self.limiter = backend, cache, limiter
        self.model = backend.model
        self.stats = LLMStats()

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.stats.calls += 1
        key = cache_key(self.model, request)
        if self.cache is not None and (hit := self.cache.get(self.model, key)) is not None:
            self.stats.cache_hits += 1
            log.info("llm cache hit tag=%s model=%s", request.tag, self.model)
            return hit
        if self.limiter is not None:
            self.stats.rate_limit_wait_s += self.limiter.acquire()
        resp = self.backend.generate(request)
        self.stats.prompt_tokens += resp.prompt_tokens
        self.stats.completion_tokens += resp.completion_tokens
        self.stats.retries += max(resp.attempts - 1, 0)
        log.info("llm call tag=%s model=%s latency_ms=%.0f tokens=%d+%d attempts=%d finish=%s",
                 request.tag, self.model, resp.latency_ms, resp.prompt_tokens,
                 resp.completion_tokens, resp.attempts, resp.finish_reason)
        if self.cache is not None and resp.text.strip() and not resp.truncated:
            self.cache.put(self.model, key, request, resp)
        return resp


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def parse_json_model(text: str, model_cls: type[T]) -> T:
    """Parse model output as JSON into `model_cls`, tolerating ```json fences."""
    return model_cls.model_validate_json(_FENCE.sub("", text.strip()))


def generate_json_full(client: LLMClient, request: LLMRequest,
                       model_cls: type[T]) -> tuple[T, list[LLMResponse]]:
    """Ask for JSON matching `model_cls`; on malformed output make ONE repair attempt that
    shows the model its own output and the validation error, then raise LLMOutputError.
    Returns the parsed object and every raw response (for token/latency accounting)."""
    if request.json_schema is None:
        request = LLMRequest(**{**request.__dict__, "json_schema": model_cls.model_json_schema()})
    resp = client.generate(request)
    try:
        return parse_json_model(resp.text, model_cls), [resp]
    except (ValidationError, json.JSONDecodeError) as first_error:
        repair = LLMRequest(**{**request.__dict__, "tag": f"{request.tag}:repair", "prompt": (
            f"{request.prompt}\n\nYour previous reply was not valid:\n{resp.text[:1500]}\n\n"
            f"Error: {str(first_error)[:400]}\nReply again with ONLY valid JSON.")})
        resp2 = client.generate(repair)
        try:
            return parse_json_model(resp2.text, model_cls), [resp, resp2]
        except (ValidationError, json.JSONDecodeError) as second_error:
            raise LLMOutputError(f"model output is not valid {model_cls.__name__} JSON: "
                                 f"{second_error}") from second_error


def generate_json(client: LLMClient, request: LLMRequest, model_cls: type[T]) -> T:
    """`generate_json_full` without the raw responses."""
    return generate_json_full(client, request, model_cls)[0]


def build_llm(settings: Settings, *, backend: str | None = None) -> CachedLLM:
    """Backend from settings (`gemini` needs LLM_API_KEY; `mock` is offline)."""
    which = backend or settings.llm_backend
    cache = DiskCache(settings.cache_dir / "llm")
    if which == "mock":
        return CachedLLM(MockLLM(), cache=None)
    if which != "gemini":
        raise ValueError(f"unknown llm backend {which!r}")
    if not settings.has_llm_key:
        raise LLMUnavailableError(
            "LLM_API_KEY is not set. Add a Google AI Studio key to .env, or run with "
            "INDIC_RAG_LLM_BACKEND=mock for offline use.")
    client = GeminiClient(settings.llm_api_key, settings.llm_model,
                          timeout_s=settings.llm_timeout_s, max_retries=settings.llm_max_retries)
    return CachedLLM(client, cache=cache, limiter=RateLimiter(settings.llm_requests_per_minute))
