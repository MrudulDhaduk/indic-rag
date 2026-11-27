"""Provider-neutral request/response types and the client protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """Base class for LLM failures."""


class LLMUnavailableError(LLMError):
    """No usable backend (missing key, library, or disabled)."""


class LLMRateLimitError(LLMError):
    """Quota/429 persisted after all retries."""


class LLMDailyQuotaError(LLMRateLimitError):
    """The per-day request quota is spent: retrying within this run cannot help."""


class LLMOutputError(LLMError):
    """The model answered, but not in the requested format (even after repair)."""


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    system: str = ""
    temperature: float = 0.0  # 0 => (near-)deterministic, and cacheable in a meaningful way
    max_output_tokens: int = 1024
    json_schema: dict[str, Any] | None = None  # ask for JSON conforming to this schema
    thinking_budget: int | None = None  # None = model default; 0 = off (where supported)
    tag: str = ""  # free-form label for logs/traces, NOT part of the cache key


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    latency_ms: float = 0.0
    cached: bool = False
    attempts: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        return "MAX_TOKENS" in self.finish_reason.upper() or self.finish_reason == "length"


class LLMClient(Protocol):
    model: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...
