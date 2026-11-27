"""Deterministic offline LLM backend for tests and keyless demos."""

from __future__ import annotations

from collections.abc import Callable

from indic_rag.llm.base import LLMRequest, LLMResponse


class MockLLM:
    """Replies with `responder(request)`; records every request it receives.

    `responder` may be a function, or a str (constant reply)."""

    def __init__(self, responder: Callable[[LLMRequest], str] | str = "OK",
                 model: str = "mock-llm") -> None:
        self.model = model
        self._responder = (lambda _r: responder) if isinstance(responder, str) else responder
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        text = self._responder(request)
        return LLMResponse(text=text, model=self.model, finish_reason="STOP",
                           prompt_tokens=len(request.prompt.split()),
                           completion_tokens=len(text.split()))
