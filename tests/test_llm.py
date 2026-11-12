import logging
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from indic_rag.config import Settings
from indic_rag.llm import (
    CachedLLM,
    DiskCache,
    GeminiClient,
    LLMDailyQuotaError,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
    MockLLM,
    RateLimiter,
    build_llm,
    cache_key,
    generate_json,
)
from indic_rag.llm.gemini import is_retryable, retry_after_seconds

# ------------------------------------------------------------------ rate limiter


class FakeClock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_rate_limiter_allows_burst_then_waits_for_the_window():
    clock = FakeClock()
    rl = RateLimiter(3, clock=clock.now, sleep=clock.sleep)
    assert [rl.acquire() for _ in range(3)] == [0, 0, 0] and clock.slept == []
    waited = rl.acquire()  # 4th request must wait for the first to leave the 60 s window
    assert waited == pytest.approx(60.0) and clock.t == pytest.approx(60.0)
    clock.t += 30  # the window now holds one request (t=60) of 3 allowed
    assert rl.acquire() == 0


def test_rate_limiter_rejects_nonsense():
    with pytest.raises(ValueError):
        RateLimiter(0)


# --------------------------------------------------------------------- disk cache


def test_cache_key_covers_inputs_but_not_the_tag():
    base = LLMRequest(prompt="p", system="s", tag="a")
    assert cache_key("m", base) == cache_key("m", LLMRequest(prompt="p", system="s", tag="b"))
    for other in (LLMRequest(prompt="p2", system="s"), LLMRequest(prompt="p", system="s2"),
                  LLMRequest(prompt="p", system="s", temperature=0.5),
                  LLMRequest(prompt="p", system="s", max_output_tokens=5),
                  LLMRequest(prompt="p", system="s", json_schema={"type": "object"}),
                  LLMRequest(prompt="p", system="s", thinking_budget=0)):
        assert cache_key("m", other) != cache_key("m", base)
    assert cache_key("m2", base) != cache_key("m", base)


def test_disk_cache_roundtrip_marks_hits_and_survives_corruption(tmp_path):
    cache, req = DiskCache(tmp_path), LLMRequest(prompt="हिंदी प्रश्न?")
    key = cache_key("m", req)
    assert cache.get("m", key) is None
    cache.put("m", key, req, LLMResponse(text="उत्तर", model="m", prompt_tokens=3))
    got = cache.get("m", key)
    assert got.text == "उत्तर" and got.cached and len(cache) == 1
    next(tmp_path.rglob("*.json")).write_text("{not json", encoding="utf-8")
    assert cache.get("m", key) is None  # corrupt entry is a miss, not a crash


# ----------------------------------------------------------------------- CachedLLM


def test_cached_llm_calls_backend_once_per_distinct_request(tmp_path):
    backend, calls = MockLLM(lambda r: f"echo:{r.prompt}"), []
    limiter = RateLimiter(100)
    llm = CachedLLM(backend, DiskCache(tmp_path), limiter)
    a1, a2 = llm.generate(LLMRequest(prompt="a")), llm.generate(LLMRequest(prompt="a", tag="x"))
    llm.generate(LLMRequest(prompt="b"))
    assert len(backend.requests) == 2 and not a1.cached and a2.cached and a2.text == a1.text
    assert llm.stats.calls == 3 and llm.stats.cache_hits == 1 and not calls
    # survives a new process: a fresh wrapper over the same directory hits the cache
    again = CachedLLM(MockLLM("different"), DiskCache(tmp_path))
    assert again.generate(LLMRequest(prompt="a")).text == "echo:a"


def test_cache_hits_do_not_consume_rate_limit(tmp_path):
    clock = FakeClock()
    llm = CachedLLM(MockLLM("x"), DiskCache(tmp_path), RateLimiter(1, clock=clock.now,
                                                                  sleep=clock.sleep))
    for _ in range(5):
        llm.generate(LLMRequest(prompt="same"))
    assert clock.slept == [] and llm.stats.cache_hits == 4


def test_truncated_and_empty_responses_are_not_cached(tmp_path):
    class Flaky:
        model = "m"

        def __init__(self):
            self.n = 0

        def generate(self, req):
            self.n += 1
            if self.n == 1:
                return LLMResponse(text="half an ans", model="m", finish_reason="MAX_TOKENS")
            if self.n == 2:
                return LLMResponse(text="  ", model="m", finish_reason="STOP")
            return LLMResponse(text="full answer", model="m", finish_reason="STOP")

    llm = CachedLLM(Flaky(), DiskCache(tmp_path))
    req = LLMRequest(prompt="q")
    assert llm.generate(req).truncated and llm.generate(req).text.strip() == ""
    assert llm.generate(req).text == "full answer"  # earlier failures were not remembered
    assert llm.generate(req).cached


# --------------------------------------------------------------------- Gemini client


class ApiError(Exception):
    """Shaped like google.genai.errors.APIError: status in `.code`, parsed body in `.details`."""

    def __init__(self, code, body=None):
        super().__init__(f"{code} error")
        self.code, self.details = code, body


def raw(text="hello", finish="FinishReason.STOP", prompt=5, cand=2, thoughts=0):
    return SimpleNamespace(
        text=text, candidates=[SimpleNamespace(finish_reason=finish)],
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=cand,
                                       thoughts_token_count=thoughts))


class FakeGenai:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def gemini(script, **kw):
    sleeps = []
    client = GeminiClient("k", "gemini-test", client=FakeGenai(script), sleep=sleeps.append, **kw)
    return client, sleeps


def test_gemini_maps_response_usage_and_finish_reason():
    client, _ = gemini([raw("नमस्ते", thoughts=7)])
    r = client.generate(LLMRequest(prompt="hi", system="be brief", json_schema={"type": "object"},
                                   thinking_budget=0))
    assert (r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens, r.attempts) == (
        "नमस्ते", "STOP", 5, 9, 1)
    cfg = client._client.calls[0]["config"]
    assert cfg.system_instruction == "be brief" and cfg.response_mime_type == "application/json"
    assert cfg.thinking_config.thinking_budget == 0 and cfg.temperature == 0.0


def test_429_is_retried_with_backoff_then_succeeds():
    hint = {"error": {"details": [{"retryDelay": "13s"}]}}
    client, sleeps = gemini([ApiError(429, hint), ApiError(503), raw("ok")])
    r = client.generate(LLMRequest(prompt="q"))
    assert r.text == "ok" and r.attempts == 3 and len(sleeps) == 2
    assert sleeps[0] >= 13.5  # honours the server's retryDelay
    assert client._client.script == []


def test_timeouts_and_transport_errors_are_retried():
    client, sleeps = gemini([httpx.ReadTimeout("slow"), httpx.ConnectError("down"), raw()])
    assert client.generate(LLMRequest(prompt="q")).attempts == 3 and len(sleeps) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_client_errors_are_not_retried(code):
    client, sleeps = gemini([ApiError(code), raw()])
    with pytest.raises(LLMError, match=str(code)):
        client.generate(LLMRequest(prompt="q"))
    assert sleeps == [] and len(client._client.script) == 1


def test_exhausted_429_raises_rate_limit_error_after_max_attempts():
    client, sleeps = gemini([ApiError(429)] * 3, max_retries=3)
    with pytest.raises(LLMRateLimitError, match="3 attempts"):
        client.generate(LLMRequest(prompt="q"))
    assert len(sleeps) == 2


def test_daily_quota_429_is_not_retried():
    body = {"error": {"details": [
        {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"retryDelay": "7200s"}]}}
    client, sleeps = gemini([ApiError(429, body), raw()])
    with pytest.raises(LLMDailyQuotaError, match=r"2\.0 h"):
        client.generate(LLMRequest(prompt="q"))
    assert sleeps == [] and len(client._client.script) == 1
    per_minute = {"error": {"details": [{"violations": [
        {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}}
    assert is_retryable(ApiError(429, per_minute)) and not is_retryable(ApiError(429, body))


def test_real_sdk_error_exposes_the_body_where_we_read_it():
    errors = pytest.importorskip("google.genai.errors")
    exc = errors.APIError(429, {"error": {"code": 429, "details": [{"retryDelay": "13s"}]}})
    assert retry_after_seconds(exc) == 13.0 and is_retryable(exc)


def test_persistent_server_error_raises_llm_error():
    client, _ = gemini([ApiError(503)] * 2, max_retries=2)
    with pytest.raises(LLMError, match="unavailable after 2"):
        client.generate(LLMRequest(prompt="q"))


def test_blocked_response_without_text_is_returned_not_raised():
    class Blocked:
        candidates = [SimpleNamespace(finish_reason="FinishReason.SAFETY")]
        usage_metadata = None

        @property
        def text(self):
            raise ValueError("no parts")

    client, _ = gemini([Blocked()])
    r = client.generate(LLMRequest(prompt="q"))
    assert r.text == "" and r.finish_reason == "SAFETY"


def test_retry_helpers():
    assert is_retryable(ApiError(429)) and is_retryable(httpx.ReadTimeout("x"))
    assert not is_retryable(ApiError(400)) and not is_retryable(ValueError("x"))
    assert retry_after_seconds(ApiError(429, {"error": {"details": [{"retryDelay": "2.5s"}]}})) == 2.5
    assert retry_after_seconds(ApiError(429, {"error": {}})) is None
    assert retry_after_seconds(ValueError()) is None


def test_missing_key_is_a_clear_error_and_the_key_never_appears_in_logs(caplog):
    with pytest.raises(LLMUnavailableError, match="LLM_API_KEY"):
        GeminiClient("", "m")
    secret = "AIza-super-secret-key"
    caplog.set_level(logging.DEBUG)
    client = GeminiClient(secret, "m", client=FakeGenai([ApiError(503), raw()]), sleep=lambda s: None)
    client.generate(LLMRequest(prompt="q"))
    assert secret not in caplog.text and secret not in repr(Settings(llm_api_key=secret))


# --------------------------------------------------------------- structured output


class Verdict(BaseModel):
    supported: bool
    reason: str


def test_generate_json_parses_fenced_output_and_attaches_schema():
    llm = MockLLM('```json\n{"supported": true, "reason": "page 3"}\n```')
    v = generate_json(llm, LLMRequest(prompt="judge"), Verdict)
    assert v == Verdict(supported=True, reason="page 3")
    assert llm.requests[0].json_schema["properties"]["supported"]


def test_generate_json_makes_exactly_one_repair_attempt():
    replies = iter(["sure! here you go", '{"supported": false, "reason": "x"}'])
    llm = MockLLM(lambda r: next(replies))
    v = generate_json(llm, LLMRequest(prompt="judge", tag="j"), Verdict)
    assert v.supported is False and len(llm.requests) == 2
    assert "sure! here you go" in llm.requests[1].prompt and llm.requests[1].tag == "j:repair"


def test_generate_json_gives_up_after_the_repair():
    llm = MockLLM("not json at all")
    with pytest.raises(LLMOutputError):
        generate_json(llm, LLMRequest(prompt="judge"), Verdict)
    assert len(llm.requests) == 2


# ------------------------------------------------------------------------ factory


def test_build_llm_mock_works_offline_and_gemini_needs_a_key(tmp_path):
    s = Settings(data_dir=tmp_path, llm_api_key=None)
    assert build_llm(s, backend="mock").generate(LLMRequest(prompt="x")).text == "OK"
    with pytest.raises(LLMUnavailableError, match="INDIC_RAG_LLM_BACKEND=mock"):
        build_llm(s)
    with pytest.raises(ValueError):
        build_llm(s, backend="nope")


@pytest.mark.slow
def test_live_gemini_smoke(tmp_path):
    """One tiny real call (needs LLM_API_KEY; uses a sliver of free-tier quota)."""
    s = Settings(data_dir=tmp_path)
    if not s.has_llm_key:
        pytest.skip("no LLM_API_KEY")
    r = build_llm(s).generate(LLMRequest(prompt="Reply with exactly: OK", max_output_tokens=20))
    assert "OK" in r.text and r.prompt_tokens > 0
