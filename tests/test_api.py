"""HTTP API: answering, streaming, search, traces, limits, and the static UI."""

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from indic_rag.answering import AnswerConfig, AnswerPipeline
from indic_rag.api import create_app
from indic_rag.api.ratelimit import SlidingWindowLimiter
from indic_rag.chunking import Chunk
from indic_rag.config import Settings
from indic_rag.llm import LLMDailyQuotaError, MockLLM
from indic_rag.retrieval import Hit
from indic_rag.tracing import TraceStore


def mk(i, text, *, doc, reg="RBI", lang="en", page=3, title="KYC Directions"):
    return Chunk(chunk_id=f"{doc}:{i:04d}", doc_id=doc, title=title, regulator=reg,
                 doc_type="master_direction", language=lang, source_url=f"https://x/{doc}.pdf",
                 page_start=page, page_end=page, heading_path=[], text=text,
                 n_chars=len(text), n_words=len(text.split()))


CHUNKS = [
    mk(0, "Aadhaar number is not mandatory for KYC. It may be provided voluntarily.",
       doc="rbi-kyc", page=27),
    mk(1, "Banks shall offer five free transactions in a month at own ATMs.", doc="rbi-atm",
       page=2, title="ATM charges"),
    mk(2, "केवाईसी के लिए आधार संख्या अनिवार्य नहीं है।", doc="rbi-kyc-hi", lang="hi"),
    mk(3, "Investment advisers may charge a fee of up to Rs 1,51,000 per family per year.",
       doc="sebi-ia", reg="SEBI", title="IA Regulations", page=11),
]
RANKED = [("rbi-kyc:0000", 0.99), ("rbi-atm:0001", 0.40), ("sebi-ia:0003", 0.30)]
ANSWER = json.dumps({"answerable": True, "answer": "Aadhaar is not mandatory for KYC [1]."})
ABSTAIN = json.dumps({"answerable": False, "answer": ""})


class StubRetriever:
    def __init__(self, ranked=RANKED, source="dense"):
        self.ranked, self.source, self.calls = ranked, source, []

    def search(self, query, k=10, flt=None):
        self.calls.append((query, k, flt))
        pool = [(cid, s) for cid, s in self.ranked
                if flt is None or flt.matches(next(c for c in CHUNKS if c.chunk_id == cid))]
        return [Hit(cid, s, r, self.source) for r, (cid, s) in enumerate(pool[:k], 1)]


def settings(tmp_path, **kw):
    base = {"data_dir": tmp_path, "api_rate_limit_per_minute": 0, "api_queue_timeout_s": 0.2}
    return Settings(_env_file=None, **{**base, **kw})


def make(tmp_path, llm="OK", *, retriever=None, **kw):
    llm = MockLLM(ANSWER if llm == "OK" else llm)
    st = settings(tmp_path, **kw)
    pipeline = AnswerPipeline(retriever or StubRetriever(), llm, CHUNKS, AnswerConfig(),
                              tracer=TraceStore(st.traces_dir))
    return TestClient(create_app(st, pipeline=pipeline)), pipeline, llm


def sse(text: str) -> list[tuple[str, object]]:
    out = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        name = data = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        out.append((name, data))
    return out


# --------------------------------------------------------------------- health


def test_healthz_reports_ready_and_chunk_count(tmp_path):
    client, *_ = make(tmp_path)
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["ready"] and body["chunks"] == len(CHUNKS)


def test_server_is_up_while_the_index_loads_and_asks_are_told_to_retry(tmp_path):
    gate = threading.Event()
    st = settings(tmp_path)

    def slow_loader(_):
        gate.wait(5)
        return AnswerPipeline(StubRetriever(), MockLLM(ANSWER), CHUNKS, AnswerConfig())

    with TestClient(create_app(st, loader=slow_loader)) as client:
        assert client.get("/healthz").json()["status"] == "loading"
        assert client.get("/readyz").status_code == 503
        r = client.post("/ask", json={"question": "Is Aadhaar mandatory?"})
        assert r.status_code == 503 and r.headers["Retry-After"] == "5"
        gate.set()
        for _ in range(100):
            if client.get("/healthz").json()["ready"]:
                break
            time.sleep(0.02)
        assert client.post("/ask", json={"question": "Is Aadhaar mandatory?"}).status_code == 200
        assert client.get("/readyz").json() == {"ready": True}
        assert client.get("/ready").json() == {"ready": True}
        assert client.get("/health").json() == client.get("/healthz").json() | {
            "uptime_s": client.get("/health").json()["uptime_s"]}


def test_a_failed_load_is_reported_not_raised(tmp_path):
    def broken(_):
        raise RuntimeError("no index")

    with TestClient(create_app(settings(tmp_path), loader=broken)) as client:
        for _ in range(100):
            if client.get("/healthz").json()["status"] == "error":
                break
            time.sleep(0.02)
        body = client.get("/healthz").json()
        assert body["status"] == "error" and "no index" in body["error"]
        assert "no index" in client.post("/ask", json={"question": "q"}).json()["detail"]


# ------------------------------------------------------------------------ ask


def test_ask_returns_a_cited_answer_with_page_links(tmp_path):
    client, *_ = make(tmp_path)
    r = client.post("/ask", json={"question": "Is Aadhaar mandatory for KYC?"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered"
    assert body["citations"][0]["page_start"] == 27
    assert body["citations"][0]["source_url"] == "https://x/rbi-kyc.pdf"
    assert "retrieved" not in body and "validation" not in body  # lean by default
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_debug_flag_adds_the_internals(tmp_path):
    client, *_ = make(tmp_path)
    body = client.post("/ask?debug=true", json={"question": "Is Aadhaar mandatory?"}).json()
    assert body["retrieved"] and "validation" in body


def test_client_request_id_is_honoured_when_well_formed_and_replaced_when_not(tmp_path):
    client, *_ = make(tmp_path)
    ok = client.post("/ask", json={"question": "q?"}, headers={"X-Request-ID": "abc-123"})
    assert ok.headers["X-Request-ID"] == "abc-123" and ok.json()["request_id"] == "abc-123"
    bad = client.post("/ask", json={"question": "q?"}, headers={"X-Request-ID": "a b\nc"})
    assert bad.headers["X-Request-ID"] != "a b\nc" and len(bad.headers["X-Request-ID"]) == 12


def test_refusal_is_a_normal_200_with_a_reason(tmp_path):
    client, *_ = make(tmp_path, llm=ABSTAIN)
    r = client.post("/ask", json={"question": "What is the repo rate?"})
    assert r.status_code == 200
    assert r.json()["status"] == "refused" and r.json()["refusal_reason"] == "model_abstained"


def test_llm_failure_is_503_and_a_quota_failure_says_when_to_retry(tmp_path):
    def quota(_):
        raise LLMDailyQuotaError("spent")

    client, *_ = make(tmp_path, llm=quota)
    r = client.post("/ask", json={"question": "Is Aadhaar mandatory?"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "60"
    assert r.json()["status"] == "error"


@pytest.mark.parametrize("payload", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {},
    {"question": "q", "regulator": "FED"}, {"question": "q", "language": "fr"}])
def test_bad_requests_are_422(tmp_path, payload):
    client, *_ = make(tmp_path)
    assert client.post("/ask", json=payload).status_code == 422


def test_regulator_and_language_reach_the_pipeline(tmp_path):
    stub = StubRetriever()
    client, *_ = make(tmp_path, retriever=stub)
    body = client.post("/ask", json={"question": "fees?", "regulator": "SEBI",
                                     "language": "hi"}).json()
    flt = stub.calls[-1][2]
    assert flt is not None and flt.regulators == frozenset({"SEBI"})
    assert body["language"] == "hi"


# --------------------------------------------------------------------- stream


def test_stream_shows_sources_before_the_final_answer(tmp_path):
    client, *_ = make(tmp_path)
    r = client.post("/ask/stream", json={"question": "Is Aadhaar mandatory for KYC?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse(r.text)
    assert [n for n, _ in events] == ["start", "sources", "status", "final"]
    sources = dict(events)["sources"]
    assert sources[0]["page_start"] == 27 and "ranks" not in sources[0]
    final = dict(events)["final"]
    assert final["status"] == "answered" and final["http_status"] == 200
    assert final["request_id"] == dict(events)["start"]["request_id"]


def test_stream_skips_generation_when_gate_one_refuses(tmp_path):
    stub = StubRetriever([("rbi-kyc:0000", 0.05)], source="rerank")
    client, _, llm = make(tmp_path, retriever=stub)
    events = sse(client.post("/ask/stream", json={"question": "weather?"}).text)
    assert [n for n, _ in events] == ["start", "sources", "final"]
    assert dict(events)["final"]["refusal_reason"] == "low_retrieval_confidence"
    assert llm.requests == []


def test_stream_always_ends_with_an_event_when_the_pipeline_raises(tmp_path):
    client, pipeline, _ = make(tmp_path)

    def boom(*a, **k):
        raise ValueError("kaboom")

    pipeline.answer = boom
    events = sse(client.post("/ask/stream", json={"question": "q?"}).text)
    assert events[-1][0] == "error" and "kaboom" not in json.dumps(events[-1][1])


def test_a_broken_stage_callback_does_not_break_answering(tmp_path):
    _, pipeline, _ = make(tmp_path)

    def bad(name, payload):
        raise RuntimeError("consumer died")

    ans = pipeline.answer("Is Aadhaar mandatory?", on_stage=bad)
    assert ans.status == "answered"


def test_slots_are_released_after_every_request(tmp_path):
    client, *_ = make(tmp_path, api_max_concurrent_answers=1)
    for _ in range(3):
        assert client.post("/ask", json={"question": "q?"}).status_code == 200
        assert sse(client.post("/ask/stream", json={"question": "q?"}).text)[-1][0] == "final"


def test_when_every_slot_is_busy_the_request_gets_503(tmp_path):
    client, *_ = make(tmp_path, api_max_concurrent_answers=1)
    state = client.app.state.indic
    assert state.slots.acquire(timeout=1)
    try:
        r = client.post("/ask", json={"question": "q?"})
        assert r.status_code == 503 and r.headers["Retry-After"] == "10"
    finally:
        state.slots.release()


# ---------------------------------------------------------------------- limits


def test_rate_limit_is_per_client_and_returns_retry_after(tmp_path):
    client, *_ = make(tmp_path, api_rate_limit_per_minute=2)
    assert [client.post("/ask", json={"question": "q?"}).status_code for _ in range(3)] == [
        200, 200, 429]
    r = client.post("/ask", json={"question": "q?"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_forwarded_for_is_ignored_unless_the_proxy_is_trusted(tmp_path):
    spoof = [{"X-Forwarded-For": f"10.0.0.{i}"} for i in range(3)]
    client, *_ = make(tmp_path, api_rate_limit_per_minute=1)
    assert [client.post("/ask", json={"question": "q?"}, headers=h).status_code
            for h in spoof] == [200, 429, 429]
    client, *_ = make(tmp_path, api_rate_limit_per_minute=1, api_trust_proxy=True)
    assert [client.post("/ask", json={"question": "q?"}, headers=h).status_code
            for h in spoof] == [200, 200, 200]


def test_sliding_window_limiter_expires_old_hits_and_bounds_memory():
    now = [0.0]
    lim = SlidingWindowLimiter(2, 60, max_keys=3, clock=lambda: now[0])
    assert lim.check("a") is None and lim.check("a") is None
    wait = lim.check("a")
    assert wait is not None and 59 <= wait <= 60
    assert lim.check("b") is None  # other clients are unaffected
    now[0] = 61
    assert lim.check("a") is None  # the window slid
    for k in "cdefghij":  # a flood of distinct clients cannot grow the table without bound
        lim.check(k)
    assert len(lim._hits) <= 3
    assert SlidingWindowLimiter(0).check("x") is None  # 0 disables


# ---------------------------------------------------------------------- search


def test_search_returns_passages_without_calling_the_llm(tmp_path):
    client, _, llm = make(tmp_path)
    r = client.get("/search", params={"q": "aadhaar kyc", "k": 2})
    body = r.json()
    assert r.status_code == 200 and [h["rank"] for h in body] == [1, 2]
    assert body[0]["chunk_id"] == "rbi-kyc:0000" and body[0]["page_start"] == 27
    assert llm.requests == []


def test_search_filters_and_validates(tmp_path):
    client, *_ = make(tmp_path)
    sebi = client.get("/search", params={"q": "fee", "regulator": "SEBI"}).json()
    assert [h["regulator"] for h in sebi] == ["SEBI"]
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/search", params={"q": "x", "k": 21}).status_code == 422
    assert client.get("/search", params={"q": "x", "mode": "rerank"}).status_code == 422
    assert client.get("/search").status_code == 422


def test_search_can_load_a_light_mode_once(tmp_path):
    loads = []

    def loader(settings, mode, chunks):
        loads.append(mode)
        return StubRetriever(source=mode)

    st = settings(tmp_path)
    pipeline = AnswerPipeline(StubRetriever(), MockLLM(ANSWER), CHUNKS, AnswerConfig())
    client = TestClient(create_app(st, pipeline=pipeline, retriever_loader=loader))
    for _ in range(2):
        assert client.get("/search", params={"q": "kyc", "mode": "bm25"}).status_code == 200
    assert loads == ["bm25"]


# ---------------------------------------------------------------------- traces


def test_traces_are_disabled_without_an_admin_token(tmp_path):
    client, *_ = make(tmp_path)
    client.post("/ask", json={"question": "q?"})
    assert client.get("/traces").status_code == 403
    assert client.get("/traces/anything").status_code == 403


def test_traces_need_the_right_token_and_join_to_the_request_id(tmp_path):
    client, *_ = make(tmp_path, api_admin_token="s3cret")
    rid = client.post("/ask", json={"question": "Is Aadhaar mandatory?"}).json()["request_id"]
    assert client.get("/traces").status_code == 401
    assert client.get("/traces", headers={"Authorization": "Bearer nope"}).status_code == 401
    auth = {"Authorization": "Bearer s3cret"}
    listing = client.get("/traces", headers=auth).json()
    assert listing[0]["request_id"] == rid and listing[0]["status"] == "answered"
    detail = client.get(f"/traces/{rid}", headers=auth).json()
    assert [s["name"] for s in detail["spans"]][0] == "retrieve"
    assert client.get("/traces/zzzz", headers=auth).status_code == 404


# -------------------------------------------------------------------------- UI


def test_ui_is_served_with_a_strict_content_security_policy(tmp_path):
    client, *_ = make(tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "<title>indic-rag" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_ui_never_writes_network_text_with_innerhtml():
    root = Path(__file__).parent.parent / "src/indic_rag/api/static"
    js = (root / "app.js").read_text(encoding="utf-8")
    html = (root / "index.html").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in js.replace("never innerHTML", "")
    assert "<script>" not in html and " style=" not in html and "onclick" not in html


def test_without_an_llm_the_app_still_serves_search_and_ask_says_why(tmp_path):
    from indic_rag.api.app import _NoLLM

    st = settings(tmp_path)
    pipeline = AnswerPipeline(StubRetriever(), _NoLLM(), CHUNKS, AnswerConfig())
    client = TestClient(create_app(st, pipeline=pipeline))
    assert client.get("/search", params={"q": "aadhaar"}).status_code == 200
    r = client.post("/ask", json={"question": "Is Aadhaar mandatory?"})
    assert r.status_code == 503 and "not configured" in r.json()["error"]
    assert "LLM_API_KEY" not in r.text  # no configuration hints to the public
