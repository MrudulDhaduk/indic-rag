"""HTTP API and single-page UI.

    GET  /                 the UI (static/index.html, no framework, no build step)
    POST /ask              question -> answer with page-level citations, or a refusal
    POST /ask/stream       the same as server-sent events: `sources` as soon as retrieval
                           is done, `final` when the answer has been validated
    GET  /search           retrieval only, no LLM call (cheap; shows what the model would see)
    GET  /health           liveness + status (index loaded, LLM key present); always 200
    GET  /ready            200 once the index is loaded, 503 before (startup probes)
                           (also at /healthz and /readyz, except behind Cloud Run, which
                           reserves paths ending in "z")
    GET  /traces[/{id}]    request traces; needs the admin bearer token (they hold questions)

Design notes (docs/DECISIONS.md D20):
* The pipeline loads in a background thread so the port opens at once (a platform health check
  must not time out on a 2 GB embedding model); /ask answers 503 + Retry-After until ready.
* Answers are streamed by *stage*, not by token. The model's JSON answer is validated (citations
  must exist) before it may be shown, so streaming raw tokens would show text we might refuse.
* Every request gets an id (client-supplied if well-formed) that is echoed in `X-Request-ID`,
  written into the log lines and the trace, and returned in the body.
"""

from __future__ import annotations

import hmac
import json
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from indic_rag.answering import Answer, AnswerPipeline
from indic_rag.api.ratelimit import SlidingWindowLimiter
from indic_rag.config import Settings, get_settings
from indic_rag.logging_utils import request_id_var
from indic_rag.retrieval import ChunkFilter
from indic_rag.tracing import TraceStore

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
LIGHT_MODES = ("bm25", "dense", "hybrid")  # modes /search may load besides the default
_QUOTA_ERRORS = ("LLMRateLimitError", "LLMDailyQuotaError")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'self'")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="Question in English or Hindi.")
    regulator: Literal["RBI", "SEBI"] | None = Field(None, description="Restrict the corpus.")
    language: Literal["en", "hi"] | None = Field(
        None, description="Answer language; default follows the question's script.")


class SearchResult(BaseModel):
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    regulator: str
    language: str
    page_start: int
    page_end: int
    source_url: str
    snippet: str


class _SerializedRetriever:
    """One retrieval at a time: torch inference gains nothing from parallel callers on a few
    CPU cores, and a cross-encoder plus its caches are simpler to reason about unshared."""

    def __init__(self, inner) -> None:
        self.inner, self._lock = inner, threading.Lock()

    def search(self, query, k=10, flt=None):
        with self._lock:
            return self.inner.search(query, k, flt)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class AppState:
    """Everything the endpoints share; also what tests replace."""

    def __init__(self, settings: Settings, *, pipeline: AnswerPipeline | None = None,
                 loader: Callable[[Settings], AnswerPipeline] | None = None,
                 retriever_loader: Callable | None = None,
                 trace_store: TraceStore | None = None) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.load_error: str | None = None
        self.limiter = SlidingWindowLimiter(settings.api_rate_limit_per_minute)
        self.slots = threading.BoundedSemaphore(max(1, settings.api_max_concurrent_answers))
        self.traces = trace_store
        self._loader = loader
        self._retriever_loader = retriever_loader
        self._retrievers: dict[str, object] = {}
        self._retriever_lock = threading.Lock()
        self.started = time.time()

    # --- loading -----------------------------------------------------------
    def load(self) -> None:
        try:
            assert self._loader is not None
            pipeline = self._loader(self.settings)
            pipeline.retriever = _SerializedRetriever(pipeline.retriever)
            self.pipeline = pipeline
            log.info("pipeline ready (mode=%s, %d chunks)", self.settings.answer_mode,
                     len(pipeline.chunks))
        except Exception as exc:  # reported by /healthz, never crashes the server
            self.load_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            log.exception("pipeline failed to load")

    def start_loading(self) -> None:
        if self.pipeline is None and self._loader is not None:
            threading.Thread(target=self.load, name="pipeline-loader", daemon=True).start()

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def retriever_for(self, mode: str | None):
        assert self.pipeline is not None
        default = self.settings.answer_mode
        if mode in (None, "", default):
            return self.pipeline.retriever
        if mode not in LIGHT_MODES:
            allowed = ", ".join(dict.fromkeys([default, *LIGHT_MODES]))
            raise HTTPException(422, f"mode must be one of: {allowed}")
        with self._retriever_lock:
            if mode not in self._retrievers:
                loader = self._retriever_loader
                if loader is None:
                    raise HTTPException(422, f"mode {mode!r} is not available")
                self._retrievers[mode] = _SerializedRetriever(
                    loader(self.settings, mode, self.pipeline.chunks))
            return self._retrievers[mode]


class _NoLLM:
    """Stands in when no API key is configured: the app still starts, /search and the UI work,
    and /ask answers 503 with a clear message instead of the whole service failing to load."""

    model = "unconfigured"

    def generate(self, request):
        from indic_rag.llm import LLMUnavailableError

        raise LLMUnavailableError("the answer service is not configured on this server")


def _default_loader(settings: Settings) -> AnswerPipeline:
    from indic_rag.answering import build_pipeline
    from indic_rag.llm import LLMUnavailableError, build_llm

    try:
        llm = build_llm(settings)
    except LLMUnavailableError as exc:
        log.warning("%s; /ask will answer 503, /search still works", exc)
        llm = _NoLLM()
    return build_pipeline(settings, llm=llm)


def _default_retriever_loader(settings, mode, chunks):
    from indic_rag.retrieval.factory import load_retriever

    return load_retriever(settings, mode, chunks)


def create_app(settings: Settings | None = None, *, pipeline: AnswerPipeline | None = None,
               loader: Callable[[Settings], AnswerPipeline] | None = None,
               retriever_loader: Callable | None = None) -> FastAPI:
    """Build the app. Tests pass a ready `pipeline`; production passes nothing and the
    pipeline is loaded from the saved indexes in a background thread at startup."""
    settings = settings or get_settings()
    from indic_rag.answering import trace_store

    state = AppState(
        settings, pipeline=pipeline,
        loader=loader or (_default_loader if pipeline is None else None),
        retriever_loader=retriever_loader or _default_retriever_loader,
        trace_store=trace_store(settings))
    if pipeline is not None and isinstance(pipeline.tracer, TraceStore):
        state.traces = pipeline.tracer  # read back exactly what the pipeline writes

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state.start_loading()
        yield

    app = FastAPI(title="indic-rag", version="0.1.0", lifespan=lifespan,
                  description="Grounded Q&A over public RBI/SEBI documents, English and Hindi.")
    app.state.indic = state
    if settings.api_cors_origins.strip():
        app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["*"],
                           allow_origins=[o.strip() for o in settings.api_cors_origins.split(",")
                                          if o.strip()])

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:12]
        request.state.request_id = rid
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("unhandled error on %s %s", request.method, request.url.path)
                response = JSONResponse({"detail": "internal error", "request_id": rid}, 500)
            log.info("%s %s -> %d in %.0f ms", request.method, request.url.path,
                     response.status_code, (time.perf_counter() - started) * 1000)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path in ("/", "/index.html"):
            response.headers["Content-Security-Policy"] = CSP
        return response

    # --------------------------------------------------------------- helpers
    def client_key(request: Request) -> str:
        if settings.api_trust_proxy:
            fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            if fwd:
                return fwd
        return request.client.host if request.client else "unknown"

    def guard(request: Request, *, need_ready: bool = True) -> None:
        wait = state.limiter.check(client_key(request))
        if wait is not None:
            raise HTTPException(429, "rate limit exceeded; slow down",
                                headers={"Retry-After": str(int(wait) + 1)})
        if need_ready and not state.ready:
            detail = ("the index failed to load: " + state.load_error if state.load_error
                      else "still loading the index, retry in a few seconds")
            raise HTTPException(503, detail, headers={"Retry-After": "5"})

    def validate_question(question: str) -> str:
        q = question.strip()
        if not q:
            raise HTTPException(422, "question is empty")
        if len(q) > settings.api_max_question_chars:
            raise HTTPException(
                422, f"question is longer than {settings.api_max_question_chars} characters")
        return q

    def to_filter(req: AskRequest) -> ChunkFilter | None:
        return ChunkFilter.of(regulators=[req.regulator]) if req.regulator else None

    def render(ans: Answer, debug: bool) -> dict:
        exclude = None if debug else {"retrieved", "validation", "gate"}
        return json.loads(ans.model_dump_json(exclude=exclude))

    def status_for(ans: Answer) -> int:
        return 200 if ans.status != "error" else 503

    # ------------------------------------------------------------- endpoints
    # Cloud Run's front end reserves paths ending in "z" (/healthz answers Google's own 404
    # there), so both names exist; probes inside the container can use either.
    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict:
        body = {"status": "ok" if state.ready else ("error" if state.load_error else "loading"),
                "ready": state.ready, "mode": settings.answer_mode,
                "llm_configured": settings.has_llm_key or settings.llm_backend == "mock",
                "llm_model": settings.llm_model, "uptime_s": round(time.time() - state.started)}
        if state.ready:
            body["chunks"] = len(state.pipeline.chunks)
        if state.load_error:
            body["error"] = state.load_error
        return body

    @app.get("/ready")
    @app.get("/readyz", include_in_schema=False)
    def readyz() -> JSONResponse:
        """200 only once the index is loaded: for platforms whose startup probe needs a failing
        status until then (Cloud Run), and which throttle CPU once a container counts as up."""
        if state.ready:
            return JSONResponse({"ready": True})
        return JSONResponse({"ready": False, "error": state.load_error}, status_code=503)

    @app.post("/ask")
    def ask(req: AskRequest, request: Request, debug: bool = False) -> JSONResponse:
        guard(request)
        question = validate_question(req.question)
        if not state.slots.acquire(timeout=settings.api_queue_timeout_s):
            raise HTTPException(503, "busy, try again shortly", headers={"Retry-After": "10"})
        try:
            ans = state.pipeline.answer(question, flt=to_filter(req), language=req.language,
                                        request_id=request.state.request_id)
        finally:
            state.slots.release()
        headers = {"Retry-After": "60"} if (ans.error or "").startswith(_QUOTA_ERRORS) else None
        return JSONResponse(render(ans, debug), status_code=status_for(ans), headers=headers)

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        guard(request)
        question = validate_question(req.question)
        if not state.slots.acquire(timeout=settings.api_queue_timeout_s):
            raise HTTPException(503, "busy, try again shortly", headers={"Retry-After": "10"})
        rid = request.state.request_id
        events: queue.Queue = queue.Queue()

        def work() -> None:
            try:
                ans = state.pipeline.answer(
                    question, flt=to_filter(req), language=req.language, request_id=rid,
                    on_stage=lambda name, payload: events.put((name, payload)))
                events.put(("final", ans))
            except Exception as exc:  # the stream must always terminate with an event
                log.exception("streaming answer failed")
                events.put(("error", f"{type(exc).__name__}"))
            finally:
                state.slots.release()
                events.put(None)

        threading.Thread(target=work, name=f"ask-{rid}", daemon=True).start()

        def sse(name: str, data: object) -> str:
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        def stream() -> Iterator[str]:
            yield sse("start", {"request_id": rid})
            while True:
                try:
                    item = events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    return
                name, payload = item
                if name == "retrieved":
                    yield sse("sources", [c.model_dump(exclude={"ranks"}) for c in payload])
                elif name == "generating":
                    yield sse("status", {"stage": "generating", "passages": len(payload)})
                elif name == "final":
                    yield sse("final", {**render(payload, False),
                                        "http_status": status_for(payload)})
                else:
                    yield sse("error", {"detail": payload, "request_id": rid})

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/search", response_model=list[SearchResult])
    def search(request: Request, q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=20),
               mode: str | None = None, regulator: Literal["RBI", "SEBI"] | None = None,
               language: Literal["en", "hi"] | None = None) -> list[SearchResult]:
        guard(request)
        q = validate_question(q)
        retriever = state.retriever_for(mode)
        flt = ChunkFilter.of(regulators=[regulator] if regulator else (),
                             languages=[language] if language else ())
        by_id = {c.chunk_id: c for c in state.pipeline.chunks}
        hits = retriever.search(q, k, flt if not flt.is_empty else None)
        out = []
        for h in hits:
            c = by_id[h.chunk_id]
            out.append(SearchResult(
                rank=h.rank, score=round(h.score, 4), chunk_id=c.chunk_id, doc_id=c.doc_id,
                title=c.title, regulator=c.regulator, language=c.language,
                page_start=c.page_start, page_end=c.page_end, source_url=c.source_url,
                snippet=c.text[:300]))
        return out

    def require_admin(request: Request) -> None:
        token = settings.api_admin_token
        if token is None or not token.get_secret_value():
            raise HTTPException(
                403, "traces are disabled; set INDIC_RAG_API_ADMIN_TOKEN to enable them")
        given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(given.encode(), token.get_secret_value().encode()):
            raise HTTPException(401, "invalid admin token", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/traces")
    def traces(request: Request, last: int = Query(20, ge=1, le=200)) -> list[dict]:
        require_admin(request)
        return [{"request_id": t.request_id, "ts": t.ts, "status": t.status,
                 "refusal_reason": t.refusal_reason, "language": t.language,
                 "total_ms": t.total_ms, "question": (t.question or "")[:120]}
                for t in state.traces.recent(last)]

    @app.get("/traces/{request_id}")
    def trace(request_id: str, request: Request) -> dict:
        require_admin(request)
        t = state.traces.get(request_id)
        if t is None:
            raise HTTPException(404, "no such trace")
        return t.to_dict()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def app_from_env() -> FastAPI:
    """`uvicorn indic_rag.api.app:app_from_env --factory` (used by the Dockerfile)."""
    from indic_rag.logging_utils import setup_logging

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    return create_app(settings)
