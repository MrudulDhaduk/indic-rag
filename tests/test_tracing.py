import json
import logging
import threading

from indic_rag.answering import AnswerConfig, AnswerPipeline
from indic_rag.llm import MockLLM
from indic_rag.logging_utils import request_id_var
from indic_rag.retrieval import ChunkFilter, Hit
from indic_rag.tracing import Trace, TraceStore, render_trace
from test_answering import CHUNKS, GOOD, StubRetriever, pipeline, reply

OK = reply(True, "Aadhaar is not mandatory for KYC [1].")


def traced(tmp_path, llm_text=OK, ranked=GOOD, **store_kw):
    p, llm = pipeline(ranked, llm_text)
    p.tracer = TraceStore(tmp_path / "traces", **store_kw)
    return p, llm


def test_answered_request_is_traced_with_spans_hits_and_hashes(tmp_path):
    p, _ = traced(tmp_path)
    ans = p.answer("Is Aadhaar mandatory for KYC?", flt=ChunkFilter.of(regulators=["RBI"]))
    t = p.tracer.get(ans.request_id)
    assert t is not None and t.status == "answered" and t.request_id == ans.request_id
    assert [s.name for s in t.spans] == ["retrieve", "gate", "llm", "validate"]
    assert all(b.start_ms >= a.start_ms for a, b in zip(t.spans, t.spans[1:], strict=False))
    assert t.spans[1].attrs["outcome"] == "passed"
    llm_span = t.spans[2].attrs
    assert len(llm_span["prompt_sha"]) == 16 and len(llm_span["response_sha"]) == 16
    assert t.filter == {"regulators": ["RBI"]}
    first = t.retrieved[0]
    assert first["chunk_id"] == "rbi-kyc:0000" and first["in_prompt"] and first["cited"]
    assert not t.retrieved[2]["in_prompt"]  # score 0.01 < min_source_score
    assert t.validation["ok"] is True


def test_refusal_at_gate_one_has_no_llm_span(tmp_path):
    p, llm = traced(tmp_path, ranked=[("rbi-fake:0003", 0.02)])
    ans = p.answer("What is the capital of France?")
    t = p.tracer.get(ans.request_id)
    assert t.status == "refused" and t.refusal_reason == "low_retrieval_confidence"
    assert [s.name for s in t.spans] == ["retrieve", "gate"]
    assert t.spans[1].attrs["outcome"] == "refused" and llm.requests == []


def test_gate_is_skipped_for_unreranked_scores(tmp_path):
    p, _ = pipeline(GOOD, OK, source="dense")
    p.tracer = TraceStore(tmp_path)
    t = p.tracer.get(p.answer("Is Aadhaar mandatory?").request_id)
    assert t.spans[1].attrs["outcome"] == "skipped"


def test_request_id_is_in_logs_and_context_is_restored(tmp_path, caplog):
    p, _ = traced(tmp_path)
    seen = []

    class Spy(logging.Handler):
        def emit(self, record):
            seen.append(request_id_var.get())

    logging.getLogger("indic_rag").addHandler(spy := Spy())
    logging.getLogger("indic_rag").setLevel(logging.INFO)
    try:
        ans = p.answer("Is Aadhaar mandatory?", request_id="req-abc")
    finally:
        logging.getLogger("indic_rag").removeHandler(spy)
    assert ans.request_id == "req-abc" and seen and set(seen) == {"req-abc"}
    assert request_id_var.get() == "-"  # reset after the call


def test_generated_ids_are_unique(tmp_path):
    p, _ = traced(tmp_path)
    ids = {p.answer("Is Aadhaar mandatory?").request_id for _ in range(3)}
    assert len(ids) == 3 and len(p.tracer.recent(10)) == 3


def test_store_text_false_keeps_only_hash(tmp_path):
    p, _ = traced(tmp_path, store_text=False)
    ans = p.answer("my secret question")
    raw = (next((tmp_path / "traces").glob("*.jsonl"))).read_text()
    assert "secret" not in raw and ans.answer not in raw
    t = p.tracer.get(ans.request_id)
    assert t.question is None and t.answer is None and len(t.question_sha) == 16


def test_error_status_is_traced(tmp_path):
    from indic_rag.llm import LLMUnavailableError

    class Boom(MockLLM):
        def generate(self, request):
            raise LLMUnavailableError("down")

    p, _ = traced(tmp_path, llm_text=Boom(""))
    t = p.tracer.get(p.answer("Is Aadhaar mandatory?").request_id)
    assert t.status == "error" and "down" in t.error


def test_tracer_failure_never_breaks_answering():
    class Broken:
        def record(self, answer, *, flt=None):
            raise OSError("disk full")

    p, _ = pipeline(GOOD, OK)
    p.tracer = Broken()
    assert p.answer("Is Aadhaar mandatory?").status == "answered"


def test_lookup_by_prefix_recent_order_and_corrupt_lines(tmp_path):
    p, _ = traced(tmp_path)
    a = p.answer("q one", request_id="aaa111")
    b = p.answer("q two", request_id="bbb222")
    path = next((tmp_path / "traces").glob("*.jsonl"))
    with open(path, "a") as fh:
        fh.write("{not json\n\n")
    assert p.tracer.get("bbb").request_id == b.request_id
    assert p.tracer.get("zzz") is None
    assert [t.request_id for t in p.tracer.recent(5)] == ["bbb222", "aaa111"]
    assert [t.request_id for t in p.tracer.recent(1)] == ["bbb222"]
    assert a.request_id == "aaa111"


def test_concurrent_writes_keep_lines_intact(tmp_path):
    p, _ = traced(tmp_path)
    answer = p.answer("warm up")

    def work():
        for _ in range(20):
            p.tracer.record(answer)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    lines = next((tmp_path / "traces").glob("*.jsonl")).read_text().splitlines()
    assert len(lines) == 121 and all(json.loads(x) for x in lines)


def test_roundtrip_and_render(tmp_path):
    p, _ = traced(tmp_path)
    t = p.tracer.get(p.answer("Is Aadhaar mandatory?").request_id)
    assert Trace.from_dict(json.loads(json.dumps(t.to_dict()))) == t
    out = render_trace(t)
    assert t.request_id in out and "retrieve" in out and "[PC]" in out and "rbi-kyc:0000" in out


def test_hit_ranks_are_recorded(tmp_path):
    class R(StubRetriever):
        def search(self, query, k=10, flt=None):
            return [Hit("rbi-kyc:0000", 0.9, 1, "rerank", {"bm25": 4, "dense": 1})]

    p = AnswerPipeline(R([]), MockLLM(OK), CHUNKS, AnswerConfig())
    p.tracer = TraceStore(tmp_path)
    t = p.tracer.get(p.answer("Is Aadhaar mandatory?").request_id)
    assert t.retrieved[0]["ranks"] == {"bm25": 4, "dense": 1}
