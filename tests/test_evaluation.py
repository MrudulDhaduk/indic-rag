"""Answer-level evaluation: deterministic metrics, the LLM judge, the runner and report.

Everything runs offline: MockLLM plays both generator and judge, HashingEmbedder
stands in for bge-m3.
"""

import json

import pytest

from indic_rag.answering import AnswerConfig, AnswerPipeline
from indic_rag.chunking import Chunk
from indic_rag.evaluation import metrics as M
from indic_rag.evaluation import runner as R
from indic_rag.evaluation.golden import GoldenCase
from indic_rag.evaluation.judge import FaithfulnessVerdict, Judge, RelevancyVerdict
from indic_rag.llm import LLMDailyQuotaError, MockLLM
from indic_rag.retrieval import Hit
from indic_rag.retrieval.embedder import HashingEmbedder


def chunk(doc, i, page, text="some text"):
    return Chunk(chunk_id=f"{doc}:{i:04d}", doc_id=doc, title=doc, regulator="RBI",
                 doc_type="faq", language="en", source_url=f"https://x/{doc}.pdf",
                 page_start=page, page_end=page, heading_path=[], text=text,
                 n_chars=len(text), n_words=2)


A1 = chunk("a", 1, 1, "Banks shall offer five free transactions in a month at own ATMs.")
A2 = chunk("a", 2, 2, "Three free transactions at other bank ATMs in metro locations.")
B1 = chunk("b", 1, 5, "A payment aggregator needs a net worth of 15 crore rupees.")
X = chunk("x", 1, 9, "Unrelated text about counterfeit notes.")
CHUNKS = [A1, A2, B1, X]
BY_ID = {c.chunk_id: c for c in CHUNKS}


def case(**kw):
    base = dict(id="c1", question="How many free ATM transactions per month?", language="en",
                category="answerable_en", gold=[{"doc_id": "a", "pages": [1]}],
                reference="Five at the bank's own ATMs.", answerable=True)
    return GoldenCase(**{**base, **kw})


MULTI = case(id="m1", category="multi_hop", multi_hop=True,
             gold=[{"doc_id": "a", "pages": [1]}, {"doc_id": "b", "pages": [5]}])
UNANSWERABLE = case(id="u1", question="What is the repo rate?", gold=[], reference="",
                    answerable=False, category="unanswerable_outside_corpus")


# ------------------------------------------------------------- deterministic metrics


def test_context_precision_is_average_precision_over_relevant_positions():
    assert M.context_precision([A1, X, X], case()) == 1.0
    assert M.context_precision([X, A1], case()) == 0.5
    assert M.context_precision([X, X], case()) == 0.0
    # relevant at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert M.context_precision([A1, X, B1], MULTI) == pytest.approx((1 + 2 / 3) / 2)


def test_context_recall_any_one_source_unless_multi_hop():
    two_gold = case(gold=[{"doc_id": "a", "pages": [1]}, {"doc_id": "b", "pages": [5]}])
    assert M.context_recall([B1, X], two_gold) == 1.0  # either source answers it
    assert M.context_recall([B1, X], MULTI) == 0.5  # multi-hop needs both
    assert M.context_recall([A1, B1], MULTI) == 1.0
    assert M.context_recall([X], case()) == 0.0


def test_citation_metrics_use_gold_pages():
    assert M.citation_precision([A1, X], case()) == 0.5
    assert M.citation_precision([A2], case()) == 0.0  # right document, wrong page
    assert M.citation_precision([], case()) is None
    assert M.citation_recall([A1], MULTI) == 0.5
    assert M.first_relevant_rank([X, A2, A1], case()) == 3
    assert M.first_relevant_rank([X], case()) is None


def rows_for_refusal():
    def r(i, answerable, status):
        return {"id": i, "answerable": answerable, "status": status}

    return [r("a1", True, "answered"), r("a2", True, "answered"), r("a3", True, "refused"),
            r("u1", False, "refused"), r("u2", False, "refused"), r("u3", False, "answered"),
            r("e1", True, "error")]


def test_refusal_precision_and_recall_treat_refusing_as_the_positive_class():
    m = M.refusal_metrics(rows_for_refusal())
    assert m["refusal_precision"] == pytest.approx(2 / 3)  # 3 refusals, 2 deserved
    assert m["refusal_recall"] == pytest.approx(2 / 3)  # 3 unanswerable, 2 refused
    assert m["false_refusals"] == 1 and m["answered_unanswerable"] == 1
    none = M.refusal_metrics([{"id": "a", "answerable": True, "status": "answered"}])
    assert none["refusal_precision"] is None and none["refusal_recall"] is None


def test_mean_skips_missing_values():
    assert M.mean([1.0, None, 0.0]) == 0.5
    assert M.mean([None]) is None and M.mean([]) is None


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rows = [{"id": str(i), "v": float(i % 4 != 0)} for i in range(100)]

    def stat(rs):
        return M.mean([r["v"] for r in rs])

    lo, hi = M.bootstrap_ci(rows, stat)
    assert lo < stat(rows) < hi and 0.05 < hi - lo < 0.25
    assert M.bootstrap_ci(rows, stat) == (lo, hi)  # seeded
    assert M.bootstrap_ci([], stat) is None
    assert M.bootstrap_ci([{"id": "x", "v": 1.0}] * 20, stat) == (1.0, 1.0)


def test_paired_bootstrap_detects_a_consistent_gain_and_not_a_noisy_one():
    def stat(rs):
        return M.mean([r["v"] for r in rs])

    a = [{"id": str(i), "v": float(i % 2)} for i in range(100)]
    better = [{"id": r["id"], "v": min(1.0, r["v"] + (i % 5 == 0))} for i, r in enumerate(a)]
    d = M.paired_bootstrap_diff(a, better, stat)
    assert d["diff"] == pytest.approx(0.1) and d["significant"] and d["ci"][0] > 0
    shuffled = [{"id": r["id"], "v": float((i // 2) % 2)} for i, r in enumerate(a)]
    d2 = M.paired_bootstrap_diff(a, shuffled, stat)
    assert d2["diff"] == pytest.approx(0.0) and not d2["significant"]
    assert M.paired_bootstrap_diff(a, [], stat)["diff"] is None


# ----------------------------------------------------------------------- the judge


def judge_llm(**replies):
    """MockLLM that answers by judge tag (faithfulness / correctness / relevancy)."""
    def respond(req):
        kind = req.tag.split(":")[-1]
        return json.dumps(replies[kind], ensure_ascii=False)

    return MockLLM(respond)


def test_faithfulness_is_supported_claims_over_claims_and_drops_phantom_citations():
    llm = judge_llm(faithfulness={"claims": [
        {"claim": "five free", "cites": [1], "supported": True, "cited_supports": True},
        {"claim": "three free", "cites": [2], "supported": True, "cited_supports": False},
        {"claim": "ten free", "cites": [9], "supported": False, "cited_supports": True}]})
    v = Judge(llm).faithfulness("Five [1]. Three [2]. Ten [9].", [A1, A2])
    assert v.score == pytest.approx(2 / 3)
    assert v.citation_score == pytest.approx(1 / 3)
    assert v.claims[2].cites == [] and v.claims[2].cited_supports is False
    prompt = llm.requests[0].prompt
    assert '<source id="1">' in prompt and "Five [1]" in prompt  # sources + cited answer
    assert FaithfulnessVerdict().score is None  # no claims: undefined, not zero


def test_correctness_maps_verdicts_to_scores_and_hides_citation_markers():
    llm = judge_llm(correctness={"missing": ["own ATMs"], "wrong": [], "verdict": "partial"})
    v = Judge(llm).correctness("How many?", "Five at own ATMs.", "Five [1].")
    assert v.score == 0.5 and v.missing == ["own ATMs"]
    assert "[1]" not in llm.requests[0].prompt and "REFERENCE\nFive at own ATMs." in \
        llm.requests[0].prompt


def test_relevancy_embeds_reverse_questions_and_never_shows_the_question():
    question = "How many free ATM transactions per month?"
    llm = judge_llm(relevancy={"questions": [question, "Unrelated counterfeit notes police"],
                               "noncommittal": False})
    v = Judge(llm, HashingEmbedder()).relevancy(question, "Five [1].", "en")
    assert v.similarities[0] == pytest.approx(1.0, abs=1e-3) and v.similarities[1] < 0.3
    assert v.score == pytest.approx(sum(v.similarities) / 2)
    assert question not in llm.requests[0].prompt  # the judge must not see it
    assert "English" in llm.requests[0].prompt
    assert RelevancyVerdict(questions=["q"], similarities=[0.9], noncommittal=True).score == 0.0
    assert Judge(llm).relevancy(question, "Five.", "en") is None  # no embedder


def test_judge_failure_returns_none_and_is_counted():
    judge = Judge(MockLLM("this is not json"))
    assert judge.correctness("q", "ref", "ans") is None
    assert judge.faithfulness("ans [1]", [A1]) is None
    assert judge.failures == 2


# ----------------------------------------------------------------------- the runner


class StubRetriever:
    def __init__(self, ranked, source="rerank"):
        self.ranked, self.source = ranked, source

    def search(self, query, k=10, flt=None):
        return [Hit(cid, s, r, self.source) for r, (cid, s) in enumerate(self.ranked[:k], 1)]


def system_llm(answer="Banks offer five free transactions at own ATMs [1].", answerable=True):
    """One MockLLM acting as generator and judge, routed by request tag."""
    def respond(req):
        if req.tag == "answer":
            return json.dumps({"answerable": answerable, "answer": answer})
        if req.tag == "judge:faithfulness":
            return json.dumps({"claims": [{"claim": "five free", "cites": [1],
                                           "supported": True, "cited_supports": True}]})
        if req.tag == "judge:correctness":
            return json.dumps({"missing": [], "wrong": [], "verdict": "correct"})
        return json.dumps({"questions": ["How many free ATM transactions?"],
                           "noncommittal": False})

    return MockLLM(respond)


def run(ranked, llm, c, *, source="rerank", threshold=0.3):
    pipe = AnswerPipeline(StubRetriever(ranked, source), llm, CHUNKS,
                          AnswerConfig(refusal_threshold=threshold))
    return R.evaluate_case(pipe, c, Judge(llm, HashingEmbedder()), BY_ID, arm="t")


def test_answered_case_gets_label_and_judge_metrics():
    row = run([("a:0001", 0.9), ("x:0001", 0.2)], system_llm(), case())
    assert row["status"] == "answered" and row["first_relevant_rank"] == 1
    assert row["context_precision"] == 1.0 and row["context_recall"] == 1.0
    assert row["citation_precision"] == 1.0 and row["citation_recall"] == 1.0
    assert row["faithfulness"] == 1.0 and row["citation_judged"] == 1.0
    assert row["correctness"] == 1.0 and row["relevancy"] > 0.5
    assert row["cited"] == [{"chunk_id": "a:0001", "pages": [1, 1]}]


def test_refusing_an_answerable_question_scores_zero_without_judge_calls():
    llm = system_llm()
    row = run([("a:0001", 0.1)], llm, case())  # below the gate-1 threshold
    assert row["status"] == "refused" and row["refusal_reason"] == "low_retrieval_confidence"
    assert row["correctness"] == 0.0 and "faithfulness" not in row
    assert row["context_recall"] == 1.0  # the passage was retrieved; the gate threw it away
    assert llm.requests == [] and row["generator"] == {}


def test_unanswerable_case_has_no_label_metrics():
    refused = run([("x:0001", 0.9)], system_llm(answerable=False), UNANSWERABLE)
    assert refused["status"] == "refused" and "context_recall" not in refused
    answered = run([("x:0001", 0.9)], system_llm("The repo rate is high [1]."), UNANSWERABLE)
    assert answered["status"] == "answered" and "correctness" not in answered
    assert answered["faithfulness"] == 1.0  # still judged: was the wrong answer grounded?


def test_gate_one_is_off_for_uncalibrated_scores():
    row = run([("a:0001", 0.01)], system_llm(), case(), source="dense")
    assert row["status"] == "answered" and row["gate1_applied"] is False


def sample_rows():
    good = run([("a:0001", 0.9)], system_llm(), case())
    wrong_page = run([("a:0002", 0.9)],
                     system_llm("Three free transactions at other ATMs [1]."), case(id="c2"))
    refused = run([("a:0001", 0.1)], system_llm(), case(id="c3"))
    unans = run([("x:0001", 0.1)], system_llm(), UNANSWERABLE)
    leaked = run([("x:0001", 0.9)], system_llm("The repo rate is high [1]."),
                 UNANSWERABLE.model_copy(update={"id": "u2"}))
    return [good, wrong_page, refused, unans, leaked]


def test_summary_scopes_each_metric_correctly():
    s = R.summarise(sample_rows(), with_ci=False)
    m = s["metrics"]
    assert (s["n"], s["answerable"], s["unanswerable"], s["answered"]) == (5, 3, 2, 3)
    assert m["answer_correctness"] == pytest.approx(2 / 3, abs=1e-4)  # the refusal counts as 0
    assert m["correctness_when_answered"] == 1.0
    assert m["answer_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["citation_precision"] == 0.5  # one answer cites the wrong page
    assert m["context_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["refusal_precision"] == 0.5 and m["refusal_recall"] == 0.5
    assert s["refusal_reasons"] == {"answerable": {"low_retrieval_confidence": 1},
                                    "unanswerable": {"low_retrieval_confidence": 1}}
    assert s["generator_calls"] == 3
    assert s["by_category"]["answerable_en"]["answered"] == 2
    assert "answer_correctness" not in s["by_category"]["unanswerable_outside_corpus"]


def test_summary_has_confidence_intervals():
    s = R.summarise(sample_rows())
    lo, hi = s["ci95"]["answer_correctness"]
    assert 0.0 <= lo <= s["metrics"]["answer_correctness"] <= hi <= 1.0


def test_gate_sweep_counts_what_gate_one_alone_would_refuse():
    rows = [{"answerable": True, "top_score": 0.9}, {"answerable": True, "top_score": 0.25},
            {"answerable": False, "top_score": 0.02}, {"answerable": False, "top_score": 0.6}]
    sweep = {r["threshold"]: r for r in R.gate_sweep(rows, thresholds=(0.1, 0.3, 0.7))}
    assert sweep[0.1]["unanswerable_refused"] == 1 and sweep[0.1]["answerable_refused"] == 0
    assert sweep[0.3]["answerable_refused"] == 1
    assert sweep[0.7]["unanswerable_refused"] == 2


def test_report_renders_a_table_and_a_paired_comparison(tmp_path):
    rows = sample_rows()
    worse = [dict(r, correctness=0.0) if r.get("correctness") else r for r in rows]
    summaries = {"dense": R.summarise(worse, with_ci=False),
                 "rerank": R.summarise(rows, with_ci=False)}
    comparison = R.compare(worse, rows)
    assert comparison["answer_correctness"]["diff"] == pytest.approx(2 / 3, abs=1e-4)
    md = R.render_markdown(summaries, comparison)
    assert "| Metric | dense | rerank |" in md and "Refusal recall" in md
    assert "rerank vs dense" in md and "+0.667" in md
    R.save_rows(rows, tmp_path / "x" / "rerank.jsonl")
    assert R.load_rows(tmp_path / "x" / "rerank.jsonl") == json.loads(json.dumps(rows))


def test_arms_form_an_ablation_with_a_dense_baseline():
    assert R.BASELINE == "dense" and not R.ARMS["dense"].gate1
    assert R.ARMS["rerank"].gate1 and not R.ARMS["rerank_nogate"].gate1
    assert R.ARMS["rerank"].retriever == R.ARMS["rerank_nogate"].retriever
    assert not any(a.gate1 for a in R.ARMS.values() if "rerank" not in a.retriever)


def test_rows_with_unicode_line_separators_survive_a_round_trip(tmp_path):
    rows = [{"id": "a", "answer": "line one\u2028line two\x85end"}, {"id": "b", "answer": "x"}]
    R.save_rows(rows, tmp_path / "r.jsonl")
    assert R.load_rows(tmp_path / "r.jsonl") == rows


# --------------------------------------------------------------------- resume / quota


def arm_run(llm, cases, **kw):
    pipe = AnswerPipeline(StubRetriever([("a:0001", 0.9)]), llm, CHUNKS, AnswerConfig())
    return R.run_arm(R.ARMS["rerank"], pipe, cases, Judge(llm, HashingEmbedder()), BY_ID, **kw)


def test_run_arm_skips_complete_rows_and_redoes_incomplete_ones():
    cases = [case(id="a"), case(id="b"), case(id="c")]
    first, finished = arm_run(system_llm(), cases)
    assert finished and all(R.is_complete(r) and r["judged"] for r in first)
    first[1].pop("faithfulness")  # a judgement that failed last time
    first[2]["status"] = "error"
    llm = system_llm()
    saved = []
    rows, finished = arm_run(llm, cases, existing=first, checkpoint=lambda rs: saved.append(len(rs)))
    assert finished and [r["id"] for r in rows] == ["a", "b", "c"]
    assert rows[0] is first[0] and all(R.is_complete(r) for r in rows)
    assert sum(r.tag == "answer" for r in llm.requests) == 2 and saved == [2, 3]


@pytest.mark.parametrize("fail_tag", ["answer", "judge:correctness"])
def test_run_arm_leaves_out_cases_when_the_daily_quota_runs_out(fail_tag):
    inner = system_llm()
    seen = {"n": 0}

    def respond(req):
        if req.tag == fail_tag:
            seen["n"] += 1
            if seen["n"] > 1:
                raise LLMDailyQuotaError("Gemini daily request quota exhausted")
        return inner._responder(req)

    rows, finished = arm_run(MockLLM(respond), [case(id="a"), case(id="b"), case(id="c")])
    assert not finished and [r["id"] for r in rows] == ["a"]  # no error rows for b, c


def test_unjudged_arm_reports_no_correctness_instead_of_zero():
    rows = [{"id": "a", "answerable": True, "status": "answered"},
            {"id": "b", "answerable": True, "status": "refused", "correctness": 0.0}]
    assert R.STATS["answer_correctness"](rows) is None
    rows[0]["correctness"] = 1.0
    assert R.STATS["answer_correctness"](rows) == 0.5


def test_quota_stop_keeps_rows_the_arm_already_had():
    cases = [case(id="a"), case(id="b")]
    pipe = AnswerPipeline(StubRetriever([("a:0001", 0.9)]), system_llm(), CHUNKS, AnswerConfig())
    unjudged, _ = R.run_arm(R.ARMS["rerank"], pipe, cases, None, BY_ID)

    def respond(req):
        raise LLMDailyQuotaError("spent")

    rows, finished = arm_run(MockLLM(respond), cases, existing=unjudged)
    assert not finished and [r["id"] for r in rows] == ["a", "b"]
    assert not any(r["judged"] for r in rows)
