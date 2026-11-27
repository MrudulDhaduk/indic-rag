"""Query decomposition (multi-hop retrieval) and the literal-escape repair."""

import json

import pytest

from indic_rag.answering import AnswerConfig, AnswerPipeline
from indic_rag.answering.decompose import decompose, multi_search
from indic_rag.chunking import Chunk
from indic_rag.llm import LLMDailyQuotaError, LLMError, MockLLM
from indic_rag.retrieval import Hit
from indic_rag.tracing import build_trace


def mk(doc, text):
    return Chunk(chunk_id=f"{doc}:0000", doc_id=doc, title=doc, regulator="SEBI",
                 doc_type="faq", language="en", source_url=f"https://x/{doc}.pdf",
                 page_start=1, page_end=1, heading_path=[], text=text,
                 n_chars=len(text), n_words=len(text.split()))


CHUNKS = [mk("ia", "Investment advisers may charge up to Rs 1,51,000 per family per year."),
          mk("ra", "Research analysts may charge up to Rs 1,51,000 per family per year."),
          mk("x1", "Unrelated passage one."), mk("x2", "Unrelated passage two.")]


class KeywordRetriever:
    """Each query finds the chunks whose doc id it mentions, then the filler."""

    def __init__(self):
        self.queries = []

    def search(self, query, k=10, flt=None):
        self.queries.append(query)
        q = query.lower()
        first = [c for c in CHUNKS if c.doc_id in ("ia", "ra")
                 and {"ia": "adviser", "ra": "analyst"}[c.doc_id] in q]
        ranked = first + [c for c in CHUNKS if c not in first]
        if "adviser" in q and "analyst" in q:  # the blended question lands near one topic only
            ranked = [ranked[1], *ranked[2:], ranked[0]]
        return [Hit(c.chunk_id, 1.0 - i / 10, i + 1, "dense") for i, c in enumerate(ranked[:k])]


def llm_for(queries, answer="Both may charge up to Rs 1,51,000 [1][2]."):
    def respond(req):
        if req.tag == "decompose":
            return json.dumps({"queries": queries})
        return json.dumps({"answerable": True, "answer": answer})
    return MockLLM(respond)


Q = "Who can charge more, an investment adviser or a research analyst?"


def test_single_topic_question_is_not_decomposed():
    assert decompose(llm_for([Q]), Q) == []
    assert decompose(llm_for(["How much can an adviser charge?"]), "x") == []


def test_multi_fact_question_yields_distinct_sub_queries_capped_at_three():
    subs = decompose(llm_for(["Adviser fee limit", "Analyst fee limit", "adviser fee limit",
                              "", "Q3", "Q4"]), Q)
    assert subs == ["Adviser fee limit", "Analyst fee limit", "Q3"]


def test_a_failed_decomposition_falls_back_but_a_spent_quota_propagates():
    def broken(req):
        raise LLMError("bad")

    assert decompose(MockLLM(broken), Q) == []

    def spent(req):
        raise LLMDailyQuotaError("spent")

    with pytest.raises(LLMDailyQuotaError):
        decompose(MockLLM(spent), Q)


def test_multi_search_merges_round_robin_without_duplicates():
    r = KeywordRetriever()
    hits = multi_search(r, [Q, "adviser fee", "analyst fee"], 3)
    assert [h.chunk_id for h in hits] == ["ra:0000", "ia:0000", "x1:0000"]
    assert [h.rank for h in hits] == [1, 2, 3] and hits[1].ranks["query"] == 1


def test_decomposition_brings_the_missing_passage_into_the_prompt():
    plain = AnswerPipeline(KeywordRetriever(), llm_for([]), CHUNKS,
                           AnswerConfig(context_chunks=2))
    without = plain.answer(Q)
    assert "ia:0000" not in [c.chunk_id for c in without.sources]

    retriever = KeywordRetriever()
    pipe = AnswerPipeline(retriever, llm_for(["investment adviser fee", "research analyst fee"]),
                          CHUNKS, AnswerConfig(context_chunks=2, decompose=True))
    ans = pipe.answer(Q)
    assert {c.chunk_id for c in ans.sources} == {"ia:0000", "ra:0000"}
    assert ans.sub_queries == ["investment adviser fee", "research analyst fee"]
    assert ans.llm["calls"] == 2 and ans.llm["decompose_calls"] == 1
    assert "decompose" in ans.timings_ms
    assert build_trace(ans).spans[0].attrs["sub_queries"] == ans.sub_queries


def test_decomposition_is_off_by_default_and_costs_nothing_then():
    llm = llm_for(["a", "b"])
    AnswerPipeline(KeywordRetriever(), llm, CHUNKS, AnswerConfig()).answer(Q)
    assert [r.tag for r in llm.requests] == ["answer"]


def test_literal_unicode_escapes_in_model_output_are_decoded_before_validation():
    answer = "Advisers may charge up to \\u20b91,51,000 per family [1]."
    pipe = AnswerPipeline(KeywordRetriever(), llm_for([], answer=answer), CHUNKS,
                          AnswerConfig())
    ans = pipe.answer("How much can an investment adviser charge?")
    assert "₹1,51,000" in ans.answer and "\\u" not in ans.answer
    assert not any("numbers not found" in w for w in ans.warnings)
