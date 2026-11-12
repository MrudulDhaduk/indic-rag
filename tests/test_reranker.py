import pytest

from indic_rag.chunking import Chunk
from indic_rag.retrieval import (
    ChunkFilter,
    Hit,
    OverlapReranker,
    RerankedRetriever,
    ScoreCache,
)


def mk(i, text):
    return Chunk(chunk_id=f"d:{i:04d}", doc_id="d", title="Title", regulator="RBI",
                 doc_type="faq", language="en", source_url="u", page_start=1, page_end=1,
                 heading_path=[], text=text, n_chars=len(text), n_words=len(text.split()))


CHUNKS = [
    mk(0, "General remarks about banking hours and branches."),
    mk(1, "Counterfeit notes must be impounded and reported to the police."),
    mk(2, "Aadhaar is not mandatory for KYC."),
    mk(3, "Penalty for delayed credit information reporting."),
]


class Base:
    """First stage with a deliberately wrong order (best answer at rank 3)."""

    def __init__(self, order):
        self.order, self.calls = order, []

    def search(self, query, k=10, flt=None):
        self.calls.append((query, k, flt))
        return [Hit(c, 1.0 / r, r, "hybrid", {"dense": r}) for r, c in enumerate(self.order[:k], 1)]


class CountingReranker(OverlapReranker):
    def __init__(self):
        self.calls = []

    def score(self, query, passages):
        self.calls.append(list(passages))
        return super().score(query, passages)


def test_overlap_fake_scores_in_unit_interval():
    r = OverlapReranker()
    s = r.score("counterfeit notes police", ["Counterfeit notes go to police.", "Unrelated text."])
    assert s[0] == 1.0 and s[1] == 0.0
    assert r.score("the of", ["anything"]) == [0.0] and r.score("x", []) == []


def test_reranking_reorders_by_cross_encoder_score_and_keeps_provenance():
    base = Base(["d:0000", "d:0003", "d:0001", "d:0002"])
    rr = RerankedRetriever(base, OverlapReranker(), CHUNKS, candidates=4)
    hits = rr.search("counterfeit notes police", k=3)
    assert hits[0].chunk_id == "d:0001" and hits[0].source == "rerank"
    assert hits[0].ranks == {"dense": 3, "first_stage": 3}
    assert [h.rank for h in hits] == [1, 2, 3] and hits[0].score > hits[1].score
    assert rr.last_latency_ms >= 0


def test_only_the_candidate_window_is_reranked_and_filters_are_forwarded():
    base = Base(["d:0000", "d:0003", "d:0001", "d:0002"])
    reranker = CountingReranker()
    flt = ChunkFilter.of(regulators=["RBI"])
    rr = RerankedRetriever(base, reranker, CHUNKS, candidates=2)
    hits = rr.search("counterfeit notes", k=5, flt=flt)
    assert len(reranker.calls[0]) == 2 and len(hits) == 2  # d:0001 never entered the window
    assert {h.chunk_id for h in hits} == {"d:0000", "d:0003"}
    assert base.calls[0][2] is flt


def test_passages_include_title_context_and_empty_results_are_safe():
    reranker = CountingReranker()
    rr = RerankedRetriever(Base(["d:0002"]), reranker, CHUNKS, candidates=5)
    rr.search("kyc aadhaar")
    assert reranker.calls[0][0].startswith("Title\n")  # index_text, same view as the indexes
    assert RerankedRetriever(Base([]), reranker, CHUNKS).search("x") == []


def test_score_cache_avoids_rescoring_and_is_keyed_by_model_query_and_passage(tmp_path):
    cache = ScoreCache(tmp_path / "rr.sqlite")
    reranker = CountingReranker()
    rr = RerankedRetriever(Base(["d:0001", "d:0002"]), reranker, CHUNKS, candidates=5, cache=cache)
    first = rr.search("counterfeit notes")
    assert len(reranker.calls) == 1
    again = rr.search("counterfeit notes")
    assert len(reranker.calls) == 1 and [h.score for h in again] == [h.score for h in first]
    rr.search("different question about aadhaar")
    assert len(reranker.calls) == 2
    assert ScoreCache.key("m1", "q", "p") != ScoreCache.key("m2", "q", "p")
    assert ScoreCache.key("m1", "q", "p") != ScoreCache.key("m1", "q2", "p")


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "rr.sqlite"
    k = ScoreCache.key("m", "q", "p")
    ScoreCache(path).put_many({k: 0.75})
    assert ScoreCache(path).get_many([k, "missing"]) == {k: pytest.approx(0.75)}


@pytest.mark.slow
def test_real_cross_encoder_ranks_the_answering_passage_first():
    from indic_rag.config import get_settings
    from indic_rag.retrieval import CrossEncoderReranker

    s = get_settings()
    r = CrossEncoderReranker(s.reranker_model, s.models_dir)
    scores = r.score("Is Aadhaar mandatory for KYC?",
                     ["Branches are open Monday to Saturday.",
                      "No. Aadhaar number is not mandatory for KYC; it may be given voluntarily.",
                      "चेक ट्रंकेशन का अर्थ है भौतिक चेक के प्रवाह को रोकना।"])
    assert scores[1] > 0.5 > max(scores[0], scores[2])
    assert all(0.0 <= x <= 1.0 for x in scores)
