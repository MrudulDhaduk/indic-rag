import pytest

from indic_rag.chunking import Chunk
from indic_rag.evaluation.retrieval import (
    GoldSource,
    RetrievalCase,
    evaluate_retrieval,
    is_relevant,
    load_cases,
    score_case,
)
from indic_rag.retrieval import BM25Index, ChunkFilter, DenseIndex, HashingEmbedder, Hit
from indic_rag.retrieval.hybrid import HybridRetriever, rrf_fuse


def H(cid, rank, source="x", score=0.0):
    return Hit(cid, score, rank, source)


def mk(i, text, *, doc="d1", p0=1, p1=None, lang="en", reg="RBI"):
    return Chunk(chunk_id=f"{doc}:{i:04d}", doc_id=doc, title="T", regulator=reg, doc_type="circular",
                 language=lang, source_url="u", page_start=p0, page_end=p1 or p0, heading_path=[],
                 text=text, n_chars=len(text), n_words=len(text.split()))


# ----------------------------------------------------------------------- RRF


def test_rrf_matches_the_formula_by_hand():
    a = [H("a", 1, "bm25"), H("b", 2, "bm25"), H("c", 3, "bm25")]
    b = [H("c", 1, "dense"), H("a", 2, "dense"), H("d", 3, "dense")]
    fused = {h.chunk_id: h for h in rrf_fuse([a, b], k=60)}
    assert fused["a"].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"].score == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"].score == pytest.approx(1 / 62) and fused["d"].score == pytest.approx(1 / 63)


def test_rrf_orders_agreement_first_and_records_provenance():
    a = [H("a", 1, "bm25"), H("b", 2, "bm25")]
    b = [H("c", 1, "dense"), H("a", 2, "dense")]
    fused = rrf_fuse([a, b])
    assert [h.chunk_id for h in fused] == ["a", "c", "b"]  # a is in both lists
    assert [h.rank for h in fused] == [1, 2, 3] and fused[0].source == "hybrid"
    assert fused[0].ranks == {"bm25": 1, "dense": 2}
    assert fused[1].ranks == {"dense": 1}


def test_rrf_weights_top_n_and_validation():
    a, b = [H("a", 1)], [H("b", 1)]
    assert [h.chunk_id for h in rrf_fuse([a, b], weights=[1, 3])] == ["b", "a"]
    assert len(rrf_fuse([a, b], top_n=1)) == 1
    with pytest.raises(ValueError):
        rrf_fuse([a, b], weights=[1])
    assert rrf_fuse([]) == [] and rrf_fuse([[], []]) == []


def test_rrf_ties_are_deterministic():
    a, b = [H("x", 1), H("y", 2)], [H("y", 1), H("x", 2)]
    # x and y have identical scores and best ranks; earlier list wins, then id
    assert [h.chunk_id for h in rrf_fuse([a, b])] == ["x", "y"]
    assert [h.chunk_id for h in rrf_fuse([b, a])] == ["y", "x"]


def test_small_k_favours_the_head_large_k_flattens():
    a = [H("top", 1), H("mid", 5)]
    b = [H("other", 1), H("mid", 2)]
    # k=1: mid = 1/6+1/3 = .5 vs top = 1/2 -> a near tie; k=1000 flattens everything
    spread_small = rrf_fuse([a, b], k=1)[0].score - rrf_fuse([a, b], k=1)[-1].score
    spread_big = rrf_fuse([a, b], k=1000)[0].score - rrf_fuse([a, b], k=1000)[-1].score
    assert spread_small > spread_big


# ------------------------------------------------------------ HybridRetriever


CORPUS = [
    mk(0, "Aadhaar number is not mandatory for KYC; it may be provided voluntarily."),
    mk(1, "Banks shall report counterfeit notes to the police.", doc="d2"),
    mk(2, "Customer due diligence requires an officially valid document.", doc="d3"),
    mk(3, "केवाईसी के लिए आधार संख्या अनिवार्य नहीं है।", doc="d4", lang="hi"),
    mk(4, "SEBI investment advisers shall maintain records.", doc="d5", reg="SEBI"),
]


class Fixed:
    def __init__(self, ids, source):
        self.ids, self.source, self.calls = ids, source, []

    def search(self, query, k=10, flt=None):
        self.calls.append((query, k, flt))
        return [Hit(c, 1.0 / r, r, self.source) for r, c in enumerate(self.ids[:k], 1)]


def test_hybrid_surfaces_hits_found_by_only_one_retriever():
    h = HybridRetriever(Fixed(["x", "a"], "bm25"), Fixed(["y", "a"], "dense"))
    ids = [r.chunk_id for r in h.search("q", k=3)]
    assert ids[0] == "a" and set(ids) == {"a", "x", "y"}


def test_hybrid_overfetches_to_depth_and_forwards_filters():
    sparse, dense = Fixed(["a"], "bm25"), Fixed(["b"], "dense")
    flt = ChunkFilter.of(regulators=["RBI"])
    HybridRetriever(sparse, dense, depth=30).search("q", k=5, flt=flt)
    assert sparse.calls == [("q", 30, flt)] and dense.calls == [("q", 30, flt)]
    HybridRetriever(sparse, dense, depth=3).search("q", k=7)
    assert sparse.calls[-1][1] == 7  # never fetches fewer than k


def test_hybrid_over_real_indexes_end_to_end():
    bm25, dense = BM25Index(CORPUS), DenseIndex.build(CORPUS, HashingEmbedder(256))
    hybrid = HybridRetriever(bm25, dense)
    hits = hybrid.search("Is Aadhaar mandatory for KYC", k=3)
    assert hits[0].chunk_id == "d1:0000" and set(hits[0].ranks) == {"bm25", "dense"}
    only_sebi = hybrid.search("records", k=3, flt=ChunkFilter.of(regulators=["SEBI"]))
    assert [h.chunk_id for h in only_sebi] == ["d5:0004"]


# ----------------------------------------------------------------- evaluation


def case(cid="q1", gold=None, category="answerable_en"):
    return RetrievalCase(id=cid, question="q", category=category,
                         gold=gold or [GoldSource(doc_id="d1", pages=[5])])


def test_relevance_requires_doc_and_page_overlap():
    g = [GoldSource(doc_id="d1", pages=[5])]
    assert is_relevant(mk(0, "x", doc="d1", p0=4, p1=6), g) == 0  # span covers page 5
    assert is_relevant(mk(0, "x", doc="d1", p0=6, p1=7), g) is None  # wrong page
    assert is_relevant(mk(0, "x", doc="d2", p0=5), g) is None  # wrong doc
    assert is_relevant(mk(0, "x", doc="d1", p0=99), [GoldSource(doc_id="d1")]) == 0  # any page


def test_score_case_mrr_hit_and_recall():
    chunks = [mk(0, "a", doc="d1", p0=5), mk(1, "b", doc="d2", p0=1), mk(2, "c", doc="d3", p0=2)]
    by_id = {c.chunk_id: c for c in chunks}
    c = case(gold=[GoldSource(doc_id="d1", pages=[5]), GoldSource(doc_id="d3", pages=[2])])
    hits = [H("d2:0001", 1), H("d1:0000", 2), H("d3:0002", 3)]
    s = score_case(hits, by_id, c, ks=(1, 2, 3))
    assert s["mrr"] == 0.5 and (s["hit@1"], s["hit@2"]) == (0.0, 1.0)
    assert (s["recall@1"], s["recall@2"], s["recall@3"]) == (0.0, 0.5, 1.0)
    miss = score_case([H("d2:0001", 1)], by_id, c, ks=(1,))
    assert miss == {"mrr": 0.0, "hit@1": 0.0, "recall@1": 0.0}


def test_evaluate_retrieval_aggregates_by_category_and_lists_misses():
    chunks = [mk(0, "a", doc="d1", p0=5), mk(1, "b", doc="d2", p0=1)]
    cases = [case("q1"), case("q2", category="answerable_hi"),
             case("q3", gold=[GoldSource(doc_id="d2", pages=[1])], category="answerable_hi")]

    def search(question, k, flt):
        return [H("d1:0000", 1)]  # always returns d1 page 5

    rep = evaluate_retrieval(search, cases, chunks, ks=(1, 5))
    assert rep["n"] == 3 and rep["overall"]["hit@1"] == pytest.approx(2 / 3, abs=1e-3)
    assert rep["by_category"]["answerable_en"]["hit@5"] == 1.0
    assert rep["by_category"]["answerable_hi"] == {"n": 2, "mrr": 0.5, "hit@1": 0.5,
                                                   "recall@1": 0.5, "hit@5": 0.5, "recall@5": 0.5}
    assert rep["missed_at_kmax"] == ["q3"] and set(rep["latency_ms"]) == {"p50", "p95"}


def test_load_cases_reads_jsonl(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text('{"id":"a","question":"क्या?","language":"hi","gold":[{"doc_id":"d1","pages":[2]}]}\n\n',
                 encoding="utf-8")
    (c,) = load_cases(p)
    assert c.language == "hi" and c.gold[0].pages == [2]


def test_excluded_docs_are_hidden_from_the_search_and_filter_semantics():
    chunks = [mk(0, "a", doc="d1"), mk(1, "b", doc="d2")]
    seen = []

    def search(question, k, flt):
        seen.append(flt)
        return []

    c = RetrievalCase(id="x", question="q", gold=[GoldSource(doc_id="d2")], exclude_docs=["d1"])
    evaluate_retrieval(search, [c, case("y")], chunks, ks=(1,))
    assert seen[0] is not None and seen[0].exclude_doc_ids == frozenset({"d1"})
    assert seen[1] is None
    f = ChunkFilter.of(exclude_doc_ids=["d1"])
    assert not f.matches(chunks[0]) and f.matches(chunks[1]) and not f.is_empty
    assert f.allowed([("RBI", "d1", "en", "t"), ("RBI", "d2", "en", "t")]) == {1}


# ------------------------------------------------------------------ interleave


def test_interleave_is_a_deduped_round_robin_with_slots_for_every_list():
    from indic_rag.retrieval.hybrid import interleave_fuse

    dense = [H("d1", 1, "dense"), H("d2", 2, "dense"), H("shared", 3, "dense")]
    sparse = [H("s1", 1, "bm25"), H("shared", 2, "bm25"), H("s3", 3, "bm25")]
    out = interleave_fuse([dense, sparse], top_n=5)
    assert [h.chunk_id for h in out] == ["d1", "s1", "d2", "shared", "s3"]
    assert [h.rank for h in out] == [1, 2, 3, 4, 5] and out[0].source == "hybrid"
    assert out[3].ranks == {"dense": 3, "bm25": 2}
    # a noisy list cannot push the other list's hits out of a short window
    noisy = [H(f"n{i}", i, "bm25") for i in range(1, 6)]
    good = [H(f"g{i}", i, "dense") for i in range(1, 6)]
    assert {h.chunk_id for h in interleave_fuse([good, noisy], top_n=4)} == {"g1", "n1", "g2", "n2"}
    assert interleave_fuse([]) == [] and interleave_fuse([[], []]) == []


def test_hybrid_fusion_modes_and_validation():
    sparse, dense = Fixed(["s1", "s2"], "bm25"), Fixed(["d1", "d2"], "dense")
    ids = [h.chunk_id for h in HybridRetriever(sparse, dense, fusion="interleave").search("q", k=4)]
    assert ids == ["d1", "s1", "d2", "s2"]
    with pytest.raises(ValueError):
        HybridRetriever(sparse, dense, fusion="magic")
