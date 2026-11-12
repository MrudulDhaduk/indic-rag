import numpy as np
import pytest

from indic_rag.chunking import Chunk
from indic_rag.retrieval import (
    ChunkFilter,
    DenseIndex,
    EmbeddingCache,
    HashingEmbedder,
    StaleDenseIndexError,
    embed_texts,
)


def mk(i, text, *, doc="d1", reg="RBI", lang="en", typ="circular"):
    return Chunk(chunk_id=f"{doc}:{i:04d}", doc_id=doc, title="T", regulator=reg, doc_type=typ,
                 language=lang, source_url="u", page_start=1, page_end=1, heading_path=[],
                 text=text, n_chars=len(text), n_words=len(text.split()))


CORPUS = [
    mk(0, "Customer due diligence for individuals requires an officially valid document."),
    mk(1, "Aadhaar number is not mandatory for KYC; it may be provided voluntarily."),
    mk(2, "Banks shall report counterfeit notes to the police.", doc="d2"),
    mk(3, "केवाईसी के लिए आधार संख्या अनिवार्य नहीं है।", doc="d3", lang="hi", typ="faq"),
    mk(4, "ग्राहक का खाता बैंक में खोला जाता है।", doc="d3", lang="hi", typ="faq"),
    mk(5, "SEBI investment advisers shall maintain records.", doc="d4", reg="SEBI"),
]


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__(128)
        self.calls: list[list[str]] = []

    def encode(self, texts, *, query=False):
        self.calls.append(list(texts))
        return super().encode(texts, query=query)


# ---------------------------------------------------------------- embedders


def test_hashing_embedder_is_normalised_deterministic_and_lexically_meaningful():
    e = HashingEmbedder(128)
    a, b, c = e.encode(["Aadhaar is not mandatory", "Aadhaar is mandatory", "counterfeit notes"])
    assert a.shape == (128,) and np.linalg.norm(a) == pytest.approx(1.0)
    assert float(a @ b) > float(a @ c)
    assert np.array_equal(e.encode(["same text"]), e.encode(["same text"]))
    assert HashingEmbedder(64).name != e.name  # dim is part of the model identity


def test_embedding_of_empty_text_is_a_zero_safe_vector():
    v = HashingEmbedder(32).encode([""])
    assert v.shape == (1, 32) and not np.isnan(v).any()


# -------------------------------------------------------------------- cache


def test_cache_roundtrip_and_key_depends_on_model_and_text(tmp_path):
    cache = EmbeddingCache(tmp_path / "e.sqlite")
    k1, k2 = EmbeddingCache.key("m1", "text"), EmbeddingCache.key("m2", "text")
    assert k1 != k2 != EmbeddingCache.key("m1", "other")
    cache.put_many({k1: np.arange(4, dtype=np.float32)})
    got = cache.get_many([k1, k2])
    assert list(got) == [k1] and got[k1].tolist() == [0, 1, 2, 3] and len(cache) == 1


def test_embed_texts_is_resumable_dedupes_and_keeps_input_order(tmp_path):
    cache = EmbeddingCache(tmp_path / "e.sqlite")
    emb = CountingEmbedder()
    texts = ["bbb bbb", "alpha", "bbb bbb", "cc cc cc"]
    first = embed_texts(emb, texts, cache, batch_size=2)
    assert sum(len(c) for c in emb.calls) == 3  # duplicate encoded once
    assert np.array_equal(first[0], first[2]) and first.shape == (4, 128)
    assert np.array_equal(first[1], HashingEmbedder(128).encode(["alpha"])[0])  # order preserved
    calls_before = len(emb.calls)
    again = embed_texts(emb, texts, cache, batch_size=2)
    assert len(emb.calls) == calls_before and np.array_equal(first, again)
    # a new text only encodes the new text
    embed_texts(emb, [*texts, "brand new"], cache, batch_size=2)
    assert emb.calls[-1] == ["brand new"]


def test_embed_texts_respects_batch_size_reports_progress_and_handles_empty():
    emb, seen = CountingEmbedder(), []
    embed_texts(emb, [f"t{i} x" for i in range(5)], None, batch_size=2,
                progress=lambda d, t: seen.append((d, t)))
    assert [len(c) for c in emb.calls] == [2, 2, 1] and seen[-1] == (5, 5)
    assert embed_texts(emb, [], None).shape == (0, 128)


# -------------------------------------------------------------------- index


@pytest.fixture
def index():
    return DenseIndex.build(CORPUS, HashingEmbedder(256))


def test_search_ranks_lexically_closest_chunk_first_with_cosine_scores(index):
    hits = index.search("counterfeit notes police", k=3)
    assert hits[0].chunk_id == "d2:0002" and hits[0].source == "dense"
    assert [h.rank for h in hits] == [1, 2, 3]
    assert all(-1.0001 <= h.score <= 1.0001 for h in hits)
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_hindi_query_finds_hindi_chunk(index):
    assert index.search("आधार संख्या अनिवार्य", k=1)[0].chunk_id == "d3:0003"


def test_k_larger_than_corpus_and_degenerate_inputs(index):
    assert len(index.search("bank", k=100)) == len(CORPUS)
    assert index.search("") == [] and index.search("   ") == [] and index.search("x", k=0) == []


def test_filters_are_applied_inside_the_search_and_topk_is_filled(index):
    hits = index.search("records", k=5, flt=ChunkFilter.of(regulators=["SEBI"]))
    assert [h.chunk_id for h in hits] == ["d4:0005"]
    hi = index.search("आधार बैंक खाता", k=5, flt=ChunkFilter.of(languages=["hi"]))
    assert {h.chunk_id for h in hi} == {"d3:0003", "d3:0004"}
    rbi_en = index.search("anything", k=3, flt=ChunkFilter.of(regulators=["RBI"], languages=["en"]))
    assert len(rbi_en) == 3 and all(h.chunk_id[:2] in ("d1", "d2") for h in rbi_en)
    assert index.search("x", flt=ChunkFilter.of(doc_ids=["missing"])) == []
    assert index.search("aadhaar", flt=ChunkFilter()) == index.search("aadhaar")


def test_query_embeddings_are_cached_per_query():
    emb = CountingEmbedder()
    idx = DenseIndex.build(CORPUS, emb)
    n = len(emb.calls)
    idx.search("aadhaar kyc"), idx.search("aadhaar kyc", k=2), idx.search("other query")
    assert len(emb.calls) == n + 2


def test_save_load_roundtrip_gives_identical_results(tmp_path, index):
    index.save(tmp_path)
    loaded = DenseIndex.load(tmp_path, HashingEmbedder(256), CORPUS)
    for q in ["aadhaar", "आधार संख्या", "counterfeit notes", "records"]:
        assert loaded.search(q, k=4) == index.search(q, k=4)


def test_stale_detection_for_changed_chunks_and_different_model(tmp_path, index):
    index.save(tmp_path)
    changed = [*CORPUS[:-1], mk(5, "different text", doc="d4", reg="SEBI")]
    with pytest.raises(StaleDenseIndexError, match="rebuild"):
        DenseIndex.load(tmp_path, HashingEmbedder(256), changed)
    with pytest.raises(StaleDenseIndexError, match="not comparable"):
        DenseIndex.load(tmp_path, HashingEmbedder(64), CORPUS)


def test_loading_without_an_embedder_works_but_searching_says_so(tmp_path, index):
    index.save(tmp_path)
    loaded = DenseIndex.load(tmp_path)
    assert len(loaded.chunk_ids) == len(CORPUS)
    with pytest.raises(RuntimeError, match="embedder"):
        loaded.search("aadhaar")


def test_empty_index_is_safe():
    assert DenseIndex.build([], HashingEmbedder(16)).search("anything") == []


def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError):
        DenseIndex(np.zeros((2, 4), dtype=np.float32), ["a"], [("r", "d", "en", "t")], "m", "f")


@pytest.mark.slow
def test_real_model_bridges_english_query_and_hindi_chunk():
    """bge-m3 should match an English question to the Hindi-only text that answers it
    (the case BM25 cannot handle). Needs the model download (~2 GB)."""
    from indic_rag.config import get_settings
    from indic_rag.retrieval import SentenceTransformerEmbedder

    s = get_settings()
    emb = SentenceTransformerEmbedder(s.embedding_model, s.models_dir)
    chunks = [
        mk(0, "चेक ट्रंकेशन का अर्थ है कि समाशोधन चक्र के दौरान भौतिक चेक का प्रवाह रोक दिया जाता है।",
           lang="hi"),
        mk(1, "Customers may withdraw cash from ATMs up to five times a month free of charge."),
        mk(2, "बैंक को जालसाजी की रिपोर्ट पुलिस को करनी होगी।", doc="d2", lang="hi"),
    ]
    idx = DenseIndex.build(chunks, emb)
    assert idx.search("What is cheque truncation?", k=1)[0].chunk_id == "d1:0000"
