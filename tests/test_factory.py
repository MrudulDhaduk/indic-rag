import pytest

from indic_rag.chunking import Chunk
from indic_rag.config import Settings
from indic_rag.retrieval import (
    BM25Index,
    DenseIndex,
    HashingEmbedder,
    OverlapReranker,
    StaleDenseIndexError,
    StaleIndexError,
)
from indic_rag.retrieval.factory import MODES, load_retriever
from indic_rag.retrieval.hybrid import HybridRetriever


def mk(i, text):
    return Chunk(chunk_id=f"d:{i:04d}", doc_id="d", title="T", regulator="RBI", doc_type="faq",
                 language="en", source_url="u", page_start=1, page_end=1, heading_path=[],
                 text=text, n_chars=len(text), n_words=len(text.split()))


CHUNKS = [mk(0, "Aadhaar is not mandatory for KYC."), mk(1, "Report counterfeit notes to police.")]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = Settings(data_dir=tmp_path)
    BM25Index(CHUNKS).save(s.index_dir)
    DenseIndex.build(CHUNKS, HashingEmbedder(64)).save(s.index_dir / "dense")
    monkeypatch.setattr("indic_rag.retrieval.factory.make_embedder", lambda _s: HashingEmbedder(64))
    # offline: no model download, no sentence-transformers needed (CI installs only `.[dev]`)
    monkeypatch.setattr("indic_rag.retrieval.factory.CrossEncoderReranker",
                        lambda *a, **k: OverlapReranker())
    return s


def test_every_mode_loads_and_searches(settings):
    for mode in MODES:
        hits = load_retriever(settings, mode, CHUNKS).search("counterfeit notes", k=1)
        assert hits[0].chunk_id == "d:0001"
    assert isinstance(load_retriever(settings, "hybrid", CHUNKS), HybridRetriever)


def test_unknown_mode_is_rejected(settings):
    with pytest.raises(ValueError, match="mode must be one of"):
        load_retriever(settings, "magic", CHUNKS)


def test_stale_indexes_are_refused_in_every_mode(settings):
    changed = [*CHUNKS[:1], mk(1, "something else entirely")]
    with pytest.raises(StaleIndexError):
        load_retriever(settings, "bm25", changed)
    with pytest.raises(StaleDenseIndexError):
        load_retriever(settings, "dense", changed)
    with pytest.raises((StaleIndexError, StaleDenseIndexError)):
        load_retriever(settings, "hybrid", changed)
