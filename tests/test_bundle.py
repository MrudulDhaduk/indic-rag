"""The shipped data bundle must be self-consistent (it is baked into the Docker image)."""

import json
from pathlib import Path

import numpy as np
import pytest

from indic_rag.bundle import verify_bundle
from indic_rag.chunking import Chunk
from indic_rag.config import Settings
from indic_rag.retrieval import BM25Index, DenseIndex, HashingEmbedder


def mk(i, text):
    return Chunk(chunk_id=f"d:{i:04d}", doc_id="d", title="T", regulator="RBI", doc_type="faq",
                 language="en", source_url="u", page_start=1, page_end=1, heading_path=[],
                 text=text, n_chars=len(text), n_words=len(text.split()))


CHUNKS = [mk(i, f"passage number {i} about topic {i * 7} and banking rule {i * 13}")
          for i in range(12)]


def write_bundle(root: Path, chunks=CHUNKS) -> Settings:
    s = Settings(_env_file=None, data_dir=root)
    s.chunks_dir.mkdir(parents=True)
    (s.chunks_dir / "d.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")
    BM25Index(chunks).save(s.index_dir)
    DenseIndex.build(chunks, HashingEmbedder(64)).save(s.index_dir / "dense")
    return s


def test_a_consistent_bundle_passes_including_the_weights_check(tmp_path):
    report = verify_bundle(write_bundle(tmp_path), HashingEmbedder(64), samples=4)
    assert report.ok and report.chunks == 12 and report.sampled == 4
    assert report.min_cosine == pytest.approx(1.0, abs=1e-5)


def test_changed_chunks_are_reported_for_both_indexes(tmp_path):
    s = write_bundle(tmp_path)
    path = s.chunks_dir / "d.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("topic 7", "topic 8"),
                    encoding="utf-8")
    problems = " ".join(verify_bundle(s, None).problems)
    assert "BM25" in problems and "different chunks" in problems


def test_corrupted_vectors_are_caught_by_the_weights_check(tmp_path):
    s = write_bundle(tmp_path)
    vec_path = s.index_dir / "dense" / "vectors.npy"
    vectors = np.load(vec_path)
    np.save(vec_path, np.roll(vectors, 1, axis=0))  # same shape, wrong rows
    report = verify_bundle(s, HashingEmbedder(64), samples=6)
    assert not report.ok and "wrong model weights" in report.problems[0]
    assert verify_bundle(s, None).ok  # structure alone cannot see it: that is why the check exists


def test_wrong_embedding_model_is_reported(tmp_path):
    s = write_bundle(tmp_path)
    other = HashingEmbedder(64)
    other.name = "some/other-model"
    assert "runtime embedder" in verify_bundle(s, other).problems[0]


def test_missing_pieces_are_problems_not_crashes(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path)
    assert not verify_bundle(s, None).ok  # no chunks
    s2 = write_bundle(tmp_path / "b")
    (s2.index_dir / "dense" / "meta.json").unlink()
    assert any("unreadable" in p for p in verify_bundle(s2, None).problems)


def test_the_committed_bundle_matches_its_chunks():
    """Guards the deployable artefact itself: if chunking or the corpus changes without
    re-indexing, this fails before a broken image can be built."""
    root = Path(__file__).parent.parent / "data"
    if not (root / "chunks").exists():
        pytest.skip("data bundle not present")
    report = verify_bundle(Settings(_env_file=None, data_dir=root), None)
    assert report.ok, report.problems
    meta = json.loads((root / "index/dense/meta.json").read_text(encoding="utf-8"))
    assert meta["model"] == "BAAI/bge-m3" and report.chunks == len(meta["chunk_ids"])
