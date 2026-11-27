"""Is the shipped data bundle (chunks + BM25 index + dense index) self-consistent?

A deployed image contains pre-built indexes, so three things must agree, and each can drift
silently: (1) the indexes were built from exactly these chunks (fingerprints), (2) the embedding
model loaded at runtime is the one that built the vectors (a model repo can change under the
same name), (3) the vectors on disk are the vectors that model produces. `verify_bundle`
checks all three; the Docker build runs it, so a mismatched image never gets published.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from indic_rag.chunking import chunk_fingerprint, load_chunks
from indic_rag.config import Settings
from indic_rag.retrieval.bm25 import BM25Index, StaleIndexError
from indic_rag.retrieval.dense import META_FILE, VECTORS_FILE
from indic_rag.retrieval.embedder import Embedder


@dataclass
class BundleReport:
    chunks: int = 0
    sampled: int = 0
    min_cosine: float | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_bundle(settings: Settings, embedder: Embedder | None, *, samples: int = 5,
                  min_cosine: float = 0.995) -> BundleReport:
    """Structural checks always; the model check only when `embedder` is given (it loads
    the weights, a few seconds on CPU)."""
    report = BundleReport()
    chunks = load_chunks(settings.chunks_dir)
    report.chunks = len(chunks)
    if not chunks:
        report.problems.append(f"no chunks in {settings.chunks_dir}")
        return report
    try:
        BM25Index.load(settings.index_dir, chunks)
    except (StaleIndexError, FileNotFoundError) as exc:
        report.problems.append(f"BM25 index: {exc}")

    dense_dir = settings.index_dir / "dense"
    try:
        meta = json.loads((dense_dir / META_FILE).read_text(encoding="utf-8"))
        vectors = np.load(dense_dir / VECTORS_FILE, mmap_mode="r")
    except (FileNotFoundError, ValueError) as exc:
        report.problems.append(f"dense index unreadable: {exc}")
        return report
    if meta["fingerprint"] != chunk_fingerprint(chunks):
        report.problems.append("dense index was built from different chunks")
    if meta["chunk_ids"] != [c.chunk_id for c in chunks]:
        report.problems.append("dense index chunk order differs from the chunks on disk")
    if vectors.shape[0] != len(meta["chunk_ids"]):
        report.problems.append("dense vectors and chunk ids differ in length")
    if embedder is not None and embedder.name != meta["model"]:
        report.problems.append(
            f"index built with {meta['model']!r}, runtime embedder is {embedder.name!r}")
    if report.problems or embedder is None:
        return report

    # the weights check: re-embed a few chunks and compare with the stored vectors
    step = max(1, len(chunks) // samples)
    picks = list(range(0, len(chunks), step))[:samples]
    fresh = embedder.encode([chunks[i].index_text for i in picks])
    stored = np.asarray(vectors[picks], dtype=np.float32)
    cos = (fresh * stored).sum(axis=1) / (
        np.linalg.norm(fresh, axis=1) * np.linalg.norm(stored, axis=1))
    report.sampled, report.min_cosine = len(picks), float(cos.min())
    if report.min_cosine < min_cosine:
        report.problems.append(
            f"re-embedded chunks differ from the stored vectors (min cosine "
            f"{report.min_cosine:.4f} < {min_cosine}): wrong model weights or revision")
    return report


def bundle_files(settings: Settings) -> list[Path]:
    """Everything a runtime image needs from data/ (used by the deploy script and docs)."""
    return [settings.manifest_path, settings.chunks_dir, settings.index_dir]
