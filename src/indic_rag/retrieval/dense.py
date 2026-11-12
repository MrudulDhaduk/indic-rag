"""Dense (vector) retrieval: exact inner-product search over normalised embeddings.

FAISS `IndexFlatIP` is exact, needs no training and handles our scale (tens of
thousands of vectors) in milliseconds; the scaling path (IVF / HNSW, or a managed
vector DB) is a constructor change behind the same `search` interface.
Metadata filters are applied *inside* FAISS via an ID selector, so the top-k is
always filled from eligible chunks.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from indic_rag.chunking import Chunk, chunk_fingerprint
from indic_rag.retrieval.embedder import Embedder, EmbeddingCache, embed_texts
from indic_rag.retrieval.types import ChunkFilter, Hit, chunk_meta

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
VECTORS_FILE, META_FILE = "vectors.npy", "meta.json"


class StaleDenseIndexError(RuntimeError):
    """The index was built from different chunks or a different embedding model."""


def _faiss():
    import faiss  # imported lazily: keeps `indic-rag --help` and BM25-only paths fast

    return faiss


class DenseIndex:
    def __init__(self, vectors: np.ndarray, chunk_ids: list[str], meta: list[tuple],
                 model: str, fingerprint: str, embedder: Embedder | None = None) -> None:
        if vectors.shape[0] != len(chunk_ids) or len(meta) != len(chunk_ids):
            raise ValueError("vectors, chunk_ids and meta must have the same length")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.chunk_ids, self._meta = chunk_ids, [tuple(m) for m in meta]
        self.model, self.fingerprint = model, fingerprint
        self.embedder = embedder
        self.dim = self.vectors.shape[1] if len(self.vectors) else (embedder.dim if embedder else 0)
        self._index = _faiss().IndexFlatIP(self.dim) if self.dim else None
        if self._index is not None and len(self.vectors):
            self._index.add(self.vectors)
        self._embed_query = lru_cache(maxsize=256)(self._embed_query_uncached)

    # ------------------------------------------------------------------ build

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder,
              cache: EmbeddingCache | None = None, *, batch_size: int = 16,
              progress: Callable[[int, int], None] | None = None) -> DenseIndex:
        vectors = embed_texts(embedder, [c.index_text for c in chunks], cache,
                              batch_size=batch_size, progress=progress)
        return cls(vectors, [c.chunk_id for c in chunks], [chunk_meta(c) for c in chunks],
                   embedder.name, chunk_fingerprint(list(chunks)), embedder)

    # ----------------------------------------------------------------- search

    def _embed_query_uncached(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("this DenseIndex has no embedder attached; pass one to load()")
        return self.embedder.encode([query], query=True)[0]

    def search(self, query: str, k: int = 10, flt: ChunkFilter | None = None) -> list[Hit]:
        if not query.strip() or k <= 0 or self._index is None or not len(self.vectors):
            return []
        qvec = self._embed_query(query).reshape(1, -1)
        params, k = None, min(k, len(self.vectors))
        allowed = flt.allowed(self._meta) if flt else None
        if allowed is not None:
            if not allowed:
                return []
            faiss = _faiss()
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(np.fromiter(sorted(allowed), dtype="int64"))
            k = min(k, len(allowed))
        scores, ids = self._index.search(qvec, k, params=params)
        return [Hit(self.chunk_ids[i], float(s), rank, "dense")
                for rank, (s, i) in enumerate(zip(scores[0], ids[0], strict=True), 1) if i >= 0]

    # ------------------------------------------------------------ persistence

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / "vectors.tmp.npy"
        np.save(tmp, self.vectors)
        os.replace(tmp, directory / VECTORS_FILE)
        meta = {"format": FORMAT_VERSION, "model": self.model, "dim": self.dim,
                "fingerprint": self.fingerprint, "chunk_ids": self.chunk_ids, "meta": self._meta}
        tmp_meta = directory / "meta.tmp.json"
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_meta, directory / META_FILE)
        return directory

    @classmethod
    def load(cls, directory: Path, embedder: Embedder | None = None,
             chunks: Sequence[Chunk] | None = None) -> DenseIndex:
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if meta.get("format") != FORMAT_VERSION:
            raise StaleDenseIndexError(f"unsupported dense index format {meta.get('format')}")
        if embedder is not None and embedder.name != meta["model"]:
            raise StaleDenseIndexError(
                f"index was built with {meta['model']!r} but the query embedder is "
                f"{embedder.name!r}; vectors from different models are not comparable")
        if chunks is not None and chunk_fingerprint(list(chunks)) != meta["fingerprint"]:
            raise StaleDenseIndexError("dense index does not match the current chunks; rebuild it")
        vectors = np.load(directory / VECTORS_FILE)
        return cls(vectors, meta["chunk_ids"], [tuple(m) for m in meta["meta"]], meta["model"],
                   meta["fingerprint"], embedder)
