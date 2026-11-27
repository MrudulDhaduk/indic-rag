"""Text embedders and a resumable on-disk embedding cache.

`Embedder` is the seam: production uses a local multilingual sentence-transformer
(bge-m3); tests use `HashingEmbedder`, a deterministic bag-of-hashed-tokens
embedder with real lexical-overlap semantics, so retrieval tests need no
model download.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from indic_rag.retrieval.tokenize import tokenize

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str  # identifies the model; part of every cache key and index
    dim: int

    def encode(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        """L2-normalised float32 matrix of shape (len(texts), dim)."""
        ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    """Deterministic fake: each token (via the BM25 tokenizer) hashes to a signed
    bucket. Cosine similarity ~ lexical overlap; identical texts are identical."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(out)


# Models that need instruction prefixes (bge-m3 does not).
_PREFIXES = {"e5": ("query: ", "passage: ")}


class SentenceTransformerEmbedder:
    """Local Hugging Face embedder on CPU/GPU. The model loads lazily so importing
    this module (and running the CLI's other commands) stays fast."""

    def __init__(self, model_name: str, cache_folder: Path, *, batch_size: int = 16,
                 max_seq_length: int = 512, device: str | None = None,
                 revision: str | None = None) -> None:
        self.name = model_name
        self._revision = revision or None
        self.batch_size, self.max_seq_length = batch_size, max_seq_length
        self._cache_folder, self._device = str(cache_folder), device
        self._model = None
        self._query_prefix, self._doc_prefix = next(
            (p for key, p in _PREFIXES.items() if key in model_name.lower()), ("", ""))
        self._dim: int | None = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedding model %s", self.name)
            self._model = SentenceTransformer(self.name, cache_folder=self._cache_folder,
                                              device=self._device, revision=self._revision)
            self._model.max_seq_length = self.max_seq_length
            get_dim = (getattr(self._model, "get_embedding_dimension", None)
                       or self._model.get_sentence_embedding_dimension)
            self._dim = int(get_dim())
        return self._model

    @property
    def dim(self) -> int:  # type: ignore[override]
        self._load()
        assert self._dim is not None
        return self._dim

    def encode(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        prefix = self._query_prefix if query else self._doc_prefix
        vecs = self._load().encode([prefix + t for t in texts], batch_size=self.batch_size,
                                   normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class EmbeddingCache:
    """SQLite key -> vector store, committed after every batch so a 30-minute
    embedding job can be interrupted and resumed. Key = sha256(model, text)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        self._db.commit()

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):  # stay under SQLite's variable limit
            part = keys[i:i + 500]
            marks = ",".join("?" * len(part))
            for k, blob in self._db.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})",
                                            part):
                found[k] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                                 [(k, v.astype(np.float32).tobytes()) for k, v in items.items()])

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM emb").fetchone()[0]

    def close(self) -> None:
        self._db.close()


_WS = re.compile(r"\s+")


def embed_texts(embedder: Embedder, texts: Sequence[str], cache: EmbeddingCache | None = None,
                *, batch_size: int = 16,
                progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Embed `texts` (documents), reading/writing `cache`. Missing texts are encoded
    longest-last in batches of `batch_size` (sorting by length cuts padding waste)."""
    keys = [EmbeddingCache.key(embedder.name, t) for t in texts]
    have = cache.get_many(list(dict.fromkeys(keys))) if cache is not None else {}
    todo = sorted({k: t for k, t in zip(keys, texts, strict=True) if k not in have}.items(),
                  key=lambda kv: len(kv[1]))
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        vecs = embedder.encode([t for _, t in batch])
        new = {k: v for (k, _), v in zip(batch, vecs, strict=True)}
        have.update(new)
        if cache is not None:  # NB: an empty cache is falsy (__len__), so no bare `if cache`
            cache.put_many(new)
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))
    if not len(texts):
        return np.zeros((0, embedder.dim), dtype=np.float32)
    return np.stack([have[k] for k in keys]).astype(np.float32)
