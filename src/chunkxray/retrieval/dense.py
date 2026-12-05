"""Offline dense vector retriever using FastEmbed ONNX or deterministic HashEmbedder."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from fastembed import TextEmbedding

from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval.base import BaseRetriever
from chunkxray.retrieval.cache import EmbeddingCache

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
_HASH_WORD_RE = re.compile(r"[a-z0-9_]+")


def l2_normalize(matrix: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """L2-normalize rows of a 2D float32 matrix, guarding zero-norm rows against NaN."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        cols = arr.shape[1] if arr.ndim == 2 else 0
        return np.zeros((0, cols), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > np.float32(0.0), norms, np.float32(1.0))
    return np.asarray(arr / safe_norms, dtype=np.float32)


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol implemented by dense document/query embedding providers."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Return L2-normalized float32 embeddings of shape (N, D) for documents."""

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        """Return L2-normalized float32 embeddings of shape (M, D) for queries."""


class HashEmbedder:
    """Zero-download deterministic SHA-256 feature-hashing embedder for fast offline tests."""

    def __init__(self, *, model_name: str = "hash-embed-128", dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}.")
        self.model_name = model_name
        self.dim = dim

    def _embed_batch(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lowered = text.lower()
            features: list[str] = []
            for word in _HASH_WORD_RE.findall(lowered):
                features.append(f"w:{word}")
                padded = f"<{word}>"
                if len(padded) >= 3:
                    for pos in range(len(padded) - 2):
                        features.append(f"g:{padded[pos : pos + 3]}")

            for feat in features:
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign

        return l2_normalize(mat)

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Embed documents deterministically via SHA-256 feature hashing."""
        return self._embed_batch(texts)

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        """Embed queries deterministically via SHA-256 feature hashing."""
        return self._embed_batch(queries)


class FastEmbedBackend:
    """Local CPU ONNX Runtime embedding backend powered by `fastembed`."""

    def __init__(
        self,
        model_name: str = DEFAULT_FASTEMBED_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                threads=self.threads,
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Embed document passages using `passage_embed` (fallback `embed`)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        model = self._get_model()
        if hasattr(model, "passage_embed"):
            vectors = list(model.passage_embed(list(texts)))
        else:
            vectors = list(model.embed(list(texts)))
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        """Embed search queries using `query_embed` (fallback `embed`)."""
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)

        model = self._get_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed(list(queries)))
        else:
            vectors = list(model.embed(list(queries)))
        return l2_normalize(np.asarray(vectors, dtype=np.float32))


class DenseRetriever(BaseRetriever):
    """Exact cosine-similarity dense retriever over L2-normalized float32 embeddings."""

    name = "dense"

    def __init__(
        self,
        backend: EmbeddingBackend | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.backend: EmbeddingBackend = backend if backend is not None else FastEmbedBackend()
        self.cache = cache
        self._chunks: list[Chunk] = []
        self._matrix: npt.NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self._indexed = False
        self.last_index_ms: float = 0.0
        self.last_search_ms: float = 0.0

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Embed *chunks* (using cache for hits) and store L2-normalized matrix."""
        t0 = time.perf_counter()
        self._chunks = list(chunks)
        if not self._chunks:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._indexed = True
            self.last_index_ms = (time.perf_counter() - t0) * 1000.0
            return

        texts = [chunk.retrieval_text for chunk in self._chunks]
        cached_map: dict[int, npt.NDArray[np.float32]] = {}
        if self.cache is not None:
            cached_map = self.cache.get_many(self.backend.model_name, texts)

        miss_indices = [idx for idx in range(len(texts)) if idx not in cached_map]
        if miss_indices:
            miss_texts = [texts[idx] for idx in miss_indices]
            computed = l2_normalize(self.backend.embed_documents(miss_texts))
            if self.cache is not None:
                self.cache.put_many(self.backend.model_name, miss_texts, computed)
            for batch_pos, orig_idx in enumerate(miss_indices):
                cached_map[orig_idx] = computed[batch_pos]

        stacked = np.vstack([cached_map[idx] for idx in range(len(texts))])
        self._matrix = l2_normalize(stacked)
        self._indexed = True
        self.last_index_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        """Return up to *top_k* chunks ranked by exact cosine similarity."""
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(self, queries: Sequence[str], top_k: int = 5) -> list[list[RetrievedHit]]:
        """Execute vectorized matrix-multiply cosine search for *queries*."""
        if not self._indexed:
            raise RuntimeError("Retriever must be indexed before searching.")
        if not queries:
            return []

        t0 = time.perf_counter()
        if top_k <= 0 or not self._chunks or self._matrix.size == 0:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return [[] for _ in queries]

        non_blank_indices = [idx for idx, q in enumerate(queries) if q.strip()]
        results_by_query: list[list[RetrievedHit]] = [[] for _ in queries]
        if not non_blank_indices:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return results_by_query

        non_blank_queries = [queries[idx] for idx in non_blank_indices]
        q_matrix = l2_normalize(self.backend.embed_queries(non_blank_queries))
        sim_matrix = q_matrix @ self._matrix.T
        k = min(top_k, len(self._chunks))

        for batch_pos, orig_idx in enumerate(non_blank_indices):
            row_scores = sim_matrix[batch_pos]
            scored: list[tuple[float, Chunk]] = []
            for doc_idx, raw_score in enumerate(row_scores):
                score = float(raw_score)
                if math.isfinite(score):
                    scored.append((score, self._chunks[doc_idx]))

            scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
            results_by_query[orig_idx] = [
                RetrievedHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rank=rank_idx + 1,
                    score=score,
                    retriever=self.name,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                )
                for rank_idx, (score, chunk) in enumerate(scored[:k])
            ]

        self.last_search_ms = (time.perf_counter() - t0) * 1000.0
        return results_by_query
