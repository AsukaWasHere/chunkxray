"""Unit and integration tests for EmbeddingCache, HashEmbedder, FastEmbedBackend, DenseRetriever."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval import (
    DEFAULT_FASTEMBED_MODEL,
    DenseRetriever,
    EmbeddingCache,
    FastEmbedBackend,
    HashEmbedder,
    l2_normalize,
)

runner = CliRunner()


def _make_chunk(index: int, text: str, *, doc_id: str = "doc.md") -> Chunk:
    return Chunk(
        chunk_id=f"structure::{doc_id}::c{index:04d}",
        doc_id=doc_id,
        strategy="structure",
        chunk_index=index,
        start_char=index * 100,
        end_char=index * 100 + len(text),
        text=text,
        page_numbers=[1],
        char_count=len(text),
        word_count=len(text.split()),
        est_tokens=max(1, round(len(text) / 4)),
    )


class _StubEmbedder:
    """Deterministic fixed-vector embedder for exact cosine-similarity math tests."""

    def __init__(
        self,
        doc_vectors: npt.NDArray[np.float32],
        query_vector: npt.NDArray[np.float32],
        *,
        model_name: str = "stub-2d",
    ) -> None:
        self.model_name = model_name
        self._doc_vectors = doc_vectors
        self._query_vector = query_vector

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        assert len(texts) == self._doc_vectors.shape[0]
        return self._doc_vectors

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        return np.vstack([self._query_vector for _ in queries])


class _SpyBackend:
    """Counting wrapper around HashEmbedder to verify SQLite cache hit isolation."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._inner = HashEmbedder(model_name=model_name, dim=64)
        self.doc_batches: int = 0
        self.doc_texts_embedded: int = 0

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        self.doc_batches += 1
        self.doc_texts_embedded += len(texts)
        return self._inner.embed_documents(texts)

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        return self._inner.embed_queries(queries)


def test_cosine_math_exactness_and_ranking() -> None:
    """DenseRetriever returns exact cosine scores for orthogonal, diagonal, and unit vectors."""
    chunks = [
        _make_chunk(0, "orthogonal y"),
        _make_chunk(1, "diagonal 45 deg"),
        _make_chunk(2, "identical x"),
    ]
    diag = np.float32(1.0 / math.sqrt(2.0))
    doc_vecs = np.array([[0.0, 1.0], [diag, diag], [1.0, 0.0]], dtype=np.float32)
    q_vec = np.array([[1.0, 0.0]], dtype=np.float32)

    retriever = DenseRetriever(backend=_StubEmbedder(doc_vecs, q_vec), cache=None)
    retriever.index(chunks)
    hits = retriever.search("unit x query", top_k=3)

    assert [h.chunk_id for h in hits] == [
        "structure::doc.md::c0002",
        "structure::doc.md::c0001",
        "structure::doc.md::c0000",
    ]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[1].score == pytest.approx(float(diag), abs=1e-6)
    assert hits[2].score == pytest.approx(0.0, abs=1e-6)


def test_sqlite_embedding_cache_hits_misses_model_isolation_and_cleanup(tmp_path: Path) -> None:
    """SQLite cache hits on repeat index, isolates per model_name, and closes cleanly."""
    cache_dir = tmp_path / "emb_cache"
    chunks = [
        _make_chunk(0, "Python async event loop"),
        _make_chunk(1, "SQLite WAL atomic storage"),
        _make_chunk(2, "ONNX CPU inference pipeline"),
    ]

    with EmbeddingCache(cache_dir) as cache:
        spy_a = _SpyBackend(model_name="model-a")
        retriever_a = DenseRetriever(backend=spy_a, cache=cache)
        retriever_a.index(chunks)

        assert cache.misses == 3
        assert cache.hits == 0
        assert spy_a.doc_batches == 1
        assert spy_a.doc_texts_embedded == 3

        # Repeat index with the same model must hit 100% cache and call backend 0 times
        cache.reset_stats()
        retriever_a_repeat = DenseRetriever(backend=spy_a, cache=cache)
        retriever_a_repeat.index(chunks)

        assert cache.hits == 3
        assert cache.misses == 0
        assert cache.hit_rate == pytest.approx(1.0)
        assert spy_a.doc_batches == 1

        # Switching model_name must NOT reuse model-a vectors
        cache.reset_stats()
        spy_b = _SpyBackend(model_name="model-b")
        retriever_b = DenseRetriever(backend=spy_b, cache=cache)
        retriever_b.index(chunks)

        assert cache.misses == 3
        assert cache.hits == 0
        assert spy_b.doc_batches == 1

    # Verify Windows file handle is closed and sqlite3 file can be deleted cleanly
    db_file = cache_dir / "embeddings.sqlite3"
    assert db_file.exists()
    db_file.unlink()
    assert not db_file.exists()


def test_dense_edge_cases_zero_vectors_and_deterministic_ties() -> None:
    """DenseRetriever guards unindexed, empty, 1-chunk, k>N, zero-norm, and tie cases."""
    unindexed = DenseRetriever(backend=HashEmbedder())
    with pytest.raises(RuntimeError, match="indexed"):
        unindexed.search("test")

    empty_retriever = DenseRetriever(backend=HashEmbedder())
    empty_retriever.index([])
    assert empty_retriever.search("test", top_k=5) == []

    # Zero-vector normalization must never produce NaN
    zero_normed = l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32))
    assert np.all(np.isfinite(zero_normed))
    assert zero_normed[0].tolist() == [0.0, 0.0]
    assert zero_normed[1].tolist() == pytest.approx([0.6, 0.8], abs=1e-6)

    # 1-chunk corpus and zero-vector chunk test
    single = DenseRetriever(
        backend=_StubEmbedder(
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
    )
    single.index([_make_chunk(0, "only chunk")])
    single_hits = single.search("q", top_k=10)
    assert len(single_hits) == 1
    assert math.isfinite(single_hits[0].score)
    assert single_hits[0].score == 0.0

    # Tied identical chunks sort deterministically by chunk_id
    tied_chunks = [
        _make_chunk(2, "shared embedding text"),
        _make_chunk(0, "shared embedding text"),
        _make_chunk(1, "shared embedding text"),
    ]
    hash_ret = DenseRetriever(backend=HashEmbedder(dim=64))
    hash_ret.index(tied_chunks)

    assert hash_ret.search("shared", top_k=0) == []
    assert hash_ret.search("   ", top_k=5) == []

    hits = hash_ret.search("shared", top_k=50)
    assert [h.chunk_id for h in hits] == [
        "structure::doc.md::c0000",
        "structure::doc.md::c0001",
        "structure::doc.md::c0002",
    ]
    assert hash_ret.batch_search(["shared", "   "], top_k=3) == [
        hash_ret.search("shared", top_k=3),
        [],
    ]


def test_cli_search_dense_hash_mode(tmp_path: Path) -> None:
    """Verify `chunkxray search --retriever dense --model hash` works end-to-end."""
    (tmp_path / "guide.md").write_text(
        "# Latency Tuning\n\nAdd B-tree database indexes to speed up SQL queries.\n\n"
        "# Billing\n\nRefunds settle within five business days.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cli_cache"
    json_res = runner.invoke(
        app,
        [
            "search",
            str(tmp_path),
            "database indexes SQL",
            "--retriever",
            "dense",
            "--model",
            "hash",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout
    payload = json.loads(json_res.stdout)
    assert payload["retriever"] == "dense"
    assert len(payload["hits"]) >= 1
    top_hit = RetrievedHit.model_validate(payload["hits"][0])
    assert top_hit.rank == 1
    assert (cache_dir / "embeddings.sqlite3").exists()


@pytest.mark.slow
def test_fastembed_onnx_semantic_retrieval_and_cache_reuse(tmp_path: Path) -> None:
    """Real FastEmbed ONNX model matches paraphrased query with zero exact keyword overlap."""
    chunks = [
        _make_chunk(0, "Shipping refund timelines take five to seven business days."),
        _make_chunk(1, "Reducing database query latency with B-tree indexes."),
        _make_chunk(2, "Rotating TLS certificates before annual expiration."),
    ]
    cache_dir = tmp_path / "onnx_sqlite_cache"
    backend = FastEmbedBackend(model_name=DEFAULT_FASTEMBED_MODEL)

    with EmbeddingCache(cache_dir) as cache:
        retriever = DenseRetriever(backend=backend, cache=cache)
        retriever.index(chunks)
        assert cache.misses == 3
        assert cache.hits == 0

        hits = retriever.search("how to make slow SQL reads faster", top_k=3)
        assert len(hits) == 3
        assert hits[0].chunk_id == "structure::doc.md::c0001"
        assert hits[0].rank == 1
        assert hits[0].score > hits[1].score

        # Repeat indexing hits SQLite cache without recomputing ONNX vectors
        cache.reset_stats()
        retriever_cached = DenseRetriever(backend=backend, cache=cache)
        retriever_cached.index(chunks)
        assert cache.hits == 3
        assert cache.misses == 0
