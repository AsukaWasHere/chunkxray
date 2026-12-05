"""Unit and integration tests for Hybrid RRF and Stage-2 Cross-Encoder Reranking."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval import (
    DEFAULT_RERANKER_MODEL,
    BaseRetriever,
    Bm25Retriever,
    DenseRetriever,
    FastEmbedRerankerBackend,
    HashEmbedder,
    HybridRetriever,
    MockRerankerBackend,
    RerankedRetriever,
    reciprocal_rank_fusion,
)

runner = CliRunner()


def _make_chunk(index: int, text: str, *, doc_id: str = "guide.md") -> Chunk:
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


def _hit(chunk_id: str, rank: int, score: float, retriever: str) -> RetrievedHit:
    return RetrievedHit(
        chunk_id=chunk_id,
        doc_id="guide.md",
        rank=rank,
        score=score,
        retriever=retriever,
        start_char=0,
        end_char=10,
    )


def test_reciprocal_rank_fusion_hand_calculated_golden_math() -> None:
    """Verify exact 1-based RRF arithmetic, order, and component rank tracking."""
    bm25_hits = [_hit("A", 1, 12.0, "bm25"), _hit("B", 2, 8.0, "bm25"), _hit("C", 3, 5.0, "bm25")]
    dense_hits = [
        _hit("C", 1, 0.91, "dense"),
        _hit("A", 2, 0.85, "dense"),
        _hit("D", 3, 0.4, "dense"),
    ]

    fused = reciprocal_rank_fusion(
        {"bm25": bm25_hits, "dense": dense_hits},
        rrf_k=60,
        weights={"bm25": 1.0, "dense": 1.0},
        top_k=5,
    )
    by_id = {h.chunk_id: h for h in fused}

    assert [h.chunk_id for h in fused] == ["A", "C", "B", "D"]
    assert [h.rank for h in fused] == [1, 2, 3, 4]
    assert by_id["A"].score == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)
    assert by_id["C"].score == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)
    assert by_id["B"].score == pytest.approx(1.0 / 62.0)
    assert by_id["D"].score == pytest.approx(1.0 / 63.0)
    assert by_id["A"].component_ranks == {"bm25": 1, "dense": 2}
    assert by_id["A"].component_scores == {"bm25": 12.0, "dense": 0.85}


def test_weighted_rrf_flips_rankings_predictably() -> None:
    """Higher bm25_weight breaks ties/close ranks toward the lexical winner."""
    bm25_hits = [_hit("X", 1, 9.0, "bm25"), _hit("Y", 3, 2.0, "bm25")]
    dense_hits = [_hit("Y", 1, 0.95, "dense"), _hit("X", 4, 0.30, "dense")]

    fused = reciprocal_rank_fusion(
        {"bm25": bm25_hits, "dense": dense_hits},
        rrf_k=60,
        weights={"bm25": 2.0, "dense": 1.0},
        top_k=2,
    )
    assert [h.chunk_id for h in fused] == ["X", "Y"]
    assert fused[0].score == pytest.approx(2.0 / 61.0 + 1.0 / 64.0)
    assert fused[1].score == pytest.approx(2.0 / 63.0 + 1.0 / 61.0)


class _SemanticQueryStubEmbedder:
    """Stub embedder where Chunk Y dominates dense search while Chunk X wins BM25."""

    model_name = "stub-hybrid"

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        vecs: list[list[float]] = []
        for text in texts:
            if "paraphrase target" in text:
                vecs.append([1.0, 0.0])
            elif "ERR_4092" in text:
                vecs.append([0.1, 0.99])
            else:
                vecs.append([0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        return np.asarray([[1.0, 0.0] for _ in queries], dtype=np.float32)


def test_hybrid_rescue_lifts_both_bm25_and_dense_winners() -> None:
    """HybridRetriever keeps both exact-keyword and semantic winners in top-2."""
    chunks = [
        _make_chunk(0, "Unrelated filler notes about weekly standup meetings."),
        _make_chunk(1, "ERR_4092 requires increasing worker timeout."),
        _make_chunk(2, "Database read optimization paraphrase target without error code."),
        _make_chunk(3, "Another unrelated paragraph about CSS colors."),
    ]
    hybrid = HybridRetriever(
        bm25=Bm25Retriever(),
        dense=DenseRetriever(backend=_SemanticQueryStubEmbedder()),
    )
    hybrid.index(chunks)
    hits = hybrid.search("ERR_4092 slow database reads", top_k=2)

    top_ids = {h.chunk_id for h in hits}
    assert top_ids == {"structure::guide.md::c0001", "structure::guide.md::c0002"}
    assert "bm25" in hits[0].component_ranks or "dense" in hits[0].component_ranks
    assert hybrid.batch_search(["ERR_4092 slow database reads"], top_k=2)[0] == hits


class _FixedOrderStage1(BaseRetriever):
    """Stub stage-1 retriever placing target chunk at rank #5."""

    name = "stub_stage1"

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        return [
            RetrievedHit(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                rank=idx + 1,
                score=float(100 - idx),
                retriever=self.name,
                start_char=c.start_char,
                end_char=c.end_char,
            )
            for idx, c in enumerate(self._chunks[:top_k])
        ]


def test_reranked_retriever_promotes_stage1_rank5_to_rank1() -> None:
    """RerankedRetriever promotes a deep stage-1 candidate to #1 and preserves stage1 rank."""
    chunks = [
        _make_chunk(0, "Background note about cloud deployment."),
        _make_chunk(1, "General overview of database monitoring."),
        _make_chunk(2, "Metrics retention policy for logs."),
        _make_chunk(3, "Worker queue heartbeat interval settings."),
        _make_chunk(4, "Configure max_retries=5 to recover from transient HTTP 503 failures."),
    ]
    reranker = RerankedRetriever(
        stage1=_FixedOrderStage1(),
        reranker=MockRerankerBackend(),
        candidate_k=10,
    )
    reranker.index(chunks)
    hits = reranker.search("max_retries=5 HTTP 503", top_k=3)

    assert len(hits) == 3
    assert hits[0].chunk_id == "structure::guide.md::c0004"
    assert hits[0].rank == 1
    assert hits[0].component_ranks["stage1"] == 5
    assert hits[0].component_scores["stage1"] == 96.0


def test_hybrid_and_rerank_edge_cases() -> None:
    """Validate error guards, empty corpora, invalid RRF params, and zero candidates."""
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion({}, rrf_k=0)

    with pytest.raises(ValueError, match="weight"):
        reciprocal_rank_fusion({"bm25": []}, weights={"bm25": 0.0})

    with pytest.raises(ValueError, match="candidate_k"):
        RerankedRetriever(stage1=Bm25Retriever(), reranker=MockRerankerBackend(), candidate_k=0)

    hybrid = HybridRetriever(bm25=Bm25Retriever(), dense=DenseRetriever(backend=HashEmbedder()))
    with pytest.raises(RuntimeError, match="indexed"):
        hybrid.search("hello")

    hybrid.index([])
    assert hybrid.search("hello", top_k=5) == []

    reranked = RerankedRetriever(stage1=hybrid, reranker=MockRerankerBackend())
    reranked.index([])
    assert reranked.search("hello", top_k=5) == []


def test_cli_search_hybrid_and_rerank_offline_modes(tmp_path: Path) -> None:
    """Verify `chunkxray search --retriever hybrid|rerank` with hash/mock backends."""
    (tmp_path / "ops.md").write_text(
        "# Recovery\n\nSet max_retries=5 when ERR_503 occurs.\n",
        encoding="utf-8",
    )

    for mode in ("hybrid", "rerank"):
        res = runner.invoke(
            app,
            [
                "search",
                str(tmp_path),
                "ERR_503 max_retries",
                "--retriever",
                mode,
                "--model",
                "hash",
                "--reranker-model",
                "mock",
                "--no-cache",
                "--json",
            ],
        )
        assert res.exit_code == 0
        assert "\x1b[" not in res.stdout
        payload = json.loads(res.stdout)
        assert len(payload["hits"]) == 1
        hit = RetrievedHit.model_validate(payload["hits"][0])
        assert hit.rank == 1


@pytest.mark.slow
def test_fastembed_onnx_cross_encoder_reranker() -> None:
    """Real ONNX Cross-Encoder scores a direct answer strictly above superficial distractor."""
    backend = FastEmbedRerankerBackend(model_name=DEFAULT_RERANKER_MODEL)
    query = "What is the default port for PostgreSQL?"
    candidates = [
        "PostgreSQL supports JSONB indexing and B-tree scans on port configuration tables.",
        "By default, PostgreSQL listens for incoming client connections on TCP port 5432.",
    ]
    scores = backend.score_pairs(query, candidates)
    assert len(scores) == 2
    assert all(isinstance(s, float) for s in scores)
    assert scores[1] > scores[0]
