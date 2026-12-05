"""Golden hand-calculated math tests for ChunkXRay IR and chunk-coverage metrics."""

from __future__ import annotations

import math

import pytest

from chunkxray.eval import (
    ResolvedEvalQuery,
    ResolvedEvidence,
    best_span_coverage_at_k,
    compute_span_coverage,
    evaluate_retrieval,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from chunkxray.models import Chunk, RetrievedHit


def _ev(
    start_char: int,
    end_char: int,
    *,
    doc_id: str = "doc.md",
    relevance: int = 1,
) -> ResolvedEvidence:
    return ResolvedEvidence(
        doc_id=doc_id,
        start_char=start_char,
        end_char=end_char,
        relevance=relevance,
        text_preview="answer",
    )


def _hit(
    chunk_id: str,
    rank: int,
    start_char: int,
    end_char: int,
    *,
    doc_id: str = "doc.md",
) -> RetrievedHit:
    return RetrievedHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        rank=rank,
        score=1.0 / rank,
        retriever="bm25",
        start_char=start_char,
        end_char=end_char,
    )


def _chunk(index: int, start_char: int, end_char: int, *, doc_id: str = "doc.md") -> Chunk:
    width = end_char - start_char
    return Chunk(
        chunk_id=f"c{index}",
        doc_id=doc_id,
        strategy="test",
        chunk_index=index,
        start_char=start_char,
        end_char=end_char,
        text="x" * width,
        page_numbers=[1],
        char_count=width,
        word_count=1,
        est_tokens=max(1, round(width / 4)),
    )


def test_golden_hand_calculated_recall_mrr_and_ndcg() -> None:
    """Verify Recall@K, MRR, and NDCG@K against hand-computed textbook numbers."""
    ev = [_ev(100, 150)]
    q1 = ResolvedEvalQuery(query_id="q1", question="Q1", category="kw", evidence=ev)
    q2 = ResolvedEvalQuery(query_id="q2", question="Q2", category="kw", evidence=ev)
    q3 = ResolvedEvalQuery(query_id="q3", question="Q3", category="sem", evidence=ev)

    # q1: relevant at rank #1
    hits_q1 = [_hit("r1", 1, 100, 150), _hit("other1", 2, 0, 20)]
    # q2: relevant at rank #3
    hits_q2 = [_hit("o1", 1, 0, 20), _hit("o2", 2, 30, 50), _hit("r3", 3, 100, 150)]
    # q3: no relevant hit
    hits_q3 = [_hit("o1", 1, 0, 20), _hit("o2", 2, 30, 50)]

    assert recall_at_k(hits_q1, ev, 1) == pytest.approx(1.0)
    assert reciprocal_rank(hits_q1, ev) == pytest.approx(1.0)
    assert ndcg_at_k(hits_q1, ev, 3) == pytest.approx(1.0)

    assert recall_at_k(hits_q2, ev, 1) == pytest.approx(0.0)
    assert recall_at_k(hits_q2, ev, 3) == pytest.approx(1.0)
    assert reciprocal_rank(hits_q2, ev) == pytest.approx(1.0 / 3.0)
    # NDCG@3 = (1 / log2(4)) / (1 / log2(2)) = (1/2) / 1 = 0.5
    assert ndcg_at_k(hits_q2, ev, 3) == pytest.approx(0.5)

    assert recall_at_k(hits_q3, ev, 5) == pytest.approx(0.0)
    assert reciprocal_rank(hits_q3, ev) == pytest.approx(0.0)
    assert ndcg_at_k(hits_q3, ev, 5) == pytest.approx(0.0)

    chunks = [_chunk(0, 0, 50), _chunk(1, 100, 150)]
    agg, per_q = evaluate_retrieval(
        [q1, q2, q3],
        chunks,
        {"q1": hits_q1, "q2": hits_q2, "q3": hits_q3},
        ks=(1, 3, 5),
    )

    assert agg.query_count == 3
    assert agg.mrr == pytest.approx((1.0 + 1.0 / 3.0 + 0.0) / 3.0)
    assert agg.mean_recall_at[1] == pytest.approx(1.0 / 3.0)
    assert agg.mean_recall_at[3] == pytest.approx(2.0 / 3.0)
    assert agg.mean_ndcg_at[3] == pytest.approx((1.0 + 0.5 + 0.0) / 3.0)
    assert agg.answer_fragmentation_rate == pytest.approx(0.0)
    assert len(per_q) == 3
    assert "kw" in agg.by_category
    assert "sem" in agg.by_category


def test_graded_relevance_ndcg_exact_hand_calculation() -> None:
    """Two graded evidence items (rel=2, rel=1) in swapped rank order match exact DCG/IDCG."""
    ev_primary = _ev(200, 260, relevance=2)
    ev_support = _ev(400, 460, relevance=1)
    evidence = [ev_primary, ev_support]

    # Retrieved swapped: rel=1 at rank 1, rel=2 at rank 2
    hits = [
        _hit("support", 1, 400, 460),
        _hit("primary", 2, 200, 260),
    ]
    dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    expected_ndcg = dcg / idcg

    assert ndcg_at_k(hits, evidence, 2) == pytest.approx(expected_ndcg)


def test_anti_overlap_cheating_prevents_ndcg_above_one() -> None:
    """Two overlapping chunks hitting the same single evidence item cannot exceed NDCG=1.0."""
    ev = [_ev(100, 200, relevance=2)]
    overlapping_hits = [
        _hit("c0", 1, 90, 200),
        _hit("c1", 2, 100, 210),
    ]
    score = ndcg_at_k(overlapping_hits, ev, 5)
    assert score <= 1.0
    assert score == pytest.approx(1.0)


def test_answer_fragmentation_and_span_coverage_threshold() -> None:
    """A 100-char answer split 60/40 across two chunks flags fragmentation accurately."""
    ev = [_ev(100, 200)]
    q = ResolvedEvalQuery(query_id="q_frag", question="Split?", category="table", evidence=ev)

    # Chunk 0 covers [100, 160) -> 60% coverage; Chunk 1 covers [160, 200) -> 40% coverage
    chunks = [_chunk(0, 100, 160), _chunk(1, 160, 200)]
    hits = [_hit("c0", 1, 100, 160), _hit("c1", 2, 160, 200)]

    assert compute_span_coverage(100, 160, 100, 200) == pytest.approx(0.6)
    assert compute_span_coverage(160, 200, 100, 200) == pytest.approx(0.4)
    assert best_span_coverage_at_k(hits, ev, 5) == pytest.approx(0.6)

    assert recall_at_k(hits, ev, 1, min_coverage=0.5) == pytest.approx(1.0)
    assert recall_at_k(hits, ev, 1, min_coverage=0.8) == pytest.approx(0.0)

    agg, per_q = evaluate_retrieval([q], chunks, {"q_frag": hits}, ks=(1, 5), min_coverage=0.5)
    assert per_q[0].answer_fragmented_by_chunker is True
    assert per_q[0].best_possible_chunk_coverage == pytest.approx(0.6)
    assert per_q[0].best_span_coverage_at_5 == pytest.approx(0.6)
    assert agg.answer_fragmentation_rate == pytest.approx(1.0)
