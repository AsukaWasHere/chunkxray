"""Mathematically verified Information Retrieval (IR) and chunk-coverage metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from chunkxray.eval.dataset import ResolvedEvalQuery, ResolvedEvidence
from chunkxray.models import Chunk, RetrievedHit


class QueryEvalResult(BaseModel):
    """Per-query IR and chunking-integrity evaluation breakdown."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    question: str
    category: str
    first_relevant_rank: int | None = Field(default=None, ge=1)
    recall_at: dict[int, float] = Field(default_factory=dict)
    reciprocal_rank: float = Field(..., ge=0.0, le=1.0)
    ndcg_at: dict[int, float] = Field(default_factory=dict)
    best_span_coverage_at_5: float = Field(..., ge=0.0, le=1.0)
    answer_fragmented_by_chunker: bool
    best_possible_chunk_coverage: float = Field(..., ge=0.0, le=1.0)
    hits: list[RetrievedHit] = Field(default_factory=list)


class AggregateEvalMetrics(BaseModel):
    """Aggregate IR metrics across an evaluation query suite."""

    model_config = ConfigDict(frozen=True)

    query_count: int = Field(..., ge=0)
    mean_recall_at: dict[int, float] = Field(default_factory=dict)
    mrr: float = Field(..., ge=0.0, le=1.0)
    mean_ndcg_at: dict[int, float] = Field(default_factory=dict)
    mean_span_coverage_at_5: float = Field(..., ge=0.0, le=1.0)
    answer_fragmentation_rate: float = Field(..., ge=0.0, le=1.0)
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)


def compute_span_coverage(
    hit_start: int,
    hit_end: int,
    ev_start: int,
    ev_end: int,
) -> float:
    """Return fraction of [ev_start, ev_end) covered by [hit_start, hit_end) in [0.0, 1.0]."""
    ev_len = ev_end - ev_start
    if ev_len <= 0:
        return 0.0
    overlap = max(0, min(hit_end, ev_end) - max(hit_start, ev_start))
    return min(1.0, overlap / float(ev_len))


def _hit_matches_evidence(
    hit: RetrievedHit,
    ev: ResolvedEvidence,
    min_coverage: float,
) -> bool:
    if hit.doc_id != ev.doc_id:
        return False
    return compute_span_coverage(hit.start_char, hit.end_char, ev.start_char, ev.end_char) >= (
        min_coverage
    )


def recall_at_k(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    k: int,
    *,
    min_coverage: float = 0.5,
) -> float:
    """Fraction of distinct ground-truth evidence spans covered by hits[:k]."""
    if not evidence or k <= 0:
        return 0.0
    top_hits = hits[:k]
    matched = sum(
        1
        for ev in evidence
        if any(_hit_matches_evidence(hit, ev, min_coverage) for hit in top_hits)
    )
    return matched / float(len(evidence))


def reciprocal_rank(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    *,
    min_coverage: float = 0.5,
) -> float:
    """Return 1.0 / rank of the first relevant hit, or 0.0 if none is relevant."""
    if not evidence:
        return 0.0
    for idx, hit in enumerate(hits):
        if any(_hit_matches_evidence(hit, ev, min_coverage) for ev in evidence):
            return 1.0 / float(idx + 1)
    return 0.0


def ndcg_at_k(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    k: int,
    *,
    min_coverage: float = 0.5,
) -> float:
    """Compute NDCG@k with per-evidence deduplication so overlap cannot push score > 1.0."""
    if not evidence or k <= 0:
        return 0.0

    ideal_rels: list[int] = sorted((ev.relevance for ev in evidence), reverse=True)[:k]
    idcg: float = sum(
        float((2**rel) - 1) / math.log2(rank_idx + 2) for rank_idx, rel in enumerate(ideal_rels)
    )
    if idcg <= 0.0:
        return 0.0

    claimed_evidence: set[int] = set()
    dcg = 0.0
    for rank_idx, hit in enumerate(hits[:k]):
        unclaimed_matches = [
            ev_idx
            for ev_idx, ev in enumerate(evidence)
            if ev_idx not in claimed_evidence and _hit_matches_evidence(hit, ev, min_coverage)
        ]
        if not unclaimed_matches:
            continue
        best_ev_idx = max(unclaimed_matches, key=lambda idx: evidence[idx].relevance)
        claimed_evidence.add(best_ev_idx)
        rel = evidence[best_ev_idx].relevance
        dcg += float((2**rel) - 1) / math.log2(rank_idx + 2)

    return float(min(1.0, dcg / idcg))


def best_span_coverage_at_k(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    k: int,
) -> float:
    """Average best single-chunk coverage across *evidence* achieved within hits[:k]."""
    if not evidence or k <= 0:
        return 0.0
    top_hits = hits[:k]
    coverages: list[float] = []
    for ev in evidence:
        best_cov = max(
            (
                compute_span_coverage(hit.start_char, hit.end_char, ev.start_char, ev.end_char)
                for hit in top_hits
                if hit.doc_id == ev.doc_id
            ),
            default=0.0,
        )
        coverages.append(best_cov)
    return sum(coverages) / float(len(coverages))


def _first_relevant_rank(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    min_coverage: float,
) -> int | None:
    for idx, hit in enumerate(hits):
        if any(_hit_matches_evidence(hit, ev, min_coverage) for ev in evidence):
            return idx + 1
    return None


def evaluate_retrieval(
    queries: Sequence[ResolvedEvalQuery],
    chunks: Sequence[Chunk],
    hits_by_query: dict[str, list[RetrievedHit]],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    min_coverage: float = 0.5,
) -> tuple[AggregateEvalMetrics, list[QueryEvalResult]]:
    """Evaluate retrieval results and chunk-level answer fragmentation across *queries*."""
    if not (0.0 < min_coverage <= 1.0):
        raise ValueError(f"min_coverage must be in (0.0, 1.0], got {min_coverage}.")
    if not ks or any(k < 1 for k in ks):
        raise ValueError(f"ks must be non-empty positive integers, got {ks!r}.")

    chunks_by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_doc[chunk.doc_id].append(chunk)

    query_results: list[QueryEvalResult] = []
    for query in queries:
        hits = hits_by_query.get(query.query_id, [])
        recall_map = {
            k: recall_at_k(hits, query.evidence, k, min_coverage=min_coverage) for k in ks
        }
        ndcg_map = {k: ndcg_at_k(hits, query.evidence, k, min_coverage=min_coverage) for k in ks}
        rr = reciprocal_rank(hits, query.evidence, min_coverage=min_coverage)
        first_rank = _first_relevant_rank(hits, query.evidence, min_coverage)
        cov_at_5 = best_span_coverage_at_k(hits, query.evidence, 5)

        ev_best_chunk_covs: list[float] = []
        for ev in query.evidence:
            doc_chunks = chunks_by_doc.get(ev.doc_id, [])
            best_cov = max(
                (
                    compute_span_coverage(c.start_char, c.end_char, ev.start_char, ev.end_char)
                    for c in doc_chunks
                ),
                default=0.0,
            )
            ev_best_chunk_covs.append(best_cov)

        best_possible = (
            sum(ev_best_chunk_covs) / float(len(ev_best_chunk_covs)) if ev_best_chunk_covs else 0.0
        )
        fragmented = any(cov < 1.0 for cov in ev_best_chunk_covs)

        query_results.append(
            QueryEvalResult(
                query_id=query.query_id,
                question=query.question,
                category=query.category,
                first_relevant_rank=first_rank,
                recall_at=recall_map,
                reciprocal_rank=rr,
                ndcg_at=ndcg_map,
                best_span_coverage_at_5=cov_at_5,
                answer_fragmented_by_chunker=fragmented,
                best_possible_chunk_coverage=best_possible,
                hits=hits,
            )
        )

    if not query_results:
        return (
            AggregateEvalMetrics(
                query_count=0,
                mean_recall_at={k: 0.0 for k in ks},
                mrr=0.0,
                mean_ndcg_at={k: 0.0 for k in ks},
                mean_span_coverage_at_5=0.0,
                answer_fragmentation_rate=0.0,
                by_category={},
            ),
            [],
        )

    n = float(len(query_results))
    mean_recall = {k: sum(r.recall_at[k] for r in query_results) / n for k in ks}
    mean_ndcg = {k: sum(r.ndcg_at[k] for r in query_results) / n for k in ks}
    mrr = sum(r.reciprocal_rank for r in query_results) / n
    mean_cov_5 = sum(r.best_span_coverage_at_5 for r in query_results) / n
    frag_rate = sum(1 for r in query_results if r.answer_fragmented_by_chunker) / n

    grouped: dict[str, list[QueryEvalResult]] = defaultdict(list)
    for res in query_results:
        grouped[res.category].append(res)

    by_category: dict[str, dict[str, float]] = {}
    for cat in sorted(grouped):
        cat_items = grouped[cat]
        cn = float(len(cat_items))
        cat_metrics: dict[str, float] = {
            "query_count": cn,
            "mrr": sum(r.reciprocal_rank for r in cat_items) / cn,
            "span_coverage_at_5": sum(r.best_span_coverage_at_5 for r in cat_items) / cn,
            "fragmentation_rate": sum(1 for r in cat_items if r.answer_fragmented_by_chunker) / cn,
        }
        for k in ks:
            cat_metrics[f"recall_at_{k}"] = sum(r.recall_at[k] for r in cat_items) / cn
            cat_metrics[f"ndcg_at_{k}"] = sum(r.ndcg_at[k] for r in cat_items) / cn
        by_category[cat] = cat_metrics

    return (
        AggregateEvalMetrics(
            query_count=len(query_results),
            mean_recall_at=mean_recall,
            mrr=mrr,
            mean_ndcg_at=mean_ndcg,
            mean_span_coverage_at_5=mean_cov_5,
            answer_fragmentation_rate=frag_rate,
            by_category=by_category,
        ),
        query_results,
    )
