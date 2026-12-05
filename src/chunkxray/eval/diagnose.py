"""Automated evidence-driven Root-Cause Failure Diagnoser for ChunkXRay."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chunkxray.eval.dataset import EvalQuery, ResolvedEvalQuery, ResolvedEvidence
from chunkxray.eval.metrics import compute_span_coverage
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import (
    BlockKind,
    Chunk,
    DamageEvent,
    DamageKind,
    Document,
    RetrievedHit,
)
from chunkxray.retrieval.bm25 import tokenize_lexical


class RootCauseCode(StrEnum):
    """Deterministic diagnostic classifications for query outcomes."""

    HEALTHY = "healthy"
    BROKEN_TABLE_OR_CODE = "broken_table_or_code"
    ANSWER_SPLIT_ACROSS_CHUNKS = "answer_split_across_chunks"
    MISSING_HEADING_CONTEXT = "missing_heading_context"
    LEXICAL_KEYWORD_MISS = "lexical_keyword_miss"
    SEMANTIC_VOCABULARY_GAP = "semantic_vocabulary_gap"
    RANKED_JUST_BELOW_TOP_K = "ranked_just_below_top_k"
    RETRIEVAL_MISS_OTHER = "retrieval_miss_other"
    UNRESOLVED_EVIDENCE = "unresolved_evidence"


class QueryDiagnosis(BaseModel):
    """Evidence-backed diagnostic verdict for a single evaluation query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    question: str
    category: str
    status: Literal["pass", "degraded", "fail"]
    primary_cause: RootCauseCode
    secondary_causes: list[RootCauseCode] = Field(default_factory=list)
    observed_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    dense_rank: int | None = Field(default=None, ge=1)
    best_chunk_coverage: float = Field(..., ge=0.0, le=1.0)
    overlapping_damage: list[DamageEvent] = Field(default_factory=list)
    evidence_summary: str
    recommendation: str


class DiagnosisReport(BaseModel):
    """Aggregate root-cause breakdown across an evaluated query suite."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    retriever: str
    top_k: int = Field(..., ge=1)
    passed_count: int = Field(..., ge=0)
    degraded_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    cause_counts: dict[str, int] = Field(default_factory=dict)
    diagnoses: list[QueryDiagnosis] = Field(default_factory=list)


def _find_relevant_rank(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    min_coverage: float,
    limit: int,
) -> int | None:
    """Return 1-based rank of the first hit in hits[:limit] covering any evidence span."""
    for idx, hit in enumerate(hits[:limit]):
        for ev in evidence:
            if hit.doc_id == ev.doc_id:
                cov = compute_span_coverage(
                    hit.start_char, hit.end_char, ev.start_char, ev.end_char
                )
                if cov >= min_coverage:
                    return idx + 1
    return None


def _channel_rank_from_hits(
    hits: Sequence[RetrievedHit],
    evidence: Sequence[ResolvedEvidence],
    channel: str,
    min_coverage: float,
    limit: int,
) -> int | None:
    """Extract earliest recorded component_ranks[channel] across matching probe hits."""
    best: int | None = None
    for hit in hits[:limit]:
        if channel not in hit.component_ranks:
            continue
        for ev in evidence:
            if hit.doc_id == ev.doc_id:
                cov = compute_span_coverage(
                    hit.start_char, hit.end_char, ev.start_char, ev.end_char
                )
                if cov >= min_coverage:
                    cand_rank = hit.component_ranks[channel]
                    if best is None or cand_rank < best:
                        best = cand_rank
    return best


def _damage_overlaps_evidence(
    event: DamageEvent,
    evidence: Sequence[ResolvedEvidence],
) -> bool:
    """Return True if *event*'s block span or cut offset intersects any ground-truth span."""
    for ev in evidence:
        if event.doc_id != ev.doc_id:
            continue
        if (
            event.block_start is not None
            and event.block_end is not None
            and max(ev.start_char, event.block_start) < min(ev.end_char, event.block_end)
        ):
            return True
        if ev.start_char <= event.cut_char < ev.end_char:
            return True
    return False


def _parent_headings_at_offset(doc: Document, offset: int) -> list[str]:
    """Return active heading titles governing *offset* inside *doc*."""
    blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
    stack: list[tuple[int, str]] = []
    for block in blocks:
        if block.start_char > offset:
            break
        if block.kind is BlockKind.HEADING:
            level = block.level if block.level is not None else 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            raw = doc.text[block.start_char : block.end_char].strip()
            title = raw.lstrip("#").strip().rstrip("#").strip()
            stack.append((level, title))
    return [title for _, title in stack]


def _has_missing_heading_context(
    query: ResolvedEvalQuery,
    docs_by_id: Mapping[str, Document],
    chunks_by_doc: Mapping[str, Sequence[Chunk]],
) -> bool:
    """Return True if a query relies on parent heading terms absent from the answer chunk."""
    query_tokens = set(tokenize_lexical(query.question, use_stopwords=True))
    if not query_tokens:
        return False

    for ev in query.evidence:
        doc = docs_by_id.get(ev.doc_id)
        if doc is None:
            continue
        parent_headings = _parent_headings_at_offset(doc, ev.start_char)
        if not parent_headings:
            continue

        heading_tokens = set(tokenize_lexical(" ".join(parent_headings), use_stopwords=True))
        shared_query_heading = query_tokens & heading_tokens
        if not shared_query_heading:
            continue

        doc_chunks = chunks_by_doc.get(ev.doc_id, ())
        best_chunk: Chunk | None = None
        best_cov = 0.0
        for chunk in doc_chunks:
            cov = compute_span_coverage(
                chunk.start_char, chunk.end_char, ev.start_char, ev.end_char
            )
            if cov > best_cov:
                best_cov = cov
                best_chunk = chunk

        if best_chunk is None or best_cov <= 0.0:
            continue

        chunk_tokens = set(tokenize_lexical(best_chunk.retrieval_text, use_stopwords=True))
        if not shared_query_heading.issubset(chunk_tokens):
            return True

    return False


def _recommendation_for_cause(
    cause: RootCauseCode,
    *,
    top_k: int,
    observed_rank: int | None,
) -> str:
    """Return a concrete, actionable engineering fix for *cause*."""
    if cause is RootCauseCode.HEALTHY:
        return "No action needed; answer chunk is intact and within top-K."
    if cause is RootCauseCode.BROKEN_TABLE_OR_CODE:
        return (
            "Switch to 'structure' chunking (or increase max_atomic_chars) "
            "to keep tables and code fences intact."
        )
    if cause is RootCauseCode.ANSWER_SPLIT_ACROSS_CHUNKS:
        return (
            "Increase chunk_size or switch to 'structure'/'sentence' chunking "
            "to avoid splitting the answer span."
        )
    if cause is RootCauseCode.MISSING_HEADING_CONTEXT:
        return (
            "Switch to 'structure' chunking with include_heading_context=True "
            "so section breadcrumbs stay attached in retrieval_text."
        )
    if cause is RootCauseCode.LEXICAL_KEYWORD_MISS:
        return (
            "Enable 'hybrid_rrf' retrieval so BM25 exact-identifier matching "
            "rescues tokens missed by dense embeddings."
        )
    if cause is RootCauseCode.SEMANTIC_VOCABULARY_GAP:
        return (
            "Enable 'hybrid_rrf' or 'dense' retrieval so ONNX semantic embeddings "
            "capture paraphrased meaning."
        )
    if cause is RootCauseCode.RANKED_JUST_BELOW_TOP_K:
        rank_hint = f" (currently rank #{observed_rank})" if observed_rank is not None else ""
        return (
            f"Increase top_k above {top_k}{rank_hint} or enable Stage-2 "
            "Cross-Encoder reranking ('hybrid_rerank') with candidate_k=20."
        )
    if cause is RootCauseCode.UNRESOLVED_EVIDENCE:
        return "Verify eval dataset doc_id paths and answer snippets match ingested documents."
    return (
        "Inspect query vocabulary and chunk boundaries, or enable 'hybrid_rerank' "
        "with structure-aware chunks."
    )


def diagnose_queries(
    *,
    strategy: str,
    retriever_name: str,
    top_k: int,
    documents: Sequence[Document],
    chunks: Sequence[Chunk],
    damage_events: Sequence[DamageEvent],
    resolved_queries: Sequence[ResolvedEvalQuery],
    probe_hits_by_query: Mapping[str, Sequence[RetrievedHit]],
    bm25_hits_by_query: Mapping[str, Sequence[RetrievedHit]] | None = None,
    dense_hits_by_query: Mapping[str, Sequence[RetrievedHit]] | None = None,
    unresolved_queries: Sequence[EvalQuery] = (),
    min_coverage: float = 0.5,
    probe_k: int = 20,
) -> DiagnosisReport:
    """Classify every evaluated query using verifiable chunk, damage, and rank evidence."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if probe_k < top_k:
        probe_k = top_k

    docs_by_id = {doc.doc_id: doc for doc in documents}
    chunks_by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_doc[chunk.doc_id].append(chunk)

    diagnoses: list[QueryDiagnosis] = []

    for uq in unresolved_queries:
        diagnoses.append(
            QueryDiagnosis(
                query_id=uq.query_id,
                question=uq.question,
                category=uq.category,
                status="fail",
                primary_cause=RootCauseCode.UNRESOLVED_EVIDENCE,
                secondary_causes=[],
                observed_rank=None,
                bm25_rank=None,
                dense_rank=None,
                best_chunk_coverage=0.0,
                overlapping_damage=[],
                evidence_summary=(
                    f"Ground-truth evidence for '{uq.query_id}' could not be resolved "
                    "against the ingested documents."
                ),
                recommendation=_recommendation_for_cause(
                    RootCauseCode.UNRESOLVED_EVIDENCE, top_k=top_k, observed_rank=None
                ),
            )
        )

    for query in resolved_queries:
        probe_hits = probe_hits_by_query.get(query.query_id, ())
        observed_rank = _find_relevant_rank(probe_hits, query.evidence, min_coverage, probe_k)

        if bm25_hits_by_query is not None:
            bm25_rank = _find_relevant_rank(
                bm25_hits_by_query.get(query.query_id, ()),
                query.evidence,
                min_coverage,
                probe_k,
            )
        elif retriever_name == "bm25":
            bm25_rank = observed_rank
        else:
            bm25_rank = _channel_rank_from_hits(
                probe_hits, query.evidence, "bm25", min_coverage, probe_k
            )

        if dense_hits_by_query is not None:
            dense_rank = _find_relevant_rank(
                dense_hits_by_query.get(query.query_id, ()),
                query.evidence,
                min_coverage,
                probe_k,
            )
        elif retriever_name == "dense":
            dense_rank = observed_rank
        else:
            dense_rank = _channel_rank_from_hits(
                probe_hits, query.evidence, "dense", min_coverage, probe_k
            )

        ev_covs: list[float] = []
        best_chunk_ids: list[str] = []
        for ev in query.evidence:
            doc_chunks = chunks_by_doc.get(ev.doc_id, ())
            best_cov = 0.0
            best_cid: str | None = None
            for chunk in doc_chunks:
                cov = compute_span_coverage(
                    chunk.start_char, chunk.end_char, ev.start_char, ev.end_char
                )
                if cov > best_cov:
                    best_cov = cov
                    best_cid = chunk.chunk_id
            ev_covs.append(best_cov)
            if best_cid is not None:
                best_chunk_ids.append(best_cid)

        best_chunk_coverage = sum(ev_covs) / float(len(ev_covs)) if ev_covs else 0.0
        overlapping_damage = [
            ev_dmg for ev_dmg in damage_events if _damage_overlaps_evidence(ev_dmg, query.evidence)
        ]

        has_broken_table_or_code = any(
            d.kind in (DamageKind.BROKEN_TABLE, DamageKind.SPLIT_CODE_BLOCK)
            for d in overlapping_damage
        )
        is_split_answer = best_chunk_coverage < 0.95
        missing_heading = _has_missing_heading_context(query, docs_by_id, chunks_by_doc)
        retrieved_in_top_k = observed_rank is not None and observed_rank <= top_k

        causes: list[RootCauseCode] = []
        if has_broken_table_or_code:
            causes.append(RootCauseCode.BROKEN_TABLE_OR_CODE)
        if is_split_answer:
            causes.append(RootCauseCode.ANSWER_SPLIT_ACROSS_CHUNKS)
        if missing_heading:
            causes.append(RootCauseCode.MISSING_HEADING_CONTEXT)

        if retrieved_in_top_k and not has_broken_table_or_code and not is_split_answer:
            status: Literal["pass", "degraded", "fail"] = "pass"
            primary_cause = RootCauseCode.HEALTHY
            secondary_causes: list[RootCauseCode] = []
        elif retrieved_in_top_k:
            status = "degraded"
            primary_cause = causes[0]
            secondary_causes = causes[1:]
        else:
            status = "fail"
            if retriever_name != "bm25" and bm25_rank is not None and bm25_rank <= top_k:
                causes.append(RootCauseCode.LEXICAL_KEYWORD_MISS)
            if retriever_name != "dense" and dense_rank is not None and dense_rank <= top_k:
                causes.append(RootCauseCode.SEMANTIC_VOCABULARY_GAP)
            if observed_rank is not None and top_k < observed_rank <= probe_k:
                causes.append(RootCauseCode.RANKED_JUST_BELOW_TOP_K)
            if not causes:
                causes.append(RootCauseCode.RETRIEVAL_MISS_OTHER)
            primary_cause = causes[0]
            secondary_causes = causes[1:]

        chunk_label = ", ".join(best_chunk_ids) if best_chunk_ids else "none"
        rank_label = f"#{observed_rank}" if observed_rank is not None else f">{probe_k}/unranked"
        bm25_label = f"#{bm25_rank}" if bm25_rank is not None else "miss"
        dense_label = f"#{dense_rank}" if dense_rank is not None else "miss"
        dmg_label = (
            "; ".join(d.explanation for d in overlapping_damage[:2])
            if overlapping_damage
            else "none"
        )
        evidence_summary = (
            f"Best chunk(s) [{chunk_label}] cover {best_chunk_coverage:.0%} of ground truth; "
            f"{retriever_name} rank={rank_label} (top_k={top_k}), "
            f"bm25={bm25_label}, dense={dense_label}; overlapping_damage=[{dmg_label}]."
        )

        diagnoses.append(
            QueryDiagnosis(
                query_id=query.query_id,
                question=query.question,
                category=query.category,
                status=status,
                primary_cause=primary_cause,
                secondary_causes=secondary_causes,
                observed_rank=observed_rank,
                bm25_rank=bm25_rank,
                dense_rank=dense_rank,
                best_chunk_coverage=best_chunk_coverage,
                overlapping_damage=overlapping_damage,
                evidence_summary=evidence_summary,
                recommendation=_recommendation_for_cause(
                    primary_cause, top_k=top_k, observed_rank=observed_rank
                ),
            )
        )

    cause_counter: dict[str, int] = defaultdict(int)
    for diag in diagnoses:
        cause_counter[diag.primary_cause.value] += 1

    sorted_causes = dict(sorted(cause_counter.items(), key=lambda item: (-item[1], item[0])))

    return DiagnosisReport(
        strategy=strategy,
        retriever=retriever_name,
        top_k=top_k,
        passed_count=sum(1 for d in diagnoses if d.status == "pass"),
        degraded_count=sum(1 for d in diagnoses if d.status == "degraded"),
        failed_count=sum(1 for d in diagnoses if d.status == "fail"),
        cause_counts=sorted_causes,
        diagnoses=diagnoses,
    )
