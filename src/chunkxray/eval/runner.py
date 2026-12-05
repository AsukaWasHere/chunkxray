"""Full Chunker x Retriever matrix experiment runner and CI regression gate."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chunkxray.audit import audit_document_chunks, compute_damage_score
from chunkxray.chunkers import ChunkerConfig, get_chunker
from chunkxray.eval.dataset import (
    EvalDataset,
    ResolvedEvalQuery,
    resolve_dataset_against_documents,
)
from chunkxray.eval.diagnose import DiagnosisReport, diagnose_queries
from chunkxray.eval.metrics import AggregateEvalMetrics, QueryEvalResult, evaluate_retrieval
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import (
    BlockKind,
    Chunk,
    DamageEvent,
    DamageKind,
    Document,
    PageSpan,
    RetrievedHit,
    StrategyAuditReport,
    StructuralBlock,
)
from chunkxray.retrieval import (
    DEFAULT_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    Bm25Retriever,
    DenseRetriever,
    EmbeddingBackend,
    EmbeddingCache,
    FastEmbedBackend,
    FastEmbedRerankerBackend,
    HashEmbedder,
    HybridRetriever,
    MockRerankerBackend,
    RerankedRetriever,
    RerankerBackend,
)

_RETRIEVER_ALIASES: dict[str, str] = {
    "bm25": "bm25",
    "dense": "dense",
    "hybrid": "hybrid_rrf",
    "hybrid_rrf": "hybrid_rrf",
    "rerank": "hybrid_rerank",
    "hybrid_rerank": "hybrid_rerank",
}


def normalize_retriever_name(name: str) -> str:
    """Normalize user-facing retriever names (`hybrid` -> `hybrid_rrf`, etc.)."""
    key = name.strip().lower()
    canonical = _RETRIEVER_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown retriever '{name}'. Expected one of: bm25, dense, hybrid, rerank."
        )
    return canonical


class ExperimentConfig(BaseModel):
    """Configuration for a controlled Chunker x Retriever matrix benchmark."""

    model_config = ConfigDict(frozen=True)

    strategies: list[str] = Field(
        default_factory=lambda: ["fixed", "recursive", "sentence", "structure"],
        min_length=1,
    )
    retrievers: list[str] = Field(
        default_factory=lambda: ["bm25", "dense", "hybrid"],
        min_length=1,
    )
    chunk_size: int = Field(default=500, ge=50)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=5, ge=1)
    probe_k: int = Field(default=20, ge=1)
    min_coverage: float = Field(default=0.5, gt=0.0, le=1.0)
    min_healthy_chars: int = Field(default=80, ge=1)
    embedding_model: str = DEFAULT_FASTEMBED_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    use_mock_models: bool = False
    cache_dir: Path | None = DEFAULT_CACHE_DIR

    @field_validator("retrievers")
    @classmethod
    def _validate_retrievers(cls, values: list[str]) -> list[str]:
        normalized = [normalize_retriever_name(v) for v in values]
        return list(dict.fromkeys(normalized))

    @field_validator("strategies")
    @classmethod
    def _validate_strategies(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip().lower() for v in values if v.strip()]
        if not cleaned:
            raise ValueError("strategies must contain at least one strategy.")
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExperimentConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})."
            )
        return self


class CellTiming(BaseModel):
    """Measured runtime latency breakdown in milliseconds for one matrix cell."""

    model_config = ConfigDict(frozen=True)

    chunk_ms: float = Field(..., ge=0.0)
    index_ms: float = Field(..., ge=0.0)
    search_ms: float = Field(..., ge=0.0)
    mean_query_ms: float = Field(..., ge=0.0)


class MatrixCellResult(BaseModel):
    """Complete audit, IR evaluation, diagnosis, and timing for one (strategy, retriever)."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    retriever: str
    audit: StrategyAuditReport
    metrics: AggregateEvalMetrics
    query_results: list[QueryEvalResult]
    diagnosis: DiagnosisReport
    timing: CellTiming


class GateCheckResult(BaseModel):
    """Outcome of CI quality threshold verification."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    failures: list[str] = Field(default_factory=list)


class ExperimentReport(BaseModel):
    """Full Chunker x Retriever comparison report ready for terminal or JSON export."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    generated_at_utc: str
    dataset_name: str
    doc_count: int = Field(..., ge=0)
    query_count: int = Field(..., ge=0)
    resolution_warnings: list[str] = Field(default_factory=list)
    config: ExperimentConfig
    cache_hits: int = Field(..., ge=0)
    cache_misses: int = Field(..., ge=0)
    cells: list[MatrixCellResult] = Field(default_factory=list)
    best_cell_label: str
    gate: GateCheckResult | None = None
    methodology_notes: list[str] = Field(default_factory=list)


MAX_VIEWER_DOC_CHARS = 150_000


class XRayDocPreview(BaseModel):
    """Document payload prepared for the interactive HTML X-Ray chunk map."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    format: str
    text: str
    total_chars: int = Field(..., ge=0)
    truncated: bool = False
    pages: list[PageSpan] = Field(default_factory=list)
    blocks: list[StructuralBlock] = Field(default_factory=list)


class XRayChunkSlice(BaseModel):
    """Lightweight chunk metadata embedded into the interactive HTML X-Ray viewer."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    strategy: str
    chunk_index: int
    start_char: int
    end_char: int
    context_prefix: str = ""
    heading_path: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    char_count: int
    est_tokens: int
    split_table_with_header: bool = False
    preview: str = ""


class XRayDocumentContext(BaseModel):
    """Full document/chunk/damage context passed to the standalone HTML X-Ray renderer."""

    model_config = ConfigDict(frozen=True)

    documents: list[XRayDocPreview] = Field(default_factory=list)
    chunks_by_strategy: dict[str, dict[str, list[XRayChunkSlice]]] = Field(default_factory=dict)
    damage_by_strategy: dict[str, dict[str, list[DamageEvent]]] = Field(default_factory=dict)
    resolved_queries: list[ResolvedEvalQuery] = Field(default_factory=list)


def build_xray_context(
    documents: Sequence[Document],
    resolved_queries: Sequence[ResolvedEvalQuery],
    chunks_by_strategy: dict[str, list[Chunk]],
    damage_by_strategy: dict[str, list[DamageEvent]],
    *,
    max_doc_chars: int = MAX_VIEWER_DOC_CHARS,
) -> XRayDocumentContext:
    """Build a bounded XRayDocumentContext suitable for standalone HTML rendering."""
    doc_previews: list[XRayDocPreview] = []
    for doc in documents:
        is_truncated = doc.char_count > max_doc_chars
        visible_text = doc.text[:max_doc_chars] if is_truncated else doc.text
        visible_len = len(visible_text)
        visible_pages = [
            PageSpan(
                page_number=p.page_number,
                start_char=min(p.start_char, visible_len),
                end_char=min(p.end_char, visible_len),
            )
            for p in doc.pages
            if p.start_char <= visible_len
        ]
        raw_blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
        visible_blocks = [
            StructuralBlock(
                kind=b.kind,
                start_char=b.start_char,
                end_char=min(b.end_char, visible_len),
                level=b.level,
                page_number=b.page_number,
            )
            for b in raw_blocks
            if b.start_char < visible_len
        ]
        doc_previews.append(
            XRayDocPreview(
                doc_id=doc.doc_id,
                format=doc.format.value,
                text=visible_text,
                total_chars=doc.char_count,
                truncated=is_truncated,
                pages=visible_pages,
                blocks=visible_blocks,
            )
        )

    chunk_map: dict[str, dict[str, list[XRayChunkSlice]]] = {}
    for strategy, chunks in chunks_by_strategy.items():
        by_doc: dict[str, list[XRayChunkSlice]] = {doc.doc_id: [] for doc in documents}
        for c in chunks:
            preview = " ".join(c.text.split())
            if len(preview) > 160:
                preview = f"{preview[:157]}..."
            by_doc.setdefault(c.doc_id, []).append(
                XRayChunkSlice(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    strategy=c.strategy,
                    chunk_index=c.chunk_index,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    context_prefix=c.context_prefix,
                    heading_path=c.heading_path,
                    page_numbers=c.page_numbers,
                    char_count=c.char_count,
                    est_tokens=c.est_tokens,
                    split_table_with_header=c.split_table_with_header,
                    preview=preview,
                )
            )
        chunk_map[strategy] = by_doc

    damage_map: dict[str, dict[str, list[DamageEvent]]] = {}
    for strategy, events in damage_by_strategy.items():
        dmg_by_doc: dict[str, list[DamageEvent]] = {doc.doc_id: [] for doc in documents}
        for ev in events:
            dmg_by_doc.setdefault(ev.doc_id, []).append(ev)
        damage_map[strategy] = dmg_by_doc

    return XRayDocumentContext(
        documents=doc_previews,
        chunks_by_strategy=chunk_map,
        damage_by_strategy=damage_map,
        resolved_queries=list(resolved_queries),
    )


def _build_strategy_audit_report(
    strategy_name: str,
    documents: Sequence[Document],
    all_chunks: Sequence[Chunk],
    all_events: Sequence[DamageEvent],
    config: ChunkerConfig,
) -> StrategyAuditReport:
    """Aggregate StrategyAuditReport from pre-computed chunks and damage events."""
    total_tables = 0
    total_code_blocks = 0
    total_headings = 0
    for doc in documents:
        blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
        total_tables += sum(1 for b in blocks if b.kind is BlockKind.TABLE)
        total_code_blocks += sum(1 for b in blocks if b.kind is BlockKind.CODE_FENCE)
        total_headings += sum(1 for b in blocks if b.kind is BlockKind.HEADING)

    char_lengths = [c.char_count for c in all_chunks]
    total_chunks = len(all_chunks)
    avg_chars = round(sum(char_lengths) / total_chunks, 2) if total_chunks else 0.0
    min_chars = min(char_lengths) if char_lengths else 0
    max_chars = max(char_lengths) if char_lengths else 0
    median_chars = float(median(char_lengths)) if char_lengths else 0.0
    avg_est_tokens = (
        round(sum(c.est_tokens for c in all_chunks) / total_chunks, 2) if total_chunks else 0.0
    )

    broken_tables = sum(1 for e in all_events if e.kind is DamageKind.BROKEN_TABLE)
    split_code_blocks = sum(1 for e in all_events if e.kind is DamageKind.SPLIT_CODE_BLOCK)
    orphaned_headings = sum(1 for e in all_events if e.kind is DamageKind.ORPHANED_HEADING)
    mid_sentence_cuts = sum(1 for e in all_events if e.kind is DamageKind.MID_SENTENCE_CUT)
    tiny_chunks = sum(1 for e in all_events if e.kind is DamageKind.TINY_CHUNK)
    oversized_chunks = sum(1 for e in all_events if e.kind is DamageKind.OVERSIZED_CHUNK)

    score = compute_damage_score(
        broken_tables=broken_tables,
        split_code_blocks=split_code_blocks,
        orphaned_headings=orphaned_headings,
        mid_sentence_cuts=mid_sentence_cuts,
        tiny_chunks=tiny_chunks,
        oversized_chunks=oversized_chunks,
    )

    return StrategyAuditReport(
        strategy=strategy_name,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        total_docs=len(documents),
        total_chunks=total_chunks,
        avg_chars=avg_chars,
        min_chars=min_chars,
        max_chars=max_chars,
        median_chars=median_chars,
        avg_est_tokens=avg_est_tokens,
        broken_tables=broken_tables,
        total_tables=total_tables,
        split_code_blocks=split_code_blocks,
        total_code_blocks=total_code_blocks,
        orphaned_headings=orphaned_headings,
        total_headings=total_headings,
        mid_sentence_cuts=mid_sentence_cuts,
        tiny_chunks=tiny_chunks,
        oversized_chunks=oversized_chunks,
        damage_score=score,
        events=list(all_events),
    )


def run_experiment(
    documents: Sequence[Document],
    dataset: EvalDataset,
    config: ExperimentConfig,
    *,
    embedding_backend: EmbeddingBackend | None = None,
    reranker_backend: RerankerBackend | None = None,
) -> ExperimentReport:
    """Execute the full Chunker x Retriever matrix without redundant chunking or embedding."""
    report, _ = run_experiment_with_context(
        documents,
        dataset,
        config,
        embedding_backend=embedding_backend,
        reranker_backend=reranker_backend,
    )
    return report


def run_experiment_with_context(
    documents: Sequence[Document],
    dataset: EvalDataset,
    config: ExperimentConfig,
    *,
    embedding_backend: EmbeddingBackend | None = None,
    reranker_backend: RerankerBackend | None = None,
    max_viewer_doc_chars: int = MAX_VIEWER_DOC_CHARS,
) -> tuple[ExperimentReport, XRayDocumentContext]:
    """Execute the full matrix and also return XRayDocumentContext for HTML rendering."""
    chunker_config = ChunkerConfig(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    chunkers = [get_chunker(name, config=chunker_config) for name in config.strategies]

    resolved_queries, resolution_warnings = resolve_dataset_against_documents(dataset, documents)
    resolved_ids = {q.query_id for q in resolved_queries}
    unresolved_queries = [q for q in dataset.queries if q.query_id not in resolved_ids]
    questions = [q.question for q in resolved_queries]

    probe_k = max(config.probe_k, config.top_k)
    eval_ks = tuple(sorted({1, 3, 5, 10, config.top_k}))

    needs_dense = any(r in {"dense", "hybrid_rrf", "hybrid_rerank"} for r in config.retrievers)
    needs_rerank = "hybrid_rerank" in config.retrievers

    resolved_emb_backend: EmbeddingBackend | None = None
    if needs_dense:
        if embedding_backend is not None:
            resolved_emb_backend = embedding_backend
        elif config.use_mock_models:
            resolved_emb_backend = HashEmbedder()
        else:
            resolved_emb_backend = FastEmbedBackend(model_name=config.embedding_model)

    resolved_reranker: RerankerBackend | None = None
    if needs_rerank:
        if reranker_backend is not None:
            resolved_reranker = reranker_backend
        elif config.use_mock_models:
            resolved_reranker = MockRerankerBackend()
        else:
            resolved_reranker = FastEmbedRerankerBackend(model_name=config.reranker_model)

    cache: EmbeddingCache | None = (
        EmbeddingCache(config.cache_dir) if (needs_dense and config.cache_dir is not None) else None
    )

    cells: list[MatrixCellResult] = []
    chunks_by_strategy: dict[str, list[Chunk]] = {}
    damage_by_strategy: dict[str, list[DamageEvent]] = {}
    try:
        for chunker in chunkers:
            t_chunk0 = time.perf_counter()
            all_chunks: list[Chunk] = []
            all_damage: list[DamageEvent] = []
            for doc in documents:
                doc_chunks = chunker.chunk(doc)
                all_chunks.extend(doc_chunks)
                all_damage.extend(
                    audit_document_chunks(
                        doc,
                        doc_chunks,
                        chunker_config,
                        min_healthy_chars=config.min_healthy_chars,
                    )
                )
            chunk_ms = (time.perf_counter() - t_chunk0) * 1000.0
            chunks_by_strategy[chunker.name] = all_chunks
            damage_by_strategy[chunker.name] = all_damage
            audit_report = _build_strategy_audit_report(
                chunker.name, documents, all_chunks, all_damage, chunker_config
            )

            # Build BM25 once per strategy (used by bm25/hybrid/rerank & as diagnostic probe)
            bm25_ret = Bm25Retriever()
            bm25_ret.index(all_chunks)
            bm25_list = bm25_ret.batch_search(questions, top_k=probe_k) if questions else []
            bm25_hits_by_query: dict[str, list[RetrievedHit]] = {
                q.query_id: hits for q, hits in zip(resolved_queries, bm25_list, strict=True)
            }

            dense_ret: DenseRetriever | None = None
            dense_hits_by_query: dict[str, list[RetrievedHit]] | None = None
            if needs_dense and resolved_emb_backend is not None:
                dense_ret = DenseRetriever(backend=resolved_emb_backend, cache=cache)
                dense_ret.index(all_chunks)
                dense_list = dense_ret.batch_search(questions, top_k=probe_k) if questions else []
                dense_hits_by_query = {
                    q.query_id: hits for q, hits in zip(resolved_queries, dense_list, strict=True)
                }

            for ret_name in config.retrievers:
                if ret_name == "bm25":
                    probe_hits_by_query = bm25_hits_by_query
                    index_ms = bm25_ret.last_index_ms
                    search_ms = bm25_ret.last_search_ms
                elif ret_name == "dense":
                    assert dense_ret is not None and dense_hits_by_query is not None
                    probe_hits_by_query = dense_hits_by_query
                    index_ms = dense_ret.last_index_ms
                    search_ms = dense_ret.last_search_ms
                elif ret_name == "hybrid_rrf":
                    assert dense_ret is not None
                    hybrid_ret = HybridRetriever.from_indexed(
                        bm25=bm25_ret,
                        dense=dense_ret,
                        corpus_size=len(all_chunks),
                    )
                    hybrid_list = (
                        hybrid_ret.batch_search(questions, top_k=probe_k) if questions else []
                    )
                    probe_hits_by_query = {
                        q.query_id: hits
                        for q, hits in zip(resolved_queries, hybrid_list, strict=True)
                    }
                    index_ms = bm25_ret.last_index_ms + dense_ret.last_index_ms
                    search_ms = hybrid_ret.last_search_ms
                else:
                    assert dense_ret is not None and resolved_reranker is not None
                    hybrid_stage1 = HybridRetriever.from_indexed(
                        bm25=bm25_ret,
                        dense=dense_ret,
                        corpus_size=len(all_chunks),
                    )
                    rerank_ret = RerankedRetriever.from_indexed(
                        stage1=hybrid_stage1,
                        chunks=all_chunks,
                        reranker=resolved_reranker,
                        candidate_k=max(probe_k, 20),
                    )
                    rerank_list = (
                        rerank_ret.batch_search(questions, top_k=probe_k) if questions else []
                    )
                    probe_hits_by_query = {
                        q.query_id: hits
                        for q, hits in zip(resolved_queries, rerank_list, strict=True)
                    }
                    index_ms = bm25_ret.last_index_ms + dense_ret.last_index_ms
                    search_ms = rerank_ret.last_search_ms

                agg_metrics, query_results = evaluate_retrieval(
                    resolved_queries,
                    all_chunks,
                    probe_hits_by_query,
                    ks=eval_ks,
                    min_coverage=config.min_coverage,
                )
                diagnosis = diagnose_queries(
                    strategy=chunker.name,
                    retriever_name=ret_name,
                    top_k=config.top_k,
                    documents=documents,
                    chunks=all_chunks,
                    damage_events=all_damage,
                    resolved_queries=resolved_queries,
                    probe_hits_by_query=probe_hits_by_query,
                    bm25_hits_by_query=bm25_hits_by_query,
                    dense_hits_by_query=dense_hits_by_query,
                    unresolved_queries=unresolved_queries,
                    min_coverage=config.min_coverage,
                    probe_k=probe_k,
                )

                mean_q_ms = search_ms / float(len(resolved_queries)) if resolved_queries else 0.0
                cells.append(
                    MatrixCellResult(
                        strategy=chunker.name,
                        retriever=ret_name,
                        audit=audit_report,
                        metrics=agg_metrics,
                        query_results=query_results,
                        diagnosis=diagnosis,
                        timing=CellTiming(
                            chunk_ms=round(chunk_ms, 3),
                            index_ms=round(index_ms, 3),
                            search_ms=round(search_ms, 3),
                            mean_query_ms=round(mean_q_ms, 3),
                        ),
                    )
                )

        cache_hits = cache.hits if cache is not None else 0
        cache_misses = cache.misses if cache is not None else 0
    finally:
        if cache is not None:
            cache.close()

    cells.sort(
        key=lambda c: (
            -c.metrics.mrr,
            -c.metrics.mean_recall_at.get(config.top_k, 0.0),
            c.audit.damage_score,
            c.strategy,
            c.retriever,
        )
    )
    best_label = f"{cells[0].strategy} + {cells[0].retriever}" if cells else "none"

    emb_label = resolved_emb_backend.model_name if resolved_emb_backend is not None else "disabled"
    rerank_label = resolved_reranker.model_name if resolved_reranker is not None else "disabled"
    methodology_notes = [
        "Deterministic span-based retrieval evaluation anchored to normalized document offsets.",
        "Zero paid cloud APIs and zero LLM-as-a-judge calls.",
        f"Embedding backend: {emb_label}; Reranker backend: {rerank_label}.",
    ]

    report = ExperimentReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        dataset_name=dataset.name,
        doc_count=len(documents),
        query_count=len(dataset.queries),
        resolution_warnings=resolution_warnings,
        config=config,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cells=cells,
        best_cell_label=best_label,
        gate=None,
        methodology_notes=methodology_notes,
    )
    xray_context = build_xray_context(
        documents,
        resolved_queries,
        chunks_by_strategy,
        damage_by_strategy,
        max_doc_chars=max_viewer_doc_chars,
    )
    return report, xray_context


def evaluate_ci_gates(
    report: ExperimentReport,
    *,
    min_recall: float | None = None,
    min_mrr: float | None = None,
    max_damage: float | None = None,
    gate_target: str | None = None,
) -> GateCheckResult:
    """Evaluate optional CI quality thresholds against the best or targeted matrix cell."""
    if not report.cells:
        return GateCheckResult(passed=False, failures=["No matrix cells were evaluated."])

    target_cell: MatrixCellResult | None = None
    if gate_target is not None:
        parts = [p.strip() for p in gate_target.split("+") if p.strip()]
        if len(parts) != 2:
            return GateCheckResult(
                passed=False,
                failures=[
                    f"Invalid --gate-target '{gate_target}'. Expected '<strategy>+<retriever>'."
                ],
            )
        target_strat = parts[0].lower()
        try:
            target_ret = normalize_retriever_name(parts[1])
        except ValueError as exc:
            return GateCheckResult(passed=False, failures=[str(exc)])

        for cell in report.cells:
            if cell.strategy == target_strat and cell.retriever == target_ret:
                target_cell = cell
                break

        if target_cell is None:
            return GateCheckResult(
                passed=False,
                failures=[f"Gate target '{target_strat} + {target_ret}' not found in report."],
            )
    else:
        target_cell = report.cells[0]

    failures: list[str] = []
    top_k = report.config.top_k
    observed_recall = target_cell.metrics.mean_recall_at.get(top_k, 0.0)
    cell_label = f"{target_cell.strategy} + {target_cell.retriever}"

    if min_recall is not None and observed_recall < min_recall:
        failures.append(
            f"[{cell_label}] Recall@{top_k} {observed_recall:.4f} < min_recall {min_recall:.4f}"
        )
    if min_mrr is not None and target_cell.metrics.mrr < min_mrr:
        failures.append(f"[{cell_label}] MRR {target_cell.metrics.mrr:.4f} < min_mrr {min_mrr:.4f}")
    if max_damage is not None and target_cell.audit.damage_score > max_damage:
        failures.append(
            f"[{cell_label}] Damage score {target_cell.audit.damage_score:.1f} "
            f"> max_damage {max_damage:.1f}"
        )

    return GateCheckResult(passed=(len(failures) == 0), failures=failures)
