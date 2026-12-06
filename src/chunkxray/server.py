"""Local-only FastAPI backend powering ChunkXRay Live Lab and interactive search."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chunkxray import __version__
from chunkxray.audit import audit_document_chunks
from chunkxray.chunkers import ChunkerConfig, get_chunker
from chunkxray.eval.dataset import (
    EvalDataset,
    EvalQuery,
    ExpectedEvidence,
    load_eval_dataset,
)
from chunkxray.eval.diagnose import DiagnosisReport
from chunkxray.eval.metrics import AggregateEvalMetrics
from chunkxray.eval.runner import (
    CellTiming,
    ExperimentConfig,
    ExperimentReport,
    MatrixCellResult,
    _build_strategy_audit_report,
    build_xray_context,
    normalize_retriever_name,
    run_experiment_with_context,
)
from chunkxray.ingest.loader import load_documents
from chunkxray.models import Chunk, DamageEvent, Document
from chunkxray.report.json_out import build_web_bundle_payload
from chunkxray.retrieval import (
    DEFAULT_CACHE_DIR,
    DEFAULT_FASTEMBED_MODEL,
    BaseRetriever,
    Bm25Retriever,
    DenseRetriever,
    EmbeddingBackend,
    EmbeddingCache,
    FastEmbedBackend,
    FastEmbedRerankerBackend,
    HashEmbedder,
    HybridRetriever,
    RerankedRetriever,
    RerankerBackend,
)
from chunkxray.retrieval.rerank import MockRerankerBackend

MAX_FILES_PER_UPLOAD = 10
MAX_FILE_BYTES = 25 * 1024 * 1024
LOW_MEMORY_MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_LIVE_SESSIONS = 3
LOW_MEMORY_MAX_LIVE_SESSIONS = 1
ALLOWED_DOC_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
ALLOWED_EVAL_EXTENSIONS = {".yaml", ".yml", ".json"}
LOCAL_CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def get_allowed_cors_origins() -> list[str]:
    """Return allowed CORS origins from CHUNKXRAY_ALLOWED_ORIGINS plus local defaults."""
    origins: list[str] = list(LOCAL_CORS_ORIGINS)
    raw = os.environ.get("CHUNKXRAY_ALLOWED_ORIGINS", "")
    for item in raw.split(","):
        cleaned = item.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins


def is_low_memory_mode() -> bool:
    """Return True when CHUNKXRAY_LOW_MEMORY=1 restricts memory usage for small hosts."""
    return os.environ.get("CHUNKXRAY_LOW_MEMORY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass
class LiveSession:
    """In-memory indexed session bound to uploaded local documents."""

    session_id: str
    documents_by_id: dict[str, Document]
    chunks_by_id_by_strategy: dict[str, dict[str, Chunk]]
    damage_by_strategy_doc: dict[str, dict[str, list[DamageEvent]]]
    retrievers: dict[tuple[str, str], BaseRetriever]


class InlineDraftQuery(BaseModel):
    """Lightweight inline evaluation question submitted from the browser UI."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    expected_text: str = Field(..., min_length=1)
    category: str = Field(default="custom", min_length=1)


class PlaygroundSearchRequest(BaseModel):
    """Single-pane live search request."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    strategy: str = Field(..., min_length=1)
    retriever: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class PlaygroundTarget(BaseModel):
    """Strategy + retriever target for one side-by-side comparison column."""

    model_config = ConfigDict(extra="forbid")

    strategy: str = Field(..., min_length=1)
    retriever: str = Field(..., min_length=1)


class PlaygroundCompareRequest(BaseModel):
    """Side-by-side live retrieval comparison request."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    left: PlaygroundTarget
    right: PlaygroundTarget
    top_k: int = Field(default=5, ge=1, le=20)


class PlaygroundHit(BaseModel):
    """Enriched retrieval hit returned to the browser Search Playground."""

    rank: int
    score: float
    chunk_id: str
    doc_id: str
    start_char: int
    end_char: int
    page_numbers: list[int]
    heading_path: list[str]
    context_prefix: str
    text: str
    component_ranks: dict[str, int]
    component_scores: dict[str, float]
    overlapping_damage: list[DamageEvent]


class PlaygroundSearchResponse(BaseModel):
    """Response for one live playground retrieval call."""

    query: str
    strategy: str
    retriever: str
    latency_ms: float
    hits: list[PlaygroundHit]


class PlaygroundCompareResponse(BaseModel):
    """Response pairing left and right side-by-side retrieval results."""

    query: str
    left: PlaygroundSearchResponse
    right: PlaygroundSearchResponse


def _sanitize_filename(raw_name: str | None, allowed_extensions: set[str]) -> str:
    """Extract a traversal-free basename and enforce an allowlisted extension."""
    candidate = (raw_name or "").replace("\\", "/").strip()
    basename = candidate.split("/")[-1].strip()
    cleaned = "".join(
        ch for ch in basename if ord(ch) >= 32 and ch not in {":", "*", "?", "<", ">"}
    )
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=400, detail=f"Invalid uploaded filename: {raw_name!r}")

    suffix = Path(cleaned).suffix.lower()
    if suffix not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix or '<none>'}' for '{cleaned}'. "
            f"Allowed: {allowed_str}.",
        )
    return cleaned


def _dedupe_filename(name: str, seen: set[str]) -> str:
    if name not in seen:
        seen.add(name)
        return name
    stem = Path(name).stem
    suffix = Path(name).suffix
    idx = 2
    while f"{stem}_{idx}{suffix}" in seen:
        idx += 1
    unique = f"{stem}_{idx}{suffix}"
    seen.add(unique)
    return unique


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and a_end > b_start


def _build_session_retrievers(
    documents: list[Document],
    config: ExperimentConfig,
) -> tuple[
    dict[str, list[Chunk]],
    dict[str, list[DamageEvent]],
    dict[tuple[str, str], BaseRetriever],
    dict[str, float],
    dict[tuple[str, str], float],
    int,
    int,
]:
    """Chunk, audit, and index all requested (strategy, retriever) pairs once."""
    chunker_cfg = ChunkerConfig(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    chunkers = [get_chunker(s, config=chunker_cfg) for s in config.strategies]

    needs_dense = any(r in {"dense", "hybrid_rrf", "hybrid_rerank"} for r in config.retrievers)
    needs_rerank = "hybrid_rerank" in config.retrievers

    emb_backend: EmbeddingBackend | None = None
    if needs_dense:
        emb_backend = (
            HashEmbedder()
            if config.use_mock_models
            else FastEmbedBackend(model_name=config.embedding_model)
        )

    rerank_backend: RerankerBackend | None = None
    if needs_rerank:
        rerank_backend = (
            MockRerankerBackend()
            if config.use_mock_models
            else FastEmbedRerankerBackend(model_name=config.reranker_model)
        )

    cache: EmbeddingCache | None = (
        EmbeddingCache(config.cache_dir) if (needs_dense and config.cache_dir is not None) else None
    )

    chunks_by_strategy: dict[str, list[Chunk]] = {}
    damage_by_strategy: dict[str, list[DamageEvent]] = {}
    retrievers_map: dict[tuple[str, str], BaseRetriever] = {}
    chunk_timings_ms: dict[str, float] = {}
    index_timings_ms: dict[tuple[str, str], float] = {}

    try:
        for chunker in chunkers:
            t0 = time.perf_counter()
            all_chunks: list[Chunk] = []
            all_damage: list[DamageEvent] = []
            for doc in documents:
                doc_chunks = chunker.chunk(doc)
                all_chunks.extend(doc_chunks)
                all_damage.extend(
                    audit_document_chunks(
                        doc,
                        doc_chunks,
                        chunker_cfg,
                        min_healthy_chars=config.min_healthy_chars,
                    )
                )
            chunk_timings_ms[chunker.name] = round((time.perf_counter() - t0) * 1000.0, 3)
            chunks_by_strategy[chunker.name] = all_chunks
            damage_by_strategy[chunker.name] = all_damage

            bm25_ret: Bm25Retriever | None = None
            if any(r in {"bm25", "hybrid_rrf", "hybrid_rerank"} for r in config.retrievers):
                bm25_ret = Bm25Retriever()
                bm25_ret.index(all_chunks)
                if "bm25" in config.retrievers:
                    retrievers_map[(chunker.name, "bm25")] = bm25_ret
                    index_timings_ms[(chunker.name, "bm25")] = round(bm25_ret.last_index_ms, 3)

            dense_ret: DenseRetriever | None = None
            if needs_dense and emb_backend is not None:
                dense_ret = DenseRetriever(backend=emb_backend, cache=cache)
                dense_ret.index(all_chunks)
                if "dense" in config.retrievers:
                    retrievers_map[(chunker.name, "dense")] = dense_ret
                    index_timings_ms[(chunker.name, "dense")] = round(dense_ret.last_index_ms, 3)

            if "hybrid_rrf" in config.retrievers:
                assert bm25_ret is not None and dense_ret is not None
                hybrid_ret = HybridRetriever.from_indexed(
                    bm25=bm25_ret,
                    dense=dense_ret,
                    corpus_size=len(all_chunks),
                )
                retrievers_map[(chunker.name, "hybrid_rrf")] = hybrid_ret
                index_timings_ms[(chunker.name, "hybrid_rrf")] = round(
                    bm25_ret.last_index_ms + dense_ret.last_index_ms, 3
                )

            if "hybrid_rerank" in config.retrievers:
                assert bm25_ret is not None and dense_ret is not None and rerank_backend is not None
                hybrid_stage1 = HybridRetriever.from_indexed(
                    bm25=bm25_ret,
                    dense=dense_ret,
                    corpus_size=len(all_chunks),
                )
                rerank_ret = RerankedRetriever.from_indexed(
                    stage1=hybrid_stage1,
                    chunks=all_chunks,
                    reranker=rerank_backend,
                    candidate_k=max(config.probe_k, 20),
                )
                retrievers_map[(chunker.name, "hybrid_rerank")] = rerank_ret
                index_timings_ms[(chunker.name, "hybrid_rerank")] = round(
                    bm25_ret.last_index_ms + dense_ret.last_index_ms, 3
                )

        cache_hits = cache.hits if cache is not None else 0
        cache_misses = cache.misses if cache is not None else 0
    finally:
        if cache is not None:
            cache.close()

    return (
        chunks_by_strategy,
        damage_by_strategy,
        retrievers_map,
        chunk_timings_ms,
        index_timings_ms,
        cache_hits,
        cache_misses,
    )


def _run_playground_query(
    session: LiveSession,
    *,
    query: str,
    strategy: str,
    retriever_name: str,
    top_k: int,
) -> PlaygroundSearchResponse:
    clean_query = query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    try:
        norm_ret = normalize_retriever_name(retriever_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    retriever = session.retrievers.get((strategy, norm_ret))
    if retriever is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Target ({strategy}, {norm_ret}) was not analyzed in session {session.session_id}."
            ),
        )

    t0 = time.perf_counter()
    raw_hits = retriever.search(clean_query, top_k=top_k)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    chunk_lookup = session.chunks_by_id_by_strategy.get(strategy, {})
    damage_by_doc = session.damage_by_strategy_doc.get(strategy, {})

    enriched_hits: list[PlaygroundHit] = []
    for hit in raw_hits:
        chunk_obj = chunk_lookup.get(hit.chunk_id)
        doc_damages = damage_by_doc.get(hit.doc_id, [])
        overlapping = [
            ev
            for ev in doc_damages
            if (
                ev.cut_char > hit.start_char
                and ev.cut_char < hit.end_char
                or (
                    ev.block_start is not None
                    and ev.block_end is not None
                    and _spans_overlap(hit.start_char, hit.end_char, ev.block_start, ev.block_end)
                )
                or hit.chunk_id in ev.chunk_ids
            )
        ]
        fallback_text = ""
        if chunk_obj is not None:
            fallback_text = chunk_obj.text
        elif hit.doc_id in session.documents_by_id:
            fallback_text = session.documents_by_id[hit.doc_id].text[hit.start_char : hit.end_char]

        enriched_hits.append(
            PlaygroundHit(
                rank=hit.rank,
                score=hit.score,
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                start_char=hit.start_char,
                end_char=hit.end_char,
                page_numbers=list(chunk_obj.page_numbers) if chunk_obj else [],
                heading_path=list(chunk_obj.heading_path) if chunk_obj else [],
                context_prefix=chunk_obj.context_prefix if chunk_obj else "",
                text=fallback_text,
                component_ranks=dict(hit.component_ranks),
                component_scores=dict(hit.component_scores),
                overlapping_damage=overlapping,
            )
        )

    return PlaygroundSearchResponse(
        query=clean_query,
        strategy=strategy,
        retriever=norm_ret,
        latency_ms=latency_ms,
        hits=enriched_hits,
    )


def create_app(*, cache_dir: Path | None = DEFAULT_CACHE_DIR) -> FastAPI:
    """Create the FastAPI application for ChunkXRay Live Lab."""
    low_memory = is_low_memory_mode()
    max_file_bytes = LOW_MEMORY_MAX_FILE_BYTES if low_memory else MAX_FILE_BYTES
    max_file_mb = max_file_bytes // (1024 * 1024)
    max_live_sessions = LOW_MEMORY_MAX_LIVE_SESSIONS if low_memory else MAX_LIVE_SESSIONS

    app = FastAPI(
        title="ChunkXRay Local API",
        version=__version__,
        description="Local-first ingestion, structural audit, and retrieval X-Ray server.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    sessions: OrderedDict[str, LiveSession] = OrderedDict()
    sessions_lock = threading.Lock()

    def _get_session(session_id: str) -> LiveSession:
        with sessions_lock:
            session = sessions.get(session_id)
            if session is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Live session '{session_id}' not found or evicted. Re-run analysis.",
                )
            sessions.move_to_end(session_id)
            return session

    def _store_session(session: LiveSession) -> None:
        with sessions_lock:
            sessions[session.session_id] = session
            sessions.move_to_end(session.session_id)
            while len(sessions) > max_live_sessions:
                sessions.popitem(last=False)

    @app.get("/api/health")
    def health_check() -> dict[str, object]:
        with sessions_lock:
            active = len(sessions)
        return {
            "status": "ok",
            "version": __version__,
            "default_embedding_model": DEFAULT_FASTEMBED_MODEL,
            "active_sessions": active,
            "low_memory_mode": low_memory,
        }

    @app.post("/api/analyze")
    async def analyze_documents(
        files: Annotated[list[UploadFile], File(...)],
        eval_file: Annotated[UploadFile | None, File()] = None,
        inline_queries_json: Annotated[str | None, Form()] = None,
        strategies: Annotated[str, Form()] = "fixed,recursive,sentence,structure",
        retrievers: Annotated[str, Form()] = "bm25,dense,hybrid",
        chunk_size: Annotated[int, Form()] = 400,
        chunk_overlap: Annotated[int, Form()] = 50,
        top_k: Annotated[int, Form()] = 3,
        use_mock_models: Annotated[bool | None, Form()] = None,
    ) -> dict[str, object]:
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one document.")
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise HTTPException(
                status_code=400,
                detail=f"At most {MAX_FILES_PER_UPLOAD} files can be analyzed per run.",
            )

        resolved_use_mock = low_memory if use_mock_models is None else use_mock_models
        strategy_list = [s.strip() for s in strategies.split(",") if s.strip()]
        retriever_raw = [r.strip() for r in retrievers.split(",") if r.strip()]
        try:
            normalized_retrievers = [normalize_retriever_name(r) for r in retriever_raw]
            exp_config = ExperimentConfig(
                strategies=strategy_list,
                retrievers=normalized_retrievers,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                top_k=top_k,
                use_mock_models=resolved_use_mock,
                cache_dir=None if resolved_use_mock else cache_dir,
            )
            for s_name in exp_config.strategies:
                get_chunker(s_name)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid configuration: {exc}") from exc

        dataset: EvalDataset | None = None
        if inline_queries_json and inline_queries_json.strip():
            try:
                raw_drafts = json.loads(inline_queries_json)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid inline_queries_json: {exc}"
                ) from exc
            if not isinstance(raw_drafts, list):
                raise HTTPException(
                    status_code=400, detail="inline_queries_json must be a JSON array."
                )
            if raw_drafts:
                try:
                    drafts = [InlineDraftQuery.model_validate(item) for item in raw_drafts]
                    dataset = EvalDataset(
                        name="live-lab-inline",
                        queries=[
                            EvalQuery(
                                query_id=f"q_live_{idx + 1}",
                                question=d.question.strip(),
                                category=d.category.strip() or "custom",
                                evidence=[
                                    ExpectedEvidence(
                                        doc_id=d.doc_id.strip(),
                                        text=d.expected_text.strip(),
                                    )
                                ],
                            )
                            for idx, d in enumerate(drafts)
                        ],
                    )
                except ValidationError as exc:
                    raise HTTPException(
                        status_code=400, detail=f"Invalid inline query entry: {exc}"
                    ) from exc

        with tempfile.TemporaryDirectory(prefix="chunkxray_live_") as tmp_dir_str:
            tmp_root = Path(tmp_dir_str)
            docs_dir = tmp_root / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            seen_names: set[str] = set()

            for upload in files:
                clean_name = _sanitize_filename(upload.filename, ALLOWED_DOC_EXTENSIONS)
                unique_name = _dedupe_filename(clean_name, seen_names)
                data = await upload.read()
                await upload.close()
                if len(data) > max_file_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File '{clean_name}' exceeds the "
                            f"{max_file_mb} MB per-file upload limit."
                        ),
                    )
                (docs_dir / unique_name).write_bytes(data)

            if eval_file is not None and eval_file.filename:
                clean_eval = _sanitize_filename(eval_file.filename, ALLOWED_EVAL_EXTENSIONS)
                eval_bytes = await eval_file.read()
                await eval_file.close()
                if len(eval_bytes) > max_file_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Eval file '{clean_eval}' exceeds the "
                            f"{max_file_mb} MB upload limit."
                        ),
                    )
                eval_disk_path = tmp_root / clean_eval
                eval_disk_path.write_bytes(eval_bytes)
                try:
                    dataset = load_eval_dataset(eval_disk_path)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            ingest_bundle = load_documents(docs_dir, max_file_mb=max_file_mb)
            if not ingest_bundle.documents:
                reasons = (
                    "; ".join(f"{w.path}: {w.reason}" for w in ingest_bundle.skipped)
                    or "No readable text could be extracted."
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"Zero readable documents extracted ({reasons}).",
                )

            documents = list(ingest_bundle.documents)
            dataset_title = (
                dataset.name
                if dataset is not None
                else (
                    documents[0].doc_id
                    if len(documents) == 1
                    else f"live-upload ({len(documents)} docs)"
                )
            )

            # Build session chunks, damage, and indexed retrievers
            (
                chunks_by_strategy,
                damage_by_strategy,
                retrievers_map,
                chunk_timings_ms,
                index_timings_ms,
                cache_hits,
                cache_misses,
            ) = _build_session_retrievers(documents, exp_config)

            if dataset is not None:
                # Dataset name overrides with friendly title if eval file was uploaded
                report, xray_context = run_experiment_with_context(documents, dataset, exp_config)
            else:
                # Audit-only Mode (query_count == 0)
                chunker_cfg = ChunkerConfig(
                    chunk_size=exp_config.chunk_size,
                    chunk_overlap=exp_config.chunk_overlap,
                )
                audit_cells: list[MatrixCellResult] = []
                eval_ks = sorted({1, 3, 5, 10, exp_config.top_k})
                zero_recall = dict.fromkeys(eval_ks, 0.0)
                for s_name in exp_config.strategies:
                    audit_report = _build_strategy_audit_report(
                        s_name,
                        documents,
                        chunks_by_strategy[s_name],
                        damage_by_strategy[s_name],
                        chunker_cfg,
                    )
                    for r_name in exp_config.retrievers:
                        audit_cells.append(
                            MatrixCellResult(
                                strategy=s_name,
                                retriever=r_name,
                                audit=audit_report,
                                metrics=AggregateEvalMetrics(
                                    query_count=0,
                                    mean_recall_at=dict(zero_recall),
                                    mrr=0.0,
                                    mean_ndcg_at=dict(zero_recall),
                                    mean_span_coverage_at_5=0.0,
                                    answer_fragmentation_rate=0.0,
                                    by_category={},
                                ),
                                query_results=[],
                                diagnosis=DiagnosisReport(
                                    strategy=s_name,
                                    retriever=r_name,
                                    top_k=exp_config.top_k,
                                    passed_count=0,
                                    degraded_count=0,
                                    failed_count=0,
                                    cause_counts={},
                                    diagnoses=[],
                                ),
                                timing=CellTiming(
                                    chunk_ms=chunk_timings_ms.get(s_name, 0.0),
                                    index_ms=index_timings_ms.get((s_name, r_name), 0.0),
                                    search_ms=0.0,
                                    mean_query_ms=0.0,
                                ),
                            )
                        )
                audit_cells.sort(key=lambda c: (c.audit.damage_score, c.strategy, c.retriever))
                best_lbl = (
                    f"{audit_cells[0].strategy} + {audit_cells[0].retriever}"
                    if audit_cells
                    else "none"
                )
                emb_note = (
                    "HashEmbedder (mock)"
                    if exp_config.use_mock_models
                    else exp_config.embedding_model
                )
                report = ExperimentReport(
                    generated_at_utc=datetime.now(UTC).isoformat(),
                    dataset_name=dataset_title,
                    doc_count=len(documents),
                    query_count=0,
                    resolution_warnings=[],
                    config=exp_config,
                    cache_hits=cache_hits,
                    cache_misses=cache_misses,
                    cells=audit_cells,
                    best_cell_label=best_lbl,
                    gate=None,
                    methodology_notes=[
                        (
                            "Audit-only live session: structural integrity audited and live "
                            "search indexes built cleanly with zero evaluation queries."
                        ),
                        f"Embedding backend: {emb_note}.",
                    ],
                )
                xray_context = build_xray_context(
                    documents,
                    [],
                    chunks_by_strategy,
                    damage_by_strategy,
                )

            session_id = str(uuid.uuid4())
            damage_by_strat_doc: dict[str, dict[str, list[DamageEvent]]] = {}
            for s_name, ev_list in damage_by_strategy.items():
                doc_map: dict[str, list[DamageEvent]] = {d.doc_id: [] for d in documents}
                for ev in ev_list:
                    doc_map.setdefault(ev.doc_id, []).append(ev)
                damage_by_strat_doc[s_name] = doc_map

            session = LiveSession(
                session_id=session_id,
                documents_by_id={d.doc_id: d for d in documents},
                chunks_by_id_by_strategy={
                    s_name: {c.chunk_id: c for c in ch_list}
                    for s_name, ch_list in chunks_by_strategy.items()
                },
                damage_by_strategy_doc=damage_by_strat_doc,
                retrievers=retrievers_map,
            )
            _store_session(session)

            bundle_payload = build_web_bundle_payload(report, xray_context)
            return {
                "session_id": session_id,
                "bundle": bundle_payload,
                "ingest_warnings": [w.model_dump(mode="json") for w in ingest_bundle.skipped],
            }

    @app.post("/api/playground/search", response_model=PlaygroundSearchResponse)
    def playground_search(req: PlaygroundSearchRequest) -> PlaygroundSearchResponse:
        session = _get_session(req.session_id)
        return _run_playground_query(
            session,
            query=req.query,
            strategy=req.strategy,
            retriever_name=req.retriever,
            top_k=req.top_k,
        )

    @app.post("/api/playground/compare", response_model=PlaygroundCompareResponse)
    def playground_compare(req: PlaygroundCompareRequest) -> PlaygroundCompareResponse:
        session = _get_session(req.session_id)
        left_res = _run_playground_query(
            session,
            query=req.query,
            strategy=req.left.strategy,
            retriever_name=req.left.retriever,
            top_k=req.top_k,
        )
        right_res = _run_playground_query(
            session,
            query=req.query,
            strategy=req.right.strategy,
            retriever_name=req.right.retriever,
            top_k=req.top_k,
        )
        return PlaygroundCompareResponse(query=req.query.strip(), left=left_res, right=right_res)

    return app
