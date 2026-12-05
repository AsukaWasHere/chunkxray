"""Fast and slow local scale benchmarks measuring latency, cache speedup, and memory."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import pymupdf
import pytest

from chunkxray.eval import (
    EvalDataset,
    EvalQuery,
    ExpectedEvidence,
    ExperimentConfig,
    run_experiment_with_context,
)
from chunkxray.ingest import load_documents
from chunkxray.report import render_xray_html


def _build_synthetic_corpus(root: Path, *, num_md: int, num_pdf: int, paras_per_doc: int) -> Path:
    docs_dir = root / "corpus"
    docs_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(num_md):
        sections: list[str] = [f"# Service Module {idx:02d}\n"]
        for sec in range(paras_per_doc):
            sections.append(
                f"## Subsection {idx:02d}.{sec:02d}\n\n"
                f"Module {idx:02d} handles fault code ERR_{4000 + idx * 10 + sec} with "
                "exponential backoff, connection pooling, and B-tree index tuning across "
                "distributed shards to keep p99 query latency predictable.\n"
            )
            if sec % 4 == 0:
                sections.append(
                    "| Parameter | Value | Scope |\n"
                    "| --- | --- | --- |\n"
                    f"| timeout_ms | {100 + sec * 10} | mod_{idx:02d} |\n"
                    f"| max_retries | {2 + (sec % 4)} | mod_{idx:02d} |\n"
                )
        (docs_dir / f"module_{idx:02d}.md").write_text("\n".join(sections), encoding="utf-8")

    for p_idx in range(num_pdf):
        pdf_path = docs_dir / f"manual_{p_idx:02d}.pdf"
        with pymupdf.open() as pdf:
            for page_num in range(1, 5):
                page = pdf.new_page()
                page.insert_text(
                    (72, 72),
                    f"PDF Manual {p_idx:02d} Page {page_num}",
                    fontsize=16,
                )
                body = (
                    f"Operational directive PDF_{p_idx:02d}_P{page_num}: verify checkpoint "
                    "integrity, WAL flush cadence, and deterministic offset recovery."
                )
                page.insert_text((72, 110), body, fontsize=11)
            pdf.save(pdf_path)

    return docs_dir


def test_scale_fast_ten_doc_corpus_under_three_seconds(tmp_path: Path) -> None:
    """Fast 10-doc (~50 KB) benchmark completes full 4x3 mock matrix in < 3.0s."""
    docs_dir = _build_synthetic_corpus(tmp_path, num_md=10, num_pdf=0, paras_per_doc=18)
    bundle = load_documents(docs_dir)
    assert len(bundle.documents) == 10

    dataset = EvalDataset(
        name="fast-scale-10",
        queries=[
            EvalQuery(
                query_id=f"q_{i}",
                question=f"How to handle ERR_{4000 + i * 10} in module {i:02d}?",
                category="exact_keyword",
                evidence=[
                    ExpectedEvidence(
                        doc_id=f"module_{i:02d}.md",
                        text=f"ERR_{4000 + i * 10}",
                    )
                ],
            )
            for i in range(5)
        ],
    )
    cfg = ExperimentConfig(
        strategies=["fixed", "recursive", "sentence", "structure"],
        retrievers=["bm25", "dense", "hybrid"],
        chunk_size=400,
        chunk_overlap=40,
        top_k=5,
        use_mock_models=True,
        cache_dir=tmp_path / "fast_cache",
    )

    t0 = time.perf_counter()
    report, ctx = run_experiment_with_context(bundle.documents, dataset, cfg)
    elapsed = time.perf_counter() - t0

    assert len(report.cells) == 12
    assert len(ctx.documents) == 10
    assert elapsed < 3.0


@pytest.mark.slow
def test_scale_benchmark_cold_vs_warm_onnx(tmp_path: Path) -> None:
    """Real ONNX ~500 KB scale benchmark measuring cold vs warm cache and peak memory."""
    docs_dir = _build_synthetic_corpus(tmp_path, num_md=18, num_pdf=2, paras_per_doc=105)
    cache_dir = tmp_path / "scale_onnx_cache"

    tracemalloc.start()
    try:
        t_ingest0 = time.perf_counter()
        bundle = load_documents(docs_dir)
        ingest_s = time.perf_counter() - t_ingest0

        total_chars = sum(d.char_count for d in bundle.documents)
        assert len(bundle.documents) == 20
        assert total_chars >= 400_000

        queries: list[EvalQuery] = [
            EvalQuery(
                query_id=f"q_md_{i}",
                question=f"What handles ERR_{4000 + i * 10 + (i % 5)} in module {i:02d}?",
                category="exact_keyword",
                evidence=[
                    ExpectedEvidence(
                        doc_id=f"module_{i:02d}.md",
                        text=f"ERR_{4000 + i * 10 + (i % 5)}",
                    )
                ],
            )
            for i in range(13)
        ]
        queries.extend(
            [
                EvalQuery(
                    query_id="q_pdf_0",
                    question="What does PDF_00_P2 verify?",
                    category="pdf",
                    evidence=[ExpectedEvidence(doc_id="manual_00.pdf", text="PDF_00_P2")],
                ),
                EvalQuery(
                    query_id="q_pdf_1",
                    question="What does PDF_01_P4 verify?",
                    category="pdf",
                    evidence=[ExpectedEvidence(doc_id="manual_01.pdf", text="PDF_01_P4")],
                ),
            ]
        )
        dataset = EvalDataset(name="scale-500kb", queries=queries)

        cfg = ExperimentConfig(
            strategies=["fixed", "recursive", "sentence", "structure"],
            retrievers=["bm25", "dense", "hybrid"],
            chunk_size=500,
            chunk_overlap=50,
            top_k=5,
            use_mock_models=False,
            cache_dir=cache_dir,
        )

        # Run 1: Cold SQLite Cache
        t_cold0 = time.perf_counter()
        cold_report, cold_ctx = run_experiment_with_context(bundle.documents, dataset, cfg)
        cold_s = time.perf_counter() - t_cold0

        t_html0 = time.perf_counter()
        html = render_xray_html(cold_report, cold_ctx)
        html_s = time.perf_counter() - t_html0

        # Run 2: Warm SQLite Cache
        t_warm0 = time.perf_counter()
        warm_report, _ = run_experiment_with_context(bundle.documents, dataset, cfg)
        warm_s = time.perf_counter() - t_warm0

        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mib = peak_bytes / (1024.0 * 1024.0)
    speedup = cold_s / warm_s if warm_s > 0 else 0.0

    print("\n=== ChunkXRay Scale Benchmark (Real ONNX BAAI/bge-small-en-v1.5) ===")
    print(f"Corpus: {len(bundle.documents)} docs, {total_chars:,} chars, {len(queries)} queries")
    print(f"Ingest time       : {ingest_s:.3f}s")
    print(
        f"Run 1 (Cold Cache): {cold_s:.3f}s "
        f"(hits={cold_report.cache_hits}, misses={cold_report.cache_misses})"
    )
    print(
        f"Run 2 (Warm Cache): {warm_s:.3f}s "
        f"(hits={warm_report.cache_hits}, misses={warm_report.cache_misses})"
    )
    print(f"Cache speedup     : {speedup:.2f}x")
    print(f"HTML X-Ray render : {html_s:.3f}s ({len(html):,} bytes)")
    print(f"tracemalloc peak  : {peak_mib:.2f} MiB (Python heap)")

    assert len(cold_report.cells) == 12
    assert cold_report.cache_misses > 0
    assert warm_report.cache_hits > 0
    assert warm_report.cache_misses == 0
    assert warm_s < cold_s
