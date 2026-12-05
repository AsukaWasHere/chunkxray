"""Unit and integration tests for the Chunker x Retriever matrix runner and CI gates."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from chunkxray.eval import (
    EvalDataset,
    EvalQuery,
    ExpectedEvidence,
    ExperimentConfig,
    evaluate_ci_gates,
    run_experiment,
)
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import DocFormat, Document, PageSpan
from chunkxray.retrieval import DEFAULT_FASTEMBED_MODEL, FastEmbedBackend, HashEmbedder


def _make_corpus() -> tuple[list[Document], EvalDataset]:
    text = (
        "# Operations Playbook\n\n"
        "## Incident ERR_4092\n\n"
        "When ERR_4092 occurs, increase worker timeout_ms to 5000 before retrying.\n\n"
        "| Tier | SLA | Rate Limit |\n"
        "| --- | --- | --- |\n"
        "| Starter | 99.0% | 60 req/min |\n"
        "| Enterprise | 99.99% | 2000 req/min |\n\n"
        "## Recovery Hook\n\n"
        "```python\n"
        "# Retry helper preserving exponential backoff\n"
        "def retry_delay(attempt: int) -> float:\n"
        "    return min(30.0, 0.5 * (2 ** attempt))\n"
        "```\n\n"
        "## Database Tuning\n\n"
        "Add B-tree database indexes to reduce SQL query latency on large tables.\n"
    )
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages)
    doc = Document(
        doc_id="playbook.md",
        source_path="D:/synthetic/playbook.md",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=pages,
        blocks=blocks,
    )
    dataset = EvalDataset(
        name="synthetic-ops",
        queries=[
            EvalQuery(
                query_id="q_err",
                question="What timeout_ms fixes ERR_4092?",
                category="exact_keyword",
                evidence=[
                    ExpectedEvidence(
                        doc_id="playbook.md",
                        text=(
                            "When ERR_4092 occurs, increase worker timeout_ms "
                            "to 5000 before retrying."
                        ),
                    )
                ],
            ),
            EvalQuery(
                query_id="q_table",
                question="What is the Enterprise SLA and rate limit?",
                category="table_lookup",
                evidence=[
                    ExpectedEvidence(
                        doc_id="playbook.md",
                        text="| Enterprise | 99.99% | 2000 req/min |",
                    )
                ],
            ),
            EvalQuery(
                query_id="q_sql",
                question="How to make slow SQL reads faster?",
                category="semantic_paraphrase",
                evidence=[
                    ExpectedEvidence(
                        doc_id="playbook.md",
                        text=(
                            "Add B-tree database indexes to reduce SQL query "
                            "latency on large tables."
                        ),
                    )
                ],
            ),
        ],
    )
    return [doc], dataset


class _CountingHashBackend:
    """Spy embedding backend verifying chunks are embedded once per strategy."""

    def __init__(self) -> None:
        self._inner = HashEmbedder(model_name="counting-hash", dim=64)
        self.model_name = self._inner.model_name
        self.doc_embed_calls = 0

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        self.doc_embed_calls += 1
        return self._inner.embed_documents(texts)

    def embed_queries(self, queries: Sequence[str]) -> npt.NDArray[np.float32]:
        return self._inner.embed_queries(queries)


def test_run_experiment_full_matrix_reuses_indexes_and_evaluates_gates(tmp_path: Path) -> None:
    """4x4 matrix runs cleanly, embeds once per strategy, and checks CI gates."""
    docs, dataset = _make_corpus()

    # Without cache: dense, hybrid, and rerank reuse the same dense index -> 4 calls total
    uncached_spy = _CountingHashBackend()
    uncached_cfg = ExperimentConfig(
        strategies=["fixed", "recursive", "sentence", "structure"],
        retrievers=["bm25", "dense", "hybrid", "rerank"],
        chunk_size=180,
        chunk_overlap=20,
        top_k=3,
        use_mock_models=True,
        cache_dir=None,
    )
    uncached_report = run_experiment(docs, dataset, uncached_cfg, embedding_backend=uncached_spy)
    assert len(uncached_report.cells) == 16
    assert uncached_spy.doc_embed_calls == 4

    # With SQLite cache: cross-strategy duplicates hit cache, and repeat run has 0 misses
    cache_dir = tmp_path / "matrix_cache"
    spy_backend = _CountingHashBackend()
    config = uncached_cfg.model_copy(update={"cache_dir": cache_dir})
    report = run_experiment(docs, dataset, config, embedding_backend=spy_backend)

    assert len(report.cells) == 16
    assert 1 <= spy_backend.doc_embed_calls <= 4
    assert report.cache_misses > 0
    assert report.best_cell_label

    # Verify deterministic sorting order
    for idx in range(1, len(report.cells)):
        prev = report.cells[idx - 1]
        curr = report.cells[idx]
        prev_key = (
            -prev.metrics.mrr,
            -prev.metrics.mean_recall_at[3],
            prev.audit.damage_score,
            prev.strategy,
            prev.retriever,
        )
        curr_key = (
            -curr.metrics.mrr,
            -curr.metrics.mean_recall_at[3],
            curr.audit.damage_score,
            curr.strategy,
            curr.retriever,
        )
        assert prev_key <= curr_key

    # Repeat run hits SQLite cache 100% with 0 new embed_documents calls
    calls_after_first = spy_backend.doc_embed_calls
    report_repeat = run_experiment(docs, dataset, config, embedding_backend=spy_backend)
    assert spy_backend.doc_embed_calls == calls_after_first
    assert report_repeat.cache_hits > 0
    assert report_repeat.cache_misses == 0

    # CI gate pass vs fail checks
    pass_gate = evaluate_ci_gates(report, min_recall=0.3, min_mrr=0.2, max_damage=100.0)
    assert pass_gate.passed is True
    assert pass_gate.failures == []

    fail_gate = evaluate_ci_gates(report, min_recall=1.01, min_mrr=0.999)
    assert fail_gate.passed is False
    assert len(fail_gate.failures) >= 1

    # Verify cache SQLite handle closed cleanly on Windows
    (cache_dir / "embeddings.sqlite3").unlink()


def test_run_experiment_bm25_only_does_not_initialize_dense_cache(tmp_path: Path) -> None:
    """BM25-only experiment leaves cache_hits/misses at 0 without creating SQLite file."""
    docs, dataset = _make_corpus()
    cache_dir = tmp_path / "unused_cache"
    config = ExperimentConfig(
        strategies=["fixed", "structure"],
        retrievers=["bm25"],
        chunk_size=180,
        chunk_overlap=20,
        top_k=3,
        cache_dir=cache_dir,
    )
    report = run_experiment(docs, dataset, config)
    assert len(report.cells) == 2
    assert report.cache_hits == 0
    assert report.cache_misses == 0
    assert not (cache_dir / "embeddings.sqlite3").exists()


@pytest.mark.slow
def test_run_experiment_real_onnx_matrix(tmp_path: Path) -> None:
    """End-to-end real FastEmbed ONNX matrix across fixed/structure x bm25/dense/hybrid."""
    docs, dataset = _make_corpus()
    cache_dir = tmp_path / "onnx_matrix_cache"
    config = ExperimentConfig(
        strategies=["fixed", "structure"],
        retrievers=["bm25", "dense", "hybrid"],
        chunk_size=180,
        chunk_overlap=20,
        top_k=3,
        use_mock_models=False,
        cache_dir=cache_dir,
    )
    report = run_experiment(
        docs,
        dataset,
        config,
        embedding_backend=FastEmbedBackend(DEFAULT_FASTEMBED_MODEL),
    )
    assert len(report.cells) == 6
    structure_cells = [c for c in report.cells if c.strategy == "structure"]
    assert all(c.audit.damage_score == 0.0 for c in structure_cells)
    assert any(c.metrics.mrr >= 0.8 for c in structure_cells)
