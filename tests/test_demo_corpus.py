"""Regression tests guaranteeing examples/demo_corpus stays valid and reproducible."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chunkxray.audit import audit_corpus
from chunkxray.chunkers import ChunkerConfig
from chunkxray.cli import app
from chunkxray.eval import (
    ExperimentConfig,
    ExperimentReport,
    load_eval_dataset,
    resolve_dataset_against_documents,
    run_experiment,
)
from chunkxray.ingest import load_documents

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DOCS = REPO_ROOT / "examples" / "demo_corpus" / "docs"
DEMO_EVAL = REPO_ROOT / "examples" / "demo_corpus" / "eval.yaml"


def test_demo_corpus_offline_audit_and_compare(tmp_path: Path) -> None:
    """Demo corpus loads with zero skipped docs/unresolved spans and lowers structural damage."""
    bundle = load_documents(DEMO_DOCS)
    assert bundle.skipped == []
    assert len(bundle.documents) == 3

    dataset = load_eval_dataset(DEMO_EVAL)
    resolved, warnings = resolve_dataset_against_documents(dataset, bundle.documents)
    assert warnings == []
    assert len(resolved) == len(dataset.queries) >= 12

    reports = audit_corpus(
        bundle.documents,
        strategies=["fixed", "recursive", "sentence", "structure"],
        config=ChunkerConfig(chunk_size=320, chunk_overlap=40),
    )
    by_strategy = {r.strategy: r for r in reports}
    assert by_strategy["structure"].damage_score < by_strategy["fixed"].damage_score

    json_out = tmp_path / "demo_report.json"
    html_out = tmp_path / "xray_report.html"
    cache_dir = tmp_path / "cache"

    res = runner.invoke(
        app,
        [
            "compare",
            str(DEMO_DOCS),
            str(DEMO_EVAL),
            "--strategies",
            "fixed,recursive,sentence,structure",
            "--retrievers",
            "bm25,dense,hybrid",
            "--chunk-size",
            "320",
            "--overlap",
            "40",
            "--top-k",
            "3",
            "--mock-embeddings",
            "--cache-dir",
            str(cache_dir),
            "--json-out",
            str(json_out),
            "--html-out",
            str(html_out),
        ],
        env={"COLUMNS": "160"},
    )
    assert res.exit_code == 0, res.output
    assert json_out.exists()
    assert html_out.exists()

    parsed = ExperimentReport.model_validate_json(json_out.read_text(encoding="utf-8"))
    assert len(parsed.cells) == 12
    html_text = html_out.read_text(encoding="utf-8")
    assert "ChunkXRay" in html_text
    assert "OrbitKV" in html_text


@pytest.mark.slow
def test_demo_corpus_real_onnx_compare(tmp_path: Path) -> None:
    """End-to-end demo corpus verification with real FastEmbed ONNX embeddings."""
    bundle = load_documents(DEMO_DOCS)
    dataset = load_eval_dataset(DEMO_EVAL)

    report = run_experiment(
        bundle.documents,
        dataset,
        ExperimentConfig(
            strategies=["fixed", "structure"],
            retrievers=["bm25", "dense", "hybrid"],
            chunk_size=320,
            chunk_overlap=40,
            top_k=3,
            use_mock_models=False,
            cache_dir=tmp_path / "onnx_cache",
        ),
    )
    assert len(report.cells) == 6
    by_pair = {(c.strategy, c.retriever): c for c in report.cells}
    fixed_bm25 = by_pair[("fixed", "bm25")]
    structure_hybrid = by_pair[("structure", "hybrid_rrf")]

    assert structure_hybrid.audit.damage_score < fixed_bm25.audit.damage_score
    assert structure_hybrid.metrics.mean_recall_at[1] >= fixed_bm25.metrics.mean_recall_at[1]
    assert structure_hybrid.metrics.mrr > fixed_bm25.metrics.mrr
    assert (
        structure_hybrid.metrics.mean_span_coverage_at_5
        >= fixed_bm25.metrics.mean_span_coverage_at_5
    )
