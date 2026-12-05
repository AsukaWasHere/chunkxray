"""CLI integration tests for the `chunkxray diagnose` command."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.eval import DiagnosisReport

runner = CliRunner()


def test_cli_diagnose_rich_and_json(tmp_path: Path) -> None:
    """Verify `chunkxray diagnose` outputs Rich diagnostic panels and valid JSON."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "# Incident Guide\n\n"
        "When ERR_4092 occurs, increase worker timeout.\n\n"
        "| Tier | SLA | Limit |\n"
        "| --- | --- | --- |\n"
        "| Pro | 99.9% | 100 req/s |\n"
        "| Enterprise | 99.99% | 1000 req/s |\n\n"
        "Add B-tree indexes to reduce query latency.\n",
        encoding="utf-8",
    )

    eval_file = tmp_path / "eval.yaml"
    eval_file.write_text(
        "name: cli-diag\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: What to do for ERR_4092?\n"
        "    category: exact_keyword\n"
        "    evidence:\n"
        "      - doc_id: guide.md\n"
        "        text: When ERR_4092 occurs, increase worker timeout.\n"
        "  - query_id: q2\n"
        "    question: How to make slow SQL reads faster?\n"
        "    category: semantic_paraphrase\n"
        "    evidence:\n"
        "      - doc_id: guide.md\n"
        "        text: Add B-tree indexes to reduce query latency.\n",
        encoding="utf-8",
    )

    rich_res = runner.invoke(
        app,
        [
            "diagnose",
            str(docs_dir),
            str(eval_file),
            "--strategy",
            "fixed",
            "--retriever",
            "bm25",
            "--top-k",
            "1",
            "--chunk-size",
            "60",
            "--overlap",
            "10",
            "--mock-embeddings",
        ],
        env={"COLUMNS": "140"},
    )
    assert rich_res.exit_code == 0
    assert "ChunkXRay Diagnose" in rich_res.stdout
    assert "q2" in rich_res.stdout

    json_res = runner.invoke(
        app,
        [
            "diagnose",
            str(docs_dir),
            str(eval_file),
            "--strategy",
            "structure",
            "--retriever",
            "hybrid",
            "--top-k",
            "3",
            "--mock-embeddings",
            "--no-cache",
            "--json",
        ],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout

    parsed = DiagnosisReport.model_validate(json.loads(json_res.stdout))
    assert parsed.strategy == "structure"
    assert parsed.retriever == "hybrid_rrf"
    assert parsed.passed_count + parsed.degraded_count + parsed.failed_count == 2
