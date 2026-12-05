"""CLI integration tests for `chunkxray compare` leaderboard, JSON export, and CI gates."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.eval import ExperimentReport

runner = CliRunner()


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "manual.md").write_text(
        "# Deployment Guide\n\n"
        "Set ERR_4092_TIMEOUT=30 to prevent worker stalls.\n\n"
        "| Plan | SLA | Support |\n"
        "| --- | --- | --- |\n"
        "| Standard | 99.5% | Business hours |\n"
        "| Enterprise | 99.99% | 24/7 Pager |\n",
        encoding="utf-8",
    )
    eval_path = tmp_path / "eval.yaml"
    eval_path.write_text(
        "name: cli-compare-suite\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: What prevents worker stalls for ERR_4092_TIMEOUT?\n"
        "    category: exact_keyword\n"
        "    evidence:\n"
        "      - doc_id: manual.md\n"
        "        text: Set ERR_4092_TIMEOUT=30 to prevent worker stalls.\n"
        "  - query_id: q2\n"
        "    question: What SLA does Enterprise include?\n"
        "    category: table_lookup\n"
        "    evidence:\n"
        "      - doc_id: manual.md\n"
        '        text: "| Enterprise | 99.99% | 24/7 Pager |"\n',
        encoding="utf-8",
    )
    return docs_dir, eval_path


def test_cli_compare_leaderboard_json_and_json_out(tmp_path: Path) -> None:
    """`chunkxray compare` renders leaderboard, emits pure JSON, and saves --json-out."""
    docs_dir, eval_path = _setup_workspace(tmp_path)
    out_file = tmp_path / "out" / "report.json"

    rich_res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "fixed,structure",
            "--retrievers",
            "bm25,dense,hybrid",
            "--chunk-size",
            "90",
            "--overlap",
            "10",
            "--top-k",
            "3",
            "--mock-embeddings",
            "--no-cache",
            "--json-out",
            str(out_file),
        ],
        env={"COLUMNS": "160"},
    )
    assert rich_res.exit_code == 0
    assert "ChunkXRay Matrix Leaderboard" in rich_res.stdout
    assert "Root-Cause & Delta Summary" in rich_res.stdout
    assert out_file.exists()

    saved_report = ExperimentReport.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert len(saved_report.cells) == 6
    assert saved_report.dataset_name == "cli-compare-suite"

    json_res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "fixed,structure",
            "--retrievers",
            "bm25,hybrid",
            "--chunk-size",
            "90",
            "--overlap",
            "10",
            "--mock-embeddings",
            "--no-cache",
            "--json",
        ],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout
    # Check pure JSON parses directly (status lines went to stderr, not stdout!)
    parsed = ExperimentReport.model_validate(json.loads(json_res.stdout))
    assert len(parsed.cells) == 4


def test_cli_compare_ci_regression_gate_exit_code_3(tmp_path: Path) -> None:
    """Breaching --min-mrr or --max-damage exits cleanly with deterministic code 3."""
    docs_dir, eval_path = _setup_workspace(tmp_path)

    fail_res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "fixed",
            "--retrievers",
            "bm25",
            "--chunk-size",
            "60",
            "--overlap",
            "10",
            "--max-damage",
            "0.0",
            "--min-mrr",
            "1.0",
            "--no-cache",
        ],
        env={"COLUMNS": "140"},
    )
    assert fail_res.exit_code == 3
    assert "CI REGRESSION GATE: FAILED" in fail_res.stdout

    pass_res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "structure",
            "--retrievers",
            "bm25",
            "--chunk-size",
            "120",
            "--overlap",
            "10",
            "--max-damage",
            "10.0",
            "--min-recall",
            "0.5",
            "--no-cache",
        ],
        env={"COLUMNS": "140"},
    )
    assert pass_res.exit_code == 0
    assert "CI REGRESSION GATE: PASSED" in pass_res.stdout


def test_cli_compare_writes_web_json_bundle(tmp_path: Path) -> None:
    """`--web-json-out` exports combined report + document/chunk/damage X-Ray JSON."""
    docs_dir, eval_path = _setup_workspace(tmp_path)
    web_json = tmp_path / "web_public" / "demo-xray.json"

    res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "fixed,structure",
            "--retrievers",
            "bm25",
            "--chunk-size",
            "90",
            "--overlap",
            "10",
            "--top-k",
            "3",
            "--mock-embeddings",
            "--no-cache",
            "--web-json-out",
            str(web_json),
        ],
        env={"COLUMNS": "140"},
    )
    assert res.exit_code == 0, res.output
    assert web_json.exists()

    payload = json.loads(web_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert len(payload["report"]["cells"]) == 2
    assert payload["documents"][0]["doc_id"] == "manual.md"
    assert "fixed" in payload["chunks_by_strategy"]
    assert "structure" in payload["chunks_by_strategy"]
    assert "fixed" in payload["damage_by_strategy"]
    assert len(payload["resolved_queries"]) == 2
