"""CLI integration tests for the `chunkxray slice` command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.models import Chunk

runner = CliRunner()


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_cli_slice_strategies_and_json_output(tmp_path: Path, strategy: str) -> None:
    """Verify `chunkxray slice` works across all strategies in Rich and JSON modes."""
    sample = tmp_path / "notes.md"
    text = (
        "# Overview\n\n"
        "First sentence explains the pipeline. Second sentence checks offsets.\n\n"
        "Third sentence confirms clean slicing across every baseline strategy.\n"
    )
    sample.write_text(text, encoding="utf-8")

    rich_res = runner.invoke(
        app,
        ["slice", str(sample), "--strategy", strategy, "--chunk-size", "60", "--overlap", "10"],
        env={"COLUMNS": "140"},
    )
    assert rich_res.exit_code == 0
    assert strategy in rich_res.stdout
    assert f"{strategy}::notes.md::c0000" in rich_res.stdout

    json_res = runner.invoke(
        app,
        [
            "slice",
            str(sample),
            "--strategy",
            strategy,
            "--chunk-size",
            "60",
            "--overlap",
            "10",
            "--json",
        ],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout

    payload = json.loads(json_res.stdout)
    assert payload["strategy"] == strategy
    assert payload["chunk_size"] == 60
    assert payload["chunk_overlap"] == 10
    assert len(payload["chunks"]) >= 2

    normalized_text = text.replace("\r\n", "\n")
    for raw_chunk in payload["chunks"]:
        chunk = Chunk.model_validate(raw_chunk)
        assert normalized_text[chunk.start_char : chunk.end_char] == chunk.text


def test_cli_slice_rejects_invalid_strategy_or_overlap(tmp_path: Path) -> None:
    """Verify invalid strategy or overlap >= chunk_size fails cleanly with exit code 1."""
    sample = tmp_path / "doc.txt"
    sample.write_text("Hello world.", encoding="utf-8")

    bad_strategy = runner.invoke(app, ["slice", str(sample), "--strategy", "magic"])
    assert bad_strategy.exit_code == 1
    assert "Unknown chunking strategy" in bad_strategy.output

    bad_overlap = runner.invoke(
        app, ["slice", str(sample), "--chunk-size", "100", "--overlap", "100"]
    )
    assert bad_overlap.exit_code == 1
    assert "chunk_overlap" in bad_overlap.output
