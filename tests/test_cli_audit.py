"""CLI integration tests for the `chunkxray audit` command."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.models import StrategyAuditReport

runner = CliRunner()


def test_cli_audit_rich_show_events_and_json(tmp_path: Path) -> None:
    """Verify `chunkxray audit` runs across strategies with --show-events and --json."""
    sample = tmp_path / "design.md"
    sample.write_text(
        "# Design Spec\n\n"
        "Paragraph introducing the architecture and strict offset boundaries for testing.\n\n"
        "| Service | Port | Owner |\n"
        "| --- | --- | --- |\n"
        "| api | 8000 | core |\n"
        "| worker | 9000 | jobs |\n\n"
        "```python\n"
        "# sample code fence\n"
        "def ping() -> str:\n"
        "    return 'pong'\n"
        "```\n",
        encoding="utf-8",
    )

    rich_res = runner.invoke(
        app,
        [
            "audit",
            str(tmp_path),
            "--chunk-size",
            "120",
            "--overlap",
            "20",
            "--show-events",
        ],
        env={"COLUMNS": "140"},
    )
    assert rich_res.exit_code == 0
    assert "fixed" in rich_res.stdout
    assert "structure" in rich_res.stdout
    assert "Damage Score" in rich_res.stdout
    assert "Damage Events" in rich_res.stdout

    json_res = runner.invoke(
        app,
        [
            "audit",
            str(tmp_path),
            "--strategies",
            "fixed,structure",
            "--chunk-size",
            "120",
            "--overlap",
            "20",
            "--json",
        ],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout

    payload = json.loads(json_res.stdout)
    reports = [StrategyAuditReport.model_validate(item) for item in payload["reports"]]
    assert len(reports) == 2
    strategies = {r.strategy: r for r in reports}
    assert strategies["structure"].damage_score <= strategies["fixed"].damage_score


def test_cli_audit_rejects_empty_or_unknown_strategies(tmp_path: Path) -> None:
    """Verify `chunkxray audit` exits with code 1 for invalid strategy input."""
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    empty_res = runner.invoke(app, ["audit", str(tmp_path), "--strategies", " , "])
    assert empty_res.exit_code == 1
    assert "Error:" in empty_res.output

    unknown_res = runner.invoke(app, ["audit", str(tmp_path), "--strategies", "bogus"])
    assert unknown_res.exit_code == 1
    assert "Unknown chunking strategy" in unknown_res.output
