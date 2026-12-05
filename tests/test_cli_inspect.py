"""CLI integration tests for ChunkXRay Typer commands."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from typer.testing import CliRunner

from chunkxray import APP_TAGLINE, __version__
from chunkxray.cli import app
from chunkxray.models import IngestBundle

runner = CliRunner()


def test_cli_help_and_version() -> None:
    """Verify --help and --version output cleanly."""
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "inspect" in help_res.stdout
    assert "audit" in help_res.stdout

    version_res = runner.invoke(app, ["--version"])
    assert version_res.exit_code == 0
    assert __version__ in version_res.stdout
    assert APP_TAGLINE in version_res.stdout


def test_cli_inspect_rich_and_json(tmp_path: Path) -> None:
    """Verify inspect outputs Rich block counts and clean parseable JSON across formats."""
    (tmp_path / "guide.md").write_text(
        "# Guide\n\nHello world.\n\n```python\nx = 1\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("Plain text notes.\n", encoding="utf-8")

    pdf_path = tmp_path / "manual.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "PDF Section", fontsize=18)
        page.insert_text((72, 108), "PDF body line.", fontsize=11)
        pdf.save(pdf_path)

    (tmp_path / "broken.pdf").write_bytes(b"corrupt")

    rich_res = runner.invoke(app, ["inspect", str(tmp_path)], env={"COLUMNS": "140"})
    assert rich_res.exit_code == 0
    assert "guide.md" in rich_res.stdout
    assert "notes.txt" in rich_res.stdout
    assert "manual.pdf" in rich_res.stdout
    assert "Headings" in rich_res.stdout
    assert "Tables" in rich_res.stdout
    assert "Code Blocks" in rich_res.stdout
    assert "broken.pdf" in rich_res.stdout

    json_res = runner.invoke(app, ["inspect", str(tmp_path), "--json"])
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout

    parsed = json.loads(json_res.stdout)
    bundle = IngestBundle.model_validate(parsed)
    assert [doc.doc_id for doc in bundle.documents] == [
        "guide.md",
        "manual.pdf",
        "notes.txt",
    ]
    assert len(bundle.documents[0].blocks) >= 3
    assert len(bundle.skipped) == 1
    assert bundle.skipped[0].path == "broken.pdf"


def test_cli_inspect_missing_path_fails(tmp_path: Path) -> None:
    """Inspect exits with code 1 when target path does not exist."""
    missing = tmp_path / "does_not_exist"
    res = runner.invoke(app, ["inspect", str(missing)])
    assert res.exit_code == 1
    assert "Error:" in res.output
