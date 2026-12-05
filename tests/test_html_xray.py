"""Unit and CLI integration tests for the standalone HTML X-Ray viewer."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from chunkxray.cli import app
from chunkxray.eval import (
    MAX_VIEWER_DOC_CHARS,
    EvalDataset,
    EvalQuery,
    ExpectedEvidence,
    ExperimentConfig,
    run_experiment_with_context,
)
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import DocFormat, Document, PageSpan
from chunkxray.report import render_xray_html

runner = CliRunner()
_SCRIPT_JSON_RE = re.compile(
    r'<script id="xray-data" type="application/json">(.*?)</script>',
    re.DOTALL,
)


def _make_doc(doc_id: str, text: str) -> Document:
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages)
    return Document(
        doc_id=doc_id,
        source_path=f"D:/synthetic/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=pages,
        blocks=blocks,
    )


def test_html_xray_self_contained_structure_and_zero_cdns() -> None:
    """Rendered HTML is offline self-contained and embeds complete parseable X-Ray JSON."""
    doc_text = (
        "# Architecture\n\n"
        "Use `structure` chunking to keep tables intact.\n\n"
        "| Engine | Mode | Notes |\n"
        "| --- | --- | --- |\n"
        "| BM25S | Sparse | Fast exact ID matching |\n"
        "| FastEmbed | Dense | Local ONNX embeddings |\n"
    )
    doc = _make_doc("arch.md", doc_text)
    dataset = EvalDataset(
        name="xray-structure-test",
        queries=[
            EvalQuery(
                query_id="q1",
                question="Which engine handles sparse matching?",
                category="table_lookup",
                evidence=[
                    ExpectedEvidence(
                        doc_id="arch.md",
                        text="| BM25S | Sparse | Fast exact ID matching |",
                    )
                ],
            )
        ],
    )
    cfg = ExperimentConfig(
        strategies=["fixed", "structure"],
        retrievers=["bm25", "dense", "hybrid"],
        chunk_size=100,
        chunk_overlap=15,
        top_k=3,
        use_mock_models=True,
        cache_dir=None,
    )
    report, context = run_experiment_with_context([doc], dataset, cfg)
    html = render_xray_html(report, context)

    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert "unpkg.com" not in html.lower()
    assert "fonts.googleapis.com" not in html.lower()
    assert 'id="theme-toggle"' in html
    assert '[data-theme="light"]' in html
    assert 'id="overview-svg-wrap"' in html
    assert 'id="methodology-bento"' in html
    assert "scrollbar-width: thin" in html
    assert "prefers-reduced-motion: reduce" in html
    assert 'id="xray-overlap-toggle"' in html
    assert 'id="xray-damage-toggle"' in html
    assert 'id="xray-prev-chunk"' in html
    assert 'id="xray-next-chunk"' in html
    assert 'id="xray-sync-toggle"' in html
    assert "@keyframes cutPulse" in html
    assert 'id="q-ratio-bar"' in html
    assert 'id="q-category-pills"' in html
    assert 'id="q-compare-winner"' in html
    assert 'id="q-changed-only"' in html
    assert "getFilteredQueries" in html
    assert "openXRayAt" in html
    assert "--bg-canvas: #09090b" in html
    assert 'class="kpi-strip"' in html
    assert "rerankerDisplay" in html
    assert "formatUtcTimestamp" in html
    assert "#0f172a" not in html.lower()
    assert "#1e293b" not in html.lower()

    match = _SCRIPT_JSON_RE.search(html)
    assert match is not None
    embedded = json.loads(match.group(1))
    assert len(embedded["report"]["cells"]) == 6
    assert embedded["context"]["documents"][0]["doc_id"] == "arch.md"
    assert "fixed" in embedded["context"]["chunks_by_strategy"]
    assert "structure" in embedded["context"]["chunks_by_strategy"]
    assert len(embedded["context"]["resolved_queries"]) == 1


def test_html_xray_xss_escape_defense() -> None:
    """Hostile script/img payloads inside documents and dataset names are safely escaped."""
    xss_payload = "</script><script>window.__pwned=1</script><img src=x onerror=alert(1)>"
    doc = _make_doc("evil.md", f"# {xss_payload}\n\nBody text with {xss_payload} inside.\n")
    dataset = EvalDataset(
        name=f"xss-{xss_payload}",
        queries=[
            EvalQuery(
                query_id="q_xss",
                question=f"Check {xss_payload}?",
                evidence=[ExpectedEvidence(doc_id="evil.md", text="Body text")],
            )
        ],
    )
    cfg = ExperimentConfig(
        strategies=["fixed"],
        retrievers=["bm25"],
        chunk_size=80,
        chunk_overlap=10,
        top_k=3,
        cache_dir=None,
    )
    report, context = run_experiment_with_context([doc], dataset, cfg)
    html = render_xray_html(report, context)

    assert "</script><script>" not in html
    assert "<img src=x onerror=" not in html
    assert "window.__pwned=1</script>" not in html
    assert "innerHTML" not in html

    match = _SCRIPT_JSON_RE.search(html)
    assert match is not None
    embedded = json.loads(match.group(1))
    assert xss_payload in embedded["context"]["documents"][0]["text"]


def test_large_document_viewer_truncation_guard() -> None:
    """200k-char document caps viewer preview safely while still evaluating full text."""
    prefix = "Filler sentence for padding retrieval corpus. " * 4400
    tail_answer = "TARGET_MARKER_9911 appears strictly at the end of the 200k document."
    full_text = prefix + "\n\n" + tail_answer
    assert len(full_text) > 200_000

    doc = _make_doc("huge.md", full_text)
    dataset = EvalDataset(
        name="large-doc-cap",
        queries=[
            EvalQuery(
                query_id="q_tail",
                question="Where does TARGET_MARKER_9911 appear?",
                evidence=[ExpectedEvidence(doc_id="huge.md", text=tail_answer)],
            )
        ],
    )
    cfg = ExperimentConfig(
        strategies=["structure"],
        retrievers=["bm25"],
        chunk_size=400,
        chunk_overlap=40,
        top_k=3,
        cache_dir=None,
    )
    report, context = run_experiment_with_context([doc], dataset, cfg)
    preview_doc = context.documents[0]

    assert preview_doc.truncated is True
    assert preview_doc.total_chars == len(full_text)
    assert len(preview_doc.text) == MAX_VIEWER_DOC_CHARS
    # Retrieval still ran on 100% of the document and found TARGET_MARKER_9911 at #1!
    assert report.cells[0].metrics.mean_recall_at[1] == 1.0

    html = render_xray_html(report, context)
    assert _SCRIPT_JSON_RE.search(html) is not None


def test_cli_compare_writes_html_out(tmp_path: Path) -> None:
    """`chunkxray compare --mock-embeddings --html-out` generates a valid standalone HTML file."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "# Setup\n\nRun local ONNX embeddings with zero paid APIs.\n",
        encoding="utf-8",
    )
    eval_path = tmp_path / "eval.yaml"
    eval_path.write_text(
        "name: html-cli-test\n"
        "queries:\n"
        "  - query_id: q1\n"
        "    question: How do ONNX embeddings run?\n"
        "    evidence:\n"
        "      - doc_id: guide.md\n"
        "        text: Run local ONNX embeddings with zero paid APIs.\n",
        encoding="utf-8",
    )
    html_file = tmp_path / "out" / "xray.html"

    res = runner.invoke(
        app,
        [
            "compare",
            str(docs_dir),
            str(eval_path),
            "--strategies",
            "fixed,structure",
            "--retrievers",
            "bm25,hybrid",
            "--mock-embeddings",
            "--no-cache",
            "--html-out",
            str(html_file),
        ],
        env={"COLUMNS": "140"},
    )
    assert res.exit_code == 0
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")
    assert content.lstrip().startswith("<!DOCTYPE html>")
    assert _SCRIPT_JSON_RE.search(content) is not None
