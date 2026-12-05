"""Adversarial 8-category QA stress suite across the full ChunkXRay pipeline."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from chunkxray.audit import DamageKind, audit_document_chunks
from chunkxray.chunkers import ChunkerConfig, StructureAwareChunker, get_chunker
from chunkxray.eval import (
    EvalDataset,
    EvalQuery,
    ExpectedEvidence,
    ExperimentConfig,
    evaluate_retrieval,
    load_eval_dataset,
    resolve_dataset_against_documents,
    run_experiment_with_context,
)
from chunkxray.ingest import load_documents, scan_structural_blocks
from chunkxray.models import BlockKind, DocFormat, Document, PageSpan
from chunkxray.report import render_xray_html
from chunkxray.retrieval import Bm25Retriever, DenseRetriever, HashEmbedder

_SCRIPT_JSON_RE = re.compile(
    r'<script id="xray-data" type="application/json">(.*?)</script>',
    re.DOTALL,
)


def _make_doc(doc_id: str, text: str) -> Document:
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages)
    return Document(
        doc_id=doc_id,
        source_path=f"D:/adversarial/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=pages,
        blocks=blocks,
    )


def test_adversarial_1_unicode_multibyte_exact_offsets() -> None:
    """Emoji, Devanagari, Japanese, and curly quotes preserve exact code-point offsets."""
    unicode_text = (
        "# \U0001f50d ChunkXRay Unicode \u201cAudit\u201d \U0001f680\n\n"
        "Devanagari test line: \u092a\u0930\u0940\u0915\u094d\u0937\u0923 "
        "\u0938\u092b\u0932 \u0930\u0939\u093e\u0964\n\n"
        "Japanese search check: \u691c\u7d22\u30a8\u30f3\u30b8\u30f3\u306e"
        "\u7cbe\u5ea6\u30c6\u30b9\u30c8\u3002\n\n"
        "Accented Latin: Caf\u00e9 cr\u00e8me na\u00efve r\u00e9sum\u00e9 \u2014 "
        "handles UTF-8 cleanly.\n"
    )
    doc = _make_doc("unicode.md", unicode_text)
    config = ChunkerConfig(chunk_size=70, chunk_overlap=15)

    for strategy in ("fixed", "recursive", "sentence", "structure"):
        chunks = get_chunker(strategy, config).chunk(doc)
        assert len(chunks) >= 1
        for c in chunks:
            assert doc.text[c.start_char : c.end_char] == c.text
            assert c.char_count == len(c.text)
        audit_document_chunks(doc, chunks, config)

        bm25 = Bm25Retriever()
        bm25.index(chunks)
        bm25.search("Devanagari UTF-8", top_k=3)

        dense = DenseRetriever(backend=HashEmbedder(dim=32))
        dense.index(chunks)
        dense.search("Japanese search", top_k=3)

    dataset = EvalDataset(
        name="unicode-eval",
        queries=[
            EvalQuery(
                query_id="qu1",
                question="What did the Devanagari test say?",
                evidence=[
                    ExpectedEvidence(
                        doc_id="unicode.md",
                        text="\u092a\u0930\u0940\u0915\u094d\u0937\u0923 \u0938\u092b\u0932",
                    )
                ],
            )
        ],
    )
    report, ctx = run_experiment_with_context(
        [doc],
        dataset,
        ExperimentConfig(
            strategies=["fixed", "structure"],
            retrievers=["bm25", "dense"],
            chunk_size=70,
            chunk_overlap=15,
            use_mock_models=True,
            cache_dir=None,
        ),
    )
    html = render_xray_html(report, ctx)
    assert "\U0001f50d" in html
    assert "\u092a\u0930\u0940\u0915\u094d\u0937\u0923" in html


def test_adversarial_2_giant_and_malformed_tables() -> None:
    """120-row table row-splits with zero BROKEN_TABLE; jagged pipes do not crash."""
    header = "| Row | Service | Region | Latency |"
    sep = "| --- | --- | --- | --- |"
    rows = [f"| R{i:03d} | worker-{i:03d} | us-east-1 | {10 + i} ms |" for i in range(1, 121)]
    giant_doc = _make_doc("giant_table.md", "# Metrics\n\n" + "\n".join([header, sep, *rows]))

    cfg = ChunkerConfig(chunk_size=350, chunk_overlap=30, max_atomic_chars=600)
    chunks = StructureAwareChunker(cfg).chunk(giant_doc)
    assert len(chunks) >= 10
    for c in chunks:
        assert giant_doc.text[c.start_char : c.end_char] == c.text
    events = audit_document_chunks(giant_doc, chunks, cfg)
    assert not any(e.kind is DamageKind.BROKEN_TABLE for e in events)

    jagged = _make_doc(
        "jagged.md",
        "| missing separator | col2\n| only_one\n| a | b | c | d |\nPlain tail line.",
    )
    for strat in ("fixed", "recursive", "sentence", "structure"):
        j_chunks = get_chunker(strat, ChunkerConfig(chunk_size=60, chunk_overlap=10)).chunk(jagged)
        for c in j_chunks:
            assert jagged.text[c.start_char : c.end_char] == c.text


def test_adversarial_3_unclosed_and_nested_code_fences() -> None:
    """Nested 4-backtick fences and unclosed EOF fences stay intact without heading leaks."""
    text = (
        "````markdown\n"
        "# Heading inside outer fence MUST NOT be a heading\n"
        "```python\n"
        "# comment inside nested fence\n"
        "print('nested')\n"
        "```\n"
        "````\n\n"
        "```python\n"
        "# unclosed comment at EOF\n"
        "x = 42\n"
    )
    doc = _make_doc("fences.md", text)
    assert not any(b.kind is BlockKind.HEADING for b in doc.blocks)
    assert [b.kind for b in doc.blocks] == [BlockKind.CODE_FENCE, BlockKind.CODE_FENCE]
    for strat in ("fixed", "recursive", "sentence", "structure"):
        chunks = get_chunker(strat, ChunkerConfig(chunk_size=80, chunk_overlap=10)).chunk(doc)
        for c in chunks:
            assert doc.text[c.start_char : c.end_char] == c.text


def test_adversarial_4_unbroken_tokens_whitespace_storms_and_tiny_docs() -> None:
    """5,000-char token, 10,000 newlines, empty, and 1-word docs terminate in < 200ms."""
    cases = [
        _make_doc("unbroken.txt", "X" * 5000),
        _make_doc("newlines.txt", "\n" * 10_000),
        _make_doc("empty.txt", ""),
        _make_doc("oneword.txt", "ping"),
    ]
    cfg = ChunkerConfig(chunk_size=200, chunk_overlap=25)
    for doc in cases:
        for strat in ("fixed", "recursive", "sentence", "structure"):
            chunker = get_chunker(strat, cfg)
            t0 = time.perf_counter()
            chunks = chunker.chunk(doc)
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.2, f"{strat} took {elapsed:.3f}s on {doc.doc_id}"
            for c in chunks:
                assert doc.text[c.start_char : c.end_char] == c.text


def test_adversarial_5_hostile_pdfs_corrupt_blank_and_multicolumn(tmp_path: Path) -> None:
    """Corrupt, blank 2-page, and 2-column synthetic PDFs behave safely."""
    (tmp_path / "corrupt.pdf").write_bytes(os.urandom(256))

    blank_pdf = tmp_path / "blank_2p.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page()
        pdf.save(blank_pdf)

    twocol_pdf = tmp_path / "twocol.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        left = pymupdf.Rect(50, 60, 270, 300)
        right = pymupdf.Rect(310, 60, 540, 300)
        page.insert_textbox(left, "Left column architecture overview and notes.", fontsize=11)
        page.insert_textbox(right, "Right column SLA metrics and throughput values.", fontsize=11)
        pdf.save(twocol_pdf)

    bundle = load_documents(tmp_path)
    assert [d.doc_id for d in bundle.documents] == ["twocol.pdf"]
    twocol = bundle.documents[0]
    assert len(twocol.pages) == 1
    assert "Left column" in twocol.text
    assert "Right column" in twocol.text

    skipped_map = {w.path: w.reason for w in bundle.skipped}
    assert "corrupt.pdf" in skipped_map
    assert "blank_2p.pdf" in skipped_map
    assert "scanned" in skipped_map["blank_2p.pdf"].lower()


def test_adversarial_6_oversized_and_os_symlink_guard(tmp_path: Path) -> None:
    """Oversized files and real OS symlinks are skipped safely."""
    (tmp_path / "ok.md").write_text("# OK\nValid content.", encoding="utf-8")
    (tmp_path / "too_big.txt").write_bytes(b"z" * (1024 * 1024 + 64))

    target = tmp_path / "ok.md"
    link_path = tmp_path / "link_to_ok.md"
    symlink_created = False
    try:
        os.symlink(target, link_path)
        symlink_created = True
    except OSError:
        # Windows without Developer Mode / Administrator privilege cannot create symlinks
        symlink_created = False

    bundle = load_documents(tmp_path, max_file_mb=1)
    assert [d.doc_id for d in bundle.documents] == ["ok.md"]
    skipped_paths = {w.path for w in bundle.skipped}
    assert "too_big.txt" in skipped_paths
    if symlink_created:
        assert "link_to_ok.md" in skipped_paths


def test_adversarial_7_hostile_eval_yaml_and_overlapping_spans(tmp_path: Path) -> None:
    """Malformed YAML, unknown keys, empty queries, missing snippets, and overlaps fail safely."""
    malformed = tmp_path / "bad_syntax.yaml"
    malformed.write_text("name: broken\nqueries:\n  - [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML syntax"):
        load_eval_dataset(malformed)

    extra_key = tmp_path / "extra.yaml"
    extra_key.write_text(
        "name: extra\nunknown_field: 1\nqueries:\n"
        "  - query_id: q1\n    question: Q?\n    evidence:\n"
        "      - doc_id: a.md\n        text: x\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_eval_dataset(extra_key)

    empty_queries = tmp_path / "empty_q.yaml"
    empty_queries.write_text("name: empty\nqueries: []\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_eval_dataset(empty_queries)

    doc = _make_doc("a.md", "Alpha beta gamma delta.")
    ds = EvalDataset(
        name="overlap-and-missing",
        queries=[
            EvalQuery(
                query_id="q_missing",
                question="Where is zzz?",
                evidence=[ExpectedEvidence(doc_id="a.md", text="zzz not present")],
            ),
            EvalQuery(
                query_id="q_overlap_gt",
                question="Alpha beta?",
                evidence=[
                    ExpectedEvidence(doc_id="a.md", text="Alpha beta"),
                    ExpectedEvidence(doc_id="a.md", text="beta gamma"),
                ],
            ),
        ],
    )
    resolved, warnings = resolve_dataset_against_documents(ds, [doc])
    assert len(warnings) >= 1
    assert [q.query_id for q in resolved] == ["q_overlap_gt"]

    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=50, chunk_overlap=0)).chunk(doc)
    agg, _ = evaluate_retrieval(resolved, chunks, {"q_overlap_gt": []}, ks=(1, 5))
    assert 0.0 <= agg.mrr <= 1.0
    assert 0.0 <= agg.mean_ndcg_at[5] <= 1.0


def test_adversarial_8_xss_and_windows_backslash_html_safety() -> None:
    """HTML report safely neutralizes </script>, <!--, quotes, and Windows backslashes."""
    tricky = r'</script><!-- comment --> "quoted" C:\Users\demo\file.md'
    doc = _make_doc("win_xss.md", f"# Title\n\nPath note: {tricky}\n")
    ds = EvalDataset(
        name=f"suite-{tricky}",
        queries=[
            EvalQuery(
                query_id="qx",
                question=f"Where is {tricky}?",
                evidence=[ExpectedEvidence(doc_id="win_xss.md", text=tricky)],
            )
        ],
    )
    report, ctx = run_experiment_with_context(
        [doc],
        ds,
        ExperimentConfig(
            strategies=["structure"],
            retrievers=["bm25"],
            chunk_size=120,
            chunk_overlap=10,
            cache_dir=None,
        ),
    )
    html = render_xray_html(report, ctx)
    assert "</script><!--" not in html
    assert "innerHTML" not in html
    match = _SCRIPT_JSON_RE.search(html)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert r"C:\Users\demo\file.md" in parsed["context"]["documents"][0]["text"]
