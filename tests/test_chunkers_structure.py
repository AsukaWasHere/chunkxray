"""Unit tests for StructureAwareChunker (atomic blocks, breadcrumbs, row splits)."""

from __future__ import annotations

from chunkxray.chunkers import ChunkerConfig, FixedWindowChunker, StructureAwareChunker
from chunkxray.ingest.blocks import _parse_heading_level, scan_structural_blocks
from chunkxray.models import BlockKind, DocFormat, Document, PageSpan


def _make_doc(text: str, *, with_blocks: bool = True, doc_id: str = "spec.md") -> Document:
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages) if with_blocks else []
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


def test_preserves_medium_markdown_table_intact() -> None:
    """A 400-char table stays unbroken in one chunk under chunk_size=300."""
    table_text = (
        "| Endpoint | Method | Rate Limit | Auth Scope | Description |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| /v1/chunks | POST | 120 req/min | write:chunks | Slice a normalized document |\n"
        "| /v1/audit | POST | 60 req/min | read:audit | Score structural integrity |\n"
        "| /v1/compare | POST | 60 req/min | read:eval | Compare retrieval pipelines |\n"
        "| /v1/report | GET | 240 req/min | read:report | Render interactive X-Ray HTML |"
    )
    assert 350 <= len(table_text) <= 500
    doc_text = (
        "# API Reference\n\n"
        "Use the endpoints below to integrate ChunkXRay cleanly.\n\n"
        f"{table_text}\n\n"
        "All endpoints emit deterministic JSON."
    )
    doc = _make_doc(doc_text)

    fixed_chunks = FixedWindowChunker(ChunkerConfig(chunk_size=300, chunk_overlap=30)).chunk(doc)
    assert not any(table_text in c.text for c in fixed_chunks)

    struct_chunks = StructureAwareChunker(ChunkerConfig(chunk_size=300, chunk_overlap=30)).chunk(
        doc
    )
    table_chunks = [c for c in struct_chunks if table_text in c.text]
    assert len(table_chunks) == 1
    for chunk in struct_chunks:
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text


def test_giant_table_splits_on_row_boundaries_with_header_context() -> None:
    """A 25-row table exceeding max_atomic_chars splits by row and preserves headers."""
    header = "| Plan | Price | Storage | Region | Support SLA |"
    separator = "| --- | --- | --- | --- | --- |"
    rows = [
        f"| Tier-{i:02d} | ${10 + i * 5} | {50 * i} GB | us-east-1 | 99.9% Enterprise SLA |"
        for i in range(1, 26)
    ]
    table_text = "\n".join([header, separator, *rows])
    assert len(table_text) > 1500

    doc_text = f"# Pricing\n\n{table_text}\n"
    doc = _make_doc(doc_text)
    chunker = StructureAwareChunker(
        ChunkerConfig(chunk_size=400, chunk_overlap=40, max_atomic_chars=600)
    )
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 4
    assert chunks[0].split_table_with_header is False
    assert header in chunks[0].text

    continuation_chunks = chunks[1:]
    assert all(c.split_table_with_header is True for c in continuation_chunks)
    for c in continuation_chunks:
        assert doc.text[c.start_char : c.end_char] == c.text
        assert header in c.context_prefix
        assert separator in c.context_prefix
        assert header in c.retrieval_text
        assert "[Section: Pricing]" in c.context_prefix
        for row_line in c.text.splitlines():
            assert row_line.startswith("| Tier-")
            assert row_line.endswith("|")


def test_preserves_code_fence_with_comments_intact() -> None:
    """A ~350-char code fence with '#' comments remains unbroken in one chunk."""
    code_block = (
        "```python\n"
        "# Initialize ChunkXRay pipeline config\n"
        "def run_pipeline(source_path: str, chunk_size: int = 500) -> dict[str, int]:\n"
        "    # Never split inside a fenced function body\n"
        "    results: dict[str, int] = {}\n"
        "    for step in ('ingest', 'slice', 'audit', 'score'):\n"
        "        results[step] = chunk_size\n"
        "    return results\n"
        "```"
    )
    assert 300 <= len(code_block) <= 450
    doc_text = f"## Pipeline Example\n\nIntro sentence.\n\n{code_block}\n\nDone."
    doc = _make_doc(doc_text)

    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=300, chunk_overlap=30)).chunk(doc)
    code_chunks = [c for c in chunks if code_block in c.text]
    assert len(code_chunks) == 1
    assert code_chunks[0].heading_path == ["Pipeline Example"]


def test_anti_orphan_headings_and_stack_popping() -> None:
    """Headings bind to body content and pop equal/deeper levels from heading_path."""
    doc_text = (
        "# Top Guide\n\n"
        "## Sub A\n\n"
        "### Deep Detail\n\n"
        "Deep detail explanation paragraph.\n\n"
        "## Sub B\n\n"
        "Sub B body paragraph explaining the next section cleanly.\n"
    )
    doc = _make_doc(doc_text)
    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=120, chunk_overlap=20)).chunk(doc)

    assert len(chunks) >= 2
    for chunk in chunks:
        last_line = chunk.text.splitlines()[-1]
        assert _parse_heading_level(last_line) is None, f"Orphan trailing heading in {chunk.text!r}"

    deep_chunks = [c for c in chunks if "Deep detail explanation" in c.text]
    sub_b_chunks = [c for c in chunks if "Sub B body paragraph" in c.text]
    assert len(deep_chunks) == 1
    assert deep_chunks[0].heading_path == ["Top Guide", "Sub A", "Deep Detail"]
    assert len(sub_b_chunks) == 1
    assert sub_b_chunks[0].heading_path == ["Top Guide", "Sub B"]
    assert "[Section: Top Guide > Sub B]" in sub_b_chunks[0].context_prefix


def test_oversized_paragraph_splits_on_sentence_boundaries() -> None:
    """A 1,000-char paragraph splits cleanly on sentence boundaries with exact offsets."""
    sentences = [
        f"Sentence number {i:02d} verifies clean boundary preservation in prose."
        for i in range(1, 16)
    ]
    big_para = " ".join(sentences)
    assert len(big_para) > 950
    doc_text = f"# Long Prose\n\n{big_para}\n"
    doc = _make_doc(doc_text)

    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=260, chunk_overlap=30)).chunk(doc)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.text.endswith(".")


def test_complex_document_full_coverage_and_fallback_scan() -> None:
    """StructureAwareChunker covers 100% of non-whitespace chars even if doc.blocks is empty."""
    doc_text = (
        "# Overview\n\n"
        "Alpha paragraph introduces the system.\n\n"
        "## Items\n\n"
        "- Item one\n"
        "- Item two\n"
        "- Item three\n\n"
        "```bash\n"
        "# comment inside bash\n"
        "echo ready\n"
        "```\n\n"
        "| Key | Val |\n"
        "| --- | --- |\n"
        "| A | 1 |\n"
        "| B | 2 |\n\n"
        "Closing summary sentence."
    )
    doc = _make_doc(doc_text, with_blocks=False)
    assert doc.blocks == []

    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=140, chunk_overlap=20)).chunk(doc)
    assert len(chunks) >= 3
    covered = [False] * len(doc_text)
    for idx, chunk in enumerate(chunks):
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
        if idx > 0:
            assert chunk.start_char > chunks[idx - 1].start_char
        for pos in range(chunk.start_char, chunk.end_char):
            covered[pos] = True

    for pos, ch in enumerate(doc_text):
        if not ch.isspace():
            assert covered[pos], f"Uncovered char {ch!r} at {pos}"

    # Also verify BlockKind import / scanner consistency
    scanned = scan_structural_blocks(doc_text, doc.pages)
    assert any(b.kind is BlockKind.TABLE for b in scanned)
