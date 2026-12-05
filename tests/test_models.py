"""Unit tests for ChunkXRay Pydantic v2 data models and offset invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chunkxray.models import (
    BlockKind,
    DocFormat,
    Document,
    IngestBundle,
    IngestWarning,
    PageSpan,
    StructuralBlock,
)


def test_page_span_valid_and_inverted_rejected() -> None:
    """PageSpan accepts valid offsets and rejects inverted bounds."""
    span = PageSpan(page_number=1, start_char=0, end_char=10)
    assert span.start_char == 0
    assert span.end_char == 10

    empty_span = PageSpan(page_number=1, start_char=0, end_char=0)
    assert empty_span.end_char == 0

    with pytest.raises(ValidationError, match="start_char"):
        PageSpan(page_number=1, start_char=12, end_char=5)


def test_structural_block_valid_and_inverted_rejected() -> None:
    """StructuralBlock validates offset ordering and heading level bounds."""
    block = StructuralBlock(
        kind=BlockKind.HEADING,
        start_char=0,
        end_char=14,
        level=2,
        page_number=1,
    )
    assert block.kind is BlockKind.HEADING
    assert block.level == 2

    with pytest.raises(ValidationError, match="start_char"):
        StructuralBlock(kind=BlockKind.PARAGRAPH, start_char=20, end_char=10)

    with pytest.raises(ValidationError):
        StructuralBlock(kind=BlockKind.HEADING, start_char=0, end_char=5, level=7)


def test_document_invariants_and_bounds_checks() -> None:
    """Document enforces normalized text, exact char_count, and span bounds."""
    text = "# Title\nBody line."
    doc = Document(
        doc_id="notes/guide.md",
        source_path="D:/docs/notes/guide.md",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=2,
        word_count=3,
        pages=[PageSpan(page_number=1, start_char=0, end_char=len(text))],
        blocks=[StructuralBlock(kind=BlockKind.HEADING, start_char=0, end_char=7, level=1)],
    )
    assert doc.char_count == 18

    with pytest.raises(ValidationError, match="line endings"):
        Document(
            doc_id="bad.txt",
            source_path="D:/docs/bad.txt",
            format=DocFormat.TEXT,
            text="hi\r\nthere",
            char_count=9,
            line_count=2,
            word_count=2,
            pages=[PageSpan(page_number=1, start_char=0, end_char=9)],
        )

    with pytest.raises(ValidationError, match="char_count"):
        Document(
            doc_id="mismatch.txt",
            source_path="D:/docs/mismatch.txt",
            format=DocFormat.TEXT,
            text="hello",
            char_count=4,
            line_count=1,
            word_count=1,
            pages=[PageSpan(page_number=1, start_char=0, end_char=5)],
        )

    with pytest.raises(ValidationError, match="out of bounds"):
        Document(
            doc_id="oob_page.txt",
            source_path="D:/docs/oob_page.txt",
            format=DocFormat.TEXT,
            text="hello",
            char_count=5,
            line_count=1,
            word_count=1,
            pages=[PageSpan(page_number=1, start_char=0, end_char=6)],
        )

    with pytest.raises(ValidationError, match="out of bounds"):
        Document(
            doc_id="oob_block.txt",
            source_path="D:/docs/oob_block.txt",
            format=DocFormat.TEXT,
            text="hello",
            char_count=5,
            line_count=1,
            word_count=1,
            pages=[PageSpan(page_number=1, start_char=0, end_char=5)],
            blocks=[StructuralBlock(kind=BlockKind.PARAGRAPH, start_char=2, end_char=99)],
        )


def test_ingest_bundle_roundtrip_json() -> None:
    """IngestBundle serializes cleanly to JSON and validates back."""
    doc = Document(
        doc_id="sample.txt",
        source_path="D:/sample.txt",
        format=DocFormat.TEXT,
        text="alpha beta",
        char_count=10,
        line_count=1,
        word_count=2,
        pages=[PageSpan(page_number=1, start_char=0, end_char=10)],
    )
    bundle = IngestBundle(
        documents=[doc],
        skipped=[IngestWarning(path="book.pdf", reason="PDF support arrives in CX-003.")],
    )
    restored = IngestBundle.model_validate_json(bundle.model_dump_json())
    assert restored == bundle
