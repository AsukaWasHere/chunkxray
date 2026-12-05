"""Unit tests for Chunk model and baseline chunkers (fixed, recursive, sentence)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chunkxray.chunkers import (
    ChunkerConfig,
    available_strategies,
    get_chunker,
)
from chunkxray.models import Chunk, DocFormat, Document, PageSpan


def _make_doc(
    text: str, *, pages: list[PageSpan] | None = None, doc_id: str = "sample.md"
) -> Document:
    resolved_pages = (
        pages if pages is not None else [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    )
    return Document(
        doc_id=doc_id,
        source_path=f"D:/synthetic/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=resolved_pages,
        blocks=[],
    )


def test_chunk_model_validation_and_retrieval_text() -> None:
    """Chunk validates span length invariants and keeps context_prefix separate."""
    chunk = Chunk(
        chunk_id="recursive::doc.md::c0000",
        doc_id="doc.md",
        strategy="recursive",
        chunk_index=0,
        start_char=10,
        end_char=15,
        text="hello",
        context_prefix="[Section 1]",
        page_numbers=[1],
        char_count=5,
        word_count=1,
        est_tokens=1,
    )
    assert chunk.retrieval_text == "[Section 1]\nhello"

    plain = Chunk(
        chunk_id="fixed::doc.md::c0000",
        doc_id="doc.md",
        strategy="fixed",
        chunk_index=0,
        start_char=0,
        end_char=5,
        text="hello",
        page_numbers=[1],
        char_count=5,
        word_count=1,
        est_tokens=1,
    )
    assert plain.retrieval_text == "hello"

    with pytest.raises(ValidationError, match="span width"):
        Chunk(
            chunk_id="bad::doc.md::c0000",
            doc_id="doc.md",
            strategy="fixed",
            chunk_index=0,
            start_char=0,
            end_char=6,
            text="hello",
            char_count=5,
            word_count=1,
            est_tokens=1,
        )


def test_chunker_config_and_registry_validation() -> None:
    """ChunkerConfig rejects invalid sizes/overlaps and registry rejects unknown names."""
    assert available_strategies() == ("fixed", "recursive", "sentence", "structure")

    with pytest.raises(ValidationError):
        ChunkerConfig(chunk_size=49, chunk_overlap=0)

    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkerConfig(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkerConfig(chunk_size=100, chunk_overlap=120)

    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        get_chunker("nonexistent")


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_baseline_chunkers_invariants_and_full_coverage(strategy: str) -> None:
    """All baseline chunkers satisfy golden offsets, monotonic starts, and full coverage."""
    text = (
        "# Introduction\n\n"
        "ChunkXRay inspects RAG documents cleanly. It measures offsets with zero drift!\n\n"
        "Second paragraph has multiple sentences. Here is sentence two. And sentence three.\n\n"
        "Third section provides final context for testing overlap and multi-chunk packing."
    )
    doc = _make_doc(text)
    chunker = get_chunker(strategy, ChunkerConfig(chunk_size=90, chunk_overlap=25))
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 2
    covered = [False] * len(text)

    for idx, chunk in enumerate(chunks):
        assert chunk.strategy == strategy
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"{strategy}::{doc.doc_id}::c{idx:04d}"
        assert chunk.text != ""
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.char_count == len(chunk.text)
        if idx > 0:
            assert chunk.start_char > chunks[idx - 1].start_char
        for pos in range(chunk.start_char, chunk.end_char):
            covered[pos] = True

    for pos, ch in enumerate(text):
        if not ch.isspace():
            assert covered[pos], f"Non-whitespace char {ch!r} at {pos} uncovered by {strategy}"


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_empty_and_whitespace_documents_return_empty_list(strategy: str) -> None:
    """Empty or whitespace-only documents return [] without errors."""
    chunker = get_chunker(strategy, ChunkerConfig(chunk_size=80, chunk_overlap=10))
    assert chunker.chunk(_make_doc("")) == []
    assert chunker.chunk(_make_doc("   \n\n\t  \n")) == []


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_adversarial_long_unbroken_token_terminates_cleanly(strategy: str) -> None:
    """1,200-char unbroken token without spaces terminates cleanly with exact offsets."""
    long_token = "A" * 1200
    doc = _make_doc(long_token)
    chunker = get_chunker(strategy, ChunkerConfig(chunk_size=120, chunk_overlap=20))
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 10
    covered = [False] * len(long_token)
    for idx, chunk in enumerate(chunks):
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
        assert len(chunk.text) <= 120
        if idx > 0:
            assert chunk.start_char > chunks[idx - 1].start_char
        for pos in range(chunk.start_char, chunk.end_char):
            covered[pos] = True
    assert all(covered)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_multipage_document_tracks_overlapping_page_numbers(strategy: str) -> None:
    """A chunk crossing a page boundary records page_numbers = [1, 2]."""
    page1 = "First page sentence one. First page sentence two."
    page2 = "Second page sentence one. Second page sentence two."
    full_text = f"{page1}\n\n{page2}"
    pages = [
        PageSpan(page_number=1, start_char=0, end_char=len(page1)),
        PageSpan(page_number=2, start_char=len(page1) + 2, end_char=len(full_text)),
    ]
    doc = _make_doc(full_text, pages=pages)
    chunker = get_chunker(strategy, ChunkerConfig(chunk_size=200, chunk_overlap=20))
    chunks = chunker.chunk(doc)

    assert len(chunks) == 1
    assert chunks[0].page_numbers == [1, 2]
    assert doc.text[chunks[0].start_char : chunks[0].end_char] == chunks[0].text


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_consecutive_chunks_share_overlap_when_configured(strategy: str) -> None:
    """Consecutive chunks share overlapping character spans when chunk_overlap > 0."""
    text = (
        "Alpha sentence one is short. Alpha sentence two is short. "
        "Beta sentence three is short. Beta sentence four is short. "
        "Gamma sentence five is short. Gamma sentence six is short."
    )
    doc = _make_doc(text)
    chunker = get_chunker(strategy, ChunkerConfig(chunk_size=80, chunk_overlap=35))
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 3
    overlaps_found = sum(
        1 for i in range(1, len(chunks)) if chunks[i].start_char < chunks[i - 1].end_char
    )
    assert overlaps_found >= 1
