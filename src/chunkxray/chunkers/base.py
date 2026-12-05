"""Chunker configuration, abstract interface, and offset-preserving helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chunkxray.models import Chunk, Document


class ChunkerConfig(BaseModel):
    """Validated parameters shared by ChunkXRay chunking strategies."""

    model_config = ConfigDict(frozen=True)

    chunk_size: int = Field(default=500, ge=50)
    chunk_overlap: int = Field(default=50, ge=0)
    max_atomic_chars: int | None = Field(default=None, ge=50)
    include_heading_context: bool = True

    @property
    def resolved_max_atomic_chars(self) -> int:
        """Maximum size allowed for keeping an atomic table or code fence unsplit."""
        if self.max_atomic_chars is not None:
            return self.max_atomic_chars
        return max(self.chunk_size * 2, 1200)

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkerConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})."
            )
        return self


def estimate_tokens(char_count: int) -> int:
    """Fast offline token heuristic (~4 chars/token; not a model-specific BPE count)."""
    if char_count <= 0:
        return 0
    return max(1, round(char_count / 4))


def compute_page_numbers(doc: Document, start_char: int, end_char: int) -> list[int]:
    """Return sorted unique 1-based page numbers overlapping [start_char, end_char)."""
    if start_char >= end_char:
        return []
    pages = {
        page.page_number
        for page in doc.pages
        if page.start_char < end_char and page.end_char > start_char
    }
    return sorted(pages)


def trim_whitespace_span(text: str, start_char: int, end_char: int) -> tuple[int, int]:
    """Advance start and retreat end to exclude leading/trailing whitespace."""
    while start_char < end_char and text[start_char].isspace():
        start_char += 1
    while end_char > start_char and text[end_char - 1].isspace():
        end_char -= 1
    return start_char, end_char


def build_chunk(
    doc: Document,
    strategy: str,
    index: int,
    start_char: int,
    end_char: int,
    context_prefix: str = "",
    heading_path: list[str] | None = None,
    split_table_with_header: bool = False,
) -> Chunk | None:
    """Create a Chunk from [start_char, end_char), trimming whitespace by shifting offsets."""
    trimmed_start, trimmed_end = trim_whitespace_span(doc.text, start_char, end_char)
    if trimmed_start >= trimmed_end:
        return None

    chunk_text = doc.text[trimmed_start:trimmed_end]
    char_count = len(chunk_text)
    return Chunk(
        chunk_id=f"{strategy}::{doc.doc_id}::c{index:04d}",
        doc_id=doc.doc_id,
        strategy=strategy,
        chunk_index=index,
        start_char=trimmed_start,
        end_char=trimmed_end,
        text=chunk_text,
        context_prefix=context_prefix,
        heading_path=list(heading_path) if heading_path else [],
        split_table_with_header=split_table_with_header,
        page_numbers=compute_page_numbers(doc, trimmed_start, trimmed_end),
        char_count=char_count,
        word_count=len(chunk_text.split()),
        est_tokens=estimate_tokens(char_count),
    )


class BaseChunker(ABC):
    """Abstract base class implemented by all ChunkXRay chunkers."""

    name: str

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.config = config if config is not None else ChunkerConfig()

    @abstractmethod
    def chunk(self, doc: Document) -> list[Chunk]:
        """Split *doc* into ordered Chunk instances preserving exact character offsets."""
