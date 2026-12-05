"""Core validated data models for ChunkXRay documents and ingestion results."""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocFormat(StrEnum):
    """Supported document formats."""

    MARKDOWN = "markdown"
    TEXT = "text"
    PDF = "pdf"


class BlockKind(StrEnum):
    """Structural block classifications within a document."""

    HEADING = "heading"
    TABLE = "table"
    CODE_FENCE = "code_fence"
    LIST = "list"
    PARAGRAPH = "paragraph"


class PageSpan(BaseModel):
    """Character-offset range mapping a 1-based page back to normalized document text."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_offsets(self) -> PageSpan:
        if self.start_char > self.end_char:
            raise ValueError(
                f"PageSpan start_char ({self.start_char}) must be <= end_char ({self.end_char})."
            )
        return self


class StructuralBlock(BaseModel):
    """Structural unit detected inside a document with exact character boundaries."""

    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)
    level: int | None = Field(default=None, ge=1, le=6)
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_offsets(self) -> StructuralBlock:
        if self.start_char > self.end_char:
            raise ValueError(
                "StructuralBlock start_char "
                f"({self.start_char}) must be <= end_char ({self.end_char})."
            )
        return self


class Document(BaseModel):
    """Normalized ingested document with exact character-offset metadata."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    format: DocFormat
    text: str
    char_count: int = Field(..., ge=0)
    line_count: int = Field(..., ge=0)
    word_count: int = Field(..., ge=0)
    pages: list[PageSpan]
    blocks: list[StructuralBlock] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_document_invariants(self) -> Document:
        if "\r" in self.text:
            raise ValueError("Document text must use normalized '\\n' line endings without '\\r'.")

        text_len = len(self.text)
        if self.char_count != text_len:
            raise ValueError(
                f"char_count ({self.char_count}) does not match len(text) ({text_len})."
            )

        for page in self.pages:
            if not (0 <= page.start_char <= page.end_char <= text_len):
                raise ValueError(
                    f"PageSpan {page.page_number} offsets [{page.start_char}, {page.end_char}] "
                    f"out of bounds for text length {text_len}."
                )

        for block in self.blocks:
            if not (0 <= block.start_char <= block.end_char <= text_len):
                raise ValueError(
                    f"StructuralBlock ({block.kind}) offsets "
                    f"[{block.start_char}, {block.end_char}] "
                    f"out of bounds for text length {text_len}."
                )

        return self


class IngestWarning(BaseModel):
    """Record of a file or path skipped safely during ingestion."""

    model_config = ConfigDict(frozen=True)

    path: str
    reason: str


class IngestBundle(BaseModel):
    """Result of ingesting a file or directory target."""

    model_config = ConfigDict(frozen=True)

    documents: list[Document] = Field(default_factory=list)
    skipped: list[IngestWarning] = Field(default_factory=list)


class Chunk(BaseModel):
    """A single document chunk anchored to exact character offsets in Document.text."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    strategy: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)
    text: str
    context_prefix: str = ""
    heading_path: list[str] = Field(default_factory=list)
    split_table_with_header: bool = False
    page_numbers: list[int] = Field(default_factory=list)
    char_count: int = Field(..., ge=0)
    word_count: int = Field(..., ge=0)
    est_tokens: int = Field(..., ge=0)

    @property
    def retrieval_text(self) -> str:
        """Return text with optional structural context prefix for retrieval indexing."""
        if self.context_prefix:
            return f"{self.context_prefix}\n{self.text}"
        return self.text

    @model_validator(mode="after")
    def _validate_chunk_offsets(self) -> Chunk:
        if self.start_char > self.end_char:
            raise ValueError(
                f"Chunk start_char ({self.start_char}) must be <= end_char ({self.end_char})."
            )
        expected_len = self.end_char - self.start_char
        if len(self.text) != expected_len:
            raise ValueError(
                f"Chunk text length ({len(self.text)}) does not match span width ({expected_len})."
            )
        if self.char_count != len(self.text):
            raise ValueError(
                f"Chunk char_count ({self.char_count}) does not match len(text) ({len(self.text)})."
            )
        return self


class DamageKind(StrEnum):
    """Categories of structural damage detected in chunked documents."""

    BROKEN_TABLE = "broken_table"
    SPLIT_CODE_BLOCK = "split_code_block"
    ORPHANED_HEADING = "orphaned_heading"
    MID_SENTENCE_CUT = "mid_sentence_cut"
    TINY_CHUNK = "tiny_chunk"
    OVERSIZED_CHUNK = "oversized_chunk"


class DamageSeverity(StrEnum):
    """Severity tier for a structural damage event."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DamageEvent(BaseModel):
    """A single structural damage defect anchored to exact document character offsets."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., min_length=1)
    strategy: str = Field(..., min_length=1)
    kind: DamageKind
    severity: DamageSeverity
    cut_char: int = Field(..., ge=0)
    block_start: int | None = Field(default=None, ge=0)
    block_end: int | None = Field(default=None, ge=0)
    chunk_ids: list[str] = Field(default_factory=list)
    explanation: str


class StrategyAuditReport(BaseModel):
    """Aggregate structural audit metrics and damage score for one chunking strategy.

    Composite damage_score formula (0.0 = zero structural damage):
        broken_tables * 10.0
        + split_code_blocks * 8.0
        + orphaned_headings * 5.0
        + mid_sentence_cuts * 2.0
        + oversized_chunks * 2.0
        + tiny_chunks * 1.0
    """

    model_config = ConfigDict(frozen=True)

    strategy: str
    chunk_size: int
    chunk_overlap: int
    total_docs: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    avg_chars: float = Field(..., ge=0.0)
    min_chars: int = Field(..., ge=0)
    max_chars: int = Field(..., ge=0)
    median_chars: float = Field(..., ge=0.0)
    avg_est_tokens: float = Field(..., ge=0.0)
    broken_tables: int = Field(..., ge=0)
    total_tables: int = Field(..., ge=0)
    split_code_blocks: int = Field(..., ge=0)
    total_code_blocks: int = Field(..., ge=0)
    orphaned_headings: int = Field(..., ge=0)
    total_headings: int = Field(..., ge=0)
    mid_sentence_cuts: int = Field(..., ge=0)
    tiny_chunks: int = Field(..., ge=0)
    oversized_chunks: int = Field(..., ge=0)
    damage_score: float = Field(..., ge=0.0)
    events: list[DamageEvent] = Field(default_factory=list)


class RetrievedHit(BaseModel):
    """A single ranked retrieval hit anchored to a Chunk's exact document offsets."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    rank: int = Field(..., ge=1)
    score: float
    retriever: str = Field(..., min_length=1)
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)
    component_ranks: dict[str, int] = Field(default_factory=dict)
    component_scores: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_hit(self) -> RetrievedHit:
        if not math.isfinite(self.score):
            raise ValueError(f"RetrievedHit score must be finite, got {self.score!r}.")
        for comp_name, comp_score in self.component_scores.items():
            if not math.isfinite(comp_score):
                raise ValueError(
                    f"RetrievedHit component score '{comp_name}' must be finite, "
                    f"got {comp_score!r}."
                )
        for comp_name, comp_rank in self.component_ranks.items():
            if comp_rank < 1:
                raise ValueError(
                    f"RetrievedHit component rank '{comp_name}' must be >= 1, got {comp_rank}."
                )
        if self.start_char > self.end_char:
            raise ValueError(
                "RetrievedHit start_char "
                f"({self.start_char}) must be <= end_char ({self.end_char})."
            )
        return self
