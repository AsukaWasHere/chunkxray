"""Sentence-boundary chunker with sentence-level overlap."""

from __future__ import annotations

from chunkxray.chunkers.base import BaseChunker
from chunkxray.chunkers.recursive import pack_spans_with_overlap, recursive_split_spans
from chunkxray.ingest.blocks import find_sentence_spans
from chunkxray.models import Chunk, Document

_OVERSIZED_SENTENCE_SEPARATORS: tuple[str, ...] = ("\n", " ", "")


class SentenceChunker(BaseChunker):
    """Packs whole contiguous sentences up to chunk_size with sentence-level overlap."""

    name = "sentence"

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split *doc* along sentence spans while handling oversized single sentences."""
        if not doc.text:
            return []

        raw_spans = find_sentence_spans(doc.text)
        if not raw_spans:
            return []

        chunk_size = self.config.chunk_size
        chunk_overlap = self.config.chunk_overlap
        normalized_spans: list[tuple[int, int]] = []

        for s_start, s_end in raw_spans:
            if s_end - s_start <= chunk_size:
                normalized_spans.append((s_start, s_end))
            else:
                normalized_spans.extend(
                    recursive_split_spans(
                        doc.text,
                        s_start,
                        s_end,
                        chunk_size,
                        chunk_overlap,
                        _OVERSIZED_SENTENCE_SEPARATORS,
                    )
                )

        return pack_spans_with_overlap(
            doc,
            self.name,
            normalized_spans,
            chunk_size,
            chunk_overlap,
        )
