"""Naive fixed-size sliding window baseline chunker."""

from __future__ import annotations

from chunkxray.chunkers.base import BaseChunker, build_chunk, trim_whitespace_span
from chunkxray.models import Chunk, Document


class FixedWindowChunker(BaseChunker):
    """Slices document text blindly by character window and fixed overlap."""

    name = "fixed"

    def chunk(self, doc: Document) -> list[Chunk]:
        """Partition *doc* using a fixed character window stepping by size - overlap."""
        text_len = len(doc.text)
        if text_len == 0:
            return []

        chunks: list[Chunk] = []
        step = self.config.chunk_size - self.config.chunk_overlap
        pos = 0

        while pos < text_len:
            raw_end = min(pos + self.config.chunk_size, text_len)
            trimmed_start, trimmed_end = trim_whitespace_span(doc.text, pos, raw_end)

            if trimmed_start < trimmed_end:
                if chunks and trimmed_start <= chunks[-1].start_char:
                    if trimmed_end <= chunks[-1].end_char:
                        if raw_end == text_len:
                            break
                        pos += step
                        continue
                    trimmed_start = max(trimmed_start, chunks[-1].start_char + 1)

                built = build_chunk(doc, self.name, len(chunks), trimmed_start, trimmed_end)
                if built is not None:
                    chunks.append(built)

            if raw_end == text_len:
                break
            pos += step

        return chunks
