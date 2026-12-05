"""Offset-preserving hierarchical recursive character chunker."""

from __future__ import annotations

from chunkxray.chunkers.base import BaseChunker, build_chunk, trim_whitespace_span
from chunkxray.models import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def split_span_hard(
    start: int, end: int, chunk_size: int, chunk_overlap: int
) -> list[tuple[int, int]]:
    """Slice an unbroken [start, end) span into non-empty sub-spans <= chunk_size."""
    if start >= end:
        return []
    if end - start <= chunk_size:
        return [(start, end)]

    piece_len = min(chunk_overlap, chunk_size - chunk_overlap) if chunk_overlap > 0 else chunk_size
    pieces: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        nxt = min(pos + piece_len, end)
        pieces.append((pos, nxt))
        pos = nxt
    return pieces


def recursive_split_spans(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[tuple[int, int]]:
    """Recursively decompose [start, end) into trimmed spans each <= chunk_size."""
    t_start, t_end = trim_whitespace_span(text, start, end)
    if t_start >= t_end:
        return []
    if t_end - t_start <= chunk_size:
        return [(t_start, t_end)]

    for sep_idx, sep in enumerate(separators):
        if sep == "":
            return split_span_hard(t_start, t_end, chunk_size, chunk_overlap)

        if text.find(sep, t_start, t_end) == -1:
            continue

        raw_pieces: list[tuple[int, int]] = []
        cursor = t_start
        sep_len = len(sep)
        while cursor < t_end:
            hit = text.find(sep, cursor, t_end)
            if hit == -1:
                raw_pieces.append((cursor, t_end))
                break
            piece_end = hit + sep_len
            raw_pieces.append((cursor, piece_end))
            cursor = piece_end

        if len(raw_pieces) <= 1:
            continue

        remaining = separators[sep_idx + 1 :]
        result: list[tuple[int, int]] = []
        for p_start, p_end in raw_pieces:
            pt_start, pt_end = trim_whitespace_span(text, p_start, p_end)
            if pt_start >= pt_end:
                continue
            if pt_end - pt_start <= chunk_size:
                result.append((pt_start, pt_end))
            else:
                result.extend(
                    recursive_split_spans(
                        text,
                        pt_start,
                        pt_end,
                        chunk_size,
                        chunk_overlap,
                        remaining,
                    )
                )
        return result

    return split_span_hard(t_start, t_end, chunk_size, chunk_overlap)


def pack_spans_with_overlap(
    doc: Document,
    strategy: str,
    spans: list[tuple[int, int]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Merge ordered atomic spans up to *chunk_size* with span-aligned overlap."""
    if not spans:
        return []

    chunks: list[Chunk] = []
    n = len(spans)
    i = 0

    while i < n:
        group_start = spans[i][0]
        j = i
        while j + 1 < n and (spans[j + 1][1] - group_start) <= chunk_size:
            j += 1

        built = build_chunk(doc, strategy, len(chunks), spans[i][0], spans[j][1])
        if built is not None:
            chunks.append(built)

        if j + 1 >= n:
            break

        next_i = j + 1
        if chunk_overlap > 0:
            while next_i - 1 > i and (spans[j][1] - spans[next_i - 1][0]) <= chunk_overlap:
                next_i -= 1

        i = next_i

    return chunks


class RecursiveChunker(BaseChunker):
    """Hierarchically splits on paragraphs, lines, sentences, and words keeping offsets."""

    name = "recursive"

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split *doc* recursively and merge atomic pieces up to chunk_size."""
        if not doc.text:
            return []

        spans = recursive_split_spans(
            doc.text,
            0,
            len(doc.text),
            self.config.chunk_size,
            self.config.chunk_overlap,
        )
        return pack_spans_with_overlap(
            doc,
            self.name,
            spans,
            self.config.chunk_size,
            self.config.chunk_overlap,
        )
