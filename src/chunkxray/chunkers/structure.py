"""Structure-aware chunker preserving headings, atomic tables, and code fences."""

from __future__ import annotations

from chunkxray.chunkers.base import BaseChunker, build_chunk
from chunkxray.chunkers.recursive import recursive_split_spans
from chunkxray.ingest.blocks import (
    _parse_heading_level,
    find_sentence_spans,
    scan_structural_blocks,
)
from chunkxray.models import BlockKind, Chunk, Document, StructuralBlock

_PROSE_FALLBACK_SEPARATORS: tuple[str, ...] = ("\n", " ", "")


def _clean_heading_text(raw_heading: str) -> str:
    """Strip ATX '#' markers and surrounding whitespace from a heading line."""
    return raw_heading.strip().lstrip("#").strip().rstrip("#").strip()


def _line_spans_in_range(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return exact (start_char, end_char) spans for each line in text[start:end]."""
    if start >= end:
        return []
    spans: list[tuple[int, int]] = []
    cursor = start
    for raw_line in text[start:end].split("\n"):
        line_len = len(raw_line)
        spans.append((cursor, cursor + line_len))
        cursor += line_len + 1
    return spans


def _format_context_prefix(
    heading_path: list[str],
    chunk_text: str,
    include_heading_context: bool,
    extra_prefix: str = "",
) -> str:
    """Build context_prefix from active heading breadcrumbs and optional block headers."""
    parts: list[str] = []
    if include_heading_context and heading_path:
        first_line = chunk_text.split("\n", 1)[0]
        first_heading_level = _parse_heading_level(first_line)
        already_shows_full_path = (
            len(heading_path) == 1
            and first_heading_level is not None
            and _clean_heading_text(first_line) == heading_path[0]
        )
        if not already_shows_full_path:
            parts.append(f"[Section: {' > '.join(heading_path)}]")
    if extra_prefix:
        parts.append(extra_prefix)
    return "\n".join(parts)


class StructureAwareChunker(BaseChunker):
    """Preserves Markdown headings, tables, code fences, and section breadcrumbs."""

    name = "structure"

    def _emit_chunk(
        self,
        doc: Document,
        chunks: list[Chunk],
        start_char: int,
        end_char: int,
        heading_path: list[str],
        *,
        extra_prefix: str = "",
        split_table_with_header: bool = False,
    ) -> None:
        raw_slice = doc.text[start_char:end_char]
        context_prefix = _format_context_prefix(
            heading_path,
            raw_slice,
            self.config.include_heading_context,
            extra_prefix=extra_prefix,
        )
        built = build_chunk(
            doc,
            self.name,
            len(chunks),
            start_char,
            end_char,
            context_prefix=context_prefix,
            heading_path=heading_path,
            split_table_with_header=split_table_with_header,
        )
        if built is not None:
            chunks.append(built)

    def _emit_giant_table(
        self,
        doc: Document,
        chunks: list[Chunk],
        block: StructuralBlock,
        heading_path: list[str],
        pending_head_start: int | None,
    ) -> None:
        """Split an oversized GFM table strictly along row boundaries with repeated headers."""
        lines = _line_spans_in_range(doc.text, block.start_char, block.end_char)
        if len(lines) < 3:
            start = pending_head_start if pending_head_start is not None else block.start_char
            self._emit_chunk(doc, chunks, start, block.end_char, heading_path)
            return

        header_line = lines[0]
        sep_line = lines[1]
        data_lines = lines[2:]
        table_header_text = doc.text[header_line[0] : sep_line[1]]
        chunk_size = self.config.chunk_size

        first_start = pending_head_start if pending_head_start is not None else header_line[0]
        j = 0
        while j + 1 < len(data_lines) and (data_lines[j + 1][1] - first_start) <= chunk_size:
            j += 1
        self._emit_chunk(doc, chunks, first_start, data_lines[j][1], heading_path)

        idx = j + 1
        while idx < len(data_lines):
            row_start = data_lines[idx][0]
            k = idx
            while k + 1 < len(data_lines) and (data_lines[k + 1][1] - row_start) <= chunk_size:
                k += 1
            self._emit_chunk(
                doc,
                chunks,
                row_start,
                data_lines[k][1],
                heading_path,
                extra_prefix=table_header_text,
                split_table_with_header=True,
            )
            idx = k + 1

    def _emit_giant_code_fence(
        self,
        doc: Document,
        chunks: list[Chunk],
        block: StructuralBlock,
        heading_path: list[str],
        pending_head_start: int | None,
    ) -> None:
        """Split an oversized code fence strictly along line boundaries."""
        lines = _line_spans_in_range(doc.text, block.start_char, block.end_char)
        if not lines:
            return

        opening_fence = doc.text[lines[0][0] : lines[0][1]]
        chunk_size = self.config.chunk_size

        idx = 0
        is_first = True
        while idx < len(lines):
            seg_start = (
                pending_head_start
                if (is_first and pending_head_start is not None)
                else lines[idx][0]
            )
            j = idx
            while j + 1 < len(lines) and (lines[j + 1][1] - seg_start) <= chunk_size:
                j += 1

            seg_end = lines[j][1]
            extra = "" if is_first else opening_fence
            self._emit_chunk(doc, chunks, seg_start, seg_end, heading_path, extra_prefix=extra)
            is_first = False
            idx = j + 1

    def _emit_prose_or_list_spans(
        self,
        doc: Document,
        chunks: list[Chunk],
        block: StructuralBlock,
        heading_path: list[str],
        pending_head_start: int | None,
    ) -> None:
        """Split an oversized paragraph or list along sentence/line spans keeping heading bound."""
        chunk_size = self.config.chunk_size
        if block.kind is BlockKind.LIST:
            raw_spans = [
                (s, e)
                for s, e in _line_spans_in_range(doc.text, block.start_char, block.end_char)
                if doc.text[s:e].strip()
            ]
        else:
            raw_spans = find_sentence_spans(doc.text[block.start_char : block.end_char])
            raw_spans = [(block.start_char + s, block.start_char + e) for s, e in raw_spans]

        spans: list[tuple[int, int]] = []
        for s_start, s_end in raw_spans:
            if s_end - s_start <= chunk_size:
                spans.append((s_start, s_end))
            else:
                spans.extend(
                    recursive_split_spans(
                        doc.text,
                        s_start,
                        s_end,
                        chunk_size,
                        self.config.chunk_overlap,
                        _PROSE_FALLBACK_SEPARATORS,
                    )
                )

        if not spans:
            if pending_head_start is not None:
                self._emit_chunk(doc, chunks, pending_head_start, block.end_char, heading_path)
            return

        idx = 0
        is_first = True
        while idx < len(spans):
            seg_start = (
                pending_head_start
                if (is_first and pending_head_start is not None)
                else spans[idx][0]
            )
            j = idx
            while j + 1 < len(spans) and (spans[j + 1][1] - seg_start) <= chunk_size:
                j += 1
            self._emit_chunk(doc, chunks, seg_start, spans[j][1], heading_path)
            is_first = False
            idx = j + 1

    def chunk(self, doc: Document) -> list[Chunk]:
        """Partition *doc* using structural blocks while preserving headings and atomic units."""
        if not doc.text.strip():
            return []

        blocks = doc.blocks if doc.blocks else scan_structural_blocks(doc.text, doc.pages)
        if not blocks:
            return []

        chunks: list[Chunk] = []
        heading_stack: list[tuple[int, str]] = []
        buf_start: int | None = None
        buf_end: int | None = None
        buf_has_body = False
        buf_heading_path: list[str] = []
        chunk_size = self.config.chunk_size
        max_atomic = self.config.resolved_max_atomic_chars

        def current_path() -> list[str]:
            return [title for _, title in heading_stack]

        def flush_buffer() -> None:
            nonlocal buf_start, buf_end, buf_has_body, buf_heading_path
            if buf_start is not None and buf_end is not None:
                self._emit_chunk(doc, chunks, buf_start, buf_end, buf_heading_path)
            buf_start = None
            buf_end = None
            buf_has_body = False
            buf_heading_path = []

        for block in blocks:
            if block.kind is BlockKind.HEADING:
                if buf_has_body:
                    flush_buffer()

                level = block.level if block.level is not None else 1
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_title = _clean_heading_text(doc.text[block.start_char : block.end_char])
                heading_stack.append((level, heading_title))

                if buf_start is None:
                    buf_start = block.start_char
                buf_end = block.end_char
                buf_heading_path = current_path()
                continue

            if block.kind in (BlockKind.TABLE, BlockKind.CODE_FENCE):
                block_len = block.end_char - block.start_char
                if block_len <= max_atomic:
                    if buf_start is not None and (block.end_char - buf_start) <= chunk_size:
                        buf_end = block.end_char
                        buf_has_body = True
                        buf_heading_path = current_path()
                    else:
                        if buf_has_body:
                            flush_buffer()
                        if buf_start is None:
                            buf_start = block.start_char
                        buf_end = block.end_char
                        buf_has_body = True
                        buf_heading_path = current_path()
                        if (buf_end - buf_start) >= chunk_size:
                            flush_buffer()
                else:
                    if buf_has_body:
                        flush_buffer()
                    pending_head = (
                        buf_start if (buf_start is not None and not buf_has_body) else None
                    )
                    buf_start = None
                    buf_end = None
                    buf_has_body = False
                    buf_heading_path = []
                    if block.kind is BlockKind.TABLE:
                        self._emit_giant_table(doc, chunks, block, current_path(), pending_head)
                    else:
                        self._emit_giant_code_fence(
                            doc, chunks, block, current_path(), pending_head
                        )
                continue

            # PARAGRAPH or LIST
            if buf_start is not None and (block.end_char - buf_start) <= chunk_size:
                buf_end = block.end_char
                buf_has_body = True
                buf_heading_path = current_path()
                continue

            if buf_has_body:
                flush_buffer()

            block_len = block.end_char - block.start_char
            if buf_start is not None and (block.end_char - buf_start) <= chunk_size:
                buf_end = block.end_char
                buf_has_body = True
                buf_heading_path = current_path()
            elif buf_start is None and block_len <= chunk_size:
                buf_start = block.start_char
                buf_end = block.end_char
                buf_has_body = True
                buf_heading_path = current_path()
            else:
                pending_head = buf_start if (buf_start is not None and not buf_has_body) else None
                buf_start = None
                buf_end = None
                buf_has_body = False
                buf_heading_path = []
                self._emit_prose_or_list_spans(doc, chunks, block, current_path(), pending_head)

        if buf_start is not None and buf_end is not None:
            flush_buffer()

        return chunks
