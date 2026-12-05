"""Deterministic structural block and sentence-boundary scanner."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chunkxray.models import BlockKind, PageSpan, StructuralBlock

_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})(?:[ \t]+.*|[ \t]*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])[ \t]+")
_LIST_CONT_RE = re.compile(r"^(?:[ \t]{2,}|\t)\S")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")

_ABBREVIATIONS = frozenset(
    {
        "e.g.",
        "i.e.",
        "etc.",
        "vs.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "prof.",
        "sr.",
        "jr.",
        "inc.",
        "ltd.",
        "fig.",
        "eq.",
        "sec.",
        "no.",
        "vol.",
        "pp.",
        "st.",
        "u.s.",
        "u.k.",
        "a.m.",
        "p.m.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
    }
)


@dataclass(frozen=True)
class _LineSpan:
    """Line content paired with its exact [start, end) character offsets."""

    text: str
    start: int
    end: int


def _index_lines(text: str) -> list[_LineSpan]:
    """Split normalized '\\n' text into lines with exact character offsets."""
    if not text:
        return []
    spans: list[_LineSpan] = []
    cursor = 0
    for raw_line in text.split("\n"):
        line_len = len(raw_line)
        spans.append(_LineSpan(text=raw_line, start=cursor, end=cursor + line_len))
        cursor += line_len + 1
    return spans


def _lookup_page(pos: int, pages: list[PageSpan]) -> int | None:
    """Return the 1-based page number containing *pos*, if available."""
    for page in pages:
        if page.start_char <= pos < page.end_char:
            return page.page_number
    for page in pages:
        if page.start_char <= pos <= page.end_char:
            return page.page_number
    return None


def _parse_fence_open(line: str) -> tuple[str, int] | None:
    """Return (fence_char, fence_len) if *line* opens a fenced code block."""
    match = _FENCE_OPEN_RE.match(line)
    if match is None:
        return None
    marker, info = match.group(1), match.group(2)
    fence_char = marker[0]
    if fence_char == "`" and "`" in info:
        return None
    return fence_char, len(marker)


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if *line* closes an active fenced code block."""
    stripped = line.lstrip(" ")
    leading_spaces = len(line) - len(stripped)
    if leading_spaces > 3 or not stripped.startswith(fence_char * fence_len):
        return False
    idx = 0
    while idx < len(stripped) and stripped[idx] == fence_char:
        idx += 1
    return stripped[idx:].strip() == ""


def _parse_heading_level(line: str) -> int | None:
    """Return heading level 1..6 if *line* is an ATX heading, else None."""
    match = _HEADING_RE.match(line)
    if match is None:
        return None
    return len(match.group(1))


def _is_table_row(line: str) -> bool:
    """Return True if *line* looks like a GFM pipe-delimited table row."""
    stripped = line.strip()
    return bool(stripped) and "|" in stripped


def _is_table_separator(line: str) -> bool:
    """Return True if *line* is a valid GFM table delimiter row (e.g. '| --- | :---: |')."""
    stripped = line.strip()
    if "|" not in stripped:
        return False
    parts = stripped.split("|")
    if stripped.startswith("|"):
        parts = parts[1:]
    if stripped.endswith("|") and parts:
        parts = parts[:-1]
    if not parts:
        return False
    cells = [cell.strip() for cell in parts]
    return all(bool(cell) and _TABLE_SEP_CELL_RE.match(cell) is not None for cell in cells)


def _is_table_start(lines: list[_LineSpan], idx: int) -> bool:
    """Return True if a GFM table (header + separator + >=1 data row) begins at *idx*."""
    if idx + 2 >= len(lines):
        return False
    header = lines[idx].text
    sep = lines[idx + 1].text
    first_data = lines[idx + 2].text
    if _parse_fence_open(header) is not None or _parse_heading_level(header) is not None:
        return False
    if not _is_table_row(header) or not _is_table_separator(sep):
        return False
    return (
        _is_table_row(first_data)
        and _parse_fence_open(first_data) is None
        and _parse_heading_level(first_data) is None
    )


def _is_list_start(line: str) -> bool:
    """Return True if *line* begins a bullet or ordered list item."""
    return _LIST_ITEM_RE.match(line) is not None


def scan_structural_blocks(text: str, pages: list[PageSpan]) -> list[StructuralBlock]:
    """Scan normalized document *text* into ordered, non-overlapping StructuralBlocks."""
    lines = _index_lines(text)
    if not lines:
        return []

    blocks: list[StructuralBlock] = []
    n = len(lines)
    i = 0

    while i < n:
        current = lines[i]
        if not current.text.strip():
            i += 1
            continue

        fence = _parse_fence_open(current.text)
        if fence is not None:
            fence_char, fence_len = fence
            start_char = current.start
            end_char = current.end
            j = i + 1
            while j < n:
                candidate = lines[j]
                if candidate.text != "" or j < n - 1:
                    end_char = candidate.end
                if _is_fence_close(candidate.text, fence_char, fence_len):
                    end_char = candidate.end
                    j += 1
                    break
                j += 1
            blocks.append(
                StructuralBlock(
                    kind=BlockKind.CODE_FENCE,
                    start_char=start_char,
                    end_char=end_char,
                    page_number=_lookup_page(start_char, pages),
                )
            )
            i = j
            continue

        heading_level = _parse_heading_level(current.text)
        if heading_level is not None:
            blocks.append(
                StructuralBlock(
                    kind=BlockKind.HEADING,
                    start_char=current.start,
                    end_char=current.end,
                    level=heading_level,
                    page_number=_lookup_page(current.start, pages),
                )
            )
            i += 1
            continue

        if _is_table_start(lines, i):
            start_char = current.start
            j = i + 2
            end_char = lines[j].end
            j += 1
            while j < n:
                row_text = lines[j].text
                if (
                    not _is_table_row(row_text)
                    or _parse_fence_open(row_text) is not None
                    or _parse_heading_level(row_text) is not None
                ):
                    break
                end_char = lines[j].end
                j += 1
            blocks.append(
                StructuralBlock(
                    kind=BlockKind.TABLE,
                    start_char=start_char,
                    end_char=end_char,
                    page_number=_lookup_page(start_char, pages),
                )
            )
            i = j
            continue

        if _is_list_start(current.text):
            start_char = current.start
            end_char = current.end
            j = i + 1
            while j < n:
                nxt = lines[j].text
                if not nxt.strip():
                    break
                if (
                    _parse_fence_open(nxt) is not None
                    or _parse_heading_level(nxt) is not None
                    or _is_table_start(lines, j)
                ):
                    break
                if _is_list_start(nxt) or _LIST_CONT_RE.match(nxt) is not None:
                    end_char = lines[j].end
                    j += 1
                    continue
                break
            blocks.append(
                StructuralBlock(
                    kind=BlockKind.LIST,
                    start_char=start_char,
                    end_char=end_char,
                    page_number=_lookup_page(start_char, pages),
                )
            )
            i = j
            continue

        start_char = current.start
        end_char = current.end
        j = i + 1
        while j < n:
            nxt = lines[j].text
            if not nxt.strip():
                break
            if (
                _parse_fence_open(nxt) is not None
                or _parse_heading_level(nxt) is not None
                or _is_table_start(lines, j)
                or _is_list_start(nxt)
            ):
                break
            end_char = lines[j].end
            j += 1
        blocks.append(
            StructuralBlock(
                kind=BlockKind.PARAGRAPH,
                start_char=start_char,
                end_char=end_char,
                page_number=_lookup_page(start_char, pages),
            )
        )
        i = j

    return blocks


def _preceding_token(segment: str, dot_idx: int) -> str:
    """Extract the whitespace-delimited token ending at *dot_idx* (stripped of open brackets)."""
    start = dot_idx
    while start > 0 and not segment[start - 1].isspace():
        start -= 1
    token = segment[start : dot_idx + 1]
    return token.lstrip("([{\"'").lower()


def _split_prose_sentences(segment: str, base_offset: int) -> list[tuple[int, int]]:
    """Split a prose *segment* into trimmed sentence (start_char, end_char) spans."""
    spans: list[tuple[int, int]] = []
    n = len(segment)
    sent_start = 0
    i = 0

    while i < n:
        ch = segment[i]
        if ch not in ".!?":
            i += 1
            continue

        if ch == ".":
            if i + 1 < n and segment[i + 1] == ".":
                while i + 1 < n and segment[i + 1] == ".":
                    i += 1
                i += 1
                continue
            if i > 0 and i + 1 < n and segment[i - 1].isdigit() and segment[i + 1].isdigit():
                i += 1
                continue
            if i + 1 < n and not segment[i + 1].isspace() and segment[i + 1] not in "\"')]":
                i += 1
                continue
            token = _preceding_token(segment, i)
            if token in _ABBREVIATIONS:
                i += 1
                continue

        end_idx = i + 1
        while end_idx < n and segment[end_idx] in "\"')]":
            end_idx += 1

        if end_idx < n and not segment[end_idx].isspace():
            i += 1
            continue

        raw_slice = segment[sent_start:end_idx]
        ltrim = len(raw_slice) - len(raw_slice.lstrip())
        rtrim = len(raw_slice) - len(raw_slice.rstrip())
        abs_start = base_offset + sent_start + ltrim
        abs_end = base_offset + end_idx - rtrim
        if abs_start < abs_end:
            spans.append((abs_start, abs_end))

        while end_idx < n and segment[end_idx].isspace():
            end_idx += 1
        sent_start = end_idx
        i = end_idx

    if sent_start < n:
        tail = segment[sent_start:n]
        ltrim = len(tail) - len(tail.lstrip())
        rtrim = len(tail) - len(tail.rstrip())
        abs_start = base_offset + sent_start + ltrim
        abs_end = base_offset + n - rtrim
        if abs_start < abs_end:
            spans.append((abs_start, abs_end))

    return spans


def find_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Find sentence (start_char, end_char) spans without splitting code fences or tables."""
    if not text:
        return []

    blocks = scan_structural_blocks(text, pages=[])
    spans: list[tuple[int, int]] = []

    for block in blocks:
        if block.kind in (BlockKind.CODE_FENCE, BlockKind.TABLE):
            spans.append((block.start_char, block.end_char))
            continue
        segment = text[block.start_char : block.end_char]
        spans.extend(_split_prose_sentences(segment, block.start_char))

    return spans
