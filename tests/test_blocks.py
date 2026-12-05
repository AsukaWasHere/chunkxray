"""Unit tests for the deterministic structural block and sentence-boundary scanner."""

from __future__ import annotations

from chunkxray.ingest.blocks import find_sentence_spans, scan_structural_blocks
from chunkxray.models import BlockKind, PageSpan


def test_scan_structural_blocks_exact_slices_and_code_fence_safety() -> None:
    """Scanner extracts exact slices and ignores '#' comments inside code fences."""
    doc_text = (
        "# Architecture\n"
        "\n"
        "Intro paragraph line one.\n"
        "\n"
        "## Data Table\n"
        "\n"
        "| Metric | Value | Unit |\n"
        "| --- | :---: | ---: |\n"
        "| Recall | 0.92 | pct |\n"
        "| MRR | 0.85 | score |\n"
        "| NDCG | 0.88 | score |\n"
        "\n"
        "```python\n"
        "# This comment must NOT become a HEADING\n"
        "def score(x: float) -> float:\n"
        "    return x * 2.0\n"
        "```\n"
        "\n"
        "- First item\n"
        "- Second item\n"
    )
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(doc_text))]
    blocks = scan_structural_blocks(doc_text, pages)

    assert [b.kind for b in blocks] == [
        BlockKind.HEADING,
        BlockKind.PARAGRAPH,
        BlockKind.HEADING,
        BlockKind.TABLE,
        BlockKind.CODE_FENCE,
        BlockKind.LIST,
    ]
    assert blocks[0].level == 1
    assert blocks[2].level == 2
    assert all(b.page_number == 1 for b in blocks)

    assert doc_text[blocks[0].start_char : blocks[0].end_char] == "# Architecture"
    assert doc_text[blocks[1].start_char : blocks[1].end_char] == "Intro paragraph line one."
    assert doc_text[blocks[2].start_char : blocks[2].end_char] == "## Data Table"
    assert doc_text[blocks[3].start_char : blocks[3].end_char] == (
        "| Metric | Value | Unit |\n"
        "| --- | :---: | ---: |\n"
        "| Recall | 0.92 | pct |\n"
        "| MRR | 0.85 | score |\n"
        "| NDCG | 0.88 | score |"
    )
    assert doc_text[blocks[4].start_char : blocks[4].end_char] == (
        "```python\n"
        "# This comment must NOT become a HEADING\n"
        "def score(x: float) -> float:\n"
        "    return x * 2.0\n"
        "```"
    )
    assert doc_text[blocks[5].start_char : blocks[5].end_char] == "- First item\n- Second item"


def test_unclosed_code_fence_at_eof_does_not_crash() -> None:
    """An unclosed fenced code block extends cleanly to EOF without errors."""
    text = "# Title\n\n~~~bash\n# unclosed comment\necho ok\n"
    blocks = scan_structural_blocks(
        text, [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    )

    assert [b.kind for b in blocks] == [BlockKind.HEADING, BlockKind.CODE_FENCE]
    code_slice = text[blocks[1].start_char : blocks[1].end_char]
    assert code_slice == "~~~bash\n# unclosed comment\necho ok"


def test_multipage_block_page_assignment() -> None:
    """Blocks receive the 1-based page number matching their start offset."""
    page1 = "# Page One\n\nAlpha text."
    page2 = "## Page Two\n\nBeta text."
    full = f"{page1}\n\n{page2}"
    pages = [
        PageSpan(page_number=1, start_char=0, end_char=len(page1)),
        PageSpan(page_number=2, start_char=len(page1) + 2, end_char=len(full)),
    ]
    blocks = scan_structural_blocks(full, pages)
    assert [(b.kind, b.page_number) for b in blocks] == [
        (BlockKind.HEADING, 1),
        (BlockKind.PARAGRAPH, 1),
        (BlockKind.HEADING, 2),
        (BlockKind.PARAGRAPH, 2),
    ]


def test_find_sentence_spans_respects_abbreviations_versions_and_blocks() -> None:
    """Sentence splitter respects versions/abbreviations and avoids tables/code fences."""
    prose = "See v2.1.0 (e.g. page 3.5). Next sentence."
    spans = find_sentence_spans(prose)
    sentences = [prose[s:e] for s, e in spans]
    assert sentences == [
        "See v2.1.0 (e.g. page 3.5).",
        "Next sentence.",
    ]

    mixed = (
        "Dr. Smith tested v1.2.3 today. Results follow.\n\n"
        "| Item | Score |\n"
        "| --- | --- |\n"
        "| e.g. A | 3.14 |\n\n"
        "```python\n"
        "x = 1.5  # Dr. test. Next.\n"
        "```\n\n"
        "Final note!"
    )
    mixed_spans = find_sentence_spans(mixed)
    mixed_segments = [mixed[s:e] for s, e in mixed_spans]
    assert mixed_segments == [
        "Dr. Smith tested v1.2.3 today.",
        "Results follow.",
        "| Item | Score |\n| --- | --- |\n| e.g. A | 3.14 |",
        "```python\nx = 1.5  # Dr. test. Next.\n```",
        "Final note!",
    ]
