"""Unit tests for the Structural Damage Auditor (damage.py)."""

from __future__ import annotations

from chunkxray.audit import (
    DamageKind,
    audit_corpus,
    audit_document_chunks,
    compute_damage_score,
)
from chunkxray.chunkers import ChunkerConfig, StructureAwareChunker
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import Chunk, DocFormat, Document, PageSpan


def _make_doc(text: str, doc_id: str = "audit_doc.md") -> Document:
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages)
    return Document(
        doc_id=doc_id,
        source_path=f"D:/synthetic/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=pages,
        blocks=blocks,
    )


def test_audit_corpus_structure_dramatically_beats_fixed() -> None:
    """Fixed chunking incurs heavy structural damage while structure scores zero."""
    doc_text = (
        "# System Overview\n\n"
        "ChunkXRay slices documents into clean retrieval units while checking structural "
        "integrity across headings, tables, and code blocks. Every boundary is measured.\n\n"
        "| Component | Latency | Throughput | Notes |\n"
        "| --- | --- | --- | --- |\n"
        "| Ingest | 12 ms | 80 docs/s | PyMuPDF layout mode |\n"
        "| Slicer | 4 ms | 400 docs/s | Exact char offsets |\n"
        "| Auditor | 2 ms | 900 docs/s | Zero external calls |\n\n"
        "## Implementation Sample\n\n"
        "```python\n"
        "# Keep this entire function inside one chunk\n"
        "def verify_offsets(doc_text: str, start: int, end: int) -> bool:\n"
        "    slice_val = doc_text[start:end]\n"
        "    return len(slice_val) == (end - start)\n"
        "```\n\n"
        "Final summary sentence explains that structure-aware chunking prevents broken blocks."
    )
    doc = _make_doc(doc_text)
    config = ChunkerConfig(chunk_size=160, chunk_overlap=20)
    reports = audit_corpus(
        [doc], ["fixed", "recursive", "sentence", "structure"], config, min_healthy_chars=40
    )

    by_strategy = {r.strategy: r for r in reports}
    fixed = by_strategy["fixed"]
    structure = by_strategy["structure"]

    assert fixed.broken_tables >= 1
    assert fixed.split_code_blocks >= 1
    assert fixed.mid_sentence_cuts >= 1
    assert fixed.total_tables == 1
    assert fixed.total_code_blocks == 1
    assert fixed.total_headings == 2

    assert structure.broken_tables == 0
    assert structure.split_code_blocks == 0
    assert structure.orphaned_headings == 0
    assert structure.mid_sentence_cuts == 0
    assert structure.damage_score < fixed.damage_score
    assert reports[0].strategy == "structure"


def test_orphaned_heading_precision_and_cut_char() -> None:
    """A chunk ending immediately after a heading triggers ORPHANED_HEADING."""
    text = "## Billing Rules\n\nInvoices are generated on the first day of every month."
    doc = _make_doc(text)
    heading_end = len("## Billing Rules")
    body_start = text.index("Invoices")

    c0 = Chunk(
        chunk_id="manual::audit_doc.md::c0000",
        doc_id=doc.doc_id,
        strategy="manual",
        chunk_index=0,
        start_char=0,
        end_char=heading_end,
        text=text[0:heading_end],
        page_numbers=[1],
        char_count=heading_end,
        word_count=3,
        est_tokens=4,
    )
    c1 = Chunk(
        chunk_id="manual::audit_doc.md::c0001",
        doc_id=doc.doc_id,
        strategy="manual",
        chunk_index=1,
        start_char=body_start,
        end_char=len(text),
        text=text[body_start:],
        page_numbers=[1],
        char_count=len(text) - body_start,
        word_count=11,
        est_tokens=15,
    )

    events = audit_document_chunks(
        doc, [c0, c1], ChunkerConfig(chunk_size=200, chunk_overlap=0), min_healthy_chars=10
    )
    orphan_events = [e for e in events if e.kind is DamageKind.ORPHANED_HEADING]
    assert len(orphan_events) == 1
    assert orphan_events[0].cut_char == heading_end
    assert orphan_events[0].chunk_ids == ["manual::audit_doc.md::c0000"]


def test_giant_table_clean_row_split_is_not_penalized() -> None:
    """Header-preserving row splits on giant tables do not trigger BROKEN_TABLE."""
    header = "| Tier | Price | Quota |"
    sep = "| --- | --- | --- |"
    rows = [f"| Plan-{i:02d} | ${i * 10} | {i * 100} GB |" for i in range(1, 22)]
    text = "# Plans\n\n" + "\n".join([header, sep, *rows])
    doc = _make_doc(text)

    config = ChunkerConfig(chunk_size=300, chunk_overlap=30, max_atomic_chars=450)
    chunks = StructureAwareChunker(config).chunk(doc)
    assert any(c.split_table_with_header for c in chunks)

    events = audit_document_chunks(doc, chunks, config, min_healthy_chars=40)
    assert not any(e.kind is DamageKind.BROKEN_TABLE for e in events)
    assert not any(e.kind is DamageKind.MID_SENTENCE_CUT for e in events)


def test_overlap_containment_and_tiny_whole_doc_negative_cases() -> None:
    """Overlap touching a table is NOT broken if another chunk contains it; tiny doc is safe."""
    table = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"
    text = f"Lead sentence here.\n\n{table}"
    doc = _make_doc(text)
    table_start = text.index("| A")
    # Chunk 0 overlaps start of table; Chunk 1 fully contains the entire table.
    c0 = Chunk(
        chunk_id="t::d::c0000",
        doc_id=doc.doc_id,
        strategy="t",
        chunk_index=0,
        start_char=0,
        end_char=table_start + 9,
        text=text[0 : table_start + 9],
        page_numbers=[1],
        char_count=table_start + 9,
        word_count=7,
        est_tokens=7,
    )
    c1 = Chunk(
        chunk_id="t::d::c0001",
        doc_id=doc.doc_id,
        strategy="t",
        chunk_index=1,
        start_char=table_start,
        end_char=len(text),
        text=text[table_start:],
        page_numbers=[1],
        char_count=len(text) - table_start,
        word_count=16,
        est_tokens=10,
    )
    events = audit_document_chunks(
        doc, [c0, c1], ChunkerConfig(chunk_size=200, chunk_overlap=20), min_healthy_chars=10
    )
    assert not any(e.kind is DamageKind.BROKEN_TABLE for e in events)

    # Tiny whole document (< 80 chars) must not emit TINY_CHUNK.
    tiny_doc = _make_doc("Short fifty-char synthetic document sentence.", doc_id="tiny.md")
    tiny_chunks = StructureAwareChunker(ChunkerConfig(chunk_size=100, chunk_overlap=10)).chunk(
        tiny_doc
    )
    tiny_events = audit_document_chunks(
        tiny_doc, tiny_chunks, ChunkerConfig(chunk_size=100, chunk_overlap=10), min_healthy_chars=80
    )
    assert not any(e.kind is DamageKind.TINY_CHUNK for e in tiny_events)


def test_oversized_chunk_and_damage_score_formula() -> None:
    """Oversized chunks are flagged and compute_damage_score matches weighted sum."""
    text = "Word " * 300
    doc = _make_doc(text)
    oversized = Chunk(
        chunk_id="big::d::c0000",
        doc_id=doc.doc_id,
        strategy="big",
        chunk_index=0,
        start_char=0,
        end_char=len(text) - 1,
        text=text[:-1],
        page_numbers=[1],
        char_count=len(text) - 1,
        word_count=300,
        est_tokens=375,
    )
    config = ChunkerConfig(chunk_size=200, chunk_overlap=20, max_atomic_chars=500)
    events = audit_document_chunks(doc, [oversized], config)
    assert any(e.kind is DamageKind.OVERSIZED_CHUNK for e in events)

    score = compute_damage_score(
        broken_tables=2,
        split_code_blocks=1,
        orphaned_headings=1,
        mid_sentence_cuts=3,
        tiny_chunks=2,
        oversized_chunks=1,
    )
    assert score == (2 * 10.0 + 1 * 8.0 + 1 * 5.0 + 3 * 2.0 + 1 * 2.0 + 2 * 1.0)
