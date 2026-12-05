"""Tests for layout-aware offline PDF ingestion using dynamically generated PDFs."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from chunkxray.ingest.loader import load_documents
from chunkxray.models import BlockKind, DocFormat


def _create_synthetic_three_page_pdf(pdf_path: Path) -> None:
    """Create a 3-page synthetic PDF with headings, body text, and a drawn table."""
    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page One Title", fontsize=18)
        page1.insert_text((72, 110), "Alpha content on the opening page.", fontsize=11)

        page2 = pdf.new_page()
        page2.insert_text((72, 72), "Page Two Metrics", fontsize=18)
        rows = [["Strategy", "Recall"], ["Fixed", "0.75"], ["Structure", "0.95"]]
        x0, y0, col_w, row_h = 72, 110, 140, 24
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                rect = pymupdf.Rect(
                    x0 + c_idx * col_w,
                    y0 + r_idx * row_h,
                    x0 + (c_idx + 1) * col_w,
                    y0 + (r_idx + 1) * row_h,
                )
                page2.draw_rect(rect)
                page2.insert_text((rect.x0 + 6, rect.y0 + 16), cell, fontsize=10)

        page3 = pdf.new_page()
        page3.insert_text((72, 72), "Page Three Summary", fontsize=18)
        page3.insert_text((72, 110), "Closing remarks on page three.", fontsize=11)

        pdf.save(pdf_path)


def test_ingest_synthetic_three_page_pdf(tmp_path: Path) -> None:
    """Three-page synthetic PDF extracts ordered PageSpans, blocks, and closes handles."""
    pdf_path = tmp_path / "report.pdf"
    _create_synthetic_three_page_pdf(pdf_path)

    bundle = load_documents(pdf_path)
    assert bundle.skipped == []
    assert len(bundle.documents) == 1

    doc = bundle.documents[0]
    assert doc.doc_id == "report.pdf"
    assert doc.format is DocFormat.PDF
    assert len(doc.pages) == 3

    for idx in range(len(doc.pages)):
        span = doc.pages[idx]
        assert span.page_number == idx + 1
        assert 0 <= span.start_char < span.end_char <= len(doc.text)
        if idx > 0:
            assert doc.pages[idx - 1].end_char < span.start_char

    p1_text = doc.text[doc.pages[0].start_char : doc.pages[0].end_char]
    p2_text = doc.text[doc.pages[1].start_char : doc.pages[1].end_char]
    p3_text = doc.text[doc.pages[2].start_char : doc.pages[2].end_char]

    assert "Page One Title" in p1_text
    assert "Alpha content" in p1_text
    assert "Page Two Metrics" in p2_text
    assert "Strategy" in p2_text
    assert "Structure" in p2_text
    assert "Page Three Summary" in p3_text
    assert "Closing remarks" in p3_text

    assert any(b.kind is BlockKind.TABLE for b in doc.blocks)
    for block in doc.blocks:
        assert doc.text[block.start_char : block.end_char].strip() != ""

    # Verify Windows file handle was closed cleanly by unlinking immediately.
    pdf_path.unlink()
    assert not pdf_path.exists()


def test_corrupt_pdf_fails_safely_with_warning(tmp_path: Path) -> None:
    """Corrupt bytes with a .pdf extension produce an IngestWarning without crashing."""
    bad_pdf = tmp_path / "fake.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary stream 1234567890")

    bundle = load_documents(bad_pdf)
    assert bundle.documents == []
    assert len(bundle.skipped) == 1
    assert bundle.skipped[0].path == "fake.pdf"
    assert "Failed to parse PDF" in bundle.skipped[0].reason


def test_blank_scanned_pdf_triggers_warning(tmp_path: Path) -> None:
    """A PDF with zero extractable text produces a clear scanned-PDF warning."""
    blank_pdf = tmp_path / "scanned.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(blank_pdf)

    bundle = load_documents(blank_pdf)
    assert bundle.documents == []
    assert len(bundle.skipped) == 1
    assert bundle.skipped[0].path == "scanned.pdf"
    assert "scanned" in bundle.skipped[0].reason.lower()
    assert "ocr" in bundle.skipped[0].reason.lower()


def test_mixed_text_and_blank_pdf_page_warns(tmp_path: Path) -> None:
    """A PDF containing a blank page alongside text pages warns about that blank page."""
    mixed_pdf = tmp_path / "mixed.pdf"
    with pymupdf.open() as pdf:
        p1 = pdf.new_page()
        p1.insert_text((72, 72), "Readable page one.")
        pdf.new_page()
        pdf.save(mixed_pdf)

    bundle = load_documents(mixed_pdf)
    assert len(bundle.documents) == 1
    assert len(bundle.documents[0].pages) == 2
    assert len(bundle.skipped) == 1
    assert "page(s) [2]" in bundle.skipped[0].reason.lower()
