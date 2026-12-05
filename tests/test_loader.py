"""Unit tests for the safe Markdown and plain-text document loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from chunkxray.ingest.loader import load_documents
from chunkxray.models import DocFormat


def test_load_single_markdown_file_and_crlf_normalization(tmp_path: Path) -> None:
    """Single file loader normalizes CRLF and UTF-8 BOM to deterministic LF offsets."""
    md_file = tmp_path / "readme.md"
    raw = "\ufeff# Heading\r\nFirst line.\r\nSecond line.\r\n"
    md_file.write_bytes(raw.encode("utf-8"))

    bundle = load_documents(md_file)
    assert len(bundle.documents) == 1
    assert bundle.skipped == []

    doc = bundle.documents[0]
    assert doc.doc_id == "readme.md"
    assert doc.format is DocFormat.MARKDOWN
    assert "\r" not in doc.text
    assert doc.text == "# Heading\nFirst line.\nSecond line.\n"
    assert doc.char_count == len(doc.text)
    assert doc.line_count == 3
    assert doc.word_count == 6
    assert len(doc.pages) == 1
    assert doc.pages[0].start_char == 0
    assert doc.pages[0].end_char == doc.char_count


def test_load_nested_directory_deterministic_posix_ids(tmp_path: Path) -> None:
    """Directory ingestion sorts deterministically and uses POSIX '/' in doc_id."""
    (tmp_path / "b_dir").mkdir()
    (tmp_path / "a_dir" / "sub").mkdir(parents=True)

    (tmp_path / "z_top.txt").write_text("top file", encoding="utf-8")
    (tmp_path / "b_dir" / "notes.markdown").write_text("# B notes", encoding="utf-8")
    (tmp_path / "a_dir" / "sub" / "intro.md").write_text("# Intro", encoding="utf-8")

    bundle = load_documents(tmp_path)
    assert bundle.skipped == []
    assert [doc.doc_id for doc in bundle.documents] == [
        "a_dir/sub/intro.md",
        "b_dir/notes.markdown",
        "z_top.txt",
    ]
    assert [doc.format for doc in bundle.documents] == [
        DocFormat.MARKDOWN,
        DocFormat.MARKDOWN,
        DocFormat.TEXT,
    ]


def test_load_empty_zero_byte_file(tmp_path: Path) -> None:
    """Zero-byte supported files load gracefully with zero counts."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")

    bundle = load_documents(empty_file)
    assert bundle.skipped == []
    assert len(bundle.documents) == 1
    doc = bundle.documents[0]
    assert doc.text == ""
    assert doc.char_count == 0
    assert doc.line_count == 0
    assert doc.word_count == 0
    assert doc.pages[0].start_char == 0
    assert doc.pages[0].end_char == 0


def test_skip_oversized_invalid_utf8_pdf_and_unsupported(tmp_path: Path) -> None:
    """Oversized, invalid UTF-8, NUL-byte, PDF, and unknown extensions are skipped safely."""
    (tmp_path / "valid.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "huge.txt").write_bytes(b"a" * (1024 * 1024 + 10))
    (tmp_path / "bad_utf8.txt").write_bytes(b"\xff\xfe\x00\x80\x81")
    (tmp_path / "nul_byte.md").write_bytes(b"hello\x00world")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 dummy")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")

    bundle = load_documents(tmp_path, max_file_mb=1)
    assert [doc.doc_id for doc in bundle.documents] == ["valid.txt"]

    reasons_by_path = {w.path: w.reason for w in bundle.skipped}
    assert "max_file_mb" in reasons_by_path["huge.txt"]
    assert "Invalid UTF-8" in reasons_by_path["bad_utf8.txt"]
    assert "Binary NUL" in reasons_by_path["nul_byte.md"]
    assert "Failed to parse PDF" in reasons_by_path["broken.pdf"]
    assert "Unsupported file extension" in reasons_by_path["image.png"]


def test_skip_symlinks_without_following(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Symlinked paths are skipped safely and recorded as warnings."""
    flagged = tmp_path / "linked.md"
    flagged.write_text("# Target", encoding="utf-8")
    normal = tmp_path / "real.md"
    normal.write_text("# Real", encoding="utf-8")

    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name == "linked.md":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

    bundle = load_documents(tmp_path)
    assert [doc.doc_id for doc in bundle.documents] == ["real.md"]
    assert len(bundle.skipped) == 1
    assert bundle.skipped[0].path == "linked.md"
    assert "symlink" in bundle.skipped[0].reason.lower()


def test_nonexistent_path_and_invalid_max_size_raise(tmp_path: Path) -> None:
    """Missing paths and invalid max_file_mb raise explicit exceptions."""
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing_folder")

    sample = tmp_path / "doc.txt"
    sample.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="max_file_mb"):
        load_documents(sample, max_file_mb=0)
