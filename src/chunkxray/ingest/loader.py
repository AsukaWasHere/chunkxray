"""Safe Markdown, plain-text, and layout-aware PDF document loader."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pymupdf

from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import (
    DocFormat,
    Document,
    IngestBundle,
    IngestWarning,
    PageSpan,
)

_MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
_TEXT_EXTENSIONS = frozenset({".txt"})
_PDF_EXTENSIONS = frozenset({".pdf"})


def _collect_files(root: Path, current: Path, skipped: list[IngestWarning]) -> list[Path]:
    """Recursively collect regular files under *current* without following symlinks."""
    discovered: list[Path] = []
    entries = sorted(current.iterdir(), key=lambda p: p.name)
    for entry in entries:
        rel_posix = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            skipped.append(IngestWarning(path=rel_posix, reason="Skipped symlink."))
            continue
        if entry.is_dir():
            discovered.extend(_collect_files(root, entry, skipped))
        elif entry.is_file():
            discovered.append(entry)
        else:
            skipped.append(IngestWarning(path=rel_posix, reason="Skipped non-regular file."))
    return discovered


def _extract_pdf_page_texts(pdf_doc: pymupdf.Document) -> list[str]:
    """Extract normalized per-page Markdown strings using PyMuPDF 2.x layout engine."""
    page_count = int(pdf_doc.page_count)
    to_markdown = getattr(pdf_doc, "to_markdown", None)
    if callable(to_markdown):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                raw_chunks = to_markdown(page_chunks=True, use_ocr=False)
            if isinstance(raw_chunks, list) and len(raw_chunks) == page_count:
                extracted: list[str] = []
                for chunk in raw_chunks:
                    raw_text = str(chunk.get("text", "")) if isinstance(chunk, dict) else ""
                    extracted.append(raw_text.replace("\r\n", "\n").replace("\r", "\n").strip())
                return extracted
        except NotImplementedError:
            pass

    fallback_pages: list[str] = []
    for idx in range(page_count):
        page = pdf_doc.load_page(idx)
        raw_text = str(page.get_text("text"))
        fallback_pages.append(raw_text.replace("\r\n", "\n").replace("\r", "\n").strip())
    return fallback_pages


def _load_pdf_file(
    file_path: Path,
    doc_id: str,
    skipped: list[IngestWarning],
) -> Document | None:
    """Open and extract a PDF into a Document with page-level offsets and blocks."""
    try:
        with pymupdf.open(file_path) as pdf_doc:
            if pdf_doc.is_encrypted or pdf_doc.needs_pass:
                skipped.append(
                    IngestWarning(
                        path=doc_id,
                        reason="Encrypted or password-protected PDF is not supported.",
                    )
                )
                return None

            if pdf_doc.page_count == 0:
                skipped.append(IngestWarning(path=doc_id, reason="PDF contains 0 pages."))
                return None

            page_texts = _extract_pdf_page_texts(pdf_doc)
            page_count = len(page_texts)
    except Exception as exc:
        skipped.append(IngestWarning(path=doc_id, reason=f"Failed to parse PDF: {exc}"))
        return None

    segments: list[str] = []
    pages: list[PageSpan] = []
    empty_pages: list[int] = []
    cursor = 0
    has_non_empty = False

    for page_idx, page_text in enumerate(page_texts):
        page_num = page_idx + 1
        if not page_text:
            empty_pages.append(page_num)
            pages.append(PageSpan(page_number=page_num, start_char=cursor, end_char=cursor))
            continue

        if has_non_empty:
            segments.append("\n\n")
            cursor += 2

        start_char = cursor
        end_char = cursor + len(page_text)
        segments.append(page_text)
        cursor = end_char
        has_non_empty = True
        pages.append(PageSpan(page_number=page_num, start_char=start_char, end_char=end_char))

    if not has_non_empty:
        skipped.append(
            IngestWarning(
                path=doc_id,
                reason=(
                    "Scanned/image-only PDF detected: 0 extractable characters across "
                    f"{page_count} page(s); OCR is required."
                ),
            )
        )
        return None

    if empty_pages:
        page_list = ", ".join(str(p) for p in empty_pages)
        skipped.append(
            IngestWarning(
                path=doc_id,
                reason=(
                    f"Scanned/image-only page(s) [{page_list}] have no extractable text layer."
                ),
            )
        )

    normalized = "".join(segments)
    blocks = scan_structural_blocks(normalized, pages)
    return Document(
        doc_id=doc_id,
        source_path=file_path.resolve().as_posix(),
        format=DocFormat.PDF,
        text=normalized,
        char_count=len(normalized),
        line_count=len(normalized.splitlines()),
        word_count=len(normalized.split()),
        pages=pages,
        blocks=blocks,
    )


def _load_single_file(
    file_path: Path,
    doc_id: str,
    max_bytes: int,
    skipped: list[IngestWarning],
) -> Document | None:
    """Validate, decode, and normalize one file into a Document, or record a warning."""
    suffix = file_path.suffix.lower()
    is_supported = (
        suffix in _MARKDOWN_EXTENSIONS or suffix in _TEXT_EXTENSIONS or suffix in _PDF_EXTENSIONS
    )
    if not is_supported:
        ext_label = suffix if suffix else "<none>"
        skipped.append(
            IngestWarning(path=doc_id, reason=f"Unsupported file extension '{ext_label}'.")
        )
        return None

    try:
        file_size = file_path.stat().st_size
    except OSError as exc:
        skipped.append(IngestWarning(path=doc_id, reason=f"Unable to stat file: {exc}"))
        return None

    if file_size > max_bytes:
        skipped.append(
            IngestWarning(
                path=doc_id,
                reason=f"File exceeds max_file_mb limit ({file_size} bytes > {max_bytes} bytes).",
            )
        )
        return None

    if suffix in _PDF_EXTENSIONS:
        return _load_pdf_file(file_path, doc_id, skipped)

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        skipped.append(IngestWarning(path=doc_id, reason=f"Failed to read file: {exc}"))
        return None

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        skipped.append(IngestWarning(path=doc_id, reason=f"Invalid UTF-8 content ({exc.reason})."))
        return None

    if "\x00" in decoded:
        skipped.append(IngestWarning(path=doc_id, reason="Binary NUL byte detected in text file."))
        return None

    normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")
    char_count = len(normalized)
    line_count = len(normalized.splitlines())
    word_count = len(normalized.split())
    doc_format = DocFormat.MARKDOWN if suffix in _MARKDOWN_EXTENSIONS else DocFormat.TEXT
    pages = [PageSpan(page_number=1, start_char=0, end_char=char_count)]
    blocks = scan_structural_blocks(normalized, pages)

    return Document(
        doc_id=doc_id,
        source_path=file_path.resolve().as_posix(),
        format=doc_format,
        text=normalized,
        char_count=char_count,
        line_count=line_count,
        word_count=word_count,
        pages=pages,
        blocks=blocks,
    )


def load_documents(target: Path, *, max_file_mb: int = 50) -> IngestBundle:
    """Load supported Markdown, plain-text, and PDF documents from *target*."""
    if max_file_mb <= 0:
        raise ValueError(f"max_file_mb must be a positive integer, got {max_file_mb}.")

    if not target.exists() and not target.is_symlink():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    if target.is_symlink():
        return IngestBundle(
            documents=[],
            skipped=[IngestWarning(path=target.as_posix(), reason="Skipped symlink.")],
        )

    max_bytes = max_file_mb * 1024 * 1024
    documents: list[Document] = []
    skipped: list[IngestWarning] = []

    if target.is_file():
        doc = _load_single_file(target, target.name, max_bytes, skipped)
        if doc is not None:
            documents.append(doc)
        return IngestBundle(documents=documents, skipped=skipped)

    if target.is_dir():
        candidates = _collect_files(target, target, skipped)
        candidates.sort(key=lambda p: p.relative_to(target).as_posix())
        for file_path in candidates:
            doc_id = file_path.relative_to(target).as_posix()
            doc = _load_single_file(file_path, doc_id, max_bytes, skipped)
            if doc is not None:
                documents.append(doc)
        return IngestBundle(documents=documents, skipped=skipped)

    skipped.append(IngestWarning(path=target.as_posix(), reason="Target is not a file or folder."))
    return IngestBundle(documents=documents, skipped=skipped)
