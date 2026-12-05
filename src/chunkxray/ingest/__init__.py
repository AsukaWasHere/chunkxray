"""Document ingestion and structural scanning helpers for ChunkXRay."""

from chunkxray.ingest.blocks import find_sentence_spans, scan_structural_blocks
from chunkxray.ingest.loader import load_documents

__all__ = ["find_sentence_spans", "load_documents", "scan_structural_blocks"]
