"""Chunker strategy registry and public exports."""

from __future__ import annotations

from chunkxray.chunkers.base import BaseChunker, ChunkerConfig, build_chunk
from chunkxray.chunkers.fixed import FixedWindowChunker
from chunkxray.chunkers.recursive import RecursiveChunker
from chunkxray.chunkers.sentence import SentenceChunker
from chunkxray.chunkers.structure import StructureAwareChunker

_CHUNKER_REGISTRY: dict[str, type[BaseChunker]] = {
    FixedWindowChunker.name: FixedWindowChunker,
    RecursiveChunker.name: RecursiveChunker,
    SentenceChunker.name: SentenceChunker,
    StructureAwareChunker.name: StructureAwareChunker,
}


def available_strategies() -> tuple[str, ...]:
    """Return registered chunking strategy names in canonical order."""
    return tuple(_CHUNKER_REGISTRY.keys())


def get_chunker(name: str, config: ChunkerConfig | None = None) -> BaseChunker:
    """Instantiate a registered chunker by *name*."""
    key = name.strip().lower()
    chunker_cls = _CHUNKER_REGISTRY.get(key)
    if chunker_cls is None:
        choices = ", ".join(available_strategies())
        raise ValueError(f"Unknown chunking strategy '{name}'. Available: {choices}.")
    return chunker_cls(config=config)


__all__ = [
    "BaseChunker",
    "ChunkerConfig",
    "FixedWindowChunker",
    "RecursiveChunker",
    "SentenceChunker",
    "StructureAwareChunker",
    "available_strategies",
    "build_chunk",
    "get_chunker",
]
