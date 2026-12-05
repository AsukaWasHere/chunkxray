"""Abstract retriever protocol/base class for ChunkXRay search engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from chunkxray.models import Chunk, RetrievedHit


class BaseRetriever(ABC):
    """Swappable retrieval interface shared by BM25, dense, hybrid, and reranked engines."""

    name: str

    @abstractmethod
    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build an internal search index over *chunks* (using chunk.retrieval_text)."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        """Return up to *top_k* ranked hits for *query*."""

    def batch_search(self, queries: Sequence[str], top_k: int = 5) -> list[list[RetrievedHit]]:
        """Execute multiple queries and return per-query ranked hit lists."""
        return [self.search(query, top_k=top_k) for query in queries]
