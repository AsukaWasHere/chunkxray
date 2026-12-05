"""Retrieval interfaces, cache, fusion, and offline search engine implementations."""

from chunkxray.models import RetrievedHit
from chunkxray.retrieval.base import BaseRetriever
from chunkxray.retrieval.bm25 import Bm25Retriever, tokenize_lexical
from chunkxray.retrieval.cache import DEFAULT_CACHE_DIR, EmbeddingCache, make_cache_key
from chunkxray.retrieval.dense import (
    DEFAULT_FASTEMBED_MODEL,
    DenseRetriever,
    EmbeddingBackend,
    FastEmbedBackend,
    HashEmbedder,
    l2_normalize,
)
from chunkxray.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from chunkxray.retrieval.rerank import (
    DEFAULT_RERANKER_MODEL,
    FastEmbedRerankerBackend,
    MockRerankerBackend,
    RerankedRetriever,
    RerankerBackend,
)

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_FASTEMBED_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "BaseRetriever",
    "Bm25Retriever",
    "DenseRetriever",
    "EmbeddingBackend",
    "EmbeddingCache",
    "FastEmbedBackend",
    "FastEmbedRerankerBackend",
    "HashEmbedder",
    "HybridRetriever",
    "MockRerankerBackend",
    "RerankedRetriever",
    "RerankerBackend",
    "RetrievedHit",
    "l2_normalize",
    "make_cache_key",
    "reciprocal_rank_fusion",
    "tokenize_lexical",
]
