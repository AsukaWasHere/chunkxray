"""Offline BM25S sparse lexical retriever preserving exact technical identifiers."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence

import bm25s

from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval.base import BaseRetriever

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_SUBTOKEN_SPLIT_RE = re.compile(r"[._-]+")

_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "s",
        "she",
        "so",
        "t",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize_lexical(text: str, *, use_stopwords: bool = True) -> list[str]:
    """Tokenize *text* while preserving exact compound technical identifiers and sub-tokens."""
    tokens: list[str] = []
    for raw_token in _TOKEN_RE.findall(text.lower()):
        if use_stopwords and raw_token in _ENGLISH_STOPWORDS:
            continue
        tokens.append(raw_token)
        if any(sep in raw_token for sep in ("_", "-", ".")):
            for part in _SUBTOKEN_SPLIT_RE.split(raw_token):
                if not part or part == raw_token:
                    continue
                if use_stopwords and part in _ENGLISH_STOPWORDS:
                    continue
                tokens.append(part)
    return tokens


class Bm25Retriever(BaseRetriever):
    """Fast CPU-only BM25S lexical retriever using Lucene non-negative IDF scoring."""

    name = "bm25"

    def __init__(
        self,
        *,
        use_stopwords: bool = True,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None:
        self.use_stopwords = use_stopwords
        self.k1 = k1
        self.b = b
        self.delta = delta
        self._chunks: list[Chunk] = []
        self._engine: bm25s.BM25 | None = None
        self._indexed = False
        self.last_index_ms: float = 0.0
        self.last_search_ms: float = 0.0

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index *chunks* using `chunk.retrieval_text` (including structural context prefixes)."""
        t0 = time.perf_counter()
        self._chunks = list(chunks)
        corpus_tokens = [
            tokenize_lexical(chunk.retrieval_text, use_stopwords=self.use_stopwords)
            for chunk in self._chunks
        ]

        if not self._chunks or not any(corpus_tokens):
            self._engine = None
            self._indexed = True
            self.last_index_ms = (time.perf_counter() - t0) * 1000.0
            return

        engine = bm25s.BM25(
            k1=self.k1,
            b=self.b,
            delta=self.delta,
            method="lucene",
            backend="numpy",
        )
        engine.index(corpus_tokens, show_progress=False)
        self._engine = engine
        self._indexed = True
        self.last_index_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        """Return up to *top_k* non-zero BM25 matches sorted deterministically."""
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(self, queries: Sequence[str], top_k: int = 5) -> list[list[RetrievedHit]]:
        """Execute *queries* in a single vectorized BM25S pass with deterministic tie-breaking."""
        if not self._indexed:
            raise RuntimeError("Retriever must be indexed before searching.")
        if not queries:
            return []

        t0 = time.perf_counter()
        if top_k <= 0 or not self._chunks or self._engine is None:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return [[] for _ in queries]

        tokenized = [tokenize_lexical(query, use_stopwords=self.use_stopwords) for query in queries]
        non_empty_indices = [idx for idx, toks in enumerate(tokenized) if toks]
        results_by_query: list[list[RetrievedHit]] = [[] for _ in queries]

        if not non_empty_indices:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return results_by_query

        k = min(top_k, len(self._chunks))
        query_batch = [tokenized[idx] for idx in non_empty_indices]
        bm25_results = self._engine.retrieve(query_batch, k=k, show_progress=False)

        for batch_pos, orig_idx in enumerate(non_empty_indices):
            doc_indices = bm25_results.documents[batch_pos]
            doc_scores = bm25_results.scores[batch_pos]

            scored: list[tuple[float, Chunk]] = []
            for raw_doc_idx, raw_score in zip(doc_indices, doc_scores, strict=True):
                score = float(raw_score)
                if math.isfinite(score) and score > 0.0:
                    scored.append((score, self._chunks[int(raw_doc_idx)]))

            scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
            results_by_query[orig_idx] = [
                RetrievedHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rank=rank_idx + 1,
                    score=score,
                    retriever=self.name,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                )
                for rank_idx, (score, chunk) in enumerate(scored)
            ]

        self.last_search_ms = (time.perf_counter() - t0) * 1000.0
        return results_by_query
