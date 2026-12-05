"""Hybrid sparse + dense retrieval via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval.base import BaseRetriever
from chunkxray.retrieval.bm25 import Bm25Retriever
from chunkxray.retrieval.dense import DenseRetriever


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievedHit]],
    *,
    rrf_k: int = 60,
    weights: Mapping[str, float] | None = None,
    top_k: int = 5,
    retriever_name: str = "hybrid_rrf",
) -> list[RetrievedHit]:
    """Fuse multiple 1-based ranked hit lists into one ranking using weighted RRF."""
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}.")

    resolved_weights: dict[str, float] = {}
    for channel in ranked_lists:
        weight = weights.get(channel, 1.0) if weights is not None else 1.0
        if weight < 0.0:
            raise ValueError(f"Channel '{channel}' weight must be >= 0.0, got {weight}.")
        resolved_weights[channel] = float(weight)

    if ranked_lists and not any(w > 0.0 for w in resolved_weights.values()):
        raise ValueError("At least one retrieval channel weight must be > 0.0.")

    if top_k <= 0 or not ranked_lists:
        return []

    fused_scores: dict[str, float] = {}
    templates: dict[str, RetrievedHit] = {}
    comp_ranks: dict[str, dict[str, int]] = {}
    comp_scores: dict[str, dict[str, float]] = {}

    for channel, hits in ranked_lists.items():
        weight = resolved_weights[channel]
        if weight == 0.0:
            continue
        for hit in hits:
            cid = hit.chunk_id
            if cid not in templates:
                templates[cid] = hit
                fused_scores[cid] = 0.0
                comp_ranks[cid] = {}
                comp_scores[cid] = {}

            if channel not in comp_ranks[cid] or hit.rank < comp_ranks[cid][channel]:
                comp_ranks[cid][channel] = hit.rank
                comp_scores[cid][channel] = hit.score

            fused_scores[cid] += weight / float(rrf_k + hit.rank)

    ordered = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [
        RetrievedHit(
            chunk_id=cid,
            doc_id=templates[cid].doc_id,
            rank=rank_idx + 1,
            score=score,
            retriever=retriever_name,
            start_char=templates[cid].start_char,
            end_char=templates[cid].end_char,
            component_ranks=comp_ranks[cid],
            component_scores=comp_scores[cid],
        )
        for rank_idx, (cid, score) in enumerate(ordered)
    ]


class HybridRetriever(BaseRetriever):
    """Combines BM25S lexical and dense vector search via Reciprocal Rank Fusion."""

    name = "hybrid_rrf"

    def __init__(
        self,
        bm25: Bm25Retriever | None = None,
        dense: DenseRetriever | None = None,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_multiplier: int = 4,
    ) -> None:
        if rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1, got {rrf_k}.")
        if bm25_weight < 0.0 or dense_weight < 0.0:
            raise ValueError("bm25_weight and dense_weight must be >= 0.0.")
        if bm25_weight == 0.0 and dense_weight == 0.0:
            raise ValueError("At least one of bm25_weight or dense_weight must be > 0.0.")
        if candidate_multiplier < 1:
            raise ValueError(f"candidate_multiplier must be >= 1, got {candidate_multiplier}.")

        self.bm25 = bm25 if bm25 is not None else Bm25Retriever()
        self.dense = dense if dense is not None else DenseRetriever()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_multiplier = candidate_multiplier
        self._corpus_size: int = 0
        self._indexed = False
        self.last_index_ms: float = 0.0
        self.last_search_ms: float = 0.0

    @classmethod
    def from_indexed(
        cls,
        bm25: Bm25Retriever,
        dense: DenseRetriever,
        corpus_size: int,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_multiplier: int = 4,
    ) -> HybridRetriever:
        """Create a HybridRetriever reusing pre-indexed BM25 and Dense retrievers."""
        instance = cls(
            bm25=bm25,
            dense=dense,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            candidate_multiplier=candidate_multiplier,
        )
        instance._corpus_size = corpus_size
        instance._indexed = True
        return instance

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index *chunks* into both BM25 and Dense child retrievers."""
        t0 = time.perf_counter()
        self._corpus_size = len(chunks)
        self.bm25.index(chunks)
        self.dense.index(chunks)
        self._indexed = True
        self.last_index_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        """Search both BM25 and Dense channels and fuse rankings via RRF."""
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(self, queries: Sequence[str], top_k: int = 5) -> list[list[RetrievedHit]]:
        """Batch-search BM25 and Dense channels and fuse each query via RRF."""
        if not self._indexed:
            raise RuntimeError("Retriever must be indexed before searching.")
        if not queries:
            return []

        t0 = time.perf_counter()
        if top_k <= 0 or self._corpus_size == 0:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return [[] for _ in queries]

        candidate_k = min(self._corpus_size, max(top_k * self.candidate_multiplier, 20))
        bm25_batch = self.bm25.batch_search(queries, top_k=candidate_k)
        dense_batch = self.dense.batch_search(queries, top_k=candidate_k)
        weights = {"bm25": self.bm25_weight, "dense": self.dense_weight}

        fused: list[list[RetrievedHit]] = []
        for idx in range(len(queries)):
            fused.append(
                reciprocal_rank_fusion(
                    {"bm25": bm25_batch[idx], "dense": dense_batch[idx]},
                    rrf_k=self.rrf_k,
                    weights=weights,
                    top_k=top_k,
                    retriever_name=self.name,
                )
            )

        self.last_search_ms = (time.perf_counter() - t0) * 1000.0
        return fused
