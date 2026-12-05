"""Stage-2 Cross-Encoder reranker using FastEmbed ONNX or deterministic Mock backend."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from chunkxray.models import Chunk, RetrievedHit
from chunkxray.retrieval.base import BaseRetriever
from chunkxray.retrieval.bm25 import tokenize_lexical

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@runtime_checkable
class RerankerBackend(Protocol):
    """Protocol implemented by stage-2 query-document pair rerankers."""

    model_name: str

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one finite relevance score per text in *texts* in exact input order."""


class MockRerankerBackend:
    """Fast deterministic zero-download reranker backend for offline unit tests."""

    def __init__(self, *, model_name: str = "mock-reranker") -> None:
        self.model_name = model_name

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Score pairs by exact phrase match plus normalized query-token coverage."""
        if not texts:
            return []

        q_lower = query.strip().lower()
        q_tokens = tokenize_lexical(query, use_stopwords=True)
        q_set = set(q_tokens)
        scores: list[float] = []

        for text in texts:
            t_lower = text.lower()
            t_tokens = tokenize_lexical(text, use_stopwords=True)
            t_set = set(t_tokens)

            overlap_ratio = len(q_set & t_set) / float(len(q_set)) if q_set else 0.0
            phrase_bonus = 1.0 if q_lower and q_lower in t_lower else 0.0
            freq_bonus = sum(t_tokens.count(tok) for tok in q_set) * 0.05
            scores.append(float(phrase_bonus + overlap_ratio + freq_bonus))

        return scores


class FastEmbedRerankerBackend:
    """Local CPU ONNX Cross-Encoder reranker powered by `fastembed`."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: TextCrossEncoder | None = None

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                threads=self.threads,
            )
        return self._model

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Score `(query, text)` pairs via local ONNX Cross-Encoder in exact input order."""
        if not texts:
            return []

        model = self._get_model()
        raw_scores = list(model.rerank(query, list(texts)))
        if len(raw_scores) != len(texts):
            raise RuntimeError(
                f"Cross-encoder returned {len(raw_scores)} scores for {len(texts)} candidates."
            )

        sanitized: list[float] = []
        for raw_score in raw_scores:
            val = float(raw_score)
            sanitized.append(val if math.isfinite(val) else 0.0)
        return sanitized


class RerankedRetriever(BaseRetriever):
    """Two-stage retriever applying a Cross-Encoder over top-N stage-1 candidates."""

    def __init__(
        self,
        stage1: BaseRetriever,
        reranker: RerankerBackend | None = None,
        *,
        candidate_k: int = 20,
        name: str | None = None,
    ) -> None:
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1, got {candidate_k}.")
        self.stage1 = stage1
        self.reranker: RerankerBackend = (
            reranker if reranker is not None else FastEmbedRerankerBackend()
        )
        self.candidate_k = candidate_k
        self.name = (
            name
            if name is not None
            else ("hybrid_rerank" if stage1.name == "hybrid_rrf" else f"{stage1.name}_rerank")
        )
        self._chunks_by_id: dict[str, Chunk] = {}
        self._indexed = False
        self.last_index_ms: float = 0.0
        self.last_search_ms: float = 0.0

    @classmethod
    def from_indexed(
        cls,
        stage1: BaseRetriever,
        chunks: Sequence[Chunk],
        reranker: RerankerBackend | None = None,
        *,
        candidate_k: int = 20,
        name: str | None = None,
    ) -> RerankedRetriever:
        """Create a RerankedRetriever reusing an already-indexed stage-1 retriever."""
        instance = cls(
            stage1=stage1,
            reranker=reranker,
            candidate_k=candidate_k,
            name=name,
        )
        instance._chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        instance._indexed = True
        return instance

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index *chunks* into stage-1 retriever and store text lookup table."""
        t0 = time.perf_counter()
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.stage1.index(chunks)
        self._indexed = True
        self.last_index_ms = (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 5) -> list[RetrievedHit]:
        """Pull stage-1 candidates and rerank top *top_k* via Cross-Encoder."""
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(self, queries: Sequence[str], top_k: int = 5) -> list[list[RetrievedHit]]:
        """Run stage-1 batch search followed by stage-2 Cross-Encoder scoring."""
        if not self._indexed:
            raise RuntimeError("Retriever must be indexed before searching.")
        if not queries:
            return []

        t0 = time.perf_counter()
        if top_k <= 0 or not self._chunks_by_id:
            self.last_search_ms = (time.perf_counter() - t0) * 1000.0
            return [[] for _ in queries]

        fetch_k = max(top_k, self.candidate_k)
        stage1_results = self.stage1.batch_search(queries, top_k=fetch_k)
        reranked_results: list[list[RetrievedHit]] = []

        for query, candidates in zip(queries, stage1_results, strict=True):
            if not candidates or not query.strip():
                reranked_results.append([])
                continue

            texts = [self._chunks_by_id[hit.chunk_id].retrieval_text for hit in candidates]
            pair_scores = self.reranker.score_pairs(query, texts)
            if len(pair_scores) != len(candidates):
                raise RuntimeError(
                    f"Reranker returned {len(pair_scores)} scores for {len(candidates)} candidates."
                )

            scored: list[tuple[float, RetrievedHit]] = []
            for candidate, raw_score in zip(candidates, pair_scores, strict=True):
                safe_score = float(raw_score)
                if not math.isfinite(safe_score):
                    safe_score = 0.0
                scored.append((safe_score, candidate))

            scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
            query_hits: list[RetrievedHit] = []
            for rank_idx, (score, cand) in enumerate(scored[:top_k]):
                comp_ranks = dict(cand.component_ranks)
                comp_ranks["stage1"] = cand.rank
                comp_scores = dict(cand.component_scores)
                comp_scores["stage1"] = cand.score
                comp_scores["rerank"] = score

                query_hits.append(
                    RetrievedHit(
                        chunk_id=cand.chunk_id,
                        doc_id=cand.doc_id,
                        rank=rank_idx + 1,
                        score=score,
                        retriever=self.name,
                        start_char=cand.start_char,
                        end_char=cand.end_char,
                        component_ranks=comp_ranks,
                        component_scores=comp_scores,
                    )
                )
            reranked_results.append(query_hits)

        self.last_search_ms = (time.perf_counter() - t0) * 1000.0
        return reranked_results
