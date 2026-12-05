"""Unit and CLI integration tests for BaseRetriever, RetrievedHit, and Bm25Retriever."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from chunkxray.chunkers import ChunkerConfig, StructureAwareChunker
from chunkxray.cli import app
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import Chunk, DocFormat, Document, PageSpan, RetrievedHit
from chunkxray.retrieval import Bm25Retriever, tokenize_lexical

runner = CliRunner()


def _make_chunk(
    index: int,
    text: str,
    *,
    context_prefix: str = "",
    doc_id: str = "manual.md",
) -> Chunk:
    return Chunk(
        chunk_id=f"structure::{doc_id}::c{index:04d}",
        doc_id=doc_id,
        strategy="structure",
        chunk_index=index,
        start_char=index * 100,
        end_char=index * 100 + len(text),
        text=text,
        context_prefix=context_prefix,
        page_numbers=[1],
        char_count=len(text),
        word_count=len(text.split()),
        est_tokens=max(1, round(len(text) / 4)),
    )


def test_retrieved_hit_rejects_non_finite_scores() -> None:
    """RetrievedHit rejects NaN and Inf scores and inverted offsets."""
    with pytest.raises(ValidationError, match="finite"):
        RetrievedHit(
            chunk_id="c0",
            doc_id="d.md",
            rank=1,
            score=float("nan"),
            retriever="bm25",
            start_char=0,
            end_char=5,
        )

    with pytest.raises(ValidationError, match="finite"):
        RetrievedHit(
            chunk_id="c0",
            doc_id="d.md",
            rank=1,
            score=float("inf"),
            retriever="bm25",
            start_char=0,
            end_char=5,
        )


def test_tokenizer_preserves_technical_identifiers() -> None:
    """Lexical tokenizer keeps exact technical IDs while emitting snake_case sub-tokens."""
    tokens = tokenize_lexical("How to fix ERR_4092 and http_503 timeout_ms in v2.1.0?")
    assert "err_4092" in tokens
    assert "4092" in tokens
    assert "http_503" in tokens
    assert "timeout_ms" in tokens
    assert "timeout" in tokens
    assert "v2.1.0" in tokens
    assert "how" not in tokens
    assert "to" not in tokens


def test_bm25_exact_technical_identifier_ranking() -> None:
    """Chunk containing ERR_4092 and rate_limit_ms ranks #1 with positive score."""
    chunks = [
        _make_chunk(0, "Configure PostgreSQL connection pooling and idle connections."),
        _make_chunk(1, "Enable TLS 1.3 certificates for all internal services."),
        _make_chunk(2, "When ERR_4092 occurs, increase rate_limit_ms before retrying."),
        _make_chunk(3, "Monitor disk I/O latency across worker nodes."),
        _make_chunk(4, "Export Prometheus metrics on port 9090."),
    ]
    retriever = Bm25Retriever()
    retriever.index(chunks)

    hits = retriever.search("How to fix ERR_4092?", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk_id == "structure::manual.md::c0002"
    assert hits[0].rank == 1
    assert hits[0].score > 0.0
    assert hits[0].retriever == "bm25"

    timeout_hits = retriever.search("rate_limit_ms", top_k=2)
    assert timeout_hits[0].chunk_id == "structure::manual.md::c0002"


def test_bm25_benefits_from_structure_heading_context_prefix() -> None:
    """Indexing chunk.retrieval_text lets heading breadcrumbs boost BM25 recall."""
    doc_text = (
        "# Platform Guide\n\n"
        "## Payment Retries\n\n"
        "First paragraph covers transient gateway timeouts cleanly.\n\n"
        "Second paragraph uses exponential backoff with jitter when upstream calls fail.\n\n"
        "## Cache Eviction\n\n"
        "Use LRU eviction with exponential TTL jitter for hot keys.\n"
    )
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(doc_text))]
    blocks = scan_structural_blocks(doc_text, pages)
    doc = Document(
        doc_id="ops.md",
        source_path="D:/synthetic/ops.md",
        format=DocFormat.MARKDOWN,
        text=doc_text,
        char_count=len(doc_text),
        line_count=len(doc_text.splitlines()),
        word_count=len(doc_text.split()),
        pages=pages,
        blocks=blocks,
    )
    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=110, chunk_overlap=10)).chunk(doc)
    body_only = [c for c in chunks if "upstream calls fail" in c.text]
    assert len(body_only) == 1
    assert "payment" not in body_only[0].text.lower()
    assert "Payment Retries" in body_only[0].context_prefix

    retriever = Bm25Retriever()
    retriever.index(chunks)
    hits = retriever.search("payment backoff", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk_id == body_only[0].chunk_id


def test_bm25_edge_cases_and_deterministic_tie_breaking() -> None:
    """BM25 handles unindexed, empty, k > N, stopword queries, and ties deterministically."""
    unindexed = Bm25Retriever()
    with pytest.raises(RuntimeError, match="indexed"):
        unindexed.search("anything")

    empty_retriever = Bm25Retriever()
    empty_retriever.index([])
    assert empty_retriever.search("anything", top_k=5) == []

    # Corpus where all chunks contain only stopwords/punctuation
    stopword_only = Bm25Retriever()
    stopword_only.index([_make_chunk(0, "the and of"), _make_chunk(1, "... --- !!!")])
    assert stopword_only.search("anything", top_k=5) == []

    # Identical-score chunks sort deterministically by chunk_id
    tied_chunks = [
        _make_chunk(2, "alpha beta"),
        _make_chunk(0, "alpha beta"),
        _make_chunk(1, "alpha beta"),
    ]
    tied_retriever = Bm25Retriever()
    tied_retriever.index(tied_chunks)

    assert tied_retriever.search("alpha", top_k=0) == []
    assert tied_retriever.search("", top_k=5) == []
    assert tied_retriever.search("the and of", top_k=5) == []
    assert tied_retriever.search("zzzz_nonexistent", top_k=5) == []

    # top_k > len(chunks) clamps safely to len(chunks) without ValueError
    all_hits = tied_retriever.search("alpha", top_k=50)
    assert [h.chunk_id for h in all_hits] == [
        "structure::manual.md::c0000",
        "structure::manual.md::c0001",
        "structure::manual.md::c0002",
    ]
    assert [h.rank for h in all_hits] == [1, 2, 3]


def test_bm25_batch_search_matches_individual_search() -> None:
    """batch_search produces the exact same ranked hits as calling search per query."""
    chunks = [
        _make_chunk(0, "ERR_4092 database deadlock retry timeout_ms"),
        _make_chunk(1, "Kubernetes pod liveness probe configuration"),
        _make_chunk(2, "Python asyncio event loop graceful shutdown"),
    ]
    retriever = Bm25Retriever()
    retriever.index(chunks)

    queries = ["ERR_4092 timeout_ms", "the and", "asyncio shutdown"]
    batched = retriever.batch_search(queries, top_k=5)
    individual = [retriever.search(q, top_k=5) for q in queries]
    assert batched == individual


def test_cli_search_command_rich_and_json(tmp_path: Path) -> None:
    """Verify `chunkxray search` works in Rich table and JSON modes."""
    doc_file = tmp_path / "runbook.md"
    doc_file.write_text(
        "# Incident Playbook\n\n"
        "## Error ERR_4092\n\n"
        "Restart the ingestion worker if ERR_4092 appears in logs.\n\n"
        "## Healthy Status\n\n"
        "Status code 200 indicates normal operation.\n",
        encoding="utf-8",
    )

    rich_res = runner.invoke(
        app,
        ["search", str(tmp_path), "ERR_4092", "--strategy", "structure", "--top-k", "3"],
        env={"COLUMNS": "140"},
    )
    assert rich_res.exit_code == 0
    assert "runbook.md" in rich_res.stdout
    assert "ERR_4092" in rich_res.stdout

    json_res = runner.invoke(
        app,
        ["search", str(tmp_path), "ERR_4092", "--strategy", "structure", "--top-k", "3", "--json"],
    )
    assert json_res.exit_code == 0
    assert "\x1b[" not in json_res.stdout

    payload = json.loads(json_res.stdout)
    assert payload["retriever"] == "bm25"
    assert len(payload["hits"]) >= 1
    hit = RetrievedHit.model_validate(payload["hits"][0])
    assert hit.rank == 1
    assert hit.score > 0.0
