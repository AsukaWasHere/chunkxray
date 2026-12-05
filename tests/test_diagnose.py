"""Unit tests for the automated Root-Cause Failure Diagnoser (diagnose.py)."""

from __future__ import annotations

import pytest

from chunkxray.audit import audit_document_chunks
from chunkxray.chunkers import ChunkerConfig, FixedWindowChunker, StructureAwareChunker
from chunkxray.eval import ResolvedEvalQuery, ResolvedEvidence, RootCauseCode, diagnose_queries
from chunkxray.eval.dataset import EvalQuery, ExpectedEvidence
from chunkxray.ingest.blocks import scan_structural_blocks
from chunkxray.models import Chunk, DocFormat, Document, PageSpan, RetrievedHit


def _make_doc(text: str, *, doc_id: str = "manual.md") -> Document:
    pages = [PageSpan(page_number=1, start_char=0, end_char=len(text))]
    blocks = scan_structural_blocks(text, pages)
    return Document(
        doc_id=doc_id,
        source_path=f"D:/synthetic/{doc_id}",
        format=DocFormat.MARKDOWN,
        text=text,
        char_count=len(text),
        line_count=len(text.splitlines()),
        word_count=len(text.split()),
        pages=pages,
        blocks=blocks,
    )


def _hit(chunk: Chunk, rank: int, retriever: str = "bm25") -> RetrievedHit:
    return RetrievedHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        rank=rank,
        score=1.0 / rank,
        retriever=retriever,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )


def test_diagnose_broken_table_and_degraded_vs_fail() -> None:
    """Broken Markdown table triggers BROKEN_TABLE_OR_CODE even when retrieved in top_k."""
    table_text = (
        "| Plan | Monthly | Seats | SLA |\n"
        "| --- | --- | --- | --- |\n"
        "| Starter | $19 | 5 | 99.0% |\n"
        "| Enterprise | $199 | 100 | 99.99% |"
    )
    text = f"# Pricing\n\nOverview paragraph for billing.\n\n{table_text}\n"
    doc = _make_doc(text)

    config = ChunkerConfig(chunk_size=90, chunk_overlap=10)
    chunks = FixedWindowChunker(config).chunk(doc)
    damage = audit_document_chunks(doc, chunks, config, min_healthy_chars=20)

    target_start = text.index("| Enterprise")
    target_end = target_start + len("| Enterprise | $199 | 100 | 99.99% |")
    q = ResolvedEvalQuery(
        query_id="q_table",
        question="What is the Enterprise SLA?",
        category="table_lookup",
        evidence=[
            ResolvedEvidence(
                doc_id=doc.doc_id,
                start_char=target_start,
                end_char=target_end,
                relevance=1,
                text_preview="| Enterprise | $199 | 100 | 99.99% |",
            )
        ],
    )

    # Even if a chunk partially covering the row is retrieved at rank #1, status is degraded!
    overlapping = [c for c in chunks if c.start_char < target_end and c.end_char > target_start]
    report_degraded = diagnose_queries(
        strategy="fixed",
        retriever_name="bm25",
        top_k=3,
        documents=[doc],
        chunks=chunks,
        damage_events=damage,
        resolved_queries=[q],
        probe_hits_by_query={"q_table": [_hit(overlapping[0], 1)]},
    )
    diag = report_degraded.diagnoses[0]
    assert diag.status == "degraded"
    assert diag.primary_cause is RootCauseCode.BROKEN_TABLE_OR_CODE
    assert len(diag.overlapping_damage) >= 1
    assert "structure" in diag.recommendation.lower()


def test_diagnose_answer_split_across_chunks() -> None:
    """A 120-char prose answer sliced 50/50 across chunks triggers ANSWER_SPLIT_ACROSS_CHUNKS."""
    answer = (
        "Configure connection pooling with max_connections=40 and idle_timeout=300 seconds "
        "before restarting the primary worker."
    )
    doc = _make_doc(f"Intro line.\n\n{answer}\n\nTail line.")
    ans_start = doc.text.index(answer)
    mid = ans_start + len(answer) // 2
    ans_end = ans_start + len(answer)

    c0 = Chunk(
        chunk_id="f::manual.md::c0000",
        doc_id=doc.doc_id,
        strategy="fixed",
        chunk_index=0,
        start_char=ans_start,
        end_char=mid,
        text=doc.text[ans_start:mid],
        page_numbers=[1],
        char_count=mid - ans_start,
        word_count=7,
        est_tokens=15,
    )
    c1 = Chunk(
        chunk_id="f::manual.md::c0001",
        doc_id=doc.doc_id,
        strategy="fixed",
        chunk_index=1,
        start_char=mid,
        end_char=ans_end,
        text=doc.text[mid:ans_end],
        page_numbers=[1],
        char_count=ans_end - mid,
        word_count=7,
        est_tokens=15,
    )
    q = ResolvedEvalQuery(
        query_id="q_split",
        question="How to configure connection pooling?",
        category="prose",
        evidence=[
            ResolvedEvidence(
                doc_id=doc.doc_id,
                start_char=ans_start,
                end_char=ans_end,
                relevance=1,
                text_preview=answer,
            )
        ],
    )
    report = diagnose_queries(
        strategy="fixed",
        retriever_name="bm25",
        top_k=3,
        documents=[doc],
        chunks=[c0, c1],
        damage_events=[],
        resolved_queries=[q],
        probe_hits_by_query={"q_split": []},
    )
    assert report.diagnoses[0].status == "fail"
    assert report.diagnoses[0].primary_cause is RootCauseCode.ANSWER_SPLIT_ACROSS_CHUNKS
    assert report.diagnoses[0].best_chunk_coverage == pytest.approx(0.5, abs=0.05)


def test_diagnose_missing_heading_context() -> None:
    """Detached parent heading queried by user triggers MISSING_HEADING_CONTEXT."""
    text = "## Kubernetes Rollbacks\n\nUse --revision=2 to restore the previous stable deployment."
    doc = _make_doc(text)
    h_end = len("## Kubernetes Rollbacks")
    body_start = text.index("Use --revision=2")

    c0 = Chunk(
        chunk_id="f::manual.md::c0000",
        doc_id=doc.doc_id,
        strategy="fixed",
        chunk_index=0,
        start_char=0,
        end_char=h_end,
        text=text[:h_end],
        page_numbers=[1],
        char_count=h_end,
        word_count=3,
        est_tokens=6,
    )
    c1 = Chunk(
        chunk_id="f::manual.md::c0001",
        doc_id=doc.doc_id,
        strategy="fixed",
        chunk_index=1,
        start_char=body_start,
        end_char=len(text),
        text=text[body_start:],
        page_numbers=[1],
        char_count=len(text) - body_start,
        word_count=9,
        est_tokens=15,
    )
    q = ResolvedEvalQuery(
        query_id="q_heading",
        question="Kubernetes rollback revision flag?",
        category="heading",
        evidence=[
            ResolvedEvidence(
                doc_id=doc.doc_id,
                start_char=body_start,
                end_char=len(text),
                relevance=1,
                text_preview=text[body_start:],
            )
        ],
    )
    report = diagnose_queries(
        strategy="fixed",
        retriever_name="bm25",
        top_k=3,
        documents=[doc],
        chunks=[c0, c1],
        damage_events=[],
        resolved_queries=[q],
        probe_hits_by_query={"q_heading": []},
    )
    assert report.diagnoses[0].status == "fail"
    assert report.diagnoses[0].primary_cause is RootCauseCode.MISSING_HEADING_CONTEXT


def test_diagnose_lexical_semantic_below_topk_healthy_and_unresolved() -> None:
    """Verify LEXICAL_KEYWORD_MISS, SEMANTIC_VOCABULARY_GAP, BELOW_TOP_K, HEALTHY, UNRESOLVED."""
    text = (
        "# Errors\n\n"
        "When ERR_4092 happens, increase queue capacity.\n\n"
        "# Performance\n\n"
        "Add B-tree indexes to speed up database lookups.\n"
    )
    doc = _make_doc(text)
    chunks = StructureAwareChunker(ChunkerConfig(chunk_size=200, chunk_overlap=0)).chunk(doc)
    err_chunk = next(c for c in chunks if "ERR_4092" in c.text)
    perf_chunk = next(c for c in chunks if "B-tree" in c.text)

    q_lex = ResolvedEvalQuery(
        query_id="q_lex",
        question="Fix ERR_4092?",
        category="kw",
        evidence=[
            ResolvedEvidence(
                doc_id=doc.doc_id,
                start_char=err_chunk.start_char,
                end_char=err_chunk.end_char,
                relevance=1,
                text_preview="ERR_4092",
            )
        ],
    )
    q_sem = ResolvedEvalQuery(
        query_id="q_sem",
        question="Make slow SQL reads faster?",
        category="sem",
        evidence=[
            ResolvedEvidence(
                doc_id=doc.doc_id,
                start_char=perf_chunk.start_char,
                end_char=perf_chunk.end_char,
                relevance=1,
                text_preview="B-tree",
            )
        ],
    )
    q_below = ResolvedEvalQuery(
        query_id="q_below",
        question="Queue capacity tuning?",
        category="rank",
        evidence=q_lex.evidence,
    )
    q_healthy = ResolvedEvalQuery(
        query_id="q_healthy",
        question="ERR_4092",
        category="kw",
        evidence=q_lex.evidence,
    )
    q_unres = EvalQuery(
        query_id="q_unres",
        question="Missing doc?",
        category="missing",
        evidence=[ExpectedEvidence(doc_id="ghost.md", text="absent")],
    )

    dummy_other = [_hit(perf_chunk, r) for r in range(1, 11)]
    report_dense = diagnose_queries(
        strategy="structure",
        retriever_name="dense",
        top_k=3,
        documents=[doc],
        chunks=chunks,
        damage_events=[],
        resolved_queries=[q_lex, q_below, q_healthy],
        probe_hits_by_query={
            "q_lex": [*dummy_other, _hit(err_chunk, 11, "dense")],
            "q_below": [_hit(perf_chunk, r, "dense") for r in range(1, 5)]
            + [_hit(err_chunk, 5, "dense")],
            "q_healthy": [_hit(err_chunk, 1, "dense")],
        },
        bm25_hits_by_query={
            "q_lex": [_hit(err_chunk, 1, "bm25")],
            "q_below": [],
            "q_healthy": [_hit(err_chunk, 1, "bm25")],
        },
        unresolved_queries=[q_unres],
    )
    by_id = {d.query_id: d for d in report_dense.diagnoses}
    assert by_id["q_lex"].primary_cause is RootCauseCode.LEXICAL_KEYWORD_MISS
    assert by_id["q_lex"].bm25_rank == 1
    assert by_id["q_lex"].observed_rank == 11
    assert by_id["q_below"].primary_cause is RootCauseCode.RANKED_JUST_BELOW_TOP_K
    assert by_id["q_below"].observed_rank == 5
    assert by_id["q_healthy"].status == "pass"
    assert by_id["q_healthy"].primary_cause is RootCauseCode.HEALTHY
    assert by_id["q_unres"].primary_cause is RootCauseCode.UNRESOLVED_EVIDENCE

    # Semantic gap when BM25 misses while Dense hits #1
    report_bm25 = diagnose_queries(
        strategy="structure",
        retriever_name="bm25",
        top_k=3,
        documents=[doc],
        chunks=chunks,
        damage_events=[],
        resolved_queries=[q_sem],
        probe_hits_by_query={"q_sem": []},
        bm25_hits_by_query={"q_sem": []},
        dense_hits_by_query={"q_sem": [_hit(perf_chunk, 1, "dense")]},
    )
    assert report_bm25.diagnoses[0].primary_cause is RootCauseCode.SEMANTIC_VOCABULARY_GAP
    assert report_bm25.diagnoses[0].dense_rank == 1
