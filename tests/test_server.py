"""Unit and security tests for the local FastAPI Live Lab backend (`chunkxray serve`)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from chunkxray.server import create_app


def _make_sample_pdf_bytes() -> bytes:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "OrbitKV Synthetic Architecture Note", fontsize=16)
        page.insert_text(
            (72, 110),
            "Error code ORB_ERR_7712 triggers when ring epoch skew exceeds 40 milliseconds.",
            fontsize=11,
        )
        return bytes(pdf.tobytes())


def _sample_markdown_bytes() -> bytes:
    text = (
        "# Storage Pool Guide\n\n"
        "Set `wal_flush_batch_us = 150` to stabilize tail latency across NVMe shards.\n\n"
        "| Profile | Memory | IOPS | SLA |\n"
        "| --- | --- | --- | --- |\n"
        "| Core | 64 GiB | 160,000 | 99.9% |\n"
        "| Scale | 128 GiB | 320,000 | 99.99% |\n"
    )
    return text.encode("utf-8")


def test_health_endpoint_returns_ok(tmp_path: Path) -> None:
    """`GET /api/health` responds cleanly with status, version, and 0 active sessions."""
    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["active_sessions"] == 0
    assert "default_embedding_model" in data


def test_analyze_audit_only_and_side_by_side_playground_compare(tmp_path: Path) -> None:
    """Upload real MD + synthetic PDF with zero eval queries and compare live queries."""
    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    pdf_bytes = _make_sample_pdf_bytes()
    md_bytes = _sample_markdown_bytes()

    analyze_resp = client.post(
        "/api/analyze",
        files=[
            ("files", ("guide.md", md_bytes, "text/markdown")),
            ("files", ("note.pdf", pdf_bytes, "application/pdf")),
        ],
        data={
            "strategies": "fixed,structure",
            "retrievers": "bm25,dense,hybrid",
            "chunk_size": "120",
            "chunk_overlap": "20",
            "top_k": "3",
            "use_mock_models": "true",
        },
    )
    assert analyze_resp.status_code == 200, analyze_resp.text
    payload = analyze_resp.json()
    session_id = payload["session_id"]
    bundle = payload["bundle"]
    assert bundle["report"]["query_count"] == 0
    assert len(bundle["documents"]) == 2
    assert "fixed" in bundle["chunks_by_strategy"]
    assert "structure" in bundle["damage_by_strategy"]

    compare_resp = client.post(
        "/api/playground/compare",
        json={
            "session_id": session_id,
            "query": "What triggers ORB_ERR_7712?",
            "left": {"strategy": "fixed", "retriever": "bm25"},
            "right": {"strategy": "structure", "retriever": "hybrid"},
            "top_k": 3,
        },
    )
    assert compare_resp.status_code == 200, compare_resp.text
    cmp_data = compare_resp.json()
    assert cmp_data["left"]["strategy"] == "fixed"
    assert cmp_data["left"]["retriever"] == "bm25"
    assert cmp_data["right"]["strategy"] == "structure"
    assert cmp_data["right"]["retriever"] == "hybrid_rrf"
    assert len(cmp_data["left"]["hits"]) >= 1
    assert len(cmp_data["right"]["hits"]) >= 1
    assert any("ORB_ERR_7712" in h["text"] for h in cmp_data["right"]["hits"])

    single_resp = client.post(
        "/api/playground/search",
        json={
            "session_id": session_id,
            "query": "Scale profile IOPS",
            "strategy": "structure",
            "retriever": "bm25",
            "top_k": 2,
        },
    )
    assert single_resp.status_code == 200
    assert single_resp.json()["hits"][0]["start_char"] >= 0


def test_analyze_with_inline_queries_builds_metrics_and_diagnoses(tmp_path: Path) -> None:
    """Inline quick questions trigger full IR evaluation + RootCause diagnoses."""
    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    md_bytes = _sample_markdown_bytes()
    inline_qs = json.dumps(
        [
            {
                "question": "What SLA does Scale profile include?",
                "doc_id": "guide.md",
                "expected_text": "| Scale | 128 GiB | 320,000 | 99.99% |",
                "category": "table_lookup",
            }
        ]
    )

    resp = client.post(
        "/api/analyze",
        files=[("files", ("guide.md", md_bytes, "text/markdown"))],
        data={
            "inline_queries_json": inline_qs,
            "strategies": "fixed,structure",
            "retrievers": "bm25,hybrid",
            "chunk_size": "90",
            "chunk_overlap": "10",
            "top_k": "3",
            "use_mock_models": "true",
        },
    )
    assert resp.status_code == 200, resp.text
    report = resp.json()["bundle"]["report"]
    assert report["query_count"] == 1
    assert len(report["cells"]) == 4
    assert report["cells"][0]["diagnosis"]["diagnoses"][0]["query_id"] == "q_live_1"


def test_server_security_guards_and_session_eviction(tmp_path: Path) -> None:
    """Enforce path-traversal stripping, disallowed extension rejection, and LRU eviction."""
    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    md_bytes = _sample_markdown_bytes()

    # Path traversal prefix stripped cleanly to safe basename
    trav_resp = client.post(
        "/api/analyze",
        files=[("files", ("../../evil/guide.md", md_bytes, "text/markdown"))],
        data={"strategies": "structure", "retrievers": "bm25", "use_mock_models": "true"},
    )
    assert trav_resp.status_code == 200
    assert trav_resp.json()["bundle"]["documents"][0]["doc_id"] == "guide.md"
    first_session = trav_resp.json()["session_id"]

    # Disallowed extension rejected with HTTP 400
    bad_ext = client.post(
        "/api/analyze",
        files=[("files", ("malware.exe", b"MZ...", "application/octet-stream"))],
        data={"use_mock_models": "true"},
    )
    assert bad_ext.status_code == 400

    # Unknown session rejected with HTTP 404
    missing_sess = client.post(
        "/api/playground/search",
        json={
            "session_id": "00000000-0000-0000-0000-000000000000",
            "query": "hello",
            "strategy": "structure",
            "retriever": "bm25",
        },
    )
    assert missing_sess.status_code == 404

    # Uploading 3 more sessions evicts the oldest session (MAX_LIVE_SESSIONS = 3)
    for idx in range(3):
        r = client.post(
            "/api/analyze",
            files=[("files", (f"doc_{idx}.md", md_bytes, "text/markdown"))],
            data={"strategies": "structure", "retrievers": "bm25", "use_mock_models": "true"},
        )
        assert r.status_code == 200

    evicted = client.post(
        "/api/playground/search",
        json={
            "session_id": first_session,
            "query": "hello",
            "strategy": "structure",
            "retriever": "bm25",
        },
    )
    assert evicted.status_code == 404
