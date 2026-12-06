"""Unit and security tests for the local FastAPI Live Lab backend (`chunkxray serve`)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from typer.testing import CliRunner

from chunkxray.cli import app as cli_app
from chunkxray.server import create_app, get_allowed_cors_origins, is_low_memory_mode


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


def test_cors_origins_env_appends_while_preserving_localhost(monkeypatch: MonkeyPatch) -> None:
    """CHUNKXRAY_ALLOWED_ORIGINS appends custom origins while always keeping localhost:3000."""
    monkeypatch.delenv("CHUNKXRAY_ALLOWED_ORIGINS", raising=False)
    assert get_allowed_cors_origins() == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    monkeypatch.setenv(
        "CHUNKXRAY_ALLOWED_ORIGINS",
        "https://chunkxray.vercel.app/, http://localhost:3000, https://preview.example.com",
    )
    origins = get_allowed_cors_origins()
    assert origins == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://chunkxray.vercel.app",
        "https://preview.example.com",
    ]

    client = TestClient(create_app())
    preflight = client.options(
        "/api/health",
        headers={
            "Origin": "https://chunkxray.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "https://chunkxray.vercel.app"


def test_low_memory_mode_limits_and_mock_default(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """CHUNKXRAY_LOW_MEMORY=1 caps upload size at 10 MB, sessions at 1, and defaults mock."""
    monkeypatch.setenv("CHUNKXRAY_LOW_MEMORY", "1")
    assert is_low_memory_mode() is True

    client = TestClient(create_app(cache_dir=tmp_path / "cache"))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["low_memory_mode"] is True

    # >10 MB payload rejected with HTTP 413
    oversized = b"x" * (10 * 1024 * 1024 + 1)
    too_big = client.post(
        "/api/analyze",
        files=[("files", ("big.txt", oversized, "text/plain"))],
        data={"strategies": "fixed", "retrievers": "bm25"},
    )
    assert too_big.status_code == 413
    assert "10 MB" in too_big.json()["detail"]

    # Omitting use_mock_models defaults to mock embeddings (cache untouched)
    md_bytes = _sample_markdown_bytes()
    first = client.post(
        "/api/analyze",
        files=[("files", ("guide_1.md", md_bytes, "text/markdown"))],
        data={"strategies": "structure", "retrievers": "bm25,dense"},
    )
    assert first.status_code == 200, first.text
    first_id = first.json()["session_id"]

    # Second upload evicts the first session immediately (max_live_sessions == 1)
    second = client.post(
        "/api/analyze",
        files=[("files", ("guide_2.md", md_bytes, "text/markdown"))],
        data={"strategies": "structure", "retrievers": "bm25"},
    )
    assert second.status_code == 200

    evicted = client.post(
        "/api/playground/search",
        json={
            "session_id": first_id,
            "query": "Scale profile",
            "strategy": "structure",
            "retriever": "bm25",
        },
    )
    assert evicted.status_code == 404


def test_serve_command_reads_port_env_and_defaults_host(monkeypatch: MonkeyPatch) -> None:
    """`chunkxray serve` defaults host to 127.0.0.1 and reads PORT env (default 8000)."""
    runner = CliRunner()
    monkeypatch.delenv("PORT", raising=False)

    with patch("uvicorn.run") as mock_run:
        res_default = runner.invoke(cli_app, ["serve"])
        assert res_default.exit_code == 0, res_default.output
        assert mock_run.call_args.kwargs["host"] == "127.0.0.1"
        assert mock_run.call_args.kwargs["port"] == 8000

    monkeypatch.setenv("PORT", "9123")
    with patch("uvicorn.run") as mock_run:
        res_env = runner.invoke(cli_app, ["serve"])
        assert res_env.exit_code == 0, res_env.output
        assert mock_run.call_args.kwargs["host"] == "127.0.0.1"
        assert mock_run.call_args.kwargs["port"] == 9123

    with patch("uvicorn.run") as mock_run:
        res_override = runner.invoke(cli_app, ["serve", "--host", "0.0.0.0", "--port", "7000"])
        assert res_override.exit_code == 0, res_override.output
        assert mock_run.call_args.kwargs["host"] == "0.0.0.0"
        assert mock_run.call_args.kwargs["port"] == 7000
