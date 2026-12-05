# ChunkXRay Testing & Verification Guide

## Synthetic-Data-Only Policy
All tests in `tests/` generate 100% synthetic Markdown, text, YAML/JSON, and programmatic `pymupdf` PDFs inside pytest's `tmp_path` fixture. Never commit personal, proprietary, or copyrighted documents into the repository or test suite.

---

## Quality Gate & Fast Offline Suite (< 10 seconds)

Run static formatting, linting, strict type-checking, and all fast unit/integration/adversarial tests (using `HashEmbedder` and `MockRerankerBackend`, requiring zero network access or ONNX downloads):

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe src tests
.\.venv\Scripts\pytest.exe -v -m "not slow"
```

---

## Real ONNX Semantic, Reranker & Scale Tests (`-m slow`)

Tests marked `@pytest.mark.slow` exercise real local ONNX Runtime models (`BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2`). The first execution downloads ~60–130 MB of quantized model weights into local cache; subsequent runs are 100% offline.

```powershell
# Run all real ONNX tests
.\.venv\Scripts\pytest.exe -v -m slow

# Run the ~500 KB cold-vs-warm SQLite cache scale benchmark with stdout table
.\.venv\Scripts\pytest.exe -v -m slow -k scale_benchmark -s
```

---

## Targeted Test Suites

```powershell
# Adversarial 8-category stress tests (Unicode, hostile PDFs, 120-row table, XSS)
.\.venv\Scripts\pytest.exe -v tests/test_adversarial.py

# Golden hand-calculated IR metrics (Recall@K, MRR, overlap-safe NDCG@K)
.\.venv\Scripts\pytest.exe -v tests/test_eval_metrics.py

# Root-cause diagnoser & structural damage auditor
.\.venv\Scripts\pytest.exe -v tests/test_diagnose.py tests/test_damage_audit.py
```
