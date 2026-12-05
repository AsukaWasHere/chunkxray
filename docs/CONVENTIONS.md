# ChunkXRay Engineering Conventions

This document defines the baseline engineering standards for `chunkxray` ("Slice. Measure. Diagnose.").

## 1. Environment & Packaging
- Always use the local `.venv` virtual environment; never install project dependencies globally.
- Keep source code under `src/chunkxray/` (PEP 517/518 `src/` layout) and install via `pip install -e ".[dev]"`.
- Never commit `.venv/`, build artifacts, or `.chunkxray_cache/` model/embedding caches to Git.

## 2. Strict Typing & Code Quality
- All production and test code must pass `mypy src tests` under `strict = true` (`src/chunkxray/py.typed` marks the package as PEP 561 typed).
- All files must pass `ruff check .` (rules `E`, `F`, `I`, `B`, `UP`, `SIM`) and `ruff format --check .` with a 100-character line limit.
- Do not silence `mypy` or `ruff` with `# type: ignore` or `# noqa`; fix the underlying type signature or code structure.

## 3. Offline-First & Zero Cloud APIs
- ChunkXRay operates 100% locally and offline.
- Do not integrate paid APIs, external LLM/embedding endpoints, or cloud telemetry.

## 4. Testing & Determinism
- Use **synthetic test data only** (generated fixtures in `tests/`); never rely on personal, proprietary, or undocumented files.
- Keep mathematical and retrieval metric tests (character/token offsets, BM25, RRF, Recall@K, MRR, NDCG@K) **deterministic** with fixed inputs and exact assertions.
- Mark tests that exercise heavy ONNX/embedding models with `@pytest.mark.slow` so fast unit suites remain instant.
