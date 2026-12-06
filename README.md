# ChunkXRay
## Live Demo

- **Web Dashboard (Vercel):** [https://chunkxray.vercel.app](https://chunkxray.vercel.app)
- **API Engine Health (Render):** [https://chunkxray-api.onrender.com/api/health](https://chunkxray-api.onrender.com/api/health)

> **Note on Live Lab:** The interactive dashboard (**Overview**, **Document X-Ray**, **Queries**, **Settings**, and JSON report uploads) loads instantly. The **Live Lab** backend runs on Render's free tier (`512 MB` RAM) and sleeps after 15 minutes of inactivity—on your first visit, please allow **50–60 seconds** for the Python engine to wake up. Free-tier cloud analysis runs in low-memory mode (PDF/Markdown parsing, chunking, structural damage detection, and BM25 search); run locally for full ONNX neural embeddings.
**Slice. Measure. Diagnose.**

Blindly setting `chunk_size=500` breaks tables in half, splits fenced code blocks mid-function, and strands headings from their paragraphs—and standard `Recall@K` scores alone never tell you *why* a query failed. ChunkXRay is an offline, deterministic Python CLI and single-file interactive HTML X-Ray debugger for RAG chunking and retrieval pipelines. It aligns every chunk, structural block, damage event, and evaluation span to exact character offsets inside normalized source text so you can measure structural destruction, benchmark sparse/dense/hybrid/reranked search side-by-side, and pinpoint root causes with verifiable numbers.

---

## What Makes ChunkXRay Different

* **4 Offset-Exact Chunking Strategies (Built from Scratch):** `fixed`, `recursive`, `sentence`, and `structure`—guaranteeing `doc.text[c.start_char:c.end_char] == c.text` on every chunk. `structure` keeps Markdown tables and code fences intact, binds headings to following content, attaches `[Section: ...]` breadcrumbs in `context_prefix`, and splits oversized tables strictly along row boundaries with column headers preserved.
* **Automated Structural Damage Auditing:** Quantifies `broken_table`, `split_code_block`, `orphaned_heading`, `mid_sentence_cut`, `tiny_chunk`, and `oversized_chunk` defects with exact `cut_char` offsets before running any model.
* **4-Way Offline Retrieval Lab:** Benchmarks `bm25` (`bm25s` Lucene BM25 preserving technical IDs like `ERR_4092`), `dense` (`fastembed` ONNX `BAAI/bge-small-en-v1.5` + exact NumPy cosine search backed by a single-file SQLite SHA-256 cache), `hybrid_rrf` (Reciprocal Rank Fusion), and `hybrid_rerank` (Stage-2 ONNX Cross-Encoder `Xenova/ms-marco-MiniLM-L-6-v2`).
* **Automated Root-Cause Failure Diagnoser:** Classifies every query as `pass`, `degraded`, or `fail` and attaches verifiable `RootCauseCode` evidence (`BROKEN_TABLE_OR_CODE`, `ANSWER_SPLIT_ACROSS_CHUNKS`, `MISSING_HEADING_CONTEXT`, `LEXICAL_KEYWORD_MISS`, `SEMANTIC_VOCABULARY_GAP`, `RANKED_JUST_BELOW_TOP_K`).
* **Single-File Interactive HTML X-Ray Report:** Generates a self-contained, XSS-hardened `.html` report (zero external CDNs, double-click offline in Edge/Chrome) with a sortable leaderboard, interactive Document X-Ray Chunk Map, and side-by-side Query Failure Inspector.

---

## Installation & Quickstart

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\chunkxray.exe --version
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/chunkxray --version
```

### Quickstart Workflow (Zero-Download Dry Run via `--mock-embeddings`)

```powershell
# 1. Inspect ingested .md, .txt, and .pdf files (pages, headings, tables, code blocks)
.\.venv\Scripts\chunkxray.exe inspect docs

# 2. Audit structural chunking damage across all 4 strategies
.\.venv\Scripts\chunkxray.exe audit docs --show-events

# 3. Run the full Chunker x Retriever comparison with offline mock embeddings + HTML X-Ray
.\.venv\Scripts\chunkxray.exe compare <docs_dir> <eval.yaml> --mock-embeddings --html-out tmp/xray.html
```

To run with real local ONNX embeddings (`BAAI/bge-small-en-v1.5`) and Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`), omit `--mock-embeddings` (first run caches model weights locally).

---

## Complete CLI Reference

All commands and flags below match `chunkxray --help` (`v0.1.0`):

| Command | Purpose |
| :--- | :--- |
| `chunkxray inspect <path>` | Ingest `.md`, `.markdown`, `.txt`, and `.pdf` files and report char/word/line/page/block counts. |
| `chunkxray slice <path>` | Slice documents with one chunking strategy and print exact character offsets (`start..end`). |
| `chunkxray audit <path>` | Compare structural damage across chunking strategies (`damage_score` leaderboard). |
| `chunkxray search <path> <query>` | Search chunked documents interactively via `bm25`, `dense`, `hybrid`, or `rerank`. |
| `chunkxray diagnose <docs_path> <eval_path>` | Classify per-query failures with verifiable root causes and fixes. |
| `chunkxray compare <docs_path> <eval_path>` | Run the full Chunker × Retriever matrix benchmark, CI gate, JSON, and HTML X-Ray export. |

### Command Flags & Defaults

#### `chunkxray inspect <path>`
* `--json`: Emit strictly valid JSON (`IngestBundle`) to stdout.
* `--max-file-mb <int>` (default `50`): Maximum size per file in MiB.

#### `chunkxray slice <path>`
* `--strategy <str>` (default `recursive`): `fixed`, `recursive`, `sentence`, or `structure`.
* `--chunk-size <int>` (default `500`, `>= 50`): Maximum chunk size in characters.
* `--overlap <int>` (default `50`, `>= 0`): Target overlap between adjacent chunks.
* `--max-file-mb <int>` (default `50`): Maximum size per file in MiB.
* `--json`: Emit strictly valid JSON to stdout.

#### `chunkxray audit <path>`
* `--strategies <str>` (default `fixed,recursive,sentence,structure`): Comma-separated strategies to compare.
* `--chunk-size <int>` (default `500`), `--overlap <int>` (default `50`).
* `--min-healthy-chars <int>` (default `80`): Minimum healthy chunk threshold.
* `--max-file-mb <int>` (default `50`).
* `--show-events`: Print detailed structural `DamageEvent` explanations.
* `--json`: Emit strictly valid JSON to stdout.

#### `chunkxray search <path> <query>`
* `--strategy <str>` (default `structure`), `--chunk-size <int>` (default `500`), `--overlap <int>` (default `50`).
* `--retriever <str>` (default `bm25`): `bm25`, `dense`, `hybrid`, or `rerank`.
* `--model <str>` (default `BAAI/bge-small-en-v1.5`): Dense embedding model (or `hash` for zero-download mode).
* `--reranker-model <str>` (default `Xenova/ms-marco-MiniLM-L-6-v2`): Stage-2 reranker model (or `mock`).
* `--cache-dir <path>` (default `.chunkxray_cache/embeddings`), `--no-cache`.
* `--top-k <int>` (default `5`), `--max-file-mb <int>` (default `50`), `--json`.

#### `chunkxray diagnose <docs_path> <eval_path>`
* `--strategy <str>` (default `fixed`), `--retriever <str>` (default `bm25`: `bm25`, `dense`, `hybrid`, `rerank`).
* `--top-k <int>` (default `3`), `--chunk-size <int>` (default `500`), `--overlap <int>` (default `50`).
* `--mock-embeddings`: Use zero-download `HashEmbedder` and `MockRerankerBackend`.
* `--cache-dir <path>` (default `.chunkxray_cache/embeddings`), `--no-cache`, `--max-file-mb <int>` (default `50`), `--json`.

#### `chunkxray compare <docs_path> <eval_path>`
* `--strategies <str>` (default `fixed,recursive,sentence,structure`).
* `--retrievers <str>` (default `bm25,dense,hybrid`; also accepts `rerank`).
* `--chunk-size <int>` (default `500`), `--overlap <int>` (default `50`), `--top-k <int>` (default `5`), `--min-coverage <float>` (default `0.5`).
* `--model <str>` (default `BAAI/bge-small-en-v1.5`), `--reranker-model <str>` (default `Xenova/ms-marco-MiniLM-L-6-v2`).
* `--cache-dir <path>` (default `.chunkxray_cache/embeddings`), `--no-cache`, `--mock-embeddings`.
* `--min-recall <float>`, `--min-mrr <float>`, `--max-damage <float>`, `--gate-target <strategy>+<retriever>`: CI regression gate thresholds.
* `--max-file-mb <int>` (default `50`).
* `--json`: Emit `ExperimentReport` JSON to stdout (progress logs go to `stderr`).
* `--json-out <path>`: Atomically write full `ExperimentReport` JSON to disk.
* `--html-out <path>`: Atomically write standalone interactive HTML X-Ray report to disk.

### `chunkxray compare` Exit Codes
* `0`: Experiment completed (and all CI gates passed, if configured).
* `1`: File or path error (`FileNotFoundError`).
* `2`: Invalid configuration or malformed input (`ValidationError` / `ValueError`).
* `3`: CI regression gate failed (`--min-recall`, `--min-mrr`, or `--max-damage` breached).

---

## Try the Synthetic Demo

Run the end-to-end `inspect -> audit -> diagnose -> compare` pipeline on the bundled 100% synthetic **OrbitKV v2.4** corpus ([examples/demo_corpus/](examples/demo_corpus/README.md), 2 Markdown docs + 1 generated 3-page PDF, 14 evaluation queries):

```powershell
# Runs with local ONNX embeddings (BAAI/bge-small-en-v1.5) and writes outputs into tmp/
powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1

# Or run zero-download offline mode with HashEmbedder
powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1 -MockEmbeddings
```

Generated reports stay inside `.gitignore`d `tmp/` (`tmp\demo_report.json` and `tmp\xray_report.html`) so running the demo never dirties `git status`.

**Observed Local ONNX Demo Results (`chunk_size=320`, `overlap=40`, `top_k=3`):**

| Rank | Strategy | Retriever | Recall@1 | Recall@3 | MRR | NDCG@3 | Span Cov | Frag Rate | Damage Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `#1` | `structure` | `hybrid_rrf` | `0.929` | `0.929` | `0.946` | `0.929` | `1.000` | `0.000` | `0.0` |
| `#2` | `structure` | `dense` | `0.857` | `1.000` | `0.929` | `0.947` | `1.000` | `0.000` | `0.0` |
| `#3` | `structure` | `bm25` | `0.929` | `0.929` | `0.929` | `0.929` | `0.929` | `0.000` | `0.0` |
| `#4` | `recursive` | `dense` | `0.786` | `0.929` | `0.863` | `0.866` | `1.000` | `0.071` | `63.0` |
| `#5` | `fixed` | `bm25` | `0.714` | `1.000` | `0.857` | `0.895` | `0.954` | `0.143` | `87.0` |
| `#12` | `sentence` | `bm25` | `0.714` | `0.857` | `0.786` | `0.804` | `0.857` | `0.071` | `64.0` |

---

## Interactive Next.js Dashboard & Live Document Dropzone (`web/`)

Beyond the single-file HTML viewer, `web/` provides a Next.js App Router + Tailwind CSS + shadcn/ui + Motion dashboard connected to a local-only FastAPI backend (`chunkxray serve` on `127.0.0.1:8000`):

```powershell
# 1. Start both the local Python FastAPI engine (127.0.0.1:8000) and Next.js UI (localhost:3000)
powershell -ExecutionPolicy Bypass -File .\scripts\run_web.ps1
```

Open `http://localhost:3000` in Chrome or Edge:
1. Click **Live Lab** to drag and drop real `.pdf`, `.md`, or `.txt` files directly from Windows Explorer (zero files ever leave your machine).
2. Click **Analyze Dropped Documents** to inspect real structural damage and explore your files interactively in the **Document X-Ray Map** or **Side-by-Side Live Search Playground** (`fixed + bm25` vs. `structure + hybrid`).
3. Toggle Light/Dark circular theme wipes or 4 palettes (`Mono`, `Pastel`, `Ocean`, `Sage`) anytime under **Settings**.

---

## Measured Local Performance Snapshot

From [docs/PERFORMANCE.md](docs/PERFORMANCE.md) on a 20-document synthetic corpus (`423,656` chars across 18 Markdown + 2 four-page PDFs, 15 queries, `4 × 3` matrix with `BAAI/bge-small-en-v1.5` on Windows 11):
* **Cold SQLite Cache:** `150.536s` (`978` cross-strategy hits, `3,828` ONNX misses)
* **Warm SQLite Cache:** `13.092s` (`4,806` hits, `0` document misses — **`11.50x` speedup**)
* **HTML X-Ray Render:** `1.593s` (`7,699,889`-byte self-contained `.html`)
* **Peak Python Heap (`tracemalloc`):** `91.04 MiB`

---

## Honest Scope & Limitations

* **Retrieval & Chunking Scope Only:** ChunkXRay deterministically evaluates document ingestion, structural chunk integrity, and top-K retrieval ranking. It does **not** evaluate downstream LLM answer generation quality or hallucination rates.
* **Scanned / Image-Only PDFs:** PDFs without an embedded text layer require external OCR; ChunkXRay flags zero-text pages/PDFs with explicit `IngestWarning` entries instead of silently emitting empty results.
* **First-Run ONNX Model Weights:** Using `FastEmbedBackend` or `FastEmbedRerankerBackend` downloads quantized ONNX weights (~60–130 MB) once into local cache before running 100% offline. Use `--mock-embeddings` (`HashEmbedder` + `MockRerankerBackend`) for instant air-gapped dry runs.
* **Large-Doc HTML Viewer Cap:** Individual documents exceeding `150,000` characters are capped in the browser X-Ray preview pane for DOM responsiveness, while all chunking, damage auditing, and IR metrics run on 100% of every document.

---

## Documentation Index

* [Architecture & Design Rationale](docs/ARCHITECTURE.md)
* [IR Metrics, Damage Score & RRF Math](docs/METRICS_MATH.md)
* [Measured Performance & Scaling Limits](docs/PERFORMANCE.md)
* [Testing & Verification Guide](docs/TESTING.md)
* [Engineering Conventions](docs/CONVENTIONS.md)
