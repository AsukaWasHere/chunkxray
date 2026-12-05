# ChunkXRay Architecture

ChunkXRay is built as a modular, strictly typed offline pipeline where **every stage shares a single canonical character-offset coordinate space** (`doc.text[start_char:end_char]`).

---

## End-to-End Data Flow

```text
  .md / .txt / .pdf                    eval.yaml / eval.json
         |                                       |
         v                                       v
+--------------------+                 +--------------------+
| ingest/loader.py   |                 | eval/dataset.py    |
| - UTF-8 / PyMuPDF  |                 | - yaml.safe_load   |
| - \r\n -> \n norm  |                 | - Span resolution  |
| - PageSpan offsets |                 +---------+----------+
+---------+----------+                           |
          |                                      |
          v                                      |
+--------------------+                           |
| ingest/blocks.py   |                           |
| - Code fences      |                           |
| - Headings, Tables |                           |
| - Lists, Sentences |                           |
+---------+----------+                           |
          |                                      |
          v                                      |
+--------------------+     +------------------+  |
| chunkers/          | --> | audit/damage.py  |  |
| - fixed, recursive |     | - Broken tables  |  |
| - sentence         |     | - Split code     |  |
| - structure        |     | - Orphan heading |  |
+---------+----------+     | - Mid-sent cuts  |  |
          |                +--------+---------+  |
          v                         |            |
+--------------------+              |            |
| retrieval/         |              |            |
| - bm25s (Lucene)   |              |            |
| - fastembed ONNX   |              |            |
|   + SQLite cache   |              |            |
| - hybrid_rrf       |              |            |
| - hybrid_rerank    |              |            |
+---------+----------+              |            |
          |                         |            |
          +------------+------------+------------+
                       |
                       v
         +-------------+-------------+
         | eval/metrics.py &         |
         | eval/diagnose.py          |
         | - Recall@K, MRR, NDCG@K   |
         | - Span Cov, Frag Rate     |
         | - RootCauseCode verdicts  |
         +-------------+-------------+
                       |
                       v
         +-------------+-------------+
         | report/                   |
         | - terminal.py (Rich)      |
         | - json_out.py (atomic)    |
         | - html_xray.py (Jinja2)   |
         +---------------------------+
```

---

## Module Responsibility Table

| Module | Responsibility |
| :--- | :--- |
| [models.py](../src/chunkxray/models.py) | Frozen Pydantic v2 schemas (`Document`, `PageSpan`, `StructuralBlock`, `Chunk`, `DamageEvent`, `StrategyAuditReport`, `RetrievedHit`) with offset-bounds validators. |
| [cli.py](../src/chunkxray/cli.py) | Typer CLI exposing `inspect`, `slice`, `audit`, `search`, `diagnose`, and `compare`. |
| [ingest/loader.py](../src/chunkxray/ingest/loader.py) | Safe single-file/directory ingestion for `.md`, `.markdown`, `.txt`, and layout-aware `.pdf` (`pymupdf 2.2` `to_markdown`), symlink/size guards, and `\r\n` → `\n` normalization. |
| [ingest/blocks.py](../src/chunkxray/ingest/blocks.py) | Deterministic line-cursor structural scanner (`scan_structural_blocks`) and code/table/abbreviation-aware `find_sentence_spans`. |
| [chunkers/base.py](../src/chunkxray/chunkers/base.py) | `ChunkerConfig`, `BaseChunker`, and `build_chunk` (shifts `start_char`/`end_char` when trimming whitespace). |
| [chunkers/fixed.py](../src/chunkxray/chunkers/fixed.py) | Naive fixed character sliding-window baseline (`"fixed"`). |
| [chunkers/recursive.py](../src/chunkxray/chunkers/recursive.py) | Offset-preserving hierarchical recursive splitter over `("\n\n", "\n", ". ", " ", "")` (`"recursive"`). |
| [chunkers/sentence.py](../src/chunkxray/chunkers/sentence.py) | Sentence-packed splitter with whole-sentence overlap (`"sentence"`). |
| [chunkers/structure.py](../src/chunkxray/chunkers/structure.py) | Heading-stack breadcrumbs, anti-orphan binding, atomic tables/code fences, and header-preserving giant-table row splits (`"structure"`). |
| [audit/damage.py](../src/chunkxray/audit/damage.py) | Deterministic structural integrity auditor (`audit_document_chunks`, `audit_corpus`, `compute_damage_score`). |
| [retrieval/base.py](../src/chunkxray/retrieval/base.py) | Swappable `BaseRetriever` interface (`index`, `search`, `batch_search`). |
| [retrieval/bm25.py](../src/chunkxray/retrieval/bm25.py) | Lucene BM25S sparse retriever with identifier-preserving `tokenize_lexical`. |
| [retrieval/cache.py](../src/chunkxray/retrieval/cache.py) | Single-file SQLite SHA-256 disk cache storing `(model_name, sha256(text))` → little-endian `float32` BLOBs. |
| [retrieval/dense.py](../src/chunkxray/retrieval/dense.py) | `EmbeddingBackend` (`FastEmbedBackend` ONNX + `HashEmbedder`), L2 normalization, and exact NumPy cosine `DenseRetriever`. |
| [retrieval/hybrid.py](../src/chunkxray/retrieval/hybrid.py) | `reciprocal_rank_fusion` and `HybridRetriever` (with `from_indexed` index reuse). |
| [retrieval/rerank.py](../src/chunkxray/retrieval/rerank.py) | `RerankerBackend` (`FastEmbedRerankerBackend` + `MockRerankerBackend`) and 2-stage `RerankedRetriever`. |
| [eval/dataset.py](../src/chunkxray/eval/dataset.py) | Strict `extra="forbid"` YAML/JSON eval loader (`yaml.safe_load`) and exact/whitespace-normalized span resolver. |
| [eval/metrics.py](../src/chunkxray/eval/metrics.py) | `Recall@K`, `MRR`, overlap-deduplicated `NDCG@K`, `Span Coverage`, and `Fragmentation Rate`. |
| [eval/diagnose.py](../src/chunkxray/eval/diagnose.py) | Evidence-driven `RootCauseCode` classifier (`diagnose_queries`). |
| [eval/runner.py](../src/chunkxray/eval/runner.py) | Controlled Chunker × Retriever matrix runner, `XRayDocumentContext` builder, and CI gate evaluator. |
| [report/terminal.py](../src/chunkxray/report/terminal.py) | Rich leaderboard, worst-vs-best delta summary, and CI gate terminal output. |
| [report/json_out.py](../src/chunkxray/report/json_out.py) | Atomic UTF-8 JSON serializer/writer (`os.replace`). |
| [report/html_xray.py](../src/chunkxray/report/html_xray.py) | Jinja2 + inline vanilla JS single-file HTML X-Ray renderer with `safe_json_for_html` XSS escaping. |

---

## Key Engineering Design Decisions & Trade-offs

1. **Exact Character Offsets + Separate `context_prefix`:**
   Off-the-shelf splitters frequently strip whitespace or prepend metadata directly into chunk strings, breaking source coordinates. ChunkXRay treats `doc.text[start_char:end_char] == chunk.text` as a hard Pydantic invariant and keeps section breadcrumbs/repeated table headers in `chunk.context_prefix` (concatenated only inside `chunk.retrieval_text`). That lets retrievers benefit from context while structural auditing and HTML highlighting remain 100% exact.
2. **Span-Based Ground Truth Instead of Chunk-ID Ground Truth:**
   Ground truth anchored to `chunk_04` cannot compare `fixed` against `structure` because different chunkers produce incompatible chunk boundaries. Anchoring `eval.yaml` answers to document `(start_char, end_char)` spans makes every chunking strategy fairly comparable on the same questions.
3. **Lean Offline Stack (`pymupdf` 2.x + `bm25s` + `fastembed` ONNX + `numpy`):**
   Avoids multi-gigabyte PyTorch installs, vector database daemons, and C++ FAISS build headaches on Windows while delivering real local CPU neural embeddings and cross-encoder reranking.
4. **Single-File SQLite `float32` BLOB Cache:**
   Storing vectors in `.chunkxray_cache/embeddings/embeddings.sqlite3` prevents thousands of small `.npy`/JSON files on Windows NTFS, enables atomic 500-key `SELECT` batches, and scopes keys by `sha256(model_name + "\0" + text)`.
5. **Zero-CDN Single-File HTML X-Ray with Sorted Breakpoint Slicing:**
   Embedding `safe_json_for_html` data into a self-contained Jinja2 template with vanilla JS (`createTextNode` only) makes reports trivial to share in CI artifacts with zero server setup. Partitioning overlapping chunks at sorted unique `[start, end]` breakpoints guarantees every character of a document is rendered once with clear overlap markers.
6. **Zero-Redundancy Matrix Execution:**
   `HybridRetriever.from_indexed(...)` and `RerankedRetriever.from_indexed(...)` reuse the already-built `Bm25Retriever` and `DenseRetriever` instances per strategy instead of re-chunking or re-embedding the same text across cells.
