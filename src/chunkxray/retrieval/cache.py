"""SQLite-backed SHA-256 disk cache for float32 embedding vectors."""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

DEFAULT_CACHE_DIR = Path(".chunkxray_cache") / "embeddings"
_DB_FILENAME = "embeddings.sqlite3"
_SQL_BATCH_SIZE = 500


def make_cache_key(model_name: str, text: str) -> str:
    """Compute a deterministic SHA-256 key scoped by embedding model and text."""
    payload = f"{model_name}\0{text}".encode()
    return hashlib.sha256(payload).hexdigest()


class EmbeddingCache:
    """Persistent single-file SQLite cache mapping (model_name, sha256(text)) -> float32 vector."""

    def __init__(self, cache_dir: Path | None = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self._db_path: Path | None = None
        self.hits: int = 0
        self.misses: int = 0

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._db_path = cache_dir / _DB_FILENAME
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        return sqlite3.connect(str(self._db_path))

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )

    @property
    def hit_rate(self) -> float:
        """Return cache hit ratio in [0.0, 1.0]."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def reset_stats(self) -> None:
        """Zero out hit/miss counters."""
        self.hits = 0
        self.misses = 0

    def get_many(self, model_name: str, texts: Sequence[str]) -> dict[int, npt.NDArray[np.float32]]:
        """Look up cached vectors for *texts*, updating hit/miss counters."""
        if not texts:
            return {}
        if self._db_path is None:
            self.misses += len(texts)
            return {}

        keys = [make_cache_key(model_name, text) for text in texts]
        unique_keys = list(dict.fromkeys(keys))
        found_by_key: dict[str, npt.NDArray[np.float32]] = {}

        with contextlib.closing(self._connect()) as conn:
            for offset in range(0, len(unique_keys), _SQL_BATCH_SIZE):
                batch = unique_keys[offset : offset + _SQL_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT cache_key, dim, vector FROM embeddings "
                    f"WHERE cache_key IN ({placeholders})",
                    batch,
                ).fetchall()
                for cache_key, dim, blob in rows:
                    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
                    if arr.shape == (int(dim),):
                        found_by_key[str(cache_key)] = arr

        results: dict[int, npt.NDArray[np.float32]] = {}
        for idx, key in enumerate(keys):
            vec = found_by_key.get(key)
            if vec is not None:
                results[idx] = vec
                self.hits += 1
            else:
                self.misses += 1
        return results

    def put_many(
        self,
        model_name: str,
        texts: Sequence[str],
        vectors: npt.NDArray[np.float32],
    ) -> None:
        """Persist *vectors* for *texts* atomically into SQLite."""
        if self._db_path is None or not texts:
            return
        if len(texts) != vectors.shape[0]:
            raise ValueError(f"Expected {len(texts)} vectors, got shape {vectors.shape}.")

        rows = [
            (
                make_cache_key(model_name, text),
                model_name,
                int(vectors.shape[1]),
                np.asarray(vectors[idx], dtype="<f4").tobytes(),
            )
            for idx, text in enumerate(texts)
        ]

        with contextlib.closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (cache_key, model_name, dim, vector)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def close(self) -> None:
        """No-op hook provided for explicit resource-lifecycle symmetry."""

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
