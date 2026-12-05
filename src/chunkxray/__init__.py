"""ChunkXRay package metadata and top-level constants."""

from __future__ import annotations

APP_NAME = "chunkxray"
APP_TAGLINE = "Slice. Measure. Diagnose."
__version__ = "0.1.0"

__all__ = [
    "APP_NAME",
    "APP_TAGLINE",
    "__version__",
    "version_banner",
]


def version_banner() -> str:
    """Return the human-readable application banner string."""
    return f"{APP_NAME} v{__version__} — {APP_TAGLINE}"
