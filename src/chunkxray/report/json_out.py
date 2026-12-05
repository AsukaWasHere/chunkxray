"""Deterministic JSON report formatting and atomic disk export."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from chunkxray import APP_TAGLINE, __version__
from chunkxray.eval.runner import ExperimentReport, XRayDocumentContext


def _atomic_write_text(output_path: Path, content: str) -> Path:
    """Write UTF-8 *content* to *output_path* atomically via a temporary sibling file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".chunkxray_",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def format_experiment_json(report: ExperimentReport) -> str:
    """Serialize *report* into deterministic indented JSON."""
    return report.model_dump_json(indent=2)


def write_experiment_json(report: ExperimentReport, output_path: Path) -> Path:
    """Write *report* as UTF-8 JSON atomically via a temporary sibling file."""
    return _atomic_write_text(output_path, format_experiment_json(report) + "\n")


def build_web_bundle_payload(
    report: ExperimentReport,
    context: XRayDocumentContext | None = None,
) -> dict[str, object]:
    """Assemble combined ExperimentReport + XRayDocumentContext JSON payload for web viewers."""
    resolved_context = context if context is not None else XRayDocumentContext()
    ctx_dump = resolved_context.model_dump(mode="json")
    return {
        "schema_version": report.schema_version,
        "app_version": __version__,
        "app_tagline": APP_TAGLINE,
        "report": report.model_dump(mode="json"),
        "documents": ctx_dump["documents"],
        "chunks_by_strategy": ctx_dump["chunks_by_strategy"],
        "damage_by_strategy": ctx_dump["damage_by_strategy"],
        "resolved_queries": ctx_dump["resolved_queries"],
    }


def write_web_bundle_json(
    output_path: Path,
    report: ExperimentReport,
    context: XRayDocumentContext | None = None,
) -> Path:
    """Atomically write the combined report + X-Ray context JSON bundle for the web app."""
    payload = build_web_bundle_payload(report, context)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return _atomic_write_text(output_path, serialized)
