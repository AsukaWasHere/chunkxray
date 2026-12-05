"""Self-contained single-file interactive HTML X-Ray report generator."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import jinja2

from chunkxray import APP_TAGLINE, __version__
from chunkxray.eval.runner import ExperimentReport, XRayDocumentContext


def safe_json_for_html(payload: object) -> str:
    """Serialize *payload* to JSON safely escaped for embedding inside HTML <script> tags."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _jinja_env() -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.PackageLoader("chunkxray.report", "templates"),
        autoescape=jinja2.select_autoescape(enabled_extensions=("html", "j2"), default=True),
    )


def render_xray_html(
    report: ExperimentReport,
    context: XRayDocumentContext | None = None,
) -> str:
    """Render a 100% offline, XSS-safe single-file interactive HTML X-Ray report."""
    resolved_context = context if context is not None else XRayDocumentContext()
    payload = {
        "app_version": __version__,
        "app_tagline": APP_TAGLINE,
        "report": report.model_dump(mode="json"),
        "context": resolved_context.model_dump(mode="json"),
    }
    env = _jinja_env()
    template = env.get_template("xray_report.html.j2")
    return template.render(
        dataset_name=report.dataset_name,
        app_version=__version__,
        app_tagline=APP_TAGLINE,
        payload_json=safe_json_for_html(payload),
    )


def write_xray_html(
    output_path: Path,
    report: ExperimentReport,
    context: XRayDocumentContext | None = None,
) -> Path:
    """Render and atomically write the standalone HTML X-Ray report to *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = render_xray_html(report, context)

    fd, tmp_name = tempfile.mkstemp(
        prefix=".chunkxray_html_",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(html)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return output_path
