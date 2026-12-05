"""Smoke tests for package metadata and version banner."""

from chunkxray import APP_NAME, APP_TAGLINE, __version__, version_banner


def test_package_metadata() -> None:
    """Verify core package metadata constants."""
    assert APP_NAME == "chunkxray"
    assert APP_TAGLINE == "Slice. Measure. Diagnose."
    assert __version__ == "0.1.0"


def test_version_banner() -> None:
    """Verify the formatted version banner includes name, version, and tagline."""
    banner = version_banner()
    assert APP_NAME in banner
    assert __version__ in banner
    assert APP_TAGLINE in banner
    assert banner == "chunkxray v0.1.0 — Slice. Measure. Diagnose."
