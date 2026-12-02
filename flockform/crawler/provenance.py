"""Informational code provenance, recorded with each area for humans; never compared or enforced."""

import subprocess
from importlib import metadata
from pathlib import Path


def _git_short_sha(directory: Path) -> str | None:
    """Short commit of the checkout containing ``directory``; None on any failure."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(directory), capture_output=True, text=True, timeout=5
        )
        sha = result.stdout.strip()
        return sha if result.returncode == 0 and sha else None
    except Exception:
        return None


def _flockform_version() -> str:
    try:
        return metadata.version("flockform")
    except Exception:
        return "unknown"


def build_provenance(flockform_version: str | None, flockform_sha: str | None) -> str:
    """Format the provenance string, e.g. ``flockform 0.1.0+ab12cd3``."""
    return f"flockform {flockform_version or 'unknown'}" + (f"+{flockform_sha}" if flockform_sha else "")


def code_provenance() -> str:
    """``flockform <version>[+<sha>]``; never raises."""
    try:
        import flockform

        flockform_dir = Path(flockform.__file__).resolve().parent
    except Exception:
        flockform_dir = None
    try:
        return build_provenance(_flockform_version(), _git_short_sha(flockform_dir) if flockform_dir else None)
    except Exception:
        return build_provenance(None, None)
