"""Consistent local configuration without replacing explicit process variables."""
from pathlib import Path

from dotenv import load_dotenv


def load_project_environment(root: Path | None = None) -> bool:
    root = root or Path(__file__).resolve().parents[1]
    project_env = root / ".env"
    # Keep legacy local setups working if no project-level file exists.
    path = project_env if project_env.is_file() else root / "flockform" / ".env"
    return load_dotenv(path, override=False)
