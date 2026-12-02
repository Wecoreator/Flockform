"""Install the crawler into the active Python environment.

    python deploy/install.py            # CPU wheels
    PYTORCH_INDEX=https://download.pytorch.org/whl/cu126 python deploy/install.py   # NVIDIA GPU

Used by the Docker image and by deploy/host_setup.py. It installs ``.[ingestion,crawler]`` from the
repository root, takes torch/torchvision from the wheel index named by ``PYTORCH_INDEX`` (CPU by
default, for example https://download.pytorch.org/whl/cu126 for NVIDIA GPUs) and pins everything
else with deploy/constraints.txt for reproducible installs.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_INDEX = "https://download.pytorch.org/whl/cpu"
# Hardware wheels follow the torch build chosen through PYTORCH_INDEX, never a pin from the lock.
HARDWARE_PREFIXES = ("torch==", "torchvision==", "nvidia-", "cuda-", "triton==", "pytorch-triton")


def application_requirements(constraints: str) -> str:
    """Constraint lines for ordinary packages: no torch/CUDA wheels (nvidia-ml-py stays)."""
    kept = []
    for line in constraints.splitlines():
        text = line.strip().lower()
        if text.startswith("nvidia-ml-py==") or not text.startswith(HARDWARE_PREFIXES):
            kept.append(line)
    return "\n".join(kept)


def torch_pins(constraints: str) -> dict[str, str]:
    """Pinned ``torch`` and ``torchvision`` versions from constraints text."""
    pins = {}
    for name in ("torch", "torchvision"):
        match = re.search(rf"^{name}==([^\s;]+)", constraints, re.MULTILINE)
        if not match:
            raise RuntimeError(f"{name} is not pinned in deploy/constraints.txt")
        pins[name] = match.group(1)
    return pins


def main() -> None:
    """Install torch first (from PYTORCH_INDEX), then the project with every other pin from constraints.txt."""
    root = Path(__file__).resolve().parent.parent
    constraints = root / "deploy" / "constraints.txt"
    pins = torch_pins(constraints.read_text(encoding="utf-8"))
    index = os.environ.get("PYTORCH_INDEX", DEFAULT_INDEX)
    pip = [sys.executable, "-m", "pip", "install"]
    subprocess.run([*pip, *(f"{name}=={version}" for name, version in pins.items()), "--index-url", index], check=True)
    subprocess.run([*pip, "-c", str(constraints), f"{root}[ingestion,crawler]"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
