"""Device selection shared by the GPU stages (GroundingDINO, CLIP, BiRefNet)."""
from __future__ import annotations

import re

_DEVICE = re.compile(r"auto|cpu|cuda(?::(\d+))?")


def resolve_device(requested: str) -> str:
    """Resolve a configured device string to a concrete torch device name.

    "auto"      -> "cuda" when torch.cuda.is_available(), otherwise "cpu".
    "cpu"       -> "cpu".
    "cuda[:N]"  -> as given; raises RuntimeError when CUDA (or device N) is unavailable.
                   An explicit CUDA request never falls back to the CPU silently.
    """
    import torch

    name = str(requested).strip().lower()
    match = _DEVICE.fullmatch(name)
    if match is None:
        raise ValueError(f"Unsupported device {requested!r}; use 'auto', 'cpu', 'cuda' or 'cuda:N'")
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError(f"Device {requested!r} was requested but CUDA is not available; "
                           "use device 'auto' to fall back to the CPU or 'cpu' to run there explicitly")
    if match.group(1) is not None and int(match.group(1)) >= torch.cuda.device_count():
        raise RuntimeError(f"Device {requested!r} was requested but only {torch.cuda.device_count()} "
                           "CUDA device(s) are present")
    return name
