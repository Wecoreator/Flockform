from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class PreprocessOutput:
    image_rgb: np.ndarray
    applied_steps: list[str]
    features: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class ProposalResult:
    backend: str
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    labels: list[str]
    polygons: Optional[list[np.ndarray]] = None
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentationStageResult:
    backend: str
    full_prob_map: Optional[np.ndarray]
    crop_prob_map: Optional[np.ndarray]
    merged_prob_map: np.ndarray
    merged_mask_u8: np.ndarray
    debug: dict[str, Any] = field(default_factory=dict)
