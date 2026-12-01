from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


@dataclass(frozen=True)
class ImageContext:
    source_path: Path
    stem: str
    input_rgb: np.ndarray
    preprocessed_rgb: np.ndarray
    preproc_steps: List[str]
    preproc_features: Dict[str, np.ndarray]


@dataclass(frozen=True)
class CropSegmentationResult:
    index: int
    box_xyxy: List[float]
    crop_rgb: np.ndarray
    prob_map: np.ndarray
    mask_u8: np.ndarray
    source_box_xyxy: List[float] | None = None


@dataclass(frozen=True)
class SegmentationResult:
    merged_prob_map: np.ndarray
    merged_mask_u8: np.ndarray
    crops: List[CropSegmentationResult] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationResult:
    normalized_mask_u8: np.ndarray
    normalized_soft_map: np.ndarray
    debug: Dict[str, Any] = field(default_factory=dict)
