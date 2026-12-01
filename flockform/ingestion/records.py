"""Plain data records passed between the ingestion stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ImageContext:
    source_path: Path
    stem: str
    input_rgb: np.ndarray
    preprocessed_rgb: np.ndarray
    preproc_steps: list[str]
    preproc_features: dict[str, np.ndarray]


@dataclass(frozen=True)
class CropSegmentationResult:
    index: int
    box_xyxy: list[float]
    crop_rgb: np.ndarray
    prob_map: np.ndarray
    mask_u8: np.ndarray
    source_box_xyxy: list[float] | None = None


@dataclass(frozen=True)
class SegmentationResult:
    merged_prob_map: np.ndarray
    merged_mask_u8: np.ndarray
    crops: list[CropSegmentationResult] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationResult:
    normalized_mask_u8: np.ndarray
    normalized_soft_map: np.ndarray
    debug: dict[str, Any] = field(default_factory=dict)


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
    debug: dict[str, Any] = field(default_factory=dict)
