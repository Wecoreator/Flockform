from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import PreprocessingStageConfig


@dataclass
class PreprocessingStage:
    cfg: PreprocessingStageConfig

    def __post_init__(self) -> None:
        try:
            from .experimental_preprocessing import ExperimentalPreprocessor, PreprocessingConfig
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing optional dependency 'experimental_preprocessing' "
                "(copied from another project)."
            ) from exc

        self._impl = ExperimentalPreprocessor(
            PreprocessingConfig(
                resize_long_side=self.cfg.resize_long_side,
                allow_upscale=self.cfg.allow_upscale,
                clahe_clip_limit=self.cfg.clahe_clip_limit,
                clahe_tile_grid_size=self.cfg.clahe_tile_grid_size,
                illumination_blur_sigma=self.cfg.illumination_blur_sigma,
                denoise_strength=self.cfg.denoise_strength,
                illumination_downsample=self.cfg.illumination_downsample,
            )
        )

    def run(self, image_rgb_uint8: np.ndarray, export_features: bool = True) -> Any:
        return self._impl.run(
            image_rgb_uint8=image_rgb_uint8,
            preset=self.cfg.preset,
            extra_steps=self.cfg.extra_steps,
            export_features=self.cfg.export_features if export_features else [],
        )
