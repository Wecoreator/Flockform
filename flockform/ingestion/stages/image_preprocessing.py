from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - runtime guard
    cv2 = None

from ..records import PreprocessOutput


def _as_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class PreprocessingConfig:
    resize_long_side: int = 1024
    allow_upscale: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    illumination_blur_sigma: float = 35.0
    denoise_strength: int = 7
    illumination_downsample: int = 1


# The only preprocessing recipe the pipeline ships (config validation enforces the preset name).
STEPS = ("clahe_local_contrast", "illumination_normalization", "edge_preserving_denoise")


class ImagePreprocessor:
    """Stage 0 image preprocessor: resize, then CLAHE, illumination normalization and denoise."""

    def __init__(self, cfg: PreprocessingConfig) -> None:
        self.cfg = cfg

    def _resize_long_side(self, image_rgb_uint8: np.ndarray) -> np.ndarray:
        h, w = image_rgb_uint8.shape[:2]
        target = int(self.cfg.resize_long_side)
        if h <= 0 or w <= 0 or target <= 0:
            return image_rgb_uint8

        long_side = max(h, w)
        if long_side == target:
            return image_rgb_uint8
        if (long_side < target) and (not self.cfg.allow_upscale):
            return image_rgb_uint8

        scale = float(target) / float(long_side)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))

        if cv2 is not None:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            return cv2.resize(image_rgb_uint8, (new_w, new_h), interpolation=interp)

        pil = Image.fromarray(image_rgb_uint8)
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return np.array(pil, dtype=np.uint8)

    def _clahe_local_contrast(self, image_rgb_uint8: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return image_rgb_uint8

        lab = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=max(0.1, float(self.cfg.clahe_clip_limit)),
            tileGridSize=(max(1, int(self.cfg.clahe_tile_grid_size)),) * 2,
        )
        l2 = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)
        return _as_uint8(out)

    def _illumination_normalization(self, image_rgb_uint8: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return image_rgb_uint8

        img_f = image_rgb_uint8.astype(np.float32)
        gray = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sigma = max(1.0, float(self.cfg.illumination_blur_sigma))
        factor = max(1, int(self.cfg.illumination_downsample))
        if factor > 1 and min(gray.shape) >= 2 * factor:
            small = cv2.resize(gray, (max(1, gray.shape[1] // factor), max(1, gray.shape[0] // factor)), interpolation=cv2.INTER_AREA)
            illum = cv2.resize(
                cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / factor, sigmaY=sigma / factor),
                (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR,
            )
        else:
            illum = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        illum = np.clip(illum, 1.0, 255.0)

        target_gray = np.clip((gray / illum) * 128.0, 0.0, 255.0)
        gain = target_gray / np.clip(gray, 1.0, 255.0)
        gain = np.clip(gain, 0.5, 2.0)

        out = img_f * gain[..., None]
        return _as_uint8(out)

    def _edge_preserving_denoise(self, image_rgb_uint8: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return image_rgb_uint8

        d = max(3, int(self.cfg.denoise_strength))
        if d % 2 == 0:
            d += 1

        if hasattr(cv2, "edgePreservingFilter"):
            bgr = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR)
            den = cv2.edgePreservingFilter(
                bgr,
                flags=1,
                sigma_s=float(max(30, d * 8)),
                sigma_r=0.12,
            )
            return cv2.cvtColor(den, cv2.COLOR_BGR2RGB)

        den = cv2.bilateralFilter(
            image_rgb_uint8,
            d=d,
            sigmaColor=float(30 + d * 3),
            sigmaSpace=float(30 + d * 3),
        )
        return _as_uint8(den)

    def _export_features(self, image_rgb_uint8: np.ndarray, feature_spaces: Iterable[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in feature_spaces:
            key = str(name).strip().lower()
            if key == "rgb":
                out["rgb"] = image_rgb_uint8.copy()
                continue

            if cv2 is None:
                continue
            if key == "lab":
                out["lab"] = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2LAB)
            elif key == "hsv":
                out["hsv"] = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2HSV)
        return out

    def run(self, image_rgb_uint8: np.ndarray, export_features: Optional[Sequence[str]] = None) -> PreprocessOutput:
        img = self._resize_long_side(image_rgb_uint8)
        step_fns = {
            "clahe_local_contrast": self._clahe_local_contrast,
            "illumination_normalization": self._illumination_normalization,
            "edge_preserving_denoise": self._edge_preserving_denoise,
        }
        applied: list[str] = []
        for step in STEPS:
            img = step_fns[step](img)
            applied.append(step)

        features = self._export_features(img, export_features or [])
        return PreprocessOutput(image_rgb=img, applied_steps=applied, features=features)
