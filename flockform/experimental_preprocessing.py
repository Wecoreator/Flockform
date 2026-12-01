from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - runtime guard
    cv2 = None

from .experimental_types import PreprocessOutput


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


DEFAULT_PRESETS: Dict[str, List[str]] = {
    "raw": [],
    "clahe": ["clahe_local_contrast"],
    "illumination": ["illumination_normalization"],
    "denoise": ["edge_preserving_denoise"],
    "clahe_illumination": ["clahe_local_contrast", "illumination_normalization"],
    "illumination_denoise": ["illumination_normalization", "edge_preserving_denoise"],
    "clahe_illumination_denoise": [
        "clahe_local_contrast",
        "illumination_normalization",
        "edge_preserving_denoise",
    ],
}


class ExperimentalPreprocessor:
    """
    Stage 0 preprocessor for the experimental pipeline.
    """

    def __init__(
        self,
        cfg: PreprocessingConfig,
        presets: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> None:
        self.cfg = cfg
        resolved = dict(DEFAULT_PRESETS)
        if presets is not None:
            for name, steps in presets.items():
                resolved[str(name)] = [str(s) for s in steps]
        self.presets = resolved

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

    def _export_features(self, image_rgb_uint8: np.ndarray, feature_spaces: Iterable[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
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

    def _resolve_steps(self, preset: str, extra_steps: Optional[Sequence[str]]) -> List[str]:
        if preset not in self.presets:
            raise ValueError(f"Unknown preprocessing preset: {preset!r}")

        steps = list(self.presets[preset])
        if extra_steps:
            steps.extend([str(s) for s in extra_steps if str(s).strip()])
        return steps

    def run(
        self,
        image_rgb_uint8: np.ndarray,
        preset: str,
        extra_steps: Optional[Sequence[str]] = None,
        export_features: Optional[Sequence[str]] = None,
    ) -> PreprocessOutput:
        img = self._resize_long_side(image_rgb_uint8)
        steps = self._resolve_steps(preset=preset, extra_steps=extra_steps)

        step_fns = {
            "clahe_local_contrast": self._clahe_local_contrast,
            "illumination_normalization": self._illumination_normalization,
            "edge_preserving_denoise": self._edge_preserving_denoise,
        }

        applied: List[str] = []
        for step in steps:
            fn = step_fns.get(step)
            if fn is None:
                raise ValueError(f"Unknown preprocessing step: {step!r}")
            img = fn(img)
            applied.append(step)

        features = self._export_features(img, export_features or [])
        return PreprocessOutput(image_rgb=img, applied_steps=applied, features=features)
