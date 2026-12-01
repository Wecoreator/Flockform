from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np


_NEIGHBOR_BITS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def _thinning_rules() -> np.ndarray:
    rules = np.zeros((2, 256), dtype=bool)
    for code in range(256):
        ring = [(code >> bit) & 1 for bit in range(8)]
        transitions = sum(a == 0 and b == 1 for a, b in zip(ring, ring[1:] + ring[:1]))
        if not (2 <= sum(ring) <= 6 and transitions == 1):
            continue
        north, east, south, west = ring[::2]
        rules[0, code] = not (north * east * south or east * south * west)
        rules[1, code] = not (north * east * west or north * south * west)
    return rules


_THINNING_RULES = _thinning_rules()


@dataclass
class SkeletonizationStage:
    max_iterations: int = 512

    @staticmethod
    def _thinning_iteration(img: np.ndarray, step: int) -> tuple[np.ndarray, int]:
        """
        Single Zhang-Suen thinning sub-iteration.
        `img` is binary uint8 with values {0,1}.
        """
        out = img.copy()
        if min(img.shape) < 3:
            return out, 0
        # The eight binary neighbors encode an integer in [0, 255].
        encoded = cv2.filter2D(img, -1, _NEIGHBOR_BITS, borderType=cv2.BORDER_CONSTANT)
        center = out[1:-1, 1:-1]
        remove = (center == 1) & _THINNING_RULES[int(step != 0), encoded[1:-1, 1:-1]]
        center[remove] = 0
        return out, int(remove.sum())

    def _skeletonize(self, mask_bool: np.ndarray) -> tuple[np.ndarray, Dict[str, Any]]:
        if not bool(mask_bool.any()):
            return np.zeros_like(mask_bool, dtype=np.uint8), {
                "iterations": 0,
                "converged": True,
                "input_area_px": 0,
                "output_area_px": 0,
                "removed_total_px": 0,
            }

        img = mask_bool.astype(np.uint8)
        removed_total = 0
        converged = False
        iterations = 0

        for i in range(max(1, int(self.max_iterations))):
            iterations = i + 1
            img, removed0 = self._thinning_iteration(img, step=0)
            img, removed1 = self._thinning_iteration(img, step=1)
            removed_total += int(removed0 + removed1)
            # Each sub-iteration only deletes pixels.
            if removed0 + removed1 == 0:
                converged = True
                break

        return img.astype(np.uint8), {
            "iterations": int(iterations),
            "converged": bool(converged),
            "input_area_px": int(mask_bool.sum()),
            "output_area_px": int(img.sum()),
            "removed_total_px": int(removed_total),
        }

    def run(self, mask_u8: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if mask_u8.ndim != 2:
            raise ValueError(f"Skeletonization expects a binary mask (H,W), got {mask_u8.shape}")
        mask_bool = mask_u8 > 0
        ys, xs = np.nonzero(mask_bool)
        if ys.size == 0:
            skeleton_bool, debug = self._skeletonize(mask_bool)
            return skeleton_bool * 255, debug

        # Zhang-Suen only inspects immediate neighbors. One pixel of zero border
        # preserves the full-canvas result while avoiding repeated 512² scans.
        y0, y1 = max(0, int(ys.min()) - 1), min(mask_bool.shape[0], int(ys.max()) + 2)
        x0, x1 = max(0, int(xs.min()) - 1), min(mask_bool.shape[1], int(xs.max()) + 2)
        roi = mask_bool[y0:y1, x0:x1]
        # Where the ROI meets the original image edge, those pixels remain fixed.
        skeleton_roi, debug = self._skeletonize(roi)
        output = np.zeros(mask_bool.shape, dtype=np.uint8)
        output[y0:y1, x0:x1] = skeleton_roi * 255
        return output, debug
