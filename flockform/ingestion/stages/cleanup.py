from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...config import PostprocessingCleanupConfig

try:
    import cv2
except Exception:
    cv2 = None


@dataclass
class PostprocessingCleanupStage:
    cfg: PostprocessingCleanupConfig

    def __post_init__(self) -> None:
        if bool(self.cfg.enabled) and cv2 is None:
            raise ModuleNotFoundError(
                "OpenCV (cv2) is required when postprocessing_cleanup is enabled."
            )

    def _remove_small_blobs(self, mask_bool: np.ndarray, min_area: int) -> tuple[np.ndarray, int]:
        if min_area <= 1 or not bool(mask_bool.any()):
            return mask_bool, 0
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return mask_bool, 0
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False  # Background must never become foreground.
        removed = (num_labels - 1) - int(np.count_nonzero(keep))
        return keep[labels], int(removed)

    def _fill_small_holes(self, mask_bool: np.ndarray, max_hole_area: int) -> tuple[np.ndarray, int]:
        if max_hole_area <= 0:
            return mask_bool, 0
        inv = np.logical_not(mask_bool).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        if num_labels <= 1:
            return mask_bool, 0

        h, w = mask_bool.shape
        fill = np.zeros(num_labels, dtype=bool)
        left = stats[:, cv2.CC_STAT_LEFT]
        top = stats[:, cv2.CC_STAT_TOP]
        widths = stats[:, cv2.CC_STAT_WIDTH]
        heights = stats[:, cv2.CC_STAT_HEIGHT]
        candidates = ((left > 0) & (top > 0) & (left + widths < w)
                      & (top + heights < h) & (stats[:, cv2.CC_STAT_AREA] <= max_hole_area))
        candidates[0] = False
        for label in np.flatnonzero(candidates):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            ww = int(stats[label, cv2.CC_STAT_WIDTH])
            hh = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])

            # Translation leaves contour lengths unchanged. Scan only this
            # component's bounds instead of allocating a full-frame mask.
            component = (labels[y:y + hh, x:x + ww] == label).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perimeter = float(sum(cv2.arcLength(cnt, True) for cnt in contours))
            if perimeter <= 1e-6:
                continue
            compactness = float((4.0 * math.pi * float(area)) / max(1e-6, perimeter * perimeter))
            aspect = float(max(ww, hh)) / float(max(1, min(ww, hh)))
            if compactness < float(self.cfg.min_hole_compactness):
                continue
            if aspect > float(self.cfg.max_hole_aspect_ratio):
                continue
            fill[label] = True
        return mask_bool | fill[labels], int(np.count_nonzero(fill))

    def _smooth_boundary(self, mask_bool: np.ndarray) -> np.ndarray:
        sigma = max(0.0, float(self.cfg.smooth_distance_sigma))
        if sigma <= 0.0:
            return mask_bool
        iterations = max(1, int(self.cfg.smooth_iterations))
        mask_u8 = (mask_bool.astype(np.uint8) * 255)
        dist_in = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5).astype(np.float32)
        dist_out = cv2.distanceTransform((255 - mask_u8), cv2.DIST_L2, 5).astype(np.float32)
        signed = dist_in - dist_out

        k = int(max(3, 2 * int(math.ceil(3.0 * sigma)) + 1))
        for _ in range(iterations):
            signed = cv2.GaussianBlur(signed, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        return signed >= 0.0

    def _cleanup_single(self, mask_u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        if mask_u8.ndim != 2:
            raise ValueError(f"Cleanup expects a binary mask (H,W), got {mask_u8.shape}")

        before_bool = mask_u8 > 0
        work = before_bool.copy()
        debug: dict[str, Any] = {
            "before_area_px": int(before_bool.sum()),
            "after_area_px": int(before_bool.sum()),
            "reference_area_px": int(before_bool.sum()),
            "small_blobs_removed": 0,
            "small_holes_filled": 0,
            "boundary_smoothed": False,
            "guardrail_triggered": False,
        }

        if bool(self.cfg.remove_small_blobs):
            work, removed = self._remove_small_blobs(work, min_area=max(1, int(self.cfg.min_blob_area_px)))
            debug["small_blobs_removed"] = int(removed)
        reference_bool = work.copy()
        reference_area = int(reference_bool.sum())
        debug["reference_area_px"] = int(reference_area)

        if bool(self.cfg.fill_small_holes):
            work, filled = self._fill_small_holes(work, max_hole_area=max(0, int(self.cfg.max_hole_area_px)))
            debug["small_holes_filled"] = int(filled)

        if bool(self.cfg.smooth_boundary):
            work = self._smooth_boundary(work)
            debug["boundary_smoothed"] = True

        if reference_area > 0:
            area_now = int(work.sum())
            growth_ratio = (float(area_now) / float(reference_area)) - 1.0
            shrink_ratio = 1.0 - (float(area_now) / float(reference_area))
            debug["growth_ratio_vs_reference"] = float(growth_ratio)
            debug["shrink_ratio_vs_reference"] = float(shrink_ratio)
            if growth_ratio > float(self.cfg.max_area_growth_ratio) or shrink_ratio > float(self.cfg.max_area_shrink_ratio):
                work = reference_bool
                debug["guardrail_triggered"] = True
                debug["guardrail_reason"] = "area_change_out_of_bounds"

        debug["after_area_px"] = int(work.sum())
        debug["delta_area_px"] = int(debug["after_area_px"] - debug["before_area_px"])
        return (work.astype(np.uint8) * 255), debug

    def run_mask(self, mask_u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        if not bool(self.cfg.enabled):
            mask_bool = mask_u8 > 0
            return (mask_bool.astype(np.uint8) * 255), {"enabled": False}
        cleaned, debug = self._cleanup_single(mask_u8)
        return cleaned, {"enabled": True, **debug}
