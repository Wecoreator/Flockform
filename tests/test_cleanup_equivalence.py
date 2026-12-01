"""Compare the optimized cleanup against the original full-frame loops."""
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from flockform.config import PostprocessingCleanupConfig
from flockform.ingestion.stages.cleanup import PostprocessingCleanupStage


class OriginalCleanup(PostprocessingCleanupStage):
    def _remove_small_blobs(self, mask_bool, min_area):
        if min_area <= 1 or not bool(mask_bool.any()):
            return mask_bool, 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
        out = np.zeros_like(mask_bool, dtype=bool)
        removed = 0
        for label in range(1, count):
            if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
                out[labels == label] = True
            else:
                removed += 1
        return out, removed

    def _fill_small_holes(self, mask_bool, max_hole_area):
        if max_hole_area <= 0:
            return mask_bool, 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats((~mask_bool).astype(np.uint8), connectivity=8)
        h, w = mask_bool.shape
        out = mask_bool.copy()
        filled = 0
        for label in range(1, count):
            x, y, ww, hh, area = map(int, stats[label])
            if x <= 0 or y <= 0 or x + ww >= w or y + hh >= h or area > max_hole_area:
                continue
            component = (labels == label).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perimeter = float(sum(cv2.arcLength(cnt, True) for cnt in contours))
            if perimeter <= 1e-6:
                continue
            compactness = (4.0 * math.pi * area) / max(1e-6, perimeter * perimeter)
            aspect = float(max(ww, hh)) / max(1, min(ww, hh))
            if compactness < self.cfg.min_hole_compactness or aspect > self.cfg.max_hole_aspect_ratio:
                continue
            out[labels == label] = True
            filled += 1
        return out, filled


def masks():
    yield np.zeros((48, 64), bool)
    yield np.ones((48, 64), bool)
    yield np.ones((1, 1), bool)
    structured = np.ones((96, 128), np.uint8)
    structured[0:5, 10:15] = 0  # Border-connected cavity must not fill.
    structured[10, 10] = 0  # Zero-perimeter hole must not fill.
    structured[20:23, 20:28] = 0  # Exactly 24 pixels.
    structured[30:32, 10:45] = 0  # Elongated hole.
    structured[40:60, 50:70] = 0
    structured[45:55, 55:65] = 1  # Island inside a hole.
    structured[70:72, 80:82] = 0
    structured[72:74, 82:84] = 0  # Diagonal 8-connectivity.
    yield structured.astype(bool)
    yield ~structured.astype(bool)
    for seed in range(12):
        rng = np.random.default_rng(seed)
        mask = rng.random((79, 113)) < (.12 if seed % 2 else .85)
        yield mask
        yield mask[::2, ::2]  # Non-contiguous input.


@pytest.mark.parametrize('min_area,max_area,compactness,aspect', [
    (1, 0, .2, 4.), (2, 24, .2, 4.), (64, 64, .5, 2.), (8, 1000, 0., 100.),
])
def test_cleanup_matches_original_pixels_counts_and_debug(min_area, max_area, compactness, aspect):
    cfg = replace(PostprocessingCleanupConfig(), enabled=True, remove_small_blobs=True,
                  fill_small_holes=True, min_blob_area_px=min_area, max_hole_area_px=max_area,
                  min_hole_compactness=compactness, max_hole_aspect_ratio=aspect)
    current, original = PostprocessingCleanupStage(cfg), OriginalCleanup(cfg)
    for mask in masks():
        before = mask.copy()
        for name, threshold in [('_remove_small_blobs', min_area), ('_fill_small_holes', max_area)]:
            actual, count = getattr(current, name)(mask, threshold)
            expected, old_count = getattr(original, name)(mask, threshold)
            np.testing.assert_array_equal(actual, expected)
            assert count == old_count
            assert actual.dtype == bool
        actual, debug = current.run_mask(mask.astype(np.uint8) * 255)
        expected, old_debug = original.run_mask(mask.astype(np.uint8) * 255)
        np.testing.assert_array_equal(actual, expected)
        assert debug == old_debug
        np.testing.assert_array_equal(mask, before)
