import unittest

import cv2
import numpy as np

from flockform.masks.metrics import measure_tag, representative_color


class TagMetricsTest(unittest.TestCase):
    def test_masked_strokes_ignore_background_and_scale(self):
        for size, thickness in ((160, 7), (640, 28)):
            with self.subTest(size=size):
                mask = np.zeros((size, size), np.uint8)
                cv2.line(mask, (size // 5, size // 2), (4 * size // 5, size // 2), 255, thickness)
                rgb = np.full((size, size, 3), [30, 210, 40], dtype=np.uint8)
                rgb[mask > 0] = [205, 25, 36]
                result = measure_tag(mask, rgb)
                self.assertEqual(result["dominant_color_hex"], "#CD1924")
                self.assertAlmostEqual(result["average_stroke_width_px"], thickness + 1, delta=3)

    def test_thin_and_empty_masks(self):
        mask = np.zeros((32, 32), np.uint8)
        rgb = np.full((32, 32, 3), [40, 50, 60], dtype=np.uint8)
        self.assertIsNone(measure_tag(mask, rgb)["dominant_color_rgb"])
        mask[16, 4:28] = 255
        result = measure_tag(mask, rgb)
        self.assertEqual(result["dominant_color_rgb"], [40, 50, 60])
        self.assertAlmostEqual(result["average_stroke_width_px"], 1, delta=0.1)

    def test_large_crop_preserves_thin_ink(self):
        mask = np.zeros((1200, 2400), np.uint8)
        mask[600, 100:2300] = 255
        rgb = np.full((1200, 2400, 3), [60, 80, 120], dtype=np.uint8)
        rgb[mask > 0] = [220, 45, 55]
        result = measure_tag(mask, rgb)
        self.assertEqual(result["dominant_color_hex"], "#DC2D37")
        self.assertIsNotNone(result["average_stroke_width_px"])

    def test_leaky_mask_prefers_ink_over_wall(self):
        rgb = np.full((100, 180, 3), [184, 165, 142], dtype=np.uint8)
        mask = np.zeros((100, 180), np.uint8)
        mask[25:75, 20:160] = 255  # Deliberately includes more wall than ink.
        cv2.putText(rgb, "TAG", (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                    (19, 17, 23), 4, cv2.LINE_AA)
        result = measure_tag(mask, rgb)
        self.assertLess(max(result["dominant_color_rgb"]), 65)

    def test_representative_color_never_blends_unrelated_inks(self):
        red, green = [225, 30, 35], [30, 170, 45]
        self.assertIn(representative_color([red, green]), (red, green))
        self.assertEqual(representative_color([red, green], [0.9, 0.1]), red)


if __name__ == "__main__":
    unittest.main()
