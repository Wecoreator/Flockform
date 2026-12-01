"""Tiny synthetic dataset for `export_static --demo` (CI and local frontend work)."""
import cv2
import numpy as np

from flockform.storage.database import _png
from flockform.masks.skeleton import SkeletonizationStage
from flockform.synthesis.graph_inputs import graph_from_mask

# (photo_id, latitude, longitude): three spots around Berlin, two photos each.
PHOTOS = [(1, 52.5200, 13.4050), (2, 52.5203, 13.4054),
          (3, 52.5163, 13.3777), (4, 52.5160, 13.3781),
          (5, 52.5219, 13.4132), (6, 52.5222, 13.4128)]
COLORS = [[200, 60, 50], [40, 120, 200], [230, 180, 40], [60, 160, 90], [150, 70, 170], [30, 30, 30]]


def stroke_mask(seed: int) -> np.ndarray:
    """A wobbly 512x512 handwriting-like stroke: white (255) on black."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((512, 512), np.uint8)
    xs = np.linspace(70, 440, 7) + rng.uniform(-12, 12, 7)
    ys = 256 + rng.uniform(-90, 90, 7)
    points = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [points], False, 255, 16, cv2.LINE_8)
    # A second branch gives the graph a junction.
    start = points[3, 0]
    end = (int(start[0] + rng.uniform(-60, 60)), int(start[1] + rng.choice([-1, 1]) * rng.uniform(70, 110)))
    cv2.line(mask, (int(start[0]), int(start[1])), end, 255, 14)
    return mask


class DemoSource:
    """Same interface as export_static.DatabaseSource, built from drawn strokes."""

    def __init__(self):
        self._masks = {}
        for photo_id, _, _ in PHOTOS:
            for tag_index in (0, 1):
                seed = photo_id * 10 + tag_index
                normalized = stroke_mask(seed)
                skeleton, _ = SkeletonizationStage().run(normalized)
                assert graph_from_mask(normalized, 0, "demo", skeleton) is not None
                self._masks[(photo_id, tag_index)] = (_png(normalized), _png(skeleton), COLORS[photo_id - 1])

    def tags(self):
        return [(pid, lat, lon, t) for pid, lat, lon in PHOTOS for t in (0, 1)]

    def masks(self, photo_ids):
        return [(pid, t, *self._masks[(pid, t)]) for pid in photo_ids for t in (0, 1)]

    def close(self):
        pass
