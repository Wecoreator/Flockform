import numpy as np

from flockform.masks.skeleton import SkeletonizationStage
from flockform.synthesis.graph_render import _prune_short_skeleton_spurs


def test_thinning_matches_zhang_suen_for_every_neighbor_pattern():
    ring_positions = ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))
    required_background = (
        ((0, 2, 4), (2, 4, 6)),
        ((0, 2, 6), (0, 4, 6)),
    )
    for code in range(256):
        img = np.zeros((3, 3), dtype=np.uint8)
        y, x = zip(*ring_positions)
        img[y, x] = [(code >> bit) & 1 for bit in range(8)]
        img[1, 1] = 1
        ring = img[y, x].astype(bool)
        for step, triples in enumerate(required_background):
            remove = (2 <= ring.sum() <= 6
                      and np.count_nonzero(~ring & np.roll(ring, -1)) == 1
                      and all(not ring[list(triple)].all() for triple in triples))
            expected = img.copy()
            expected[1, 1] -= int(remove)
            actual, removed = SkeletonizationStage._thinning_iteration(img, step)
            np.testing.assert_array_equal(actual, expected)
            assert removed == int(remove)


def test_thinning_tiny_image_keeps_boundary_pixels_and_metadata():
    mask = np.full((2, 20), 255, dtype=np.uint8)
    skeleton, meta = SkeletonizationStage().run(mask)
    np.testing.assert_array_equal(skeleton, mask)
    assert meta == {"iterations": 1, "converged": True, "input_area_px": 40,
                    "output_area_px": 40, "removed_total_px": 0}


def test_spur_prefilter_keeps_endpoint_with_two_suppressed_diagonals():
    skeleton = np.zeros((12, 13), dtype=bool)
    skeleton[4, 1:12] = True
    skeleton[5, 6] = True
    skeleton[9, 3:5] = True
    expected = skeleton.copy()
    expected[5, 6] = False
    np.testing.assert_array_equal(_prune_short_skeleton_spurs(skeleton, 2), expected)
