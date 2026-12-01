"""Generator form of crop segmentation: same results, GPU forwards only in 'segment' steps."""
from dataclasses import replace

import numpy as np
import pytest

from flockform.config import BiRefNetStageConfig
from flockform.ingestion.stages.segmentation import BiRefNetCropStage


def drain(steps):
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


class Segmenter:
    """Deterministic prob maps that force the full fallback ladder on some crops."""
    def __init__(self, log):
        self.log = log

    def predict_prob(self, crop, inference_size):
        self.log.append(('predict', inference_size))
        h, w = crop.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(inference_size + h * 7 + w)
        strokes = ((xx // 3 + yy // 5) % 4 == 0).astype(np.float32)
        return np.clip(strokes * .55 + rng.random((h, w), dtype=np.float32) * .3, 0, 1)

    @staticmethod
    def threshold(prob_map, threshold):
        return (prob_map >= threshold).astype(np.uint8) * 255


def stage(log, **overrides):
    obj = BiRefNetCropStage.__new__(BiRefNetCropStage)
    obj.cfg = replace(BiRefNetStageConfig(), crop_padding_frac=0, **overrides)
    obj.pre_segmentation_gate = None
    obj.segmenter = Segmenter(log)
    original = obj._evaluate_candidate

    def evaluate(*args, **kwargs):
        log.append(('evaluate',))
        return original(*args, **kwargs)
    obj._evaluate_candidate = evaluate
    return obj


def same(a, b):
    """Deep equality over dataclasses, dicts, sequences and numpy arrays."""
    from dataclasses import fields, is_dataclass
    if is_dataclass(a):
        return type(a) is type(b) and all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class Boxes:
    boxes_xyxy = np.array([[0, 0, 40, 30], [10, 5, 70, 60], [0, 0, 80, 64]], np.float32)
    scores = [.9, .8, .7]


@pytest.mark.parametrize('fast', [False, True])
def test_steps_are_deterministic_and_keep_forwards_in_segment_steps(fast):
    rgb = np.random.default_rng(1).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    blocking = drain(stage([], fast_path_enabled=fast).run_steps(rgb, Boxes()))
    log = []
    obj = stage(log, fast_path_enabled=fast)
    steps = obj.run_steps(rgb, Boxes())
    current = None
    while True:
        log.append(('stage', current))
        try:
            current = next(steps)
        except StopIteration as done:
            stepped = done.value
            break
    owner = None
    for entry in log:
        if entry[0] == 'stage':
            owner = entry[1]
        elif entry[0] == 'predict':
            assert owner == 'segment'
        elif entry[0] == 'evaluate':
            assert owner == 'evaluate'  # never on the GPU-owner stage
    assert sum(e[0] == 'predict' for e in log) >= len(Boxes.boxes_xyxy)
    assert same(blocking, stepped)
    # The fallback ladder (several forwards/evaluations per crop) was exercised.
    assert sum(e[0] == 'evaluate' for e in log) > len(Boxes.boxes_xyxy)
