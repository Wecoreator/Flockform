import logging
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flockform.ingestion.stages.birefnet import BiRefNetSegmenter, logger


@pytest.mark.parametrize('debug', [False, True])
def test_logit_reductions_only_run_with_debug_logging(debug):
    segmenter = BiRefNetSegmenter.__new__(BiRefNetSegmenter)
    logits = torch.zeros(1, 1, 2, 2)
    segmenter._to_model_input = lambda rgb, inference_size: logits
    segmenter.model = lambda inputs: [logits]
    original_min, original_max = torch.Tensor.min, torch.Tensor.max
    reductions = []
    def minimum(self, *args, **kwargs):
        reductions.append('min')
        return original_min(self, *args, **kwargs)
    def maximum(self, *args, **kwargs):
        reductions.append('max')
        return original_max(self, *args, **kwargs)
    level = logger.level
    try:
        logger.setLevel(logging.DEBUG if debug else logging.INFO)
        with patch.object(torch.Tensor, 'min', minimum), patch.object(torch.Tensor, 'max', maximum):
            result = segmenter.predict_prob(np.zeros((2, 2, 3), np.uint8), inference_size=2)
        assert reductions == (['min', 'max'] if debug else [])
        assert np.all(result == .5)
    finally:
        logger.setLevel(level)
