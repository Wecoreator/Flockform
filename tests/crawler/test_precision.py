from types import SimpleNamespace

import pytest
import torch

from flockform.crawler.config import Workers
from flockform.crawler.worker import precision


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        y = self.linear(x)
        return {"logits": y, "pred_boxes": y.half(), "index": torch.tensor([1])}


def service():
    gdino, birefnet = Tiny(), Tiny()
    return (
        SimpleNamespace(
            proposal_stage=SimpleNamespace(_impl=SimpleNamespace(model=gdino)),
            segmentation_stage=SimpleNamespace(segmenter=SimpleNamespace(model=birefnet)),
        ),
        gdino,
        birefnet,
    )


def test_fp32_and_cpu_leave_models_untouched():
    svc, gdino, birefnet = service()
    forward = gdino.forward
    assert precision.apply(svc, "fp32", "cuda") == "fp32"
    assert precision.apply(svc, "fp16", "cpu") == "fp32"
    assert gdino.forward == forward and not hasattr(birefnet.forward, "_graffiti_fp16")


def test_fp16_wraps_only_the_two_models_and_returns_fp32_outputs():
    svc, gdino, birefnet = service()
    assert precision.apply(svc, "fp16", "cuda:0") == "fp16"
    for model in (gdino, birefnet):
        assert model.forward._graffiti_fp16
        out = model(torch.ones(1, 4))  # autocast('cuda') is inert for CPU tensors here
        assert out["logits"].dtype == out["pred_boxes"].dtype == torch.float32
        assert out["index"].dtype == torch.int64
    wrapped = gdino.forward
    precision.apply(svc, "fp16", "cuda")
    assert gdino.forward is wrapped  # idempotent, never double-wrapped


def test_fp16_refuses_partial_model_set():
    svc, _, _ = service()
    svc.segmentation_stage = None
    with pytest.raises(RuntimeError, match="both"):
        precision.apply(svc, "fp16", "cuda")


def test_tuple_outputs_are_cast():
    out = precision._to_fp32((torch.ones(2, dtype=torch.float16), [torch.ones(1, dtype=torch.float16)]))
    assert out[0].dtype == out[1][0].dtype == torch.float32


def test_precision_is_validated():
    assert Workers().precision == "fp32"
    with pytest.raises(ValueError):
        Workers(precision="bf16")
