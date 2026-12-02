"""Opt-in fp16 autocast for the two heavy GPU models (Grounding DINO, BiRefNet).

A T4 has no TF32; its fp16 tensor cores are several times faster than fp32.
Only the model forward passes run under autocast, and every floating output is
cast back to fp32, so CLIP, box selection, thresholds and all numpy
post-processing keep exactly their fp32 code paths.

fp16 changes numerics. It is therefore part of the area's mapped config
(`workers.precision`), never something a scheduling profile can switch on
for an existing queue (see ``runner.run``).
"""

import functools
import logging


def _to_fp32(value):
    """Recursively cast floating tensors in a model output back to fp32."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, (list, tuple)):
        items = [_to_fp32(v) for v in value]
        if hasattr(value, "_fields"):  # namedtuple
            return type(value)(*items)
        return type(value)(items)
    if isinstance(value, dict):
        # transformers ModelOutput is a dict subclass with attribute access
        for key in list(value.keys()):
            value[key] = _to_fp32(value[key])
        return value
    return value


def autocast_forward(module, device_type: str = "cuda"):
    """Run module.forward under fp16 autocast and return fp32 outputs."""
    import torch

    if getattr(module.forward, "_graffiti_fp16", False):
        return module
    original = module.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        with torch.autocast(device_type, dtype=torch.float16):
            output = original(*args, **kwargs)
        return _to_fp32(output)

    # Marker (also checked by tests) so wrapping the same module twice is a no-op.
    forward._graffiti_fp16 = True
    module.forward = forward
    return module


def models(service) -> dict:
    """The two models to wrap for fp16, from an initialized ingestion service."""
    found = {}
    proposals = getattr(service, "proposal_stage", None)
    impl = getattr(proposals, "_impl", None)
    if getattr(impl, "model", None) is not None:
        found["grounding_dino"] = impl.model
    segmentation = getattr(service, "segmentation_stage", None)
    segmenter = getattr(segmentation, "segmenter", None)
    if getattr(segmenter, "model", None) is not None:
        found["birefnet"] = segmenter.model
    return found


def apply(service, precision: str, device) -> str:
    """Enable the requested precision. Returns what is actually in effect."""
    if precision == "fp32":
        return "fp32"
    if not str(device).startswith("cuda"):
        logging.warning("precision=%s requested on %s; running fp32 (fp16 is CUDA only)", precision, device)
        return "fp32"
    wrapped = models(service)
    if set(wrapped) != {"grounding_dino", "birefnet"}:
        raise RuntimeError(f"fp16 needs both Grounding DINO and BiRefNet; found {sorted(wrapped)}")
    for module in wrapped.values():
        autocast_forward(module)
    logging.info("fp16 autocast enabled for %s (outputs cast to fp32)", ", ".join(sorted(wrapped)))
    return "fp16"
