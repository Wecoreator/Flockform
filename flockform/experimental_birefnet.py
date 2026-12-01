from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageSegmentation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BiRefNetConfig:
    model_id: str = "ZhengPeng7/BiRefNet"
    device: str = "cpu"
    threshold: float = 0.5
    size_multiple: int = 32
    model_revision: str | None = None


class BiRefNetSegmenter:
    def __init__(self, cfg: BiRefNetConfig) -> None:
        self.cfg = cfg
        requested_device = str(cfg.device)
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA is unavailable; running BiRefNet on CPU instead.")
            requested_device = "cpu"
        self.device = torch.device(requested_device)
        self.model_id = str(cfg.model_id).strip()
        self.model = AutoModelForImageSegmentation.from_pretrained(
            self.model_id, revision=cfg.model_revision, trust_remote_code=True)
        self.model.to(self.device).eval()
        if self.device.type == "cpu":
            self.model = self.model.float()
        self.size_multiple = max(1, int(cfg.size_multiple))

    def _round_to_multiple(self, size: int) -> int:
        m = max(1, int(self.size_multiple))
        if m <= 1:
            return int(size)
        return int(np.ceil(float(size) / float(m)) * float(m))

    def _to_model_input(self, image_rgb_uint8: np.ndarray, inference_size: int | None = None) -> torch.Tensor:
        # Official BiRefNet inference uses ImageNet normalization after resize.
        model_dtype = next(self.model.parameters()).dtype
        x = torch.from_numpy(image_rgb_uint8).to(self.device)
        x = x.permute(2, 0, 1).contiguous().to(dtype=model_dtype) / 255.0
        x = x.unsqueeze(0)
        if inference_size is not None:
            target = self._round_to_multiple(max(1, int(inference_size)))
            x = F.interpolate(x, size=(target, target), mode="bilinear", align_corners=False)
        else:
            h, w = image_rgb_uint8.shape[:2]
            m = self.size_multiple
            if m > 1:
                pad_h = (m - (h % m)) % m
                pad_w = (m - (w % m)) % m
                if pad_h or pad_w:
                    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        mean = x.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = x.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        return (x - mean) / std

    def _extract_logits(self, outputs: Any) -> torch.Tensor:
        if isinstance(outputs, dict):
            for key in ("logits", "pred", "preds", "mask", "masks"):
                value = outputs.get(key, None)
                if torch.is_tensor(value):
                    return value

        for key in ("logits", "pred", "preds", "mask", "masks"):
            value = getattr(outputs, key, None)
            if torch.is_tensor(value):
                return value

        if isinstance(outputs, (tuple, list)):
            # Official example: model(input)[-1].sigmoid(). The earlier heads
            # are intermediate supervision and must not be used as masks.
            for item in reversed(outputs):
                if torch.is_tensor(item):
                    return item
                if isinstance(item, (tuple, list)):
                    for sub in reversed(item):
                        if torch.is_tensor(sub):
                            return sub

        raise RuntimeError("Could not extract logits tensor from BiRefNet outputs.")

    @torch.inference_mode()
    def predict_prob(self, image_rgb_uint8: np.ndarray, inference_size: int | None = None) -> np.ndarray:
        h, w = image_rgb_uint8.shape[:2]
        inputs = self._to_model_input(image_rgb_uint8, inference_size=inference_size)
        outputs = self.model(inputs)
        logits = self._extract_logits(outputs)
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        if logits.ndim != 4:
            raise RuntimeError(f"Unexpected BiRefNet output shape: {tuple(logits.shape)}")

        # The selected final head has one foreground channel.
        logits = logits[:, :1, :, :]
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        logits = logits[0, 0]

        # ZhengPeng7/BiRefNet returns logits (official inference applies sigmoid).
        probs = torch.sigmoid(logits)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "BiRefNet inference: input_shape=%s inference_size=%s logits_range=(%.4f, %.4f)",
                (h, w), inference_size, float(logits.min().item()), float(logits.max().item()),
            )
        return probs.detach().cpu().numpy().astype(np.float32)

    def threshold(self, prob_map: np.ndarray, threshold: float | None = None) -> np.ndarray:
        thr = float(self.cfg.threshold if threshold is None else threshold)
        return ((prob_map >= thr).astype(np.uint8) * 255)
