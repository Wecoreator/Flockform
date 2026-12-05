from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .device import resolve_device


def pad_and_clip_box(box: np.ndarray, H: int, W: int, pad_frac: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * float(pad_frac)
    pad_y = bh * float(pad_frac)
    x1p = int(np.clip(x1 - pad_x, 0, W - 1))
    y1p = int(np.clip(y1 - pad_y, 0, H - 1))
    x2p = int(np.clip(x2 + pad_x, 0, W - 1))
    y2p = int(np.clip(y2 + pad_y, 0, H - 1))
    if x2p <= x1p:
        x2p = min(W - 1, x1p + 1)
    if y2p <= y1p:
        y2p = min(H - 1, y1p + 1)
    return x1p, y1p, x2p, y2p


@dataclass(frozen=True)
class ClipDecision:
    keep_mask: np.ndarray          # (N,) bool
    best_label: list[str]          # len N
    pos_prob: np.ndarray           # (N,) float32
    best_neg_prob: np.ndarray      # (N,) float32


class ClipFilter:
    def __init__(
        self,
        model_id: str,
        pos_texts: list[str],
        neg_texts: list[str],
        pos_prob_threshold: float,
        margin_over_neg: float,
        crop_pad_frac: float,
        batch_size: int,
        revision: str | None = None,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.pos_texts = pos_texts
        self.neg_texts = neg_texts
        self.pos_prob_threshold = float(pos_prob_threshold)
        self.margin_over_neg = float(margin_over_neg)
        self.crop_pad_frac = float(crop_pad_frac)
        self.batch_size = int(batch_size)

        self.processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
        self.device = resolve_device(device)
        self.model = CLIPModel.from_pretrained(model_id, revision=revision).to(self.device).eval()
        self._text_features: torch.Tensor | None = None

    @torch.inference_mode()
    def _get_text_features(self) -> torch.Tensor:
        if self._text_features is None:
            tokens = self.processor(text=self.pos_texts + self.neg_texts, return_tensors="pt", padding=True).to(self.device)
            result = self.model.get_text_features(**tokens)
            features = result.pooler_output if hasattr(result, "pooler_output") else result
            self._text_features = F.normalize(features, dim=-1)
        return self._text_features

    def run(self, image_rgb_uint8: np.ndarray, boxes_xyxy: np.ndarray) -> ClipDecision:
        """
        Sub-orchestrator for CLIP:
          - crop with padding
          - evaluate pos/neg texts
          - return decision + probabilities
        """
        return self.decide(self.prepare_crops(image_rgb_uint8, boxes_xyxy), len(boxes_xyxy))

    def prepare_crops(self, image_rgb_uint8: np.ndarray, boxes_xyxy: np.ndarray) -> list:
        """CPU half of ``run``: padded box crops through the CLIPProcessor, one entry per
        batch of ``batch_size`` boxes. CPU tensors only; no model access."""
        n = len(boxes_xyxy)
        H, W = image_rgb_uint8.shape[:2]
        pil_full = Image.fromarray(image_rgb_uint8)
        batches = []
        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            crops: list[Image.Image] = []

            for i in range(start, end):
                x1, y1, x2, y2 = pad_and_clip_box(boxes_xyxy[i], H, W, self.crop_pad_frac)
                crops.append(pil_full.crop((x1, y1, x2, y2)))

            batches.append(self.processor(images=crops, return_tensors="pt"))
        return batches

    @torch.inference_mode()
    def decide(self, batches: list, n: int) -> ClipDecision:
        """GPU half of ``run``: CLIP forward on ``prepare_crops`` output for ``n`` boxes."""
        if n == 0:
            return ClipDecision(
                keep_mask=np.zeros((0,), dtype=bool),
                best_label=[],
                pos_prob=np.zeros((0,), np.float32),
                best_neg_prob=np.zeros((0,), np.float32),
            )

        class_texts = self.pos_texts + self.neg_texts
        n_pos = len(self.pos_texts)

        keep_mask = np.zeros((n,), dtype=bool)
        best_label: list[str] = [""] * n
        pos_prob = np.zeros((n,), dtype=np.float32)
        best_neg_prob = np.zeros((n,), dtype=np.float32)

        text_features = self._get_text_features()

        for batch, start in zip(batches, range(0, n, self.batch_size), strict=True):
            end = min(n, start + self.batch_size)
            image_inputs = batch.to(self.device)

            result = self.model.get_image_features(**image_inputs)
            image_features = result.pooler_output if hasattr(result, "pooler_output") else result
            logits = self.model.logit_scale.exp() * (F.normalize(image_features, dim=-1) @ text_features.T)
            probs = logits.softmax(dim=1).cpu().numpy()

            for bi, i in enumerate(range(start, end)):
                p = probs[bi]
                p_pos = float(p[:n_pos].sum()) if n_pos > 0 else 0.0
                p_best_neg = float(p[n_pos:].max()) if len(self.neg_texts) > 0 else 0.0

                idx_best = int(p.argmax())
                best_label[i] = class_texts[idx_best]
                pos_prob[i] = p_pos
                best_neg_prob[i] = p_best_neg

                keep_mask[i] = (p_pos >= self.pos_prob_threshold) and ((p_pos - p_best_neg) >= self.margin_over_neg)

        return ClipDecision(keep_mask=keep_mask, best_label=best_label, pos_prob=pos_prob, best_neg_prob=best_neg_prob)
