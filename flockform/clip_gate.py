"""Batched pre-BiRefNet semantic gate, borrowing the detector's CLIP model."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .clip_gate_config import NEGATIVE_TEXTS, POSITIVE_TEXTS, GateConfig


def decide_summary(positive, negative, best_negative, config):
    """Bypass the strongest blank-wall margin, not the positive similarity floor."""
    margin = positive - negative
    override = (config.allow_blank_wall_margin_override
        and best_negative == 'a photo of a blank wall without graffiti'
        and margin < config.minimum_margin)
    keep = positive >= config.minimum_similarity and (margin >= config.minimum_margin or override)
    reason = ('insufficient_graffiti_similarity' if positive < config.minimum_similarity
        else 'blank_wall_margin_override' if override
        else 'passed' if keep else 'hard_negative_wins_or_margin_too_small')
    return {'keep': bool(keep), 'positive_cosine': positive, 'negative_cosine': negative,
        'margin': margin, 'best_negative': best_negative, 'reason': reason}


def decide_scores(scores, config):
    decisions = []
    negatives = NEGATIVE_TEXTS + tuple(config.additional_negative_texts)
    for row in np.asarray(scores):
        positive = float(np.max(row[:len(POSITIVE_TEXTS)]))
        neg_index = int(np.argmax(row[len(POSITIVE_TEXTS):]))
        negative = float(row[len(POSITIVE_TEXTS) + neg_index])
        decisions.append(decide_summary(positive, negative, negatives[neg_index], config))
    return decisions


class AdditionalClipGate:
    def __init__(self, existing_clip_filter, config=GateConfig()):
        self.config = config
        self.clip = existing_clip_filter
        self._text = None

    @staticmethod
    def features(output):
        return output.pooler_output if hasattr(output, 'pooler_output') else output

    @torch.inference_mode()
    def prepare_text(self):
        if not self.config.enabled:
            return
        if self._text is None:
            tokens = self.clip.processor(text=list(POSITIVE_TEXTS + NEGATIVE_TEXTS + tuple(self.config.additional_negative_texts)),
                return_tensors='pt', padding=True).to(self.clip.device)
            self._text = F.normalize(self.features(self.clip.model.get_text_features(**tokens)), dim=-1)

    @torch.inference_mode()
    def evaluate(self, crops):
        if not self.config.enabled:
            return [{'keep': True, 'reason': 'gate_disabled'} for _ in crops]
        if not crops:
            return []
        self.prepare_text()
        image_size = self.clip.model.config.vision_config.image_size
        scores = []
        for start in range(0, len(crops), self.config.batch_size):
            # Letterbox: never hide the edges of wide/tall graffiti by center cropping.
            images = [ImageOps.pad(im.convert('RGB') if isinstance(im, Image.Image) else Image.fromarray(im),
                (image_size, image_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
                for im in crops[start:start + self.config.batch_size]]
            inputs = self.clip.processor(images=images, return_tensors='pt', do_resize=False,
                do_center_crop=False).to(self.clip.device)
            features = F.normalize(self.features(self.clip.model.get_image_features(**inputs)), dim=-1)
            scores.append((features @ self._text.T).float().cpu().numpy())
        return decide_scores(np.concatenate(scores), self.config)
