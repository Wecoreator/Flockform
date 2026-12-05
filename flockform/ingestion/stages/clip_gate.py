"""Batched pre-BiRefNet semantic gate, borrowing the detector's CLIP model."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from ...config import NEGATIVE_TEXTS, POSITIVE_TEXTS, GateConfig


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


def gate_texts(config):
    """Text prompts in score-column order: positives, negatives, then hard negatives."""
    return (POSITIVE_TEXTS + NEGATIVE_TEXTS + tuple(config.additional_negative_texts)
            + tuple(config.hard_negative_texts))


def hard_negative_decision(positive, hard_scores, config):
    """Best hard negative and whether it beats the best positive by more than the margin."""
    if not len(config.hard_negative_texts):
        return None
    index = int(np.argmax(hard_scores))
    margin = float(hard_scores[index]) - positive
    return {'hard_negative': config.hard_negative_texts[index], 'hard_negative_margin': margin,
            'reject': margin > config.hard_negative_margin}


def decide_scores(scores, config):
    decisions = []
    negatives = NEGATIVE_TEXTS + tuple(config.additional_negative_texts)
    positive_end, negative_end = len(POSITIVE_TEXTS), len(POSITIVE_TEXTS) + len(negatives)
    for row in np.asarray(scores):
        positive = float(np.max(row[:positive_end]))
        neg_index = int(np.argmax(row[positive_end:negative_end]))
        negative = float(row[positive_end + neg_index])
        decision = decide_summary(positive, negative, negatives[neg_index], config)
        hard = hard_negative_decision(positive, row[negative_end:], config)
        if hard is not None:
            decision.update(hard_negative=hard['hard_negative'],
                            hard_negative_margin=hard['hard_negative_margin'])
            if decision['keep'] and hard['reject']:
                decision.update(keep=False, reason='hard_negative_object')
        decisions.append(decision)
    return decisions


class AdditionalClipGate:
    def __init__(self, existing_clip_filter, config=GateConfig()):
        self.config = config
        self.clip = existing_clip_filter
        self._text = None

    @staticmethod
    def features(output):
        return output.pooler_output if hasattr(output, 'pooler_output') else output

    def evaluate(self, crops):
        return self.evaluate_prepared(crops, self.prepare(crops))

    def prepare(self, crops):
        """CPU half of ``evaluate``: letterbox each crop to the CLIP input size and run the
        CLIPProcessor, one entry per batch. CPU tensors only; no model forward."""
        if not self.config.enabled or not crops:
            return None
        return self._batches(crops)

    def _batches(self, crops):
        image_size = self.clip.model.config.vision_config.image_size
        batches = []
        for start in range(0, len(crops), self.config.batch_size):
            # Letterbox: never hide the edges of wide/tall graffiti by center cropping.
            images = [ImageOps.pad(im.convert('RGB') if isinstance(im, Image.Image) else Image.fromarray(im),
                (image_size, image_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
                for im in crops[start:start + self.config.batch_size]]
            batches.append(self.clip.processor(images=images, return_tensors='pt', do_resize=False,
                do_center_crop=False))
        return batches

    @torch.inference_mode()
    def evaluate_prepared(self, crops, prepared):
        """GPU half of ``evaluate``: decisions for ``crops`` from their ``prepare`` output."""
        if not self.config.enabled:
            return [{'keep': True, 'reason': 'gate_disabled'} for _ in crops]
        if not crops:
            return []
        return decide_scores(self.scores_prepared(prepared), self.config)

    def scores(self, crops):
        """Cosine similarity of each crop to every prompt, columns in gate_texts() order."""
        return self.scores_prepared(self._batches(crops))

    @torch.inference_mode()
    def scores_prepared(self, prepared):
        if self._text is None:
            tokens = self.clip.processor(text=list(gate_texts(self.config)),
                return_tensors='pt', padding=True).to(self.clip.device)
            self._text = F.normalize(self.features(self.clip.model.get_text_features(**tokens)), dim=-1)
        scores = []
        for batch in prepared:
            inputs = batch.to(self.clip.device)
            features = F.normalize(self.features(self.clip.model.get_image_features(**inputs)), dim=-1)
            scores.append((features @ self._text.T).float().cpu().numpy())
        return np.concatenate(scores)
