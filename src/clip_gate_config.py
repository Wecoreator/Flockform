"""Lightweight semantic-gate recipe, usable without model dependencies."""
from dataclasses import dataclass

POSITIVE_TEXTS = (
    'a close-up photo of a handwritten graffiti tag',
    'a photo of spray-painted graffiti lettering on a wall',
    'a photo of graffiti ink strokes',
    'a photo of a painted graffiti piece',
)
NEGATIVE_TEXTS = (
    'a photo of a trash can or garbage bin',
    'a photo of metal bollards and poles',
    'a photo of a metal railing or fence',
    'a photo of a park or street scene without graffiti',
    'a photo of a blank wall without graffiti',
    'a photo of a traffic sign',
    'a photo of trees and vegetation',
    'a photo of litter or a discarded object',
    'a photo of an electrical panel or utility box',
    'a photo of printed text on a manufactured sign',
    'a photo of a plain painted solid surface',
)


@dataclass(frozen=True)
class GateConfig:
    enabled: bool = False
    minimum_similarity: float = .20
    minimum_margin: float = .02
    batch_size: int = 8
    allow_blank_wall_margin_override: bool = False
    additional_negative_texts: tuple[str, ...] = ()

    def __post_init__(self):
        if self.batch_size < 1 or not -1 <= self.minimum_similarity <= 1 or not 0 <= self.minimum_margin <= 2:
            raise ValueError('Invalid CLIP gate thresholds/batch size')
