"""Validate browser-built PNGs before they enter the shared cache.

The server cannot recompute a synthesis, so this answers one question cheaply: could this image
plausibly be an average tag built from *these* sources? Photos, screenshots, memes and thin text
fail; the real renderer's output (single-colour, thick strokes, inside the sources' footprint) passes.
"""
import base64
from io import BytesIO

import cv2
from PIL import Image, UnidentifiedImageError
import numpy as np

from flockform.tag_metrics import representative_color

CANVAS = 512
GRID = 64                 # coarse footprint grid: 8x8 px cells
CELL = CANVAS // GRID
INK_THRESHOLD = 245       # a channel below this means "ink" (the renderer blends toward white)
DEFAULT_COLOR = (123, 108, 113)


class InvalidResult(ValueError):
    pass


def _footprint(mask: np.ndarray) -> np.ndarray:
    return mask.reshape(GRID, CELL, GRID, CELL).any(axis=(1, 3))


def expectation_from_snapshot(snapshot: dict) -> dict:
    """Compact, signable description of what a genuine result must look like."""
    union = np.zeros((CANVAS, CANVAS), bool)
    for source in snapshot["sources"]:
        with Image.open(BytesIO(base64.b64decode(source["normalized"]))) as image:
            mask = image.convert("L")
            if mask.size != (CANVAS, CANVAS):
                mask = mask.resize((CANVAS, CANVAS), Image.NEAREST)
            union |= np.asarray(mask) > 127
    weights = list(snapshot["weights"])
    colors = [(s["color_rgb"], weights[i]) for i, s in enumerate(snapshot["sources"])
              if isinstance(s["color_rgb"], list) and len(s["color_rgb"]) == 3]
    color = (representative_color([c for c, _ in colors], [w for _, w in colors]) if colors
             else list(DEFAULT_COLOR))
    return {"u": base64.b64encode(np.packbits(_footprint(union).ravel()).tobytes()).decode(),
            "c": [int(v) for v in color]}


def check_plausible(rgb: np.ndarray, expected: dict) -> None:
    """Raise InvalidResult unless `rgb` (512x512x3 uint8) looks like a real average tag for `expected`."""
    color = np.asarray(expected["c"], np.float32)
    ink = rgb.min(axis=2) < INK_THRESHOLD
    # 1. One ink colour: every inked pixel is white blended toward the expected colour.
    pixels = rgb[ink].astype(np.float32)
    span = 255.0 - color
    channels = span > 24                     # skip channels where the colour is near white
    if channels.any():
        alpha = (255.0 - pixels[:, channels]) / span[channels]
        spread = alpha.max(axis=1) - alpha.min(axis=1)
        if np.mean(spread > .2) > .02 or np.mean(np.abs(alpha - np.median(alpha, axis=1, keepdims=True)) > .4) > .02:
            raise InvalidResult("Result does not use the expected ink colour")
    # 2. Inside the footprint of the source tags (with a margin for the relaxation's drift).
    footprint = np.unpackbits(np.frombuffer(base64.b64decode(expected["u"]), np.uint8))[:GRID * GRID].reshape(GRID, GRID)
    allowed = cv2.dilate(footprint.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    cells = _footprint(ink)
    if cells.sum() and np.mean(~allowed[cells]) > .05:
        raise InvalidResult("Result does not match the nearby tags")
    # 3. Thick strokes: text, photos and noise have thin or fragmented ink; the renderer draws 4-9 px strokes.
    solid = ink.astype(np.uint8)
    kept = cv2.erode(solid, np.ones((3, 3), np.uint8)).sum() / max(1, solid.sum())
    if kept < .45:
        raise InvalidResult("Result does not look like a synthesized mark")
    # 4. The renderer's stroke-width signature. Genuine marks never have more than ~4% of ink wider than
    #    16 px and always have >10% wider than 12 px; large blocks/letters and thin text fall outside.
    width = cv2.distanceTransform(solid, cv2.DIST_L2, 3)[ink]
    if np.mean(width > 8) > .10 or np.mean(width > 6) < .04:
        raise InvalidResult("Result does not look like a synthesized mark")
    # 5. A handful of connected strokes, not scattered specks.
    count, _, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= 40)) > 16:
        raise InvalidResult("Result does not look like a synthesized mark")


def normalize_result_png(data: bytes, max_bytes: int, expected: dict | None = None) -> bytes:
    """Return a freshly encoded 512x512 RGB PNG, or raise InvalidResult.

    Re-encoding drops any ancillary chunks or trailing bytes a client could smuggle in.
    With `expected` (from a server-issued token) the picture must also be plausible for the recipe.
    """
    if not data or len(data) > max_bytes:
        raise InvalidResult("Result is empty or too large")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (CANVAS, CANVAS):
                raise InvalidResult("Result must be a 512x512 PNG")
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise InvalidResult("Result is not a readable PNG") from exc
    pixels = np.asarray(rgb)
    ink = float(np.mean(pixels.min(axis=2) < INK_THRESHOLD))
    if not .001 <= ink <= .5:
        raise InvalidResult("Result does not look like a synthesized mark")
    if expected is not None:
        check_plausible(pixels, expected)
    out = BytesIO()
    rgb.save(out, "PNG", optimize=True)
    return out.getvalue()
