"""Cheap input-quality gate run on every downloaded image before inference.

Rejects images that are too large, too small, blurry or badly exposed so that
no GPU time is spent on them. The returned dict is stored with the task.
"""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def check(data: bytes, config) -> dict:
    """Return ``{"accepted": bool, "reasons": [...], ...measurements}`` for image bytes.

    ``config`` is the processing config (pixel budget, sharpness and exposure limits).
    """
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > config.max_image_pixels:
            return {'accepted': False, 'reasons': ['pixel-budget']}
        image.verify()
    with Image.open(BytesIO(data)) as image:
        # Keep raw pixels and EXIF orientation as stored; never silently rotate pixels.
        rgb = image.convert('RGB')
        width, height = rgb.size
        rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark = float((gray < 15).mean())
    light = float((gray > 245).mean())
    reasons = []
    if min(width, height) < 256:
        reasons.append('insufficient-resolution')
    if sharpness < config.min_sharpness:
        reasons.append('blur-or-insufficient-texture')
    if max(dark, light) > config.max_exposure_fraction:
        reasons.append('extreme-exposure')
    return {
        'accepted': not reasons,
        'reasons': reasons,
        'sharpness_512': sharpness,
        'dark_fraction': dark,
        'light_fraction': light,
        'width': width,
        'height': height,
        'perspective_status': 'unmeasured',
        'exif_orientation_applied': False,
    }
