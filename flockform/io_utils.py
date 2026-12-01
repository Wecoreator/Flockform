from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def iter_images(in_dir: Path) -> List[Path]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tif", "*.tiff")
    paths: List[Path] = []
    for e in exts:
        paths.extend(in_dir.glob(e))
    return sorted(paths)


def save_u8_png(arr_u8: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    Image.fromarray(arr_u8).save(path)


def save_rgb_png(arr_rgb: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    Image.fromarray(arr_rgb.astype(np.uint8)).save(path)


def overlay_mask(image_rgb_uint8: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    # Safety check: mask and image must share (H,W). If this fails, some part of
    # the pipeline mixed original and resized geometries.
    if image_rgb_uint8.ndim != 3:
        raise ValueError(f"overlay_mask: expected image of shape (H,W,3), got {image_rgb_uint8.shape}")
    if mask_u8.ndim != 2:
        raise ValueError(f"overlay_mask: expected mask of shape (H,W), got {mask_u8.shape}")
    if image_rgb_uint8.shape[:2] != mask_u8.shape:
        ih, iw = image_rgb_uint8.shape[:2]
        mh, mw = mask_u8.shape
        raise ValueError(f"overlay_mask: image size {(ih, iw)} and mask size {(mh, mw)} do not match")

    img = image_rgb_uint8.astype(np.float32).copy()
    m = (mask_u8 > 0)

    overlay = img.copy()
    overlay[m, 0] = 255.0
    overlay[m, 1] = img[m, 1] * 0.2
    overlay[m, 2] = img[m, 2] * 0.2

    out = img * (1.0 - alpha) + overlay * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_boxes_with_scores(
    image_rgb_uint8: np.ndarray,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray | None = None,
    labels: List[str] | None = None,
    width: int = 3,
) -> np.ndarray:
    pil = Image.fromarray(image_rgb_uint8)
    draw = ImageDraw.Draw(pil)

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return np.array(pil, dtype=np.uint8)

    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy.astype(int)):
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=width)
        parts = [f"{i}"]
        if scores is not None and i < len(scores):
            parts.append(f"{float(scores[i]):.2f}")
        if labels is not None and i < len(labels):
            lab = labels[i]
            lab = (lab[:40] + "…") if len(lab) > 41 else lab
            parts.append(lab)
        draw.text((x1 + 2, y1 + 2), " | ".join(parts), fill=(255, 0, 0))

    return np.array(pil, dtype=np.uint8)
