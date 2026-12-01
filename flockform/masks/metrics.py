"""Fast, approximate measurements of extracted graffiti ink."""

import cv2
import numpy as np


def representative_color(colors: list[list[int]], weights: list[float] | None = None) -> list[int] | None:
    """Choose an observed color closest to the weighted palette in Lab space.

    Mixing RGB channels can turn distinct red/green/blue tags into muddy brown.
    A medoid is guaranteed to be a color that actually occurred in a tag.
    """
    if not colors:
        return None
    lab = cv2.cvtColor(np.asarray(colors, dtype=np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    points = lab.reshape(-1, 3).astype(np.float32)
    diff = points[:, None, :] - points[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    mass = np.ones(len(colors), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    return list(colors[int(np.argmin(distances @ mass))])


def _distance_map(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(mask used for measuring, its distance transform, scale). Bounds work on large masks."""
    h, w = binary.shape
    scale = min(1.0, 1024.0 / max(h, w))
    if scale < 1.0:
        small = (cv2.resize(binary.astype(np.float32), (max(1, round(w * scale)), max(1, round(h * scale))),
                            interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    else:
        small = binary
    return small, cv2.distanceTransform(small, cv2.DIST_L2, 5), scale


def _ridge_width(small: np.ndarray, distance: np.ndarray, scale: float) -> float | None:
    # A local maximum of the Euclidean distance map approximates a medial-axis
    # point. Median radii suppress thick intersections, holes and occasional
    # segmentation artifacts.
    ridge = (small > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 1e-5)
    radii = distance[ridge]
    return float((2.0 * np.median(radii) - 1.0) / scale) if radii.size else None


def stroke_width_px(mask_u8: np.ndarray) -> float | None:
    """Average stroke width of an ink mask in its own pixels (2 * median ridge radius - 1).

    The estimator behind measure_tag's ``average_stroke_width_px``. Synthesis applies it to the
    normalized 512 px masks so every source is measured on the same canvas. numpy + OpenCV only.
    """
    binary = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if not binary.any():
        return None
    return _ridge_width(*_distance_map(binary))


def measure_tag(mask_u8: np.ndarray, crop_rgb: np.ndarray) -> dict:
    """Measure a cleaned ink mask and its aligned, original-color crop.

    Width is in crop/source pixels; callers may supply a resized crop as long as
    its mask has the same shape. Empty masks have no measurable color or width.
    """
    if mask_u8.shape != crop_rgb.shape[:2]:
        raise ValueError("Mask and RGB crop must have matching dimensions")
    binary = (mask_u8 > 0).astype(np.uint8)
    if not binary.any():
        return {"average_stroke_width_px": None, "dominant_color_rgb": None,
                "dominant_color_hex": None}

    small, distance, scale = _distance_map(binary)
    width = _ridge_width(small, distance, scale)

    # Sample interior ink only, avoiding anti-aliased wall pixels at the edge.
    # Thin one-pixel strokes still contribute when there is no deeper interior.
    if scale == 1.0:
        core = (small > 0) & (distance >= max(1.0, float(np.median(distance[distance > 0])) * 0.5))
    else:
        # Keep full-resolution ink colors: resizing a one-pixel stroke mixes it
        # into the background even when the reduced mask retains the stroke.
        core = binary > 0
    pixels = crop_rgb[core]
    if len(pixels) > 4096:
        pixels = pixels[::int(np.ceil(len(pixels) / 4096))]
    # Three compact color groups tolerate highlights, shadows and residual wall
    # pixels; one attempt and a capped sample keep the work bounded.
    samples = pixels.astype(np.float32)
    if len(samples) < 3:
        color = np.median(samples, axis=0)
    else:
        _, labels, _ = cv2.kmeans(samples, 3, None,
                                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0),
                                        1, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.ravel(), minlength=3)
        # Compare candidate ink groups with pixels just outside the mask. A
        # leaky mask on a wall may contain more wall than paint, so population
        # alone is not evidence that a group is graffiti.
        band = (cv2.dilate(binary, np.ones((9, 9), np.uint8)) > 0) & (binary == 0)
        background = crop_rgb[band]
        if len(background) == 0:
            background = crop_rgb[binary == 0]
        if len(background):
            bg = np.median(background[::max(1, len(background) // 4096)], axis=0)
            centers = np.asarray([np.median(samples[labels.ravel() == i], axis=0) for i in range(3)])
            lab = cv2.cvtColor(np.clip(np.rint(np.vstack((centers, bg))), 0, 255)
                                   .astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
            contrast = np.linalg.norm(lab[:3].astype(np.float32) - lab[3].astype(np.float32), axis=1)
            scores = counts * np.maximum(contrast - 8.0, 0.0) ** 1.5
            scores[counts < max(3, len(samples) * 0.05)] = 0
            group = int(np.argmax(scores)) if np.any(scores) else int(np.argmax(counts))
        else:
            group = int(np.argmax(counts))
        color = np.median(samples[labels.ravel() == group], axis=0)
    rgb = np.clip(np.rint(color), 0, 255).astype(np.uint8).tolist()
    return {"average_stroke_width_px": round(width, 2) if width is not None else None,
            "dominant_color_rgb": rgb,
            "dominant_color_hex": "#{:02X}{:02X}{:02X}".format(*rgb)}
