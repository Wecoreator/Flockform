"""Pure location-based tag selection and weighting (numpy only; runs in Pyodide)."""
import math

import numpy as np


def location_weights(distances_km: list[float], distance_scale_km: float,
                     weight_floor: float) -> np.ndarray:
    """Positive distance weights, normalized across the selected images."""
    distances = np.asarray(distances_km, np.float64)
    if not len(distances) or not np.all(np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError("Distances must be finite and non-negative")
    if not math.isfinite(distance_scale_km) or distance_scale_km <= 0:
        raise ValueError("distance_scale_km must be positive")
    if not math.isfinite(weight_floor) or not 0 < weight_floor <= 1:
        raise ValueError("weight_floor must be in (0, 1]")
    weights = weight_floor + (1 - weight_floor) * np.exp(-distances / distance_scale_km)
    return weights / weights.sum()


def select_location_tags(rows: list[tuple], count: int, selection_seed: int) -> list[tuple]:
    """Rows: (photo_id, tag_index, latitude, longitude, distance_km)."""
    groups: dict[tuple[float, float], list[tuple]] = {}
    for row in rows:
        groups.setdefault((row[2], row[3]), []).append(row)
    ordered = sorted(groups.values(), key=lambda group: (group[0][4], group[0][2], group[0][3]))
    rng = np.random.default_rng(selection_seed)
    selected = []
    for group in ordered:
        remaining = count - len(selected)
        if remaining <= 0:
            break
        if len(group) > remaining:
            group = [group[i] for i in sorted(rng.choice(len(group), remaining, replace=False))]
        selected.extend(group)
    return selected
