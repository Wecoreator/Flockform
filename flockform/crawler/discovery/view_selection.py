"""Budgeted view selection and metadata verification.

``allocate_budget`` and ``select_views`` implement the legacy ``budgeted`` selection mode, which
picks a bounded, diverse set of views BEFORE metadata lookups or GPU work. ``verified_walking``
is the metadata check used in both modes once an image's full metadata has been fetched.
"""

import math
from collections import defaultdict
from datetime import UTC, datetime

# Metres per degree of latitude (and of longitude at the equator).
METRES_PER_DEGREE = 111320
MILLISECONDS_PER_DAY = 86400000


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def allocate_budget(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder allocation: per-tile limits sum to the exact area limit."""
    if not weights:
        return []
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError('Budget allocation requires positive total area')
    amounts = [total * w / weight_sum for w in weights]
    result = [math.floor(v) for v in amounts]
    # Hand the leftover units to the entries with the largest fractional remainders.
    by_remainder = sorted(range(len(weights)), key=lambda i: (-(amounts[i] - result[i]), i))
    for i in by_remainder[: total - sum(result)]:
        result[i] += 1
    return result


def select_views(records: list[dict], config, limit: int) -> list[dict]:
    """Recent high-quality alternatives per spatial/view slot, spread across cells.

    This is budgeted sampling, not exhaustive coverage. No sequence's walking
    label is inferred from another frame. Every returned ID needs verification.

    A "slot" is a spacing-sized grid cell plus one of four compass quadrants. Each slot keeps
    its best ``candidates_per_view`` recent images; each cell keeps up to ``max_views_per_cell``
    slots, preferring different directions. Selection then proceeds round-robin over cells so the
    ``limit`` is spread across the whole area.
    """
    if limit <= 0:
        return []
    metres_per_degree_lon = METRES_PER_DEGREE * math.cos(math.radians(config.area.polygon().centroid.y))
    spacing = config.mapping.sample_spacing_m
    slots = defaultdict(list)
    for record in records:
        cell = (
            math.floor(record['lon'] * metres_per_degree_lon / spacing),
            math.floor(record['lat'] * METRES_PER_DEGREE / spacing),
        )
        heading = record.get('heading')
        if not _is_finite_number(heading):
            continue
        slots[(cell, int((heading % 360) // 90))].append(record)
    cells = defaultdict(list)
    window = config.mapping.prefer_latest_days * MILLISECONDS_PER_DAY
    for (cell, direction), rows in slots.items():
        newest = max(r['captured_ms'] for r in rows)
        rows = [r for r in rows if newest - r['captured_ms'] <= window]
        rows.sort(key=lambda r: (-r['quality'], -r['captured_ms'], r['image_id']))
        unique = {}
        for row in rows:
            unique.setdefault(row['image_id'], row)
        best = list(unique.values())[: config.mapping.candidates_per_view]
        cells[cell].append((direction, best))
    for cell, views in cells.items():
        views.sort(key=lambda item: (-item[1][0]['quality'], -item[1][0]['captured_ms'], item[0]))
        # After the best view, prefer the most different direction (quadrants wrap around: 0 and 3 are adjacent).
        chosen = views[:1]
        while len(chosen) < min(config.mapping.max_views_per_cell, len(views)):
            rest = [v for v in views if v not in chosen]
            chosen.append(
                max(
                    rest,
                    key=lambda v: (
                        min(min(abs(v[0] - p[0]), 4 - abs(v[0] - p[0])) for p in chosen),
                        v[1][0]['quality'],
                    ),
                )
            )
        cells[cell] = chosen
    ordered = sorted(cells)
    # If budget is smaller than cell count, sample across the whole spatial list,
    # rather than silently spending it on the first dense sequence/left edge.
    if len(ordered) > limit:
        ordered = [ordered[int((i + 0.5) * len(ordered) / limit)] for i in range(limit)]
    selected = []
    seen = set()
    for alternative in range(config.mapping.candidates_per_view):
        for view in range(config.mapping.max_views_per_cell):
            for cell in ordered:
                views = cells[cell]
                if view >= len(views) or alternative >= len(views[view][1]):
                    continue
                record = views[view][1][alternative]
                if record['image_id'] not in seen:
                    selected.append(record)
                    seen.add(record['image_id'])
                    if len(selected) == limit:
                        return selected
    return selected


def verified_walking(raw: dict, config) -> bool:
    """Unknown, non-walking, low quality, old and low-resolution views never qualify."""
    if raw.get('on_foot') is not True or raw.get('is_pano') is not False:
        return False
    quality = raw.get('quality_score')
    width = raw.get('width')
    captured = raw.get('captured_at')
    if not _is_finite_number(quality) or quality < config.mapping.minimum_quality:
        return False
    if not _is_finite_number(width) or width < config.mapping.minimum_image_width:
        return False
    cutoff = datetime(config.mapping.minimum_capture_year, 1, 1, tzinfo=UTC).timestamp() * 1000
    return _is_finite_number(captured) and captured >= cutoff
