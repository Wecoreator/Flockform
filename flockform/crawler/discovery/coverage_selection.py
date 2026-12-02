"""Coverage-mode view selection: one sampling pass per capture sequence, with no heading-bin quota.

This is the default selection mode. It runs during route planning (``mapping.finalize``), after every
image's metadata (sequence ID, heading, capture time) has been verified and stored.
"""

import math
from collections import defaultdict

from .mapping import key

# Metres per degree of latitude (and of longitude at the equator).
METRES_PER_DEGREE = 111320


def sequence_routes(sources, config):
    """Pick images to process, sequence by sequence, and describe every candidate as a sample.

    Within a sequence, an image is skipped as redundant when an already kept image lies closer than
    ``sample_spacing_m`` and looks in nearly the same direction. Kept images are split into "legs"
    wherever consecutive kept images are further apart than ``max_sequence_gap_m``.

    Returns ``(samples, chosen)``: ``samples`` has one record per input image (state ``pending``
    or ``same-sequence-nearby-view``); ``chosen`` holds the kept source rows with ``region`` and
    ``ordinal`` added.
    """
    spacing = config.mapping.sample_spacing_m
    metres_per_degree_lon = METRES_PER_DEGREE * math.cos(math.radians(config.area.polygon().centroid.y))
    by_sequence = defaultdict(list)
    for row in sources:
        # Missing sequence/heading evidence must not cause a view to disappear.
        by_sequence[row.get('sequence_id') or 'image:' + row['image_id']].append(row)
    chosen, samples = [], []
    for sequence, rows in sorted(by_sequence.items()):
        # Kept images bucketed into spacing-sized grid cells, so only neighbouring cells are searched.
        kept_by_cell = defaultdict(list)
        leg, previous_xy = 0, None
        for row in sorted(rows, key=lambda r: (r['captured_at'], r['image_id'])):
            lon, lat = row['metadata']['geometry']['coordinates']
            xy = lon * metres_per_degree_lon, lat * METRES_PER_DEGREE
            heading = row['metadata'].get('compass_angle')
            heading_known = isinstance(heading, (float, int)) and math.isfinite(heading)
            cell = math.floor(xy[0] / spacing), math.floor(xy[1] / spacing)
            redundant = heading_known and _has_nearby_similar_view(kept_by_cell, cell, xy, heading, config)
            state = 'same-sequence-nearby-view' if redundant else 'pending'
            if heading_known and row.get('sequence_id'):
                evidence = 'position/heading approximation; not wall visibility'
            else:
                evidence = 'uncertain sequence/heading retained; not wall visibility'
            samples.append(
                dict(
                    id=key(['coverage', row['image_id']]),
                    longitude=lon,
                    latitude=lat,
                    image_id=row['image_id'],
                    street='Mapillary camera positions',
                    state=state,
                    sequence_id=row.get('sequence_id'),
                    heading=heading,
                    evidence=evidence,
                )
            )
            if redundant:
                continue
            if previous_xy is not None and math.dist(previous_xy, xy) > config.mapping.max_sequence_gap_m:
                leg += 1
            if heading_known:
                kept_by_cell[cell].append((xy, heading))
            chosen.append(dict(row, region=key([sequence, leg])[:20], ordinal=len(chosen)))
            previous_xy = xy
    return samples, chosen


def _has_nearby_similar_view(kept_by_cell, cell, xy, heading, config) -> bool:
    """True if a kept image within the sampling spacing faces within the heading tolerance."""
    spacing = config.mapping.sample_spacing_m
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for point, kept_heading in kept_by_cell[(cell[0] + dx, cell[1] + dy)]:
                heading_difference = abs((heading - kept_heading + 180) % 360 - 180)
                if math.dist(xy, point) < spacing and heading_difference < config.mapping.view_heading_tolerance_deg:
                    return True
    return False
