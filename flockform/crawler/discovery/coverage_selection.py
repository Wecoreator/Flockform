"""One 20 m-style sampling pass, within sequences only; no heading-bin quota."""
import math
from collections import defaultdict

from .mapping import key


def sequence_routes(sources, config):
    spacing = config.mapping.sample_spacing_m
    scale = 111320*math.cos(math.radians(config.area.polygon().centroid.y))
    groups = defaultdict(list)
    for row in sources:
        # Missing sequence/heading evidence must not cause a view to disappear.
        groups[row.get('sequence_id') or 'image:'+row['image_id']].append(row)
    chosen, samples = [], []
    for sequence, rows in sorted(groups.items()):
        grid = defaultdict(list)
        leg, previous = 0, None
        for row in sorted(rows, key=lambda r:(r['captured_at'],r['image_id'])):
            lon, lat = row['metadata']['geometry']['coordinates']
            xy = lon*scale, lat*111320
            heading = row['metadata'].get('compass_angle')
            known = isinstance(heading, (float, int)) and math.isfinite(heading)
            cell = math.floor(xy[0]/spacing), math.floor(xy[1]/spacing)
            redundant = False
            if known:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for point, old_heading in grid[(cell[0]+dx,cell[1]+dy)]:
                            if (math.dist(xy, point) < spacing
                                    and abs((heading-old_heading+180)%360-180) < config.mapping.view_heading_tolerance_deg):
                                redundant = True
                                break
            state = 'same-sequence-nearby-view' if redundant else 'pending'
            samples.append(dict(id=key(['coverage',row['image_id']]),longitude=lon,latitude=lat,
                image_id=row['image_id'],street='Mapillary camera positions',state=state,
                sequence_id=row.get('sequence_id'), heading=heading,
                evidence=('position/heading approximation; not wall visibility' if known and row.get('sequence_id')
                          else 'uncertain sequence/heading retained; not wall visibility')))
            if redundant:
                continue
            if previous is not None and math.dist(previous, xy) > config.mapping.max_sequence_gap_m:
                leg += 1
            if known:
                grid[cell].append((xy, heading))
            chosen.append(dict(row, region=key([sequence,leg])[:20], ordinal=len(chosen)))
            previous = xy
    return samples, chosen
