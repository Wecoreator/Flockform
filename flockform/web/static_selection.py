"""Reference for the static site's candidate selection and coverage grid (no PostGIS).

The TypeScript port mirrors this file function by function. It works on the exported
`index.json` (see export_static.py):

    {"format": 1, "shard_zoom": 10,
     "photos": [[photo_id, lat, lon], ...],      # only photos with >= 1 usable tag
     "tags":   [[photo_row, tag_index], ...]}    # photo_row indexes into "photos"

`candidates()` reproduces the SQL of `WebSources.nearby`; feed its rows to
`flockform.browser_recipe.build_recipe` (or `select_location_tags`) for the final pick.
"""
import math

from flockform.web.sources import (LOCAL_COVERAGE_LEVEL, MERCATOR_HALF_WORLD, MERCATOR_WORLD,
                                   coverage_grid, project, snap_selection_point, unproject)

# PostGIS ST_Distance(geography, geography, use_spheroid=false) measures on a sphere whose radius
# is the WGS84 mean radius (2a + b) / 3. (Not the 6371008.8 snapping constant; that is a rounding.)
WGS84_A, WGS84_B = 6378137.0, 6356752.314245179
SPHERE_RADIUS_M = (2 * WGS84_A + WGS84_B) / 3


def sphere_distance_m(lat1, lon1, lat2, lon2):
    """PostGIS `sphere_distance` (Vincenty on a sphere) times the radius."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.hypot(math.cos(p2) * math.sin(dl),
                   math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))
    b = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return math.atan2(a, b) * SPHERE_RADIUS_M


def tags_by_photo(index: dict) -> list[list[int]]:
    """tag_index values per photo row (build once, reuse for every query)."""
    by_photo = [[] for _ in index["photos"]]
    for photo_row, tag_index in index["tags"]:
        by_photo[photo_row].append(tag_index)
    return by_photo


def candidates(index: dict, latitude: float, longitude: float, count: int, radius_km: float,
               by_photo=None) -> list[dict]:
    """Candidate tags sorted by (distance_km, latitude, longitude, photo_id, tag_index)."""
    by_photo = by_photo or tags_by_photo(index)
    latitude, longitude = snap_selection_point(latitude, longitude)  # stable ~10 m pin cell
    radius_m = radius_km * 1000
    near = []  # (metres, photo_id, photo_row) for photos with a usable tag inside the radius
    for row, (photo_id, lat, lon) in enumerate(index["photos"]):
        if by_photo[row]:
            metres = sphere_distance_m(latitude, longitude, lat, lon)
            if metres <= radius_m:
                near.append((metres, photo_id, row))
    near.sort()
    nearest = near[:count]
    if not nearest:
        return []
    # Everything at or inside the farthest of the `count` nearest photos (tiny epsilon as in SQL).
    boundary = min(nearest[-1][0] + 0.000001, radius_m)
    out = []
    for metres, photo_id, row in near:
        if metres > boundary:
            break
        _, lat, lon = index["photos"][row]
        out += [{"photo_id": photo_id, "tag_index": t, "latitude": lat, "longitude": lon,
                 "distance_km": metres / 1000} for t in by_photo[row]]
    out.sort(key=lambda c: (c["distance_km"], c["latitude"], c["longitude"], c["photo_id"], c["tag_index"]))
    return out


def coverage_cells(index: dict, west, south, east, north, zoom=10, by_photo=None) -> dict:
    """Same GeoJSON as `WebSources.coverage`: Mercator-square cells with tag/photo counts."""
    by_photo = by_photo or tags_by_photo(index)
    step, left, right, bottom, top = coverage_grid(west, south, east, north, zoom)
    cell_west, cell_south = unproject(left * step - MERCATOR_HALF_WORLD, bottom * step - MERCATOR_HALF_WORLD)
    cell_east, cell_north = unproject((right + 1) * step - MERCATOR_HALF_WORLD,
                                      (top + 1) * step - MERCATOR_HALF_WORLD)
    cells = {}  # (x, y) -> [tags, photos]
    for row, (_, lat, lon) in enumerate(index["photos"]):
        if not by_photo[row] or not cell_south <= lat <= cell_north:
            continue
        inside = (cell_west <= lon <= cell_east) if west <= east else (lon >= cell_west or lon <= cell_east)
        if not inside:
            continue
        px, py = project(lon, lat)
        x = math.floor(min(max(px + MERCATOR_HALF_WORLD, 0), MERCATOR_WORLD - 1e-6) / step)
        y = math.floor(min(max(py + MERCATOR_HALF_WORLD, 0), MERCATOR_WORLD - 1e-6) / step)
        cell = cells.setdefault((x, y), [0, 0])
        cell[0] += len(by_photo[row])
        cell[1] += 1
    features = []
    for (x, y), (tags, photos) in sorted(cells.items()):
        x0, y0 = unproject(x * step - MERCATOR_HALF_WORLD, y * step - MERCATOR_HALF_WORLD)
        x1, y1 = unproject((x + 1) * step - MERCATOR_HALF_WORLD, (y + 1) * step - MERCATOR_HALF_WORLD)
        features.append({"type": "Feature", "properties": {"tag_count": tags, "photo_count": photos},
                         "geometry": {"type": "Polygon", "coordinates": [
                             [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
    return {"type": "FeatureCollection", "features": features,
            "grid": {"cell_size_projected_m": step,
                     "aggregated": step > MERCATOR_WORLD / (2 ** LOCAL_COVERAGE_LEVEL)}}
