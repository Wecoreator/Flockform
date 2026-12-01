"""Reference for the static site's candidate selection and coverage grid (no PostGIS).

The TypeScript port mirrors this file function by function. It works on the exported
`index.json` (see export_static.py):

    {"format": 1, "shard_zoom": 10,
     "photos": [[photo_id, lat, lon], ...],      # only photos with >= 1 usable tag
     "tags":   [[photo_row, tag_index], ...]}    # photo_row indexes into "photos"

`candidates()` reproduces the PostGIS nearest-photo query (kept as an inline SQL reference in
tests/test_static_export.py, enabled with FLOCKFORM_PARITY_DB=1); feed its rows to
`flockform.synthesis.recipe.build_recipe` (or `select_location_tags`) for the final pick.
"""
import math

MERCATOR_RADIUS = 6378137.0
MERCATOR_HALF_WORLD = math.pi * MERCATOR_RADIUS
MERCATOR_WORLD = 2 * MERCATOR_HALF_WORLD
MERCATOR_MAX_LATITUDE = math.degrees(math.atan(math.sinh(math.pi)))
LOCAL_COVERAGE_LEVEL = 14
SELECTION_CELL_METRES = 10.0
EARTH_RADIUS_METRES = 6371008.8


def snap_selection_point(latitude: float, longitude: float) -> tuple[float, float]:
    """Use a stable ~10m cell centre; account for shrinking longitude at high latitudes."""
    latitude_bands = math.ceil(math.pi * EARTH_RADIUS_METRES / SELECTION_CELL_METRES)
    band = min(latitude_bands - 1, max(0, math.floor((latitude + 90) / 180 * latitude_bands)))
    snapped_latitude = -90 + (band + 0.5) * 180 / latitude_bands
    longitude_cells = max(1, round(2 * math.pi * EARTH_RADIUS_METRES *
                                   math.cos(math.radians(snapped_latitude)) / SELECTION_CELL_METRES))
    # +180 and -180 describe the same meridian and must select the same cell.
    wrapped_longitude = (longitude + 180) % 360
    column = min(longitude_cells - 1, math.floor(wrapped_longitude / 360 * longitude_cells))
    snapped_longitude = -180 + (column + 0.5) * 360 / longitude_cells
    return snapped_latitude, snapped_longitude


def project(longitude, latitude):
    latitude = max(-MERCATOR_MAX_LATITUDE, min(MERCATOR_MAX_LATITUDE, latitude))
    return (MERCATOR_RADIUS * math.radians(longitude),
            MERCATOR_RADIUS * math.asinh(math.tan(math.radians(latitude))))


def unproject(x, y):
    return (math.degrees(x / MERCATOR_RADIUS),
            math.degrees(math.atan(math.sinh(y / MERCATOR_RADIUS))))


def coverage_grid(west, south, east, north, zoom):
    # Keep the same local cells across zoom levels. Only large overview viewports
    # need aggregation to bound payload/rendering cost, not a zoom-dependent grid.
    level = LOCAL_COVERAGE_LEVEL
    west_x, south_y = project(west, south)
    east_x, north_y = project(east, north)
    width = east_x - west_x if east >= west else MERCATOR_WORLD - west_x + east_x
    step = MERCATOR_WORLD / (2 ** level)
    while level > 0 and (width / step + 2) * ((north_y - south_y) / step + 2) > 5000:
        level -= 1
        step *= 2
    last = 2 ** level - 1

    def index(value):
        return max(0, min(last, math.floor((value + MERCATOR_HALF_WORLD) / step)))

    return step, index(west_x), index(east_x), index(south_y), index(north_y)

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
    """GeoJSON of Mercator-square cells with tag and photo counts (matches the PostGIS reference query)."""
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
