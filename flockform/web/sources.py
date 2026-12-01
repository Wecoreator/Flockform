"""Read-only extraction adapter: no schema initialization or original blob access."""
import math

from flockform.database import NearbyMask, select_location_tags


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


class WebSources:
    def __init__(self, connection):
        self.conn = connection

    def _fetch_masks(self, selected):
        if not selected:
            return []
        rows = self.conn.execute("""
            SELECT p.id, p.latitude, p.longitude, s.distance_km,
                   t.tag_index, t.normalized_png, t.skeleton_png,
                   t.average_stroke_width_px, t.dominant_color_rgb, e.processing_version
            FROM unnest(%s::bigint[], %s::integer[], %s::double precision[])
                 WITH ORDINALITY AS s(photo_id, tag_index, distance_km, position)
            JOIN graffiti_photos p ON p.id = s.photo_id
            JOIN current_extractions e ON e.photo_id = p.id
            JOIN graffiti_tags t ON t.photo_id = p.id AND t.tag_index = s.tag_index AND t.graph_usable
            ORDER BY s.position
        """, ([r[0] for r in selected], [r[1] for r in selected], [r[2] for r in selected])).fetchall()
        return [NearbyMask(int(r[0]), "", r[1], r[2], float(r[3]), int(r[4]),
                           bytes(r[5]), bytes(r[6]), r[7], r[8], str(r[9]).strip()) for r in rows]

    def nearby(self, latitude, longitude, count, seed, radius_km):
        with self.conn.transaction():
            self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            rows = self.conn.execute("""
                WITH query AS (
                    SELECT ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography AS point
                ), nearest AS MATERIALIZED (
                    SELECT p.id, ST_Distance(p.location, q.point, false) AS metres
                    FROM graffiti_photos p CROSS JOIN query q
                    WHERE p.location IS NOT NULL
                      AND ST_DWithin(p.location, q.point, %s, false)
                      AND EXISTS (SELECT 1 FROM graffiti_tags t
                                  WHERE t.photo_id = p.id AND t.graph_usable)
                    ORDER BY p.location <-> q.point LIMIT %s
                ), boundary AS (SELECT max(metres) + 0.000001 AS radius FROM nearest)
                SELECT p.id, t.tag_index, p.latitude, p.longitude,
                       ST_Distance(p.location, q.point, false) / 1000 AS distance_km
                FROM graffiti_photos p CROSS JOIN query q CROSS JOIN boundary b
                JOIN graffiti_tags t ON t.photo_id = p.id AND t.graph_usable
                WHERE ST_DWithin(p.location, q.point, LEAST(b.radius, %s), false)
                ORDER BY distance_km, p.latitude, p.longitude, p.id, t.tag_index
            """, (longitude, latitude, radius_km * 1000, count, radius_km * 1000)).fetchall()
            selected = select_location_tags(rows, count, seed)
            return self._fetch_masks([(r[0], r[1], r[4]) for r in selected])

    def coverage(self, west, south, east, north, zoom):
        # Equal-degree cells stretch vertically on Mercator. Aggregate in the map's
        # projected coordinates, then convert square corners back to GeoJSON.
        step, left, right, bottom, top = coverage_grid(west, south, east, north, zoom)
        cell_west, cell_south = unproject(left * step - MERCATOR_HALF_WORLD,
                                         bottom * step - MERCATOR_HALF_WORLD)
        cell_east, cell_north = unproject((right + 1) * step - MERCATOR_HALF_WORLD,
                                         (top + 1) * step - MERCATOR_HALF_WORLD)
        with self.conn.transaction():
            self.conn.execute("SET TRANSACTION READ ONLY")
            rows = self.conn.execute("""
                WITH projected AS MATERIALIZED (
                    SELECT p.id, ST_Transform(p.location::geometry, 3857) AS point
                    FROM graffiti_photos p
                    WHERE p.location IS NOT NULL
                      AND p.latitude >= %s AND p.latitude <= %s
                      AND ((%s <= %s AND p.longitude >= %s AND p.longitude <= %s)
                        OR (%s > %s AND (p.longitude >= %s OR p.longitude <= %s)))
                )
                SELECT floor(LEAST(GREATEST(ST_X(p.point) + %s, 0), %s) / %s)::int AS x,
                       floor(LEAST(GREATEST(ST_Y(p.point) + %s, 0), %s) / %s)::int AS y,
                       count(*) AS tags, count(DISTINCT p.id) AS photos
                FROM projected p JOIN graffiti_tags t ON t.photo_id = p.id AND t.graph_usable
                GROUP BY x, y ORDER BY x, y
            """, (cell_south, cell_north, west, east, cell_west, cell_east,
                  west, east, cell_west, cell_east,
                  MERCATOR_HALF_WORLD, MERCATOR_WORLD - 1e-6, step,
                  MERCATOR_HALF_WORLD, MERCATOR_WORLD - 1e-6, step)).fetchall()
        features = []
        for x, y, tags, photos in rows:
            x0, y0 = unproject(x * step - MERCATOR_HALF_WORLD, y * step - MERCATOR_HALF_WORLD)
            x1, y1 = unproject((x + 1) * step - MERCATOR_HALF_WORLD, (y + 1) * step - MERCATOR_HALF_WORLD)
            features.append({"type": "Feature", "properties": {"tag_count": tags, "photo_count": photos},
                             "geometry": {"type": "Polygon", "coordinates": [
                                 [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
        return {"type": "FeatureCollection", "features": features,
                "grid": {"cell_size_projected_m": step,
                         "aggregated": step > MERCATOR_WORLD / (2 ** LOCAL_COVERAGE_LEVEL)}}
