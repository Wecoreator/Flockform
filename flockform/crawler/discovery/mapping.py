"""Area registration, Mapillary discovery and route planning: the "map" step of the pipeline.

``register`` stores an area and one ``map`` task per cell (or per coverage tile). Workers run
``map_cell`` on each task, which downloads image metadata and checkpoints progress to PostgreSQL
after every batch, so an interrupted run resumes where it stopped. Once every map task is done,
``finalize`` plans routes cell by cell: it chooses which images to process and queues them as
``process`` tasks for the GPU workers (see ``flockform.crawler.worker``).

Selection modes (``mapping.selection_mode``): ``coverage`` (default, tile-based, no photo budgets) and the
legacy ``budgeted`` mode. The payload field ``selection_version`` records which one a task was created
with: 3 is coverage, 2 is budgeted tiles, and absent is the original bbox-search cell.
"""

import hashlib
import json
import math
import uuid
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests
from psycopg.types.json import Jsonb
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box, mapping, shape
from shapely.ops import transform

from .. import db
from .coverage_tiles import tile_cells
from .mapillary import BboxQueryTooLarge, Client, sanitize
from .view_selection import allocate_budget, select_views, verified_walking


def key(value) -> str:
    """Stable SHA-256 hex digest of any JSON-serialisable value; used for IDs and region names."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cells(config) -> list[list[float]]:
    """Bounding boxes of the grid cells intersecting the area, nearest the centre first."""
    polygon = config.area.polygon()
    w, s, e, n = polygon.bounds
    step = config.mapping.cell_degrees
    center = polygon.centroid
    result = []
    for x in range(math.ceil((e - w) / step)):
        for y in range(math.ceil((n - s) / step)):
            bbox = [w + x * step, s + y * step, min(e, w + (x + 1) * step), min(n, s + (y + 1) * step)]
            if polygon.intersects(box(*bbox)):
                distance = Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).distance(center)
                result.append((distance, bbox))
    return [bbox for _, bbox in sorted(result)]


def register(config, notify=lambda message: None, *, refresh=False) -> str:
    """Store the area and queue one ``map`` task per tile; return the area ID.

    The area ID is a hash of the config and extraction recipe, so registering the same area
    again resumes it. ``refresh=True`` salts the hash to start a new additive revision.
    """
    from flockform import config_path

    avg_yaml = config_path().read_text(encoding='utf-8')
    from ..provenance import code_provenance

    provenance = code_provenance()  # informational only; not part of the area identity
    identity = {'config': config.model_dump(mode='json'), 'avg_yaml': avg_yaml}
    if refresh:
        identity['refresh'] = uuid.uuid4().hex
    area_id = key(identity)
    records = []
    tiles = tile_cells(config)
    weights = [box(*p['bbox']).intersection(config.area.polygon()).area for p in tiles]
    coverage = config.mapping.selection_mode == 'coverage'
    if coverage and (config.mapping.max_metadata_images is not None or config.mapping.max_gpu_images is not None):
        raise ValueError(
            'Coverage mode has no photo budgets; remove caps or explicitly choose selection_mode: budgeted'
        )
    if not coverage and (config.mapping.max_metadata_images is None or config.mapping.max_gpu_images is None):
        raise ValueError('Legacy budgeted mode requires explicit metadata/GPU caps')
    metadata_budgets = [None] * len(tiles) if coverage else allocate_budget(config.mapping.max_metadata_images, weights)
    gpu_budgets = [None] * len(tiles) if coverage else allocate_budget(config.mapping.max_gpu_images, weights)
    for index, payload in enumerate(tiles):
        payload.update(
            selection_version=3 if coverage else 2,
            metadata_budget=metadata_budgets[index],
            gpu_budget=gpu_budgets[index],
        )
        region = key(payload['tile'])[:20]
        records.append({'region': region, 'ordinal': index, 'payload': payload})
    notify(f'Registering {len(records):,} cells in one database batch')
    if coverage:
        notify(
            f'Coverage-first walking selection | NO photo budgets | {config.mapping.sample_spacing_m:g} m sampling once per sequence | no heading quota; distinct passes retained'
        )
    else:
        notify(
            f'Budgeted pilot selection | metadata cap {config.mapping.max_metadata_images:,} IDs | GPU cap {config.mapping.max_gpu_images:,} images'
        )
    notify(
        'Additive: compatible completed images reused; incompatible prior results preserved'
        if config.mapping.additive
        else 'WARNING: additive protection disabled; existing extractions may be replaced'
    )
    with db.connect() as conn, conn.transaction():
        conn.execute(
            'INSERT INTO crawler.areas(id,name,config,avg_yaml,recipe) VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING',
            (area_id, config.area.name, Jsonb(config.model_dump(mode='json')), avg_yaml, provenance),
        )
        conn.execute(
            """INSERT INTO crawler.tasks(area_id,kind,external_key,region,ordinal,payload)
            SELECT %s,'map',r.region,r.region,r.ordinal,r.payload
            FROM jsonb_to_recordset(%s::jsonb) AS r(region text,ordinal bigint,payload jsonb)
            ON CONFLICT DO NOTHING""",
            (area_id, Jsonb(records)),
        )
    return area_id


def fetch_roads(bbox, endpoint: str) -> list[dict]:
    """Walkable OpenStreetMap ways inside ``bbox`` from an Overpass endpoint."""
    w, s, e, n = bbox
    query = f'[out:json][timeout:45];way["highway"]["highway"!~"^(motorway|motorway_link|trunk|trunk_link|construction|proposed)$"]["access"!="private"]["foot"!="no"]({s},{w},{n},{e});out tags geom;'
    try:
        response = requests.post(endpoint, data={'data': query}, timeout=60)
        if not response.ok:
            raise RuntimeError(f'Road mapping service HTTP {response.status_code}')
        payload = response.json()
        if payload.get('remark') or not isinstance(payload.get('elements'), list):
            raise RuntimeError('Road service returned an incomplete response')
        elements = payload['elements']
    except (requests.RequestException, ValueError):
        raise RuntimeError('Road network query failed') from None
    return [e for e in elements if e.get('type') == 'way' and len(e.get('geometry', [])) >= 2]


def next_cursor(result: dict) -> str | None:
    """The ``after`` cursor for the next page of a Graph response, or None on the last page."""
    paging = result.get('paging', {})
    if not paging.get('next'):
        return None
    cursor = paging.get('cursors', {}).get('after')
    if not cursor:
        cursor = parse_qs(urlparse(paging['next']).query).get('after', [None])[0]
    if not cursor or not isinstance(cursor, str):
        raise RuntimeError('Pagination indicates more imagery but provides no resumable cursor')
    return cursor


def store_sources(conn, area_id, rows):
    """Upsert a whole metadata page in one round trip.

    A remote database makes per-row inserts dominate mapping time, so the page
    travels as one JSON document. Mapillary can repeat an image across pages and
    `ON CONFLICT DO UPDATE` forbids touching a row twice in one statement, so
    duplicate ids within the batch collapse to the last observation.
    """
    unique = {row['image_id']: row for row in rows}
    if not unique:
        return
    conn.execute(
        """INSERT INTO crawler.sources(area_id,image_id,sequence_id,captured_at,location,metadata)
        SELECT %s, r.image_id, r.sequence_id,
            CASE WHEN r.captured_ms IS NULL THEN NULL ELSE to_timestamp(r.captured_ms/1000.0) END,
            ST_SetSRID(ST_MakePoint(r.lon,r.lat),4326)::geography, r.metadata
        FROM jsonb_to_recordset(%s::jsonb) AS r(image_id text,sequence_id text,captured_ms double precision,
            lon double precision,lat double precision,metadata jsonb)
        ON CONFLICT(area_id,image_id) DO UPDATE SET metadata=excluded.metadata,sequence_id=excluded.sequence_id,
            captured_at=excluded.captured_at,location=excluded.location""",
        (area_id, Jsonb(list(unique.values()))),
    )


def discovery_children(bbox, depth, result, force_split=False):
    """BBox pagination isn't documented as supported. Split potentially capped results.

    Count raw records, not eligible/unique images: filtering must never hide a cap.
    At the depth limit fail explicitly rather than claim complete coverage.
    """
    if not force_split and len(result['data']) < 2000 and not result.get('paging', {}).get('next'):
        return []
    if depth >= 12:
        raise RuntimeError('Unresolved Mapillary coverage: bbox still saturated at subdivision depth 12')
    w, s, e, n = bbox
    x, y = (w + e) / 2, (s + n) / 2
    return [{'bbox': b, 'depth': depth + 1} for b in ([w, s, x, y], [x, s, e, y], [w, y, x, n], [x, y, e, n])]


def _source_row(raw: dict) -> dict:
    """Shape a Graph image record into a ``crawler.sources`` row (coordinates must be present)."""
    sequence = raw.get('sequence')
    sequence_id = sequence.get('id') if isinstance(sequence, dict) else sequence
    coords = raw['geometry']['coordinates']
    return {
        'image_id': str(raw['id']),
        'sequence_id': sequence_id,
        'captured_ms': raw.get('captured_at'),
        'lon': coords[0],
        'lat': coords[1],
        'metadata': dict(sanitize(raw), attribution='Mapillary / contributor; verify applicable CC BY-SA terms'),
    }


def map_tile(conn, task, config, client, notify) -> None:
    """Discover images for one coverage tile, resuming from the checkpoint stored on the task.

    Phase 1 downloads the tile and saves the candidate ID list in ``result``. Phase 2 fetches
    metadata 50 IDs at a time, keeping only verified walking views inside the area, and saves
    the offset after every batch. If the page budget runs out the task goes back to ``ready``.
    """
    payload = task['payload']
    coverage = payload.get('selection_version') == 3
    selected = payload.get('selection_version') in (2, 3)
    if 'tile_image_ids' not in (task.get('result') or {}):
        notify(f'Downloading coverage tile {payload["tile"]} (no bbox search)')
        stats = {}
        if coverage:
            ids, stats = client.tile_image_ids(
                payload['tile'], config.mapping.minimum_capture_year, config=config, limit=None
            )
        elif selected:
            if payload['metadata_budget'] == 0 or payload['gpu_budget'] == 0:
                ids = []
                stats = {'metadata_candidates': 0, 'selection_limited': True, 'reason': 'tile budget zero'}
            else:
                ids, stats = client.tile_image_ids(
                    payload['tile'],
                    config.mapping.minimum_capture_year,
                    config=config,
                    limit=payload['metadata_budget'],
                )
        else:
            ids = client.tile_image_ids(payload['tile'], config.mapping.minimum_capture_year)
        with db.completion(conn, task):
            task['result'] = {'tile_image_ids': ids, 'selection': stats}
            payload['metadata_offset'] = 0
            # Keep the large immutable ID list separate from the small cursor:
            # checkpointing 50 images must not re-upload/rewrite 100,000 IDs.
            conn.execute(
                'UPDATE crawler.tasks SET payload=%s,result=%s WHERE id=%s',
                (Jsonb(payload), Jsonb(task['result']), task['id']),
            )
        notify(f'Coverage tile checkpoint saved | {len(ids):,} candidate IDs | fetching metadata in batches of 50')
        if selected:
            notify(
                f'Tile filtering | total {stats.get("tile_records", 0):,} | walking inside area {stats.get("walking_in_area", 0):,} | qualified {stats.get("qualified_views", 0):,} | shortlisted {len(ids):,}'
            )
    ids = task['result']['tile_image_ids']
    for _ in range(config.mapping.max_pages_per_cell):
        offset = payload['metadata_offset']
        batch = ids[offset : offset + 50]
        notify(f'Image metadata | {offset:,}/{len(ids):,} IDs checkpointed')
        raw_rows = client.image_metadata(batch) if batch else []
        rows = []
        for raw in raw_rows:
            if selected and not verified_walking(raw, config):
                continue
            coords = (raw.get('geometry') or {}).get('coordinates')
            if not coords or len(coords) != 2:
                raise RuntimeError('Image metadata lacks coordinates; coverage remains incomplete')
            if not config.area.polygon().covers(Point(*coords)):
                continue
            rows.append(_source_row(raw))
        with db.completion(conn, task):
            store_sources(conn, task['area_id'], rows)
            payload['metadata_offset'] = offset + len(batch)
            payload['walking_saved'] = payload.get('walking_saved', 0) + len(rows)
            payload['metadata_rejected'] = payload.get('metadata_rejected', 0) + len(raw_rows) - len(rows)
            conn.execute('UPDATE crawler.tasks SET payload=%s WHERE id=%s', (Jsonb(payload), task['id']))
            complete = payload['metadata_offset'] >= len(ids)
            if complete:
                db.finish(
                    conn,
                    task,
                    {
                        'mapping_complete': True,
                        'discovery_method': 'coverage-walking-tiles-v3'
                        if coverage
                        else 'selected-walking-tiles-v2'
                        if selected
                        else 'coverage-tiles-v1',
                        'candidate_ids': len(ids),
                        'selection': task['result'].get('selection', {}),
                        'walking_saved': payload['walking_saved'],
                        'metadata_rejected': payload['metadata_rejected'],
                    },
                )
        notify(
            f'Metadata checkpoint saved | {payload["metadata_offset"]:,}/{len(ids):,} IDs | {len(rows):,} image records saved'
        )
        if complete:
            return
    with db.completion(conn, task):
        conn.execute(
            "UPDATE crawler.tasks SET status='ready',attempts=0,lease_token=NULL,worker_id=NULL,lease_until=NULL WHERE id=%s",
            (task['id'],),
        )


def map_cell(conn, task, config, notify=lambda message: None) -> None:
    """Run one ``map`` task: optional roads, then tile discovery or (for legacy cells) bbox subdivision."""
    bbox = task['payload']['bbox']
    client = Client(conn, config.mapping.request_interval_seconds)
    if not task['payload'].get('roads_done'):
        notify('Checking optional road network')
        roads = fetch_roads(bbox, config.mapping.road_query_url) if config.mapping.include_roads else []
        with db.completion(conn, task):
            records = []
            for road in roads:
                line = LineString([(p['lon'], p['lat']) for p in road['geometry']])
                clipped = line.intersection(config.area.polygon())
                if clipped.is_empty:
                    continue
                records.append(
                    {
                        'way_id': str(road['id']),
                        'name': road.get('tags', {}).get('name', 'unnamed'),
                        'geometry': json.dumps(mapping(clipped)),
                        'metadata': road.get('tags', {}),
                    }
                )
            if records:
                conn.execute(
                    """INSERT INTO crawler.roads(area_id,way_id,name,geometry,metadata)
                    SELECT %s,r.way_id,r.name,ST_SetSRID(ST_GeomFromGeoJSON(r.geometry),4326),r.metadata
                    FROM jsonb_to_recordset(%s::jsonb) AS r(way_id text,name text,geometry text,metadata jsonb)
                    ON CONFLICT DO NOTHING""",
                    (task['area_id'], Jsonb(records)),
                )
            task['payload']['roads_done'] = True
            conn.execute('UPDATE crawler.tasks SET payload=%s WHERE id=%s', (Jsonb(task['payload']), task['id']))
    if 'tile' in task['payload']:
        return map_tile(conn, task, config, client, notify)
    # A stack of spatial queries lives in the original cell task. No undocumented
    # bbox cursor is trusted, including old checkpoints: restart that cell spatially.
    pending = task['payload'].setdefault('discovery_pending', [{'bbox': bbox, 'depth': 0}])
    for _ in range(config.mapping.max_pages_per_cell):
        query = pending[-1]
        notify(
            f'Querying Mapillary | depth {query["depth"]} | {len(pending):,} sub-boxes pending (rate-limit waits included)'
        )
        force_split = False
        try:
            result = client.images(query['bbox'], None)
        except BboxQueryTooLarge:
            # No data was returned; never treat this as an exhausted/empty box.
            result = {'data': []}
            force_split = True
            notify('Mapillary requested a smaller bbox (Graph code 1); subdividing and saving progress')
        children = discovery_children(query['bbox'], query['depth'], result, force_split=force_split)
        notify(f'Saving {len(result["data"]):,} returned records' + (' | capped box: subdividing' if children else ''))
        with db.completion(conn, task):
            rows = []
            for raw in result.get('data', []):
                coords = (raw.get('geometry') or {}).get('coordinates')
                if (
                    not coords
                    or not str(raw.get('id', '')).isdecimal()
                    or not config.area.polygon().covers(Point(*coords))
                ):
                    continue
                rows.append(_source_row(raw))
            store_sources(conn, task['area_id'], rows)
            pending = pending[:-1] + children
            task['payload']['discovery_pending'] = pending
            task['payload'].pop('after', None)
            task['payload'].pop('cursor_hashes', None)
            conn.execute('UPDATE crawler.tasks SET payload=%s WHERE id=%s', (Jsonb(task['payload']), task['id']))
            if not pending:
                db.finish(conn, task, {'mapping_complete': True, 'discovery_method': 'bbox-subdivision-v1'})
        notify(f'Checkpoint saved | {len(result["data"]):,} returned | {len(pending):,} sub-boxes pending')
        if not pending:
            return
    with db.completion(conn, task):
        # Page budgets yield safely, not a falsely completed coverage cell.
        conn.execute(
            "UPDATE crawler.tasks SET status='ready',attempts=0,lease_token=NULL,worker_id=NULL,lease_until=NULL WHERE id=%s",
            (task['id'],),
        )


def select_route_samples(roads, sources, config):
    """Legacy route planning: sample along roads, then add uncovered walking sequences.

    Returns ``(samples, routes)``; ``samples`` records every sampling decision (also the negative
    ones), ``routes`` is the ordered list of images to process with ``region`` and ``ordinal``.
    """
    polygon = config.area.polygon()
    lat = polygon.centroid.y

    def project(x, y, z=None):
        return np.asarray(x) * 111320 * math.cos(math.radians(lat)), np.asarray(y) * 111320

    eligible = []
    for r in sources:
        m = r['metadata']
        if m.get('on_foot') is not True or m.get('is_pano') is not False or not r.get('captured_at'):
            continue
        if r['captured_at'].year < config.mapping.minimum_capture_year or (
            m.get('quality_score') is not None and m['quality_score'] < config.mapping.minimum_quality
        ):
            continue
        eligible.append(r)
    points = [project(*r['metadata']['geometry']['coordinates']) for r in eligible]
    tree = cKDTree(np.array(points).reshape(-1, 2)) if points else None
    unknown = [
        project(*r['metadata']['geometry']['coordinates'])
        for r in sources
        if r['metadata'].get('on_foot') is None and r['metadata'].get('is_pano') is False
    ]
    unknown_tree = cKDTree(np.array(unknown).reshape(-1, 2)) if unknown else None
    samples, chosen = [], {}
    for road in roads:
        geom = shape(road['geometry'])

        def lines(g):
            if g.geom_type == 'LineString':
                yield g
            elif hasattr(g, 'geoms'):
                for part in g.geoms:
                    yield from lines(part)

        parts = list(lines(geom))
        previous = None
        for part in parts:
            if part.geom_type != 'LineString':
                continue
            metric = transform(project, part)
            for distance in np.arange(0, max(1, metric.length), config.mapping.sample_spacing_m):
                p = metric.interpolate(min(distance, metric.length))
                lon, latp = p.x / (111320 * math.cos(math.radians(lat))), p.y / 111320
                nearby = tree.query_ball_point([p.x, p.y], config.mapping.corridor_m) if tree is not None else []
                match = None
                if nearby:
                    newest = max(eligible[i]['captured_at'] for i in nearby)
                    recent = [
                        i
                        for i in nearby
                        if (newest - eligible[i]['captured_at']).total_seconds()
                        <= config.mapping.prefer_latest_days * 86400
                    ]
                    index = min(
                        recent,
                        key=lambda i: (
                            not bool(previous and previous == eligible[i]['sequence_id']),
                            math.dist(points[i], (p.x, p.y)),
                            -eligible[i]['captured_at'].timestamp(),
                            eligible[i]['image_id'],
                        ),
                    )
                    match = eligible[index]
                    previous = match['sequence_id']
                    chosen[match['image_id']] = match
                state = (
                    'pending'
                    if match
                    else 'walking-classification-unresolved'
                    if unknown_tree is not None and unknown_tree.query_ball_point([p.x, p.y], config.mapping.corridor_m)
                    else 'no-eligible-on-foot-imagery'
                )
                samples.append(
                    {
                        'id': key([road['way_id'], round(lon, 7), round(latp, 7)]),
                        'longitude': lon,
                        'latitude': latp,
                        'image_id': match['image_id'] if match else None,
                        'street': road['name'],
                        'state': state,
                    }
                )
    # Do not lose walking coverage in parks/courtyards or unmapped paths just
    # because no OSM street lies nearby. Add spatial/directional samples from
    # every eligible capture sequence, preferring newest local observations.
    grid = {}
    spacing = config.mapping.sample_spacing_m

    def heading(r):
        return r['metadata'].get('compass_angle')

    def covered(r, xy):
        cx, cy = math.floor(xy[0] / spacing), math.floor(xy[1] / spacing)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other, pos in grid.get((cx + dx, cy + dy), []):
                    h1, h2 = heading(r), heading(other)
                    difference = abs((h1 - h2 + 180) % 360 - 180) if h1 is not None and h2 is not None else 0
                    if math.dist(xy, pos) < spacing and difference < 60:
                        return True
        return False

    for r in chosen.values():
        xy = project(*r['metadata']['geometry']['coordinates'])
        grid.setdefault((math.floor(xy[0] / spacing), math.floor(xy[1] / spacing)), []).append((r, xy))
    for r in sorted(eligible, key=lambda r: (-r['captured_at'].timestamp(), r['image_id'])):
        if r['image_id'] in chosen:
            continue
        coords = r['metadata']['geometry']['coordinates']
        xy = project(*coords)
        if covered(r, xy):
            continue
        chosen[r['image_id']] = r
        grid.setdefault((math.floor(xy[0] / spacing), math.floor(xy[1] / spacing)), []).append((r, xy))
        samples.append(
            {
                'id': key(['sequence', r['image_id']]),
                'longitude': coords[0],
                'latitude': coords[1],
                'image_id': r['image_id'],
                'street': 'Mapillary walking sequence',
                'state': 'pending',
            }
        )
    # Follow real capture sequences, not round-robin street selection. Gaps and
    # sequence switches become separate region/leg IDs and are visible in the DB.
    groups = {}
    for r in chosen.values():
        groups.setdefault(r['sequence_id'] or r['image_id'], []).append(r)
    routes = []
    center = np.array(project(polygon.centroid.x, polygon.centroid.y))
    for seq, group in sorted(
        groups.items(),
        key=lambda pair: min(math.dist(project(*r['metadata']['geometry']['coordinates']), center) for r in pair[1]),
    ):
        group.sort(key=lambda r: (r['captured_at'], r['image_id']))
        previous, leg = None, 0
        for r in group:
            xy = project(*r['metadata']['geometry']['coordinates'])
            if previous is not None and math.dist(previous, xy) > config.mapping.max_sequence_gap_m:
                leg += 1
            routes.append(dict(r, region=key([seq, leg])[:20], ordinal=len(routes)))
            previous = xy
    return samples, routes


def finalize(conn, area_id, config, notify=lambda message: None) -> bool:
    """Plan routes for every cell once all map tasks are done; return True when the area is ready.

    Safe to call repeatedly and from several workers: each cell is planned in its own transaction
    and marked ``route_planned``, so finished cells survive an interruption.
    """
    notify('Checking discovery completion before route planning')
    if conn.execute(
        "SELECT 1 FROM crawler.tasks WHERE area_id=%s AND kind='map' AND status<>'done' LIMIT 1", (area_id,)
    ).fetchone():
        return False
    # Plan one cell per transaction. Neither RAM nor a transaction scales with
    # all city imagery. Completed cells survive interruption of route planning.
    while True:
        with conn.transaction():
            cell = conn.execute(
                """SELECT * FROM crawler.tasks WHERE area_id=%s AND kind='map'
                AND NOT COALESCE((result->>'route_planned')::boolean,false)
                ORDER BY ordinal FOR UPDATE SKIP LOCKED LIMIT 1""",
                (area_id,),
            ).fetchone()
            if not cell:
                break
            notify(f'Planning routes | cell {cell["ordinal"] + 1:,}')
            coverage = cell['payload'].get('selection_version') == 3
            w, s, e, n = cell['payload']['bbox']
            envelope = json.dumps(mapping(box(w, s, e, n)))
            roads = (
                []
                if coverage
                else [
                    dict(r, geometry=json.loads(r['geometry']))
                    for r in conn.execute(
                        """
                SELECT way_id,name,ST_AsGeoJSON(ST_Intersection(geometry,ST_SetSRID(ST_GeomFromGeoJSON(%s),4326))) AS geometry
                FROM crawler.roads WHERE area_id=%s AND ST_Intersects(geometry,ST_SetSRID(ST_GeomFromGeoJSON(%s),4326)) ORDER BY way_id""",
                        (envelope, area_id, envelope),
                    )
                ]
            )
            sources = conn.execute(
                """SELECT * FROM crawler.sources WHERE area_id=%s AND
                ST_DWithin(location,ST_SetSRID(ST_GeomFromGeoJSON(%s),4326)::geography,%s) ORDER BY image_id""",
                (area_id, envelope, 0 if coverage else config.mapping.corridor_m),
            ).fetchall()
            if coverage:
                from . import additive
                from .coverage_selection import sequence_routes

                samples, routes = sequence_routes(sources, config)
                if config.mapping.additive:
                    avg_yaml = conn.execute('SELECT avg_yaml FROM crawler.areas WHERE id=%s', (area_id,)).fetchone()[
                        'avg_yaml'
                    ]
                    identity = additive.extraction_identity(avg_yaml, config.processing.high_resolution_crops)
                    previous = additive.history(conn, [r['image_id'] for r in routes])
                    decisions = {
                        r['image_id']: additive.decision(previous.get(r['image_id']), identity, config.processing)
                        for r in routes
                    }
                    for sample in samples:
                        state = decisions.get(sample['image_id'], 'new')
                        if state != 'new':
                            prior = previous[sample['image_id']]
                            sample.update(state=state, prior_task_id=prior['task_id'], prior_photo_id=prior['photo_id'])
                    routes = [r for r in routes if decisions[r['image_id']] == 'new']
                    notify(
                        f'Additive checkpoint | reused {sum(s["state"] == "previously-processed" for s in samples):,}'
                        f' | incompatible prior results preserved {sum(s["state"] == "prior-result-incompatible" for s in samples):,}'
                    )
            else:
                samples, routes = select_route_samples(roads, sources, config)
            if cell['payload'].get('selection_version') == 2:
                limit = cell['payload']['gpu_budget']
                candidates = [
                    {
                        'image_id': r['image_id'],
                        'lon': r['metadata']['geometry']['coordinates'][0],
                        'lat': r['metadata']['geometry']['coordinates'][1],
                        'quality': r['metadata'].get('quality_score', 0),
                        'heading': r['metadata'].get('compass_angle'),
                        'captured_ms': r['captured_at'].timestamp() * 1000,
                    }
                    for r in routes
                ]
                retained = {r['image_id'] for r in select_views(candidates, config, limit)}
                routes = [r for r in routes if r['image_id'] in retained]
                for sample in samples:
                    if sample['image_id'] and sample['image_id'] not in retained:
                        sample['state'] = 'not-selected-budget'
            if not samples:
                state = (
                    'no-eligible-on-foot-imagery'
                    if coverage
                    else 'no-verified-walking-view-in-selection'
                    if cell['payload'].get('selection_version') == 2
                    else 'walking-classification-unresolved'
                    if any(r['metadata'].get('on_foot') is None for r in sources)
                    else 'no-eligible-on-foot-imagery'
                )
                samples = [
                    {
                        'id': key([cell['region'], 'empty']),
                        'longitude': (w + e) / 2,
                        'latitude': (s + n) / 2,
                        'image_id': None,
                        'state': state,
                        'street': 'mapping cell',
                        'scope': 'cell evidence, not wall visibility',
                    }
                ]
            if routes:
                # Plan the whole cell in one round trip; a cell can hold thousands of legs.
                conn.execute(
                    """INSERT INTO crawler.tasks(area_id,kind,external_key,region,ordinal,payload)
                    SELECT %s,'process',r.external_key,r.region,r.ordinal,r.payload
                    FROM jsonb_to_recordset(%s::jsonb) AS r(external_key text,region text,ordinal bigint,payload jsonb)
                    ON CONFLICT DO NOTHING""",
                    (
                        area_id,
                        Jsonb(
                            [
                                {
                                    'external_key': r['image_id'],
                                    'region': cell['region'] + '/' + r['region'],
                                    'ordinal': cell['ordinal'] * 1000000 + r['ordinal'],
                                    'payload': {'image_id': r['image_id']},
                                }
                                for r in routes
                            ]
                        ),
                    ),
                )
            conn.execute(
                """INSERT INTO crawler.samples(id,area_id,region,ordinal,geometry,image_id,state,details)
                SELECT r.id,%s,r.region,r.ordinal,ST_SetSRID(ST_MakePoint(r.lon,r.lat),4326)::geography,r.image_id,r.state,r.details
                FROM jsonb_to_recordset(%s::jsonb) AS r(id text,region text,ordinal bigint,lon double precision,
                    lat double precision,image_id text,state text,details jsonb)
                ON CONFLICT DO NOTHING""",
                (
                    area_id,
                    Jsonb(
                        [
                            {
                                'id': key([area_id, p['id']]),
                                'region': cell['region'],
                                'ordinal': cell['ordinal'] * 1000000 + i,
                                'lon': p['longitude'],
                                'lat': p['latitude'],
                                'image_id': p['image_id'],
                                'state': p['state'],
                                'details': p,
                            }
                            for i, p in enumerate(samples)
                        ]
                    ),
                ),
            )
            conn.execute(
                'UPDATE crawler.tasks SET result=result || %s WHERE id=%s', (Jsonb({'route_planned': True}), cell['id'])
            )
        notify(
            f'Route checkpoint saved | cell {cell["ordinal"] + 1:,} | {len(routes):,} images / {len(samples):,} samples'
        )
    with conn.transaction():
        # Another planner may still hold a cell lock. Do not falsely declare ready.
        unfinished = conn.execute(
            "SELECT 1 FROM crawler.tasks WHERE area_id=%s AND kind='map' AND NOT COALESCE((result->>'route_planned')::boolean,false) LIMIT 1",
            (area_id,),
        ).fetchone()
        if unfinished:
            return False
        conn.execute("UPDATE crawler.areas SET status='ready' WHERE id=%s", (area_id,))
    return True
