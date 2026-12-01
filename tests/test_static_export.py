"""Static-site export, browser recipe and PostGIS-free selection."""
import base64
import json
import math
import os
import random
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from flockform.config import load_pipeline_config
from flockform.storage.database import NearbyMask, select_location_tags
from flockform.synthesis.recipe import build_recipe, select_rows, snapshot_from_sources, summary_from_rows
from flockform.web import export_static
from flockform.web import static_selection as ss
from flockform.web.demo_data import DemoSource
from flockform.web.static_selection import snap_selection_point

ROOT = Path(__file__).resolve().parents[1]
BERLIN = (52.52, 13.40)
PNG_MAGIC = bytes([0x89]) + b"PNG"


def _settings(sample_count=6):
    web = export_static.ExportSettings("postgresql://demo.invalid/demo")
    cfg, _ = load_pipeline_config(ROOT / "flockform/config.yaml")
    return cfg, export_static.site_config(cfg, web, sample_count)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    cfg, config = _settings()
    export_static.export(DemoSource(), out, config, decimals=4)
    return out, cfg


def test_demo_export_files_and_schema(demo):
    out, _ = demo
    index = json.loads((out / "index.json").read_text())
    assert index["format"] == 1 and index["shard_zoom"] == 10
    assert len(index["photos"]) == 6 and len(index["tags"]) == 12
    assert all(len(p) == 3 for p in index["photos"]) and all(0 <= t[0] < 6 for t in index["tags"])
    config = json.loads((out / "config.json").read_text())
    assert {"sample_count", "max_radius_km", "map_style_url", "settings", "code_url", "generated_at"} <= set(config)
    assert "cache_days" not in config
    assert config["settings"]["selection_seed"] == 17
    assert (out / config["code_url"]).is_file()
    with zipfile.ZipFile(out / config["code_url"]) as z:
        names = z.namelist()
    assert "flockform/synthesis/selection.py" in names and "flockform/synthesis/recipe.py" in names
    assert sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) < 300_000


def test_tile_formula_and_shards(demo):
    out, _ = demo
    assert export_static.tile_for(52.52, 13.405) == (550, 335)
    assert export_static.tile_for(0, -180) == (0, 512)
    assert export_static.tile_for(90, 180) == (1023, 0)
    index = json.loads((out / "index.json").read_text())
    expected = {}
    n = 2 ** 10
    for photo_id, lat, lon in index["photos"]:
        x, y = export_static.tile_for(lat, lon)
        # independent re-derivation of the documented formula
        rad = math.radians(lat)
        assert x == int((lon + 180) / 360 * n)
        assert y == int((1 - math.log(math.tan(rad) + 1 / math.cos(rad)) / math.pi) / 2 * n)
        expected.setdefault(f"10-{x}-{y}.json", set()).update(
            f"{photo_id}:{t}" for r, t in index["tags"] if index["photos"][r][0] == photo_id)
    assert {p.name for p in (out / "masks").iterdir()} == set(expected)
    for name, keys in expected.items():
        shard = json.loads((out / "masks" / name).read_text())
        assert set(shard) == keys
        entry = next(iter(shard.values()))
        assert base64.b64decode(entry["n"])[:4] == PNG_MAGIC and len(entry["c"]) == 3


def test_export_replaces_stale_masks_and_preserves_cached_bundle_urls(tmp_path):
    (tmp_path / "masks").mkdir()
    (tmp_path / "masks" / "10-1-1.json").write_text("{}")
    (tmp_path / "code-old.zip").write_bytes(b"x")
    _, config = _settings()
    updated = export_static.export(DemoSource(), tmp_path, config)
    assert not (tmp_path / "masks" / "10-1-1.json").exists()
    assert (tmp_path / "code-old.zip").read_bytes() == b"x"
    assert (tmp_path / updated["code_url"]).is_file()


def _reference_snapshot(rows: list[NearbyMask], cfg) -> dict:
    """Snapshot built straight from database-style rows (the former server-side recipe)."""
    return snapshot_from_sources(
        asdict(cfg), [r.distance_km for r in rows],
        [{"normalized": base64.b64encode(r.normalized_png).decode(),
          "skeleton": base64.b64encode(r.skeleton_png).decode(),
          "color_rgb": r.color_rgb} for r in rows])


def _reference_summary(rows: list[NearbyMask]) -> dict:
    return summary_from_rows([r.image_id for r in rows], [(r.latitude, r.longitude) for r in rows],
                             [r.distance_km for r in rows])


def _masks(out):
    masks = {}
    for path in (out / "masks").glob("*.json"):
        masks.update(json.loads(path.read_text()))
    return masks


def test_build_recipe_matches_row_based_reference(demo):
    out, cfg = demo
    index = json.loads((out / "index.json").read_text())
    config = json.loads((out / "config.json").read_text())
    settings, count = config["settings"], config["sample_count"]
    cands = ss.candidates(index, *BERLIN, count, config["max_radius_km"])
    masks = _masks(out)
    result = build_recipe(cands, masks, count, settings)
    assert [tuple(s) for s in result["selected"]] == \
        [(r["photo_id"], r["tag_index"]) for r in select_rows(cands, count, settings)]

    rows = []
    for photo_id, tag_index in result["selected"]:
        c = next(c for c in cands if (c["photo_id"], c["tag_index"]) == (photo_id, tag_index))
        m = masks[f"{photo_id}:{tag_index}"]
        rows.append(NearbyMask(photo_id, "", c["latitude"], c["longitude"], c["distance_km"], tag_index,
                               base64.b64decode(m["n"]), base64.b64decode(m["s"]), None, m["c"], "v"))
    server_cfg = replace(cfg.average_tag_weighted_graph, sample_count=count)
    assert result["snapshot"] == _reference_snapshot(rows, server_cfg)
    assert result["summary"] == _reference_summary(rows)
    with pytest.raises(ValueError, match="Not enough"):
        build_recipe(cands, masks, 13, settings)


def test_demo_snapshot_renders(demo):
    from flockform.synthesis.browser import render_png
    out, _ = demo
    index = json.loads((out / "index.json").read_text())
    config = json.loads((out / "config.json").read_text())
    cands = ss.candidates(index, *BERLIN, 3, 10)
    png = render_png(build_recipe(cands, _masks(out), 3, config["settings"])["snapshot"])
    assert png[:4] == PNG_MAGIC


def _fake_index(n=400, seed=3):
    rnd = random.Random(seed)
    photos, tags = [], []
    for i in range(n):
        # a dense core with exactly shared coordinates, plus a sparse spread
        lat, lon = (52.5, 13.4) if i % 10 == 0 else (52.5 + rnd.uniform(-.1, .1), 13.4 + rnd.uniform(-.15, .15))
        photos.append([1000 + i, round(lat, 4), round(lon, 4)])
        tags += [[i, t] for t in range(rnd.randint(1, 3))]
    photos.append([9999, 52.5, 13.4])  # no usable tag: never a candidate
    return {"format": 1, "shard_zoom": 10, "photos": photos, "tags": tags}


def test_static_candidates_follow_sql_rules():
    index = _fake_index()
    by_photo = ss.tags_by_photo(index)
    lat, lon = 52.51, 13.41
    snapped = snap_selection_point(lat, lon)
    got = ss.candidates(index, lat, lon, 20, 10, by_photo)
    keys = [(c["distance_km"], c["latitude"], c["longitude"], c["photo_id"], c["tag_index"]) for c in got]
    assert keys == sorted(keys) and 9999 not in {c["photo_id"] for c in got}
    # brute force: the 20 nearest photos define the boundary
    dist = {p[0]: ss.sphere_distance_m(*snapped, p[1], p[2])
            for r, p in enumerate(index["photos"]) if by_photo[r]}
    nearest20 = sorted(dist.values())[:20]
    inside = {pid for pid, d in dist.items() if d <= nearest20[-1] + 1e-6}
    assert {c["photo_id"] for c in got} == inside and len(inside) >= 20
    # radius caps the search
    assert all(c["distance_km"] <= 1.0 for c in ss.candidates(index, lat, lon, 400, 1, by_photo))
    assert ss.candidates(index, 10.0, 10.0, 5, 10, by_photo) == []
    picked = select_location_tags([(c["photo_id"], c["tag_index"], c["latitude"], c["longitude"],
                                    c["distance_km"]) for c in got], 20, 17)
    assert len(picked) == 20


def test_sphere_distance_reference_values():
    assert ss.SPHERE_RADIUS_M == pytest.approx(6371008.7714, abs=1e-3)
    assert ss.sphere_distance_m(0, 0, 0, 1) == pytest.approx(111195.08, abs=0.1)
    assert ss.sphere_distance_m(52.5, 13.4, 52.5, 13.4) == 0


def test_coverage_cells_counts():
    index = _fake_index()
    result = ss.coverage_cells(index, 13.2, 52.4, 13.6, 52.6, 10)
    features = result["features"]
    assert result["grid"]["aggregated"] is False
    usable_photos = sum(1 for tags in ss.tags_by_photo(index) if tags)
    assert sum(f["properties"]["photo_count"] for f in features) <= usable_photos
    assert sum(f["properties"]["tag_count"] for f in features) <= len(index["tags"])
    assert any(f["properties"]["photo_count"] >= 40 for f in features)  # shared (52.5, 13.4) spot
    ring = features[0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 5


def _postgis_nearby(conn, latitude, longitude, count, seed, radius_km):
    """Reference candidate selection in PostGIS (the SQL the static `candidates()` reproduces)."""
    rows = conn.execute("""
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
    return select_location_tags(rows, count, seed)


def _postgis_coverage(conn, west, south, east, north, zoom):
    """Reference coverage cells in PostGIS (the SQL `coverage_cells()` reproduces)."""
    step, left, right, bottom, top = ss.coverage_grid(west, south, east, north, zoom)
    half, world = ss.MERCATOR_HALF_WORLD, ss.MERCATOR_WORLD
    cell_west, cell_south = ss.unproject(left * step - half, bottom * step - half)
    cell_east, cell_north = ss.unproject((right + 1) * step - half, (top + 1) * step - half)
    rows = conn.execute("""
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
          half, world - 1e-6, step, half, world - 1e-6, step)).fetchall()
    features = []
    for x, y, tags, photos in rows:
        x0, y0 = ss.unproject(x * step - half, y * step - half)
        x1, y1 = ss.unproject((x + 1) * step - half, (y + 1) * step - half)
        features.append({"type": "Feature", "properties": {"tag_count": tags, "photo_count": photos},
                         "geometry": {"type": "Polygon", "coordinates": [
                             [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
    return {"type": "FeatureCollection", "features": features,
            "grid": {"cell_size_projected_m": step,
                     "aggregated": step > world / (2 ** ss.LOCAL_COVERAGE_LEVEL)}}


@pytest.mark.skipif(os.getenv("FLOCKFORM_PARITY_DB") != "1", reason="set FLOCKFORM_PARITY_DB=1 (needs DATABASE_URL)")
def test_static_selection_matches_postgis(tmp_path):
    import psycopg

    from flockform.environment import load_project_environment
    load_project_environment()
    dsn = os.environ["DATABASE_URL"]
    web = export_static.ExportSettings(dsn)
    cfg, config = _settings(None)
    source = export_static.DatabaseSource(dsn)
    try:
        export_static.export(source, tmp_path, config, decimals=None)
    finally:
        source.close()
    index = json.loads((tmp_path / "index.json").read_text())
    by_photo = ss.tags_by_photo(index)
    settings, count = config["settings"], config["sample_count"]

    # Group photos into ~100 m cells to find dense and sparse spots.
    cells = {}
    for _, lat, lon in index["photos"]:
        cells.setdefault((round(lat, 3), round(lon, 3)), []).append((lat, lon))
    ranked = sorted(cells.values(), key=len)
    rnd = random.Random(5)
    spots = [g[0] for g in ranked[-8:]] + [g[0] for g in ranked[:6]] + [rnd.choice(ranked)[0] for _ in range(3)]
    pins = list(spots)
    for lat, lon in rnd.sample(spots, 5):
        pins.append((lat + rnd.uniform(-.02, .02), lon + rnd.uniform(-.03, .03)))
    assert len(pins) >= 20

    with psycopg.connect(dsn, autocommit=True) as conn:
        compared = 0
        for lat, lon in pins:
            slat, slon = snap_selection_point(lat, lon)
            expected = _postgis_nearby(conn, slat, slon, count, settings["selection_seed"], web.max_radius_km)
            cands = ss.candidates(index, lat, lon, count, web.max_radius_km, by_photo)
            actual = select_location_tags(
                [(c["photo_id"], c["tag_index"], c["latitude"], c["longitude"], c["distance_km"]) for c in cands],
                count, settings["selection_seed"])
            assert [(r[0], r[1]) for r in actual] == [(r[0], r[1]) for r in expected], (lat, lon)
            compared += bool(expected)
        assert compared >= 10
        boxes = [(13.0, 52.3, 13.8, 52.7), (13.35, 52.49, 13.45, 52.55), (-10, 35, 30, 60), (-180, -85, 180, 85)]
        for west, south, east, north in boxes:
            for zoom in (3, 10):
                assert ss.coverage_cells(index, west, south, east, north, zoom, by_photo) == \
                    _postgis_coverage(conn, west, south, east, north, zoom), (west, south, east, north, zoom)
