import math
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import mapbox_vector_tile
import pytest

from flockform.crawler.config import Config, load
from flockform.crawler.discovery import mapping
from flockform.crawler.discovery.coverage_tiles import select_tile_ids, tile_cells
from flockform.crawler.discovery.view_selection import allocate_budget, select_views, verified_walking


def config():
    return Config.model_validate(
        {
            "area": {"name": "test", "bbox": [13.42, 52.50, 13.43, 52.51]},
            "mapping": {"sample_spacing_m": 50, "minimum_capture_year": 2024, "minimum_quality": 0.65},
        }
    )


def record(id, lon=13.425, lat=52.505, quality=0.9, heading=0):
    return {
        "image_id": str(id),
        "lon": lon,
        "lat": lat,
        "quality": quality,
        "heading": heading,
        "captured_ms": 1730000000000,
    }


def test_budget_allocation_is_exact_and_deterministic():
    assert allocate_budget(7, [1, 1, 1]) == [3, 2, 2]
    for total in (1, 3, 500, 1500):
        assert sum(allocate_budget(total, [0.1, 0.3, 0.6, 0])) == total
    assert allocate_budget(100, []) == []


def test_nearby_frames_are_thinned_and_different_directions_preserved():
    c = config()
    rows = [record(i, quality=0.7 + i / 1000) for i in range(100)]
    rows.append(record(100, heading=180))
    selected = select_views(rows, c, 1000)
    assert len(selected) == 3  # Two alternative forward views + one opposite view.
    assert selected[0]["image_id"] == "100"
    assert {r["image_id"] for r in selected} == {"100", "99", "98"}
    assert select_views(rows, c, 0) == []
    assert len(select_views(rows, c, 2)) == 2


def test_small_budget_is_spread_across_locations_not_spent_on_first_sequence():
    rows = [record(i, lon=13.42 + i * 0.001) for i in range(10)]
    chosen = select_views(rows, config(), 3)
    assert len(chosen) == 3
    assert max(r["lon"] for r in chosen) - min(r["lon"] for r in chosen) > 0.005


def tile_config():
    tile = [14, 8803, 5376]
    z, x, y = tile
    lat = lambda row: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / 2**z))))
    bounds = [x / 2**z * 360 - 180, lat(y + 1), (x + 0.5) / 2**z * 360 - 180, lat(y)]
    return tile, Config.model_validate(
        {
            "area": {"name": "half-tile", "bbox": bounds},
            "mapping": {"minimum_capture_year": 2024, "minimum_quality": 0.65},
        }
    )


def encode_tile(props):
    return mapbox_vector_tile.encode(
        {
            "name": "image",
            "features": [
                {"geometry": {"type": "Point", "coordinates": p.pop("point", [1000, 2000])}, "properties": p}
                for p in deepcopy(props)
            ],
        },
        default_options={"y_coord_down": True},
    )


def test_tile_foot_polygon_age_quality_and_budget_filter_before_metadata():
    tile, c = tile_config()
    base = {"foot": True, "is_pano": False, "captured_at": 1730000000000, "quality_score": 0.9, "compass_angle": 0}
    props = [
        dict(base, id=1),
        dict(base, id=2, foot=False),
        dict(base, id=3, foot=None),
        dict(base, id=4, is_pano=True),
        dict(base, id=5, captured_at=1500000000000),
        dict(base, id=6, quality_score=0.2),
        dict(base, id=7, point=[3000, 2000]),
    ]
    ids, stats = select_tile_ids(encode_tile(props), tile, c, 10)
    assert ids == ["1"]
    assert stats["tile_records"] == 7
    assert stats["qualified_views"] == 1
    assert stats["unknown_foot"] == 1
    assert select_tile_ids(encode_tile(props), tile, c, 0)[0] == []


def test_missing_foot_signal_never_falls_back_to_bulk_metadata_scan():
    tile, c = tile_config()
    with pytest.raises(RuntimeError, match="refusing an unbounded metadata scan"):
        select_tile_ids(encode_tile([{"id": 1}]), tile, c, 10)


def test_entity_classification_is_verified_again_not_inherited_from_tile():
    c = config()
    raw = {"on_foot": True, "is_pano": False, "quality_score": 0.9, "width": 2048, "captured_at": 1730000000000}
    assert verified_walking(raw, c)
    for key, value in [
        ("on_foot", False),
        ("on_foot", None),
        ("quality_score", None),
        ("quality_score", 0.3),
        ("width", 400),
        ("is_pano", True),
        ("captured_at", 1500000000000),
    ]:
        assert not verified_walking(dict(raw, **{key: value}), c)


def test_only_verified_walking_rows_are_persisted(monkeypatch):
    c = config()
    saved = []
    done = []
    task = {
        "id": 1,
        "area_id": "test",
        "payload": {"tile": [14, 8803, 5376], "metadata_offset": 0, "selection_version": 2},
        "result": {"tile_image_ids": ["1", "2", "3"], "selection": {}},
    }

    class Client:
        def image_metadata(self, ids):
            return [
                dict(
                    id=i,
                    on_foot=foot,
                    is_pano=False,
                    quality_score=0.9,
                    width=2048,
                    captured_at=1730000000000,
                    geometry={"coordinates": [13.425, 52.505]},
                )
                for i, foot in zip(ids, [True, False, None])
            ]

    class Conn:
        def execute(self, *args):
            pass

    monkeypatch.setattr(mapping.db, "completion", lambda *args: nullcontext())
    monkeypatch.setattr(mapping.db, "finish", lambda conn, task, result: done.append(result))
    monkeypatch.setattr(mapping, "store_sources", lambda conn, area, rows: saved.extend(rows))
    mapping.map_tile(Conn(), task, c, Client(), lambda *args: None)
    assert [r["image_id"] for r in saved] == ["1"]
    assert task["payload"]["metadata_offset"] == 3
    assert done[0]["metadata_rejected"] == 2


def test_neukoelln_profile_is_uncapped_additive_20m_coverage():
    c = load(Path(__file__).resolve().parents[2] / "areas" / "neukoelln.yaml")
    assert c.area.name == "neukoelln"
    assert c.area.geometry and not c.area.bbox
    assert c.mapping.max_gpu_images is None
    assert c.mapping.max_metadata_images is None
    assert c.mapping.sample_spacing_m == 20
    assert c.mapping.selection_mode == "coverage" and c.mapping.additive
    assert c.workers.device == "cuda" and c.workers.max_gpu_processes == 1
    tiles = tile_cells(c)
    assert len(tiles) < 30
