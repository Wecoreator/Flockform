from contextlib import nullcontext
from copy import deepcopy

import mapbox_vector_tile
import pytest

from flockform.crawler.config import Config
from flockform.crawler.discovery import mapping
from flockform.crawler.discovery.coverage_tiles import decode_image_ids, tile_cells


def config():
    return Config.model_validate(
        {"area": {"name": "test", "bbox": [13.42, 52.50, 13.43, 52.51]}, "mapping": {"max_pages_per_cell": 1}}
    )


def test_tile_cells_cover_area_once_without_duplicate_tiles():
    from shapely.geometry import box
    from shapely.ops import unary_union

    c = config()
    cells = tile_cells(c)
    assert len({tuple(p["tile"]) for p in cells}) == len(cells)
    assert unary_union([box(*p["bbox"]) for p in cells]).equals(c.area.polygon())
    assert all(p["tile"][0] == 14 for p in cells)


def test_decode_tile_ids_filters_only_known_old_or_panoramic_images():
    props = [
        {"id": 123, "captured_at": 1730000000000, "is_pano": False},
        {"id": 123, "captured_at": 1730000000000},
        {"id": 124, "is_pano": True},
        {"id": 125, "captured_at": 1500000000000},
        {"id": 126},
    ]
    content = mapbox_vector_tile.encode(
        {
            "name": "image",
            "features": [{"geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": p} for p in props],
        }
    )
    assert decode_image_ids(content, 2022) == ["123", "126"]
    with pytest.raises(Exception):  # noqa: B017
        decode_image_ids(b"invalid-protobuf", 2022)


def test_tile_mapping_resumes_metadata_cursor_without_redownloading_tile(monkeypatch):
    c = config()
    ids = [str(i) for i in range(100, 151)]
    calls = []
    stored = []
    messages = []
    task = {"id": 1, "area_id": "area", "payload": {"tile": [14, 8802, 5374], "bbox": list(c.area.bbox)}}

    class Client:
        def tile_image_ids(self, *args):
            calls.append("tile")
            return ids

        def image_metadata(self, batch):
            calls.append(len(batch))
            return [{"id": i, "geometry": {"coordinates": [13.425, 52.505]}, "on_foot": True} for i in batch]

    class Conn:
        def execute(self, *args):
            pass

    monkeypatch.setattr(mapping.db, "completion", lambda *args: nullcontext())
    monkeypatch.setattr(mapping.db, "finish", lambda *args: messages.append("done"))
    monkeypatch.setattr(mapping, "store_sources", lambda conn, area, rows: stored.extend(rows))
    mapping.map_tile(Conn(), task, c, Client(), messages.append)
    assert task["payload"]["metadata_offset"] == 50
    assert "tile_image_ids" not in task["payload"]
    assert "done" not in messages
    task = deepcopy(task)
    mapping.map_tile(Conn(), task, c, Client(), messages.append)
    assert calls == ["tile", 50, 1]
    assert len(stored) == 51 and "done" in messages


def test_incomplete_metadata_batch_is_not_silently_accepted():
    from flockform.crawler.discovery.mapillary import Client

    client = Client.__new__(Client)
    client.graph = lambda *args: {"123": {"id": "123"}, "124": {"error": {"code": 100}}}
    with pytest.raises(RuntimeError, match="explicit gap"):
        client.image_metadata(["123", "124"])
