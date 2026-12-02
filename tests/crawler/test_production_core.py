from datetime import UTC, datetime
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageFilter
from pydantic import ValidationError

from flockform.crawler.config import Config
from flockform.crawler.discovery.mapillary import BboxQueryTooLarge, bbox_query_too_large, rate_limited
from flockform.crawler.discovery.mapping import cells, discovery_children, next_cursor, select_route_samples
from flockform.crawler.worker.quality import check
from flockform.crawler.worker.supervisor import should_scale


def cfg():
    return Config.model_validate({"area": {"name": "test-anywhere", "bbox": [2.30, 48.85, 2.32, 48.87]}})


def test_config_is_not_city_specific_and_rejects_invalid_or_unknown_settings():
    c = cfg()
    assert cells(c)
    assert all(2.3 <= b[0] < b[2] <= 2.32 for b in cells(c))
    with pytest.raises(ValidationError):
        Config.model_validate({"area": {"name": "bad", "bbox": [3, 49, 2, 48]}})
    with pytest.raises(ValidationError):
        Config.model_validate({"area": {"name": "x", "bbox": [2, 48, 3, 49]}, "workers": {"unlimited_gpu": True}})


def test_mapillary_rate_limit_is_detected_beyond_http_429():
    # The documented Graph limit body (code 4 / subcode 1349210) can arrive as a
    # plain 4xx, so it must still trigger the coordinated cooldown.
    assert rate_limited(429, None)
    assert rate_limited(400, {"message": "Application request limit reached", "code": 4})
    assert rate_limited(400, {"error_subcode": 1349210})
    assert not rate_limited(400, {"message": "Invalid bbox"})
    assert not rate_limited(200, None)


def test_bbox_discovery_splits_capped_results_even_without_pagination():
    bbox = [2, 48, 3, 49]
    assert discovery_children(bbox, 0, {"data": [{}] * 1999}) == []
    children = discovery_children(bbox, 0, {"data": [{}] * 2000})
    assert [c["bbox"] for c in children] == [
        [2, 48, 2.5, 48.5],
        [2.5, 48, 3, 48.5],
        [2, 48.5, 2.5, 49],
        [2.5, 48.5, 3, 49],
    ]
    assert all(c["depth"] == 1 for c in children)
    assert discovery_children(bbox, 0, {"data": [], "paging": {"next": "untrusted"}}) == children
    with pytest.raises(RuntimeError, match="Unresolved Mapillary coverage"):
        discovery_children(bbox, 12, {"data": [{}] * 2000})
    assert discovery_children(bbox, 12, {"data": []}) == []
    assert discovery_children(bbox, 0, {"data": []}, force_split=True) == children
    with pytest.raises(RuntimeError, match="Unresolved Mapillary coverage"):
        discovery_children(bbox, 12, {"data": []}, force_split=True)


def test_only_specific_graph_error_requests_bbox_subdivision():
    assert bbox_query_too_large(
        {"code": 1, "message": "Please reduce the amount of data you're asking for, then retry your request"}
    )
    assert not bbox_query_too_large({"code": 1, "message": "Unknown server error"})
    assert not bbox_query_too_large({"code": 190, "message": "Invalid access token"})
    assert not bbox_query_too_large(None)


@pytest.mark.parametrize("overloaded", [False, True])
def test_mapping_resumes_spatial_stack_without_old_bbox_cursor(monkeypatch, overloaded):
    import copy
    from contextlib import nullcontext

    from flockform.crawler.discovery import mapping

    config = cfg()
    config.mapping.max_pages_per_cell = 1
    bbox = list(config.area.bbox)
    task = {"id": 1, "area_id": "area", "payload": {"bbox": bbox, "roads_done": True, "after": "old-cursor"}}
    saved = {}
    calls = []

    class Conn:
        def execute(self, sql, params):
            if "SET payload=" in sql:
                saved["payload"] = copy.deepcopy(params[0].obj)

    class Client:
        def __init__(self, *args):
            pass

        def images(self, box, after):
            assert after is None
            calls.append(box)
            if overloaded and len(calls) == 1:
                raise BboxQueryTooLarge("reduce query size")
            # Capped root, then four uncapped children. No paging metadata.
            return {"data": [{}] * 2000 if len(calls) == 1 else []}

    monkeypatch.setattr(mapping, "Client", Client)
    monkeypatch.setattr(mapping.db, "completion", lambda *args: nullcontext())
    monkeypatch.setattr(mapping.db, "finish", lambda *args: saved.update(done=True))
    monkeypatch.setattr(mapping, "store_sources", lambda *args: None)
    for i in range(5):
        mapping.map_cell(Conn(), task, config)
        task["payload"] = copy.deepcopy(saved["payload"])  # Simulate another process.
        assert len(task["payload"]["discovery_pending"]) == 4 - i
        assert bool(saved.get("done")) == (i == 4)
    assert calls[0] == bbox
    assert len({tuple(box) for box in calls[1:]}) == 4
    assert "after" not in saved["payload"]


def source(id, lon, stamp, seq="walking", foot=True, pano=False):
    return {
        "image_id": str(id),
        "sequence_id": seq,
        "captured_at": datetime.fromtimestamp(stamp, UTC),
        "metadata": {"geometry": {"coordinates": [lon, 48.86]}, "on_foot": foot, "is_pano": pano, "quality_score": 0.9},
    }


def test_route_selection_uses_only_walking_and_follows_sequence_order():
    config = cfg()
    roads = [
        {
            "way_id": "1",
            "name": "small street",
            "geometry": {"type": "LineString", "coordinates": [[2.305, 48.86], [2.31, 48.86]]},
        }
    ]
    rows = [
        source(1, 2.305, 1730000000),
        source(2, 2.307, 1730000010),
        source(3, 2.309, 1730000020),
        source(4, 2.306, 1730000100, foot=False),
        source(5, 2.308, 1730000100, pano=True),
    ]
    samples, routes = select_route_samples(roads, rows, config)
    assert [r["image_id"] for r in routes] == ["1", "2", "3"]
    assert all(p["image_id"] not in {"4", "5"} for p in samples)
    assert len({r["region"] for r in routes}) == 3  # explicit gaps >60m


def test_missing_walking_imagery_is_not_coverage():
    roads = [
        {
            "way_id": "1",
            "name": "street",
            "geometry": {"type": "LineString", "coordinates": [[2.305, 48.86], [2.306, 48.86]]},
        }
    ]
    samples, routes = select_route_samples(roads, [], cfg())
    assert not routes
    assert all(p["state"] == "no-eligible-on-foot-imagery" for p in samples)


def test_walking_sequences_off_the_road_network_are_not_silently_dropped():
    samples, routes = select_route_samples([], [source(1, 2.305, 1730000000), source(2, 2.309, 1730000020)], cfg())
    assert len(samples) == 2 and len(routes) == 2
    assert all(s["state"] == "pending" for s in samples)


def test_unknown_walking_classification_is_not_reported_as_absent_imagery():
    roads = [
        {
            "way_id": "1",
            "name": "street",
            "geometry": {"type": "LineString", "coordinates": [[2.305, 48.86], [2.3051, 48.86]]},
        }
    ]
    samples, routes = select_route_samples(roads, [source(1, 2.305, 1730000000, foot=None)], cfg())
    assert not routes
    assert all(s["state"] == "walking-classification-unresolved" for s in samples)


def test_pagination_never_calls_an_incomplete_snapshot_complete():
    assert next_cursor({}) is None
    assert (
        next_cursor({"paging": {"next": "https://graph.mapillary.com/images?after=next-page&access_token=secret"}})
        == "next-page"
    )
    with pytest.raises(RuntimeError):
        next_cursor({"paging": {"next": "https://graph.mapillary.com/images"}})


def test_quality_rejects_blur_and_exposure_without_claiming_wall_rectification():
    image = Image.fromarray(np.random.default_rng(1).integers(20, 230, (512, 512, 3), dtype=np.uint8))

    def encoded(im):
        stream = BytesIO()
        im.save(stream, format="PNG")
        return stream.getvalue()

    assert check(encoded(image), cfg().processing)["accepted"]
    assert not check(encoded(image.filter(ImageFilter.GaussianBlur(10))), cfg().processing)["accepted"]
    assert "extreme-exposure" in check(encoded(Image.new("RGB", (512, 512), "white")), cfg().processing)["reasons"]
    assert check(encoded(image), cfg().processing)["perspective_status"] == "unmeasured"


def test_gpu_scaling_requires_ready_work_headroom_and_real_telemetry():
    metrics = {
        "gpu_utilization": 30,
        "gpu_free_bytes": 12_000,
        "gpu_total_bytes": 16_000,
        "model_peak_bytes": 2_000,
        "prefetched": 4,
    }
    assert should_scale([metrics], 1, 4, 0.85)
    assert not should_scale([dict(metrics, prefetched=0)], 1, 4, 0.85)
    assert not should_scale([dict(metrics, gpu_free_bytes=1000)], 1, 4, 0.85)
    assert not should_scale([], 1, 4, 0.85)
    assert not should_scale([metrics], 4, 4, 0.85)
    assert not should_scale([dict(metrics, gpu_utilization=95)], 1, 4, 0.85)
