"""Web boundary, ordered cache identity, browser-result upload, and code bundle."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

pytest.importorskip("psycopg_pool")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from flockform.config import AverageTagWeightedGraphConfig
from flockform.database import NearbyMask
from flockform.web.api import create_app
from flockform.web.cache import make_recipe
from flockform.web import tokens
from flockform.web.bundle import SYNTHESIS_MODULES, build_code_bundle
from flockform.web.repository import GenerationRepository
from flockform.web.result_png import InvalidResult, check_plausible, expectation_from_snapshot, normalize_result_png
from flockform.web.settings import WebSettings
from flockform.web.sources import (WebSources, coverage_grid, project, MERCATOR_HALF_WORLD,
                             MERCATOR_MAX_LATITUDE, snap_selection_point)

ROOT = Path(__file__).resolve().parents[1]


def test_production_requires_explicit_secret_and_https_map():
    with pytest.raises(ValueError, match="WEB_RATE_LIMIT_SECRET"):
        WebSettings("postgresql://unused/test", production=True)
    with pytest.raises(ValueError, match="HTTPS"):
        WebSettings("postgresql://unused/test", map_style_url="http://example.test/style.json")


def test_startup_surfaces_tls_error_without_pool_retry():
    import psycopg

    settings = WebSettings("postgresql://unused/test", config_path=ROOT / "flockform/config.yaml")
    with patch("flockform.web.api.ConnectionPool") as factory, \
            patch("flockform.web.api.psycopg.connect", side_effect=psycopg.OperationalError("root.crt does not exist")):
        pool = factory.return_value
        app = create_app(settings)
        with pytest.raises(psycopg.OperationalError, match="root.crt"):
            with TestClient(app):
                pass
        pool.open.assert_not_called()
        pool.close.assert_called_once()


def test_startup_opens_pool_after_successful_connection_check():
    settings = WebSettings("postgresql://unused/test", config_path=ROOT / "flockform/config.yaml")
    with patch("flockform.web.api.ConnectionPool") as factory, patch("flockform.web.api.psycopg.connect") as connect:
        pool = factory.return_value
        app = create_app(settings)
        with TestClient(app):
            connect.assert_called_once_with(settings.database_url, connect_timeout=5)
            pool.open.assert_called_once_with(wait=True, timeout=5)
        pool.close.assert_called_once()


def png_rows(count):
    """Rows whose masks are real (crossing-stroke) PNGs, as the server needs for expectations and rendering."""
    import cv2
    import numpy as np
    image = np.zeros((512, 512), dtype=np.uint8)
    cv2.line(image, (60, 100), (420, 400), 255, 8)
    cv2.line(image, (80, 400), (400, 120), 255, 8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return [replace(row(i), normalized_png=encoded.tobytes(), skeleton_png=encoded.tobytes()) for i in range(count)]


def synthetic_snapshot():
    return make_recipe(png_rows(6), AverageTagWeightedGraphConfig(sample_count=6))[1]


def row(image_id=1, distance=1., tag_index=0):
    return NearbyMask(image_id, "SECRET-photo.jpg", 52., 13., distance, tag_index,
                      b"private-mask", b"private-skeleton", 8., [10, 20, 30], "a" * 64)


def test_cache_is_order_and_amount_sensitive():
    cfg = AverageTagWeightedGraphConfig(sample_count=3)
    sources = [row(1), row(2), row(3)]
    key = make_recipe(sources, cfg)[0]
    assert key == make_recipe(sources, cfg)[0]
    assert key != make_recipe(list(reversed(sources)), cfg)[0]
    assert key != make_recipe(sources + [row(4)], cfg)[0]
    assert key != make_recipe(sources, replace(cfg, sample_count=4))[0]
    # Multiple tags in one source image must remain distinct.
    assert key != make_recipe([row(1, tag_index=1), *sources[1:]], cfg)[0]


@pytest.mark.parametrize("change", [
    {"normalized_png": b"changed"}, {"skeleton_png": b"changed"},
    {"processing_version": "b" * 64}, {"color_rgb": [30, 20, 10]},
])
def test_cache_invalidates_content_and_versions(change):
    sources = [row(1), row(2), row(3)]
    cfg = AverageTagWeightedGraphConfig(sample_count=3)
    changed = [replace(sources[0], **change), *sources[1:]]
    assert make_recipe(sources, cfg)[0] != make_recipe(changed, cfg)[0]
    assert make_recipe(sources, cfg)[0] != make_recipe(sources, replace(cfg, seam_gap_px=25))[0]


def test_cache_ignores_distances_and_derived_weights_for_same_ordered_sources():
    cfg = AverageTagWeightedGraphConfig(sample_count=3)
    sources = [row(1), row(2), row(3)]
    changed = [replace(sources[0], distance_km=2.), *sources[1:]]
    key, payload, summary = make_recipe(sources, cfg)
    changed_key, changed_payload, changed_summary = make_recipe(changed, cfg)
    assert key == changed_key
    assert payload["weights"] != changed_payload["weights"]
    assert summary["max_distance_km"] != changed_summary["max_distance_km"]


def test_public_summary_and_snapshot_have_no_filenames_or_gps():
    _, payload, public = make_recipe([row(1), row(2), row(3)], AverageTagWeightedGraphConfig())
    assert set(public) == {"tag_count", "photo_count", "location_count", "max_distance_km"}
    assert "SECRET" not in str(payload) + str(public)
    assert "latitude" not in str(payload) + str(public)
    assert "normalized" in payload["sources"][0]  # This payload is only sent with a result token.


@pytest.fixture
def client(tmp_path):
    pool = Mock()
    pool.connection.return_value.__enter__ = Mock(return_value=Mock())
    pool.connection.return_value.__exit__ = Mock(return_value=False)
    settings = WebSettings("postgresql://unused/test", config_path=ROOT / "flockform/config.yaml",
                           frontend_dir=tmp_path)
    with patch("flockform.web.api.GenerationRepository") as factory:
        repo = factory.return_value
        repo.admit.return_value = True
        repo.find.return_value = None
        with TestClient(create_app(settings, pool=pool)) as http:
            yield http, repo


@pytest.mark.parametrize("body", [
    {"latitude": 91, "longitude": 0}, {"latitude": 0, "longitude": 181},
    {"latitude": True, "longitude": 0},
    {"latitude": 0, "longitude": 0, "sample_count": 2},
    {"latitude": 0, "longitude": 0, "sample_count": 101},
    {"latitude": 0, "longitude": 0, "sample_count": True},
    {"latitude": 0, "longitude": 0, "photo_ids": [1, 2, 3]},
    {"latitude": 0, "longitude": 0, "path": "data/images/secret.jpg"},
])
def test_rejects_invalid_and_source_selection_requests(client, body):
    http, repo = client
    assert http.post("/api/generations", json=body).status_code == 422
    repo.find.assert_not_called()


def test_needs_compute_without_snapshot_has_no_masks_or_token(client):
    http, repo = client
    with (patch.object(WebSources, "nearby", return_value=[row(1), row(2), row(3)]),
          patch("flockform.web.api.recipe_snapshot") as build_snapshot):
        result = http.post("/api/generations", json={"latitude": 52, "longitude": 13, "sample_count": 3})
    build_snapshot.assert_not_called()
    assert result.status_code == 200
    body = result.json()
    assert body["status"] == "needs_compute" and body["cache_hit"] is False
    assert body["summary"]["tag_count"] == 3
    assert not {"key", "snapshot", "result_token"} & set(body)
    assert not any(secret in result.text for secret in ("SECRET", "private-mask", "normalized", "processing_version"))
    assert len(repo.find.call_args.args[0]) == 64
    assert result.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in result.headers["content-security-policy"]


def test_needs_compute_with_snapshot_has_token_and_no_secrets(client):
    http, repo = client
    with patch.object(WebSources, "nearby", return_value=png_rows(3)):
        result = http.post("/api/generations", json={"latitude": 52.123456, "longitude": 13.654321,
                                                       "sample_count": 3, "include_snapshot": True})
    body = result.json()
    claims = tokens.verify_claims("local-development-only", body["result_token"], body["key"])
    assert set(claims["x"]["expect"]) == {"u", "c"} and claims["x"]["center"] == [52.123, 13.654]
    assert result.status_code == 200 and body["status"] == "needs_compute"
    assert len(body["key"]) == 64 and body["snapshot"]["sources"] and body["result_token"]
    assert tokens.verify("local-development-only", body["result_token"], body["key"]) == body["summary"]
    assert "SECRET" not in result.text and "latitude" not in str(body["snapshot"])


def test_include_snapshot_must_be_boolean(client):
    http, _ = client
    body = {"latitude": 0, "longitude": 0, "include_snapshot": "yes"}
    assert http.post("/api/generations", json=body).status_code == 422


def test_cached_generation_returns_200(client):
    http, repo = client
    repo.find.return_value = GenerationRepository.public((uuid4(), "succeeded", {"tag_count": 3}))
    with (patch.object(WebSources, "nearby", return_value=[row(1), row(2), row(3)]),
          patch("flockform.web.api.recipe_snapshot") as build_snapshot):
        response = http.post("/api/generations", json={"latitude": 52, "longitude": 13, "sample_count": 3,
                                                         "include_snapshot": True})
    build_snapshot.assert_not_called()
    body = response.json()
    assert response.status_code == 200 and body["cache_hit"] is True and body["status"] == "succeeded"
    assert body["image_url"].endswith("/image")
    assert "snapshot" not in body and "result_token" not in body


@pytest.mark.parametrize("latitude,longitude", [(52, 13), (0, 0), (-33.9, 151.2), (80, 20)])
def test_selection_grid_is_stable_and_about_ten_metres(latitude, longitude):
    import math
    centre = snap_selection_point(latitude, longitude)
    lat, lon = centre
    # Two metres from the centre stays in the same cell; twelve metres does not.
    assert snap_selection_point(lat + 2 / 111195, lon) == centre
    assert snap_selection_point(lat, lon + 2 / (111195 * math.cos(math.radians(lat)))) == centre
    assert snap_selection_point(lat + 12 / 111195, lon) != centre
    assert snap_selection_point(*centre) == centre


def test_selection_grid_handles_poles_and_antimeridian():
    for latitude in (-90, 90):
        lat, lon = snap_selection_point(latitude, 180)
        assert -90 <= lat <= 90 and -180 <= lon <= 180
    assert snap_selection_point(52, 180) == snap_selection_point(52, -180)


def test_assessment_and_generation_use_same_snapped_point(client):
    http, repo = client
    lat, lon = snap_selection_point(52, 13)
    with patch.object(WebSources, "nearby", return_value=[row(1), row(2), row(3)]) as nearby:
        for endpoint, latitude in (("/api/locations/assess", lat), ("/api/generations", lat + 2 / 111195)):
            response = http.post(endpoint, json={"latitude": latitude, "longitude": lon, "sample_count": 3})
            assert response.status_code == 200
        assert nearby.call_args_list[0] == nearby.call_args_list[1]
        assert nearby.call_args.args[:2] == (lat, lon)


def test_nearby_pin_reuses_result_and_retains_original_generation_summary(client):
    http, repo = client
    stored = {}
    keys = []

    def find(key):
        keys.append(key)
        return stored.get(key)

    repo.find.side_effect = find
    rows = [row(1), row(2), row(3)]
    nearby_rows = [replace(rows[0], distance_km=1.001), *rows[1:]]
    with patch.object(WebSources, "nearby", side_effect=[rows, nearby_rows]):
        first = http.post("/api/generations", json={"latitude": 52., "longitude": 13., "sample_count": 3})
        assert first.json()["status"] == "needs_compute"
        stored[keys[0]] = GenerationRepository.public((uuid4(), "succeeded", first.json()["summary"]))
        second = http.post("/api/generations", json={"latitude": 52.000001, "longitude": 13., "sample_count": 3})
    assert second.status_code == 200 and second.json()["cache_hit"] is True
    assert first.json()["summary"] == second.json()["summary"]
    assert keys[0] == keys[1]


def test_insufficient_local_data_is_not_silently_expanded(client):
    http, repo = client
    with patch.object(WebSources, "nearby", return_value=[row(1)]):
        response = http.post("/api/generations", json={"latitude": 52, "longitude": 13})
    assert response.status_code == 409
    assert response.json()["detail"]["available_count"] == 1
    repo.find.assert_not_called()


def test_rate_limits(client):
    http, repo = client
    repo.admit.return_value = False
    assert http.get(f"/api/generations/{uuid4()}").status_code == 429
    assert http.put(f"/api/results/{'a' * 64}", content=b"x",
                    headers={"X-Result-Token": "t"}).status_code == 429


def test_body_limit_checks_actual_bytes(client):
    http, _ = client
    result = http.post("/api/generations", content=b"x" * 8193, headers={"Content-Length": "1"})
    assert result.status_code == 413


@pytest.mark.parametrize("path", ["/data/images/secret.jpg", "/runs/secret.png", "/api/photos/1",
                                   "/api/originals/1", "/api/ingestion", "/src/config.yaml"])
def test_source_assets_and_ingestion_are_not_http_resources(client, path):
    http, _ = client
    assert http.get(path).status_code == 404


def test_generated_png_only_and_etag(client):
    http, repo = client
    repo.image.return_value = b"generated-png-only"
    path = f"/api/generations/{uuid4()}/image"
    response = http.get(path)
    assert response.content == b"generated-png-only"
    assert response.headers["content-type"] == "image/png"
    assert http.get(path, headers={"If-None-Match": response.headers["etag"]}).status_code == 304


def test_health_alias_for_local_run_configuration(client):
    http, _ = client
    assert http.get("/health").json() == http.get("/api/health").json() == {"status": "ok"}
    assert http.get("/health").headers["cache-control"] == "no-store"


def test_built_map_worker_is_published_with_javascript_mime():
    import re
    frontend = ROOT / "web/dist"
    if not (frontend / "index.html").is_file():
        pytest.skip("Build the frontend with npm run build first")
    workers = list((frontend / "assets").glob("maplibre-gl-worker-*.js"))
    assert workers, "MapLibre's worker must be emitted by Vite, not assumed to exist next to the app bundle"
    pool = Mock()
    settings = WebSettings("postgresql://unused/test", config_path=ROOT / "flockform/config.yaml",
                           frontend_dir=frontend)
    with TestClient(create_app(settings, pool=pool)) as http:
        html = http.get("/").text
        bundle_url = re.search(r'src="([^"]+\.js)"', html).group(1)
        bundle = http.get(bundle_url).text
        for worker in workers:
            assert worker.name in bundle
            response = http.get(f"/assets/{worker.name}")
            assert response.status_code == 200
            assert response.headers["content-type"].split(";")[0] in {"text/javascript", "application/javascript"}
            assert "worker-src 'self'" in response.headers["content-security-policy"]
            assert "./maplibre-gl-shared.mjs" not in response.text


def test_coverage_does_not_return_points_or_ids():
    conn = Mock()
    conn.transaction.return_value.__enter__ = Mock()
    conn.transaction.return_value.__exit__ = Mock(return_value=False)
    conn.execute.return_value.fetchall.return_value = [(9670, 7125, 50, 20)]
    result = WebSources(conn).coverage(13, 52, 14, 53, 14)
    feature = result["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"tag_count": 50, "photo_count": 20}
    assert "photo_id" not in str(result)


@pytest.mark.parametrize("latitude", [-75., -30., 0., 52.52, 80.])
def test_coverage_cells_are_square_in_map_projection(latitude):
    longitude = 13.4
    step, left, _, bottom, _ = coverage_grid(longitude, latitude, longitude + .1, latitude + .1, 14)
    conn = Mock()
    conn.transaction.return_value.__enter__ = Mock()
    conn.transaction.return_value.__exit__ = Mock(return_value=False)
    conn.execute.return_value.fetchall.return_value = [(left, bottom, 50, 20)]
    result = WebSources(conn).coverage(longitude, latitude, longitude + .1, latitude + .1, 14)
    ring = result["features"][0]["geometry"]["coordinates"][0]
    projected = [project(lon, lat) for lon, lat in ring]
    width = projected[1][0] - projected[0][0]
    height = projected[2][1] - projected[1][1]
    assert width == pytest.approx(step, abs=1e-6)
    assert height == pytest.approx(step, abs=1e-6)
    assert width == pytest.approx(height, abs=1e-6)
    assert ring[0] == ring[-1]


def test_coverage_grid_handles_dateline_poles_and_large_views():
    step, left, right, bottom, top = coverage_grid(179, -90, -179, 90, 14)
    assert left > right
    count = round(2 * MERCATOR_HALF_WORLD / step)
    assert 0 <= bottom <= top < count
    assert project(0, 90)[1] == pytest.approx(MERCATOR_HALF_WORLD)
    assert project(0, -90)[1] == pytest.approx(-MERCATOR_HALF_WORLD)
    assert MERCATOR_MAX_LATITUDE < 90
    step, left, right, bottom, top = coverage_grid(-180, -90, 180, 90, 22)
    assert (right - left + 1) * (top - bottom + 1) <= 5000


def test_local_coverage_grid_does_not_change_at_zoom_thresholds():
    bounds = (13.35, 52.49, 13.5, 52.56)
    grid = coverage_grid(*bounds, 10)
    assert all(coverage_grid(*bounds, zoom) == grid for zoom in range(8, 19))
    # Zooming into a smaller viewport retains the same globally anchored cell size.
    assert coverage_grid(13.4, 52.52, 13.43, 52.54, 16)[0] == grid[0]


def test_coverage_reports_overview_aggregation():
    conn = Mock()
    conn.transaction.return_value.__enter__ = Mock()
    conn.transaction.return_value.__exit__ = Mock(return_value=False)
    conn.execute.return_value.fetchall.return_value = []
    source = WebSources(conn)
    local = source.coverage(13.35, 52.49, 13.5, 52.56, 10)
    overview = source.coverage(-180, -90, 180, 90, 1)
    assert local["grid"]["aggregated"] is False
    assert overview["grid"]["aggregated"] is True
    assert overview["grid"]["cell_size_projected_m"] > local["grid"]["cell_size_projected_m"]


def test_private_selection_never_reads_originals_or_filenames():
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [
        (1, 52., 13., .5, 0, b"mask", b"skeleton", 8., [10, 20, 30], "a" * 64)]
    rows = WebSources(conn)._fetch_masks([(1, 0, .5)])
    assert rows[0].filename == ""
    query = conn.execute.call_args.args[0]
    assert "original" not in query and "source_path" not in query
    assert "ORDER BY s.position" in query


SECRET = "local-development-only"
KEY = "a" * 64


def png_bytes(size=(512, 512), blank=False, fmt="PNG"):
    from io import BytesIO
    from PIL import Image, ImageDraw
    image = Image.new("RGB", size, "white")
    if not blank:
        ImageDraw.Draw(image).line((60, 100, 420, 400), fill=(10, 10, 10), width=12)
    out = BytesIO()
    image.save(out, fmt)
    return out.getvalue()


def test_tokens_round_trip_and_expiry():
    token = tokens.issue(SECRET, KEY, {"tag_count": 3}, 60, now=1000)
    assert tokens.verify(SECRET, token, KEY, now=1030) == {"tag_count": 3}
    assert tokens.verify(SECRET, token, KEY, now=1061) is None
    assert tokens.verify(SECRET, token, "b" * 64, now=1030) is None
    assert tokens.verify("other-secret", token, KEY, now=1030) is None
    assert tokens.verify(SECRET, "garbage", KEY) is None
    assert tokens.verify(SECRET, token[:-2] + "00", KEY, now=1030) is None


def test_normalize_result_png_reencodes_and_rejects_bad_images():
    original = png_bytes()
    normalized = normalize_result_png(original + b"trailing-smuggled-bytes", 10 ** 6)
    assert normalized.startswith(b"\x89PNG") and b"trailing-smuggled-bytes" not in normalized
    for bad, limit in [(png_bytes(blank=True), 10 ** 6), (original, 100), (b"", 100),
                       (png_bytes((256, 256)), 10 ** 6), (png_bytes(fmt="JPEG"), 10 ** 6), (b"not a png", 10 ** 6)]:
        with pytest.raises(InvalidResult):
            normalize_result_png(bad, limit)


def upload(client, key=KEY, body=None, token=None):
    http, repo = client
    token = token if token is not None else tokens.issue(SECRET, key, {"tag_count": 3}, 1800)
    return http.put(f"/api/results/{key}", content=png_bytes() if body is None else body,
                    headers={"X-Result-Token": token})


def test_put_result_stores_valid_png_and_returns_201(client):
    http, repo = client
    repo.store.return_value = (GenerationRepository.public((uuid4(), "succeeded", {"tag_count": 3})), True)
    response = upload(client)
    assert response.status_code == 201 and response.json()["status"] == "succeeded"
    key, stored_png, summary, center = repo.store.call_args.args
    assert key == KEY and stored_png.startswith(b"\x89PNG") and summary == {"tag_count": 3} and center is None


def test_put_result_existing_returns_200(client):
    http, repo = client
    repo.store.return_value = (GenerationRepository.public((uuid4(), "succeeded", {})), False)
    response = upload(client)
    assert response.status_code == 200 and response.json()["cache_hit"] is True


@pytest.mark.parametrize("make_token", [
    lambda: "bad.token",
    lambda: tokens.issue(SECRET, "b" * 64, {}, 1800),
    lambda: tokens.issue(SECRET, KEY, {}, 1800, now=0),
    lambda: "",
])
def test_put_result_rejects_wrong_expired_or_other_key_token(client, make_token):
    http, repo = client
    assert upload(client, token=make_token() or "x").status_code == 403
    repo.store.assert_not_called()


@pytest.mark.parametrize("body", [b"not a png", b"", png_bytes((256, 256)), png_bytes(blank=True)])
def test_put_result_rejects_invalid_images(client, body):
    http, repo = client
    assert upload(client, body=body).status_code == 422
    repo.store.assert_not_called()


def test_put_result_rejects_bad_key_and_oversize_body(client):
    http, repo = client
    assert http.put("/api/results/not-a-key", content=b"x", headers={"X-Result-Token": "t"}).status_code == 422
    assert upload(client, body=b"x" * 262145).status_code == 413
    repo.store.assert_not_called()


def test_code_bundle_is_deterministic_and_complete():
    import zipfile
    from io import BytesIO
    data, digest = build_code_bundle()
    assert (data, digest) == build_code_bundle()
    names = set(zipfile.ZipFile(BytesIO(data)).namelist())
    assert "flockform/__init__.py" in names
    assert {f"flockform/{m}.py" for m in SYNTHESIS_MODULES} <= names


def test_code_bundle_is_served_only_for_current_digest(client):
    http, _ = client
    url = http.get("/api/config").json()["synthesis_code_url"]
    response = http.get(url)
    assert response.status_code == 200 and response.content == build_code_bundle()[0]
    assert "immutable" in response.headers["cache-control"]
    assert http.get("/api/synthesis/code-0000000000000000.zip").status_code == 404


def test_browser_render_png_produces_512_png():
    from io import BytesIO
    import cv2
    import numpy as np
    from PIL import Image
    from flockform.browser_synthesis import render_png
    image = np.zeros((512, 512), dtype=np.uint8)
    cv2.line(image, (60, 100), (420, 400), 255, 8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    rows = [replace(row(i), normalized_png=encoded.tobytes(), skeleton_png=encoded.tobytes()) for i in range(3)]
    _, payload, _ = make_recipe(rows, AverageTagWeightedGraphConfig(sample_count=3))
    stages = []
    png = render_png(payload, lambda stage, fraction=0.0: stages.append(stage))
    assert Image.open(BytesIO(png)).size == (512, 512)
    assert "graphs" in stages


# --- cache lifetime setting ---------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("7", 7.0), ("0.5", 0.5), (" 30 ", 30.0), ("never", None), ("NONE", None),
    ("off", None), ("forever", None), ("0", None),
])
def test_parse_cache_days(text, expected):
    assert WebSettings.parse_cache_days(text) == expected


def test_parse_cache_days_rejects_text():
    with pytest.raises(ValueError, match="WEB_CACHE_DAYS"):
        WebSettings.parse_cache_days("soon")


@pytest.mark.parametrize("days", [0, -1, float("inf"), float("nan")])
def test_settings_reject_non_positive_or_non_finite_cache_days(days):
    with pytest.raises(ValueError, match="WEB_CACHE_DAYS"):
        WebSettings("postgresql://unused/test", cache_days=days)


@pytest.mark.parametrize("value, expected", [("0.5", 0.5), ("never", None), ("", 7)])
def test_from_environment_honours_web_cache_days(monkeypatch, value, expected):
    # The project .env must not be read: it could hold real secrets and override the test values.
    monkeypatch.setattr("flockform.environment.load_project_environment", lambda *a, **k: False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost/test")
    monkeypatch.setenv("WEB_CACHE_DAYS", value)
    assert WebSettings.from_environment().cache_days == expected


def test_config_reports_null_cache_days_when_results_never_expire(tmp_path):
    pool = Mock()
    settings = WebSettings("postgresql://unused/test", config_path=ROOT / "flockform/config.yaml",
                           frontend_dir=tmp_path, cache_days=None)
    with patch("flockform.web.api.GenerationRepository"):
        with TestClient(create_app(settings, pool=pool)) as http:
            assert http.get("/api/config").json()["cache_days"] is None


# --- signed token extras ------------------------------------------------------------------------

def test_token_extra_claims_round_trip_and_tamper_is_rejected():
    extra = {"expect": {"u": "AA==", "c": [1, 2, 3]}, "center": [52.5, 13.4]}
    token = tokens.issue(SECRET, KEY, {"tag_count": 3}, 60, now=1000, extra=extra)
    claims = tokens.verify_claims(SECRET, token, KEY, now=1030)
    assert claims["s"] == {"tag_count": 3} and claims["x"] == extra
    assert tokens.verify(SECRET, token, KEY, now=1030) == {"tag_count": 3}
    assert tokens.verify_claims(SECRET, token, "b" * 64, now=1030) is None
    assert tokens.verify_claims(SECRET, token, KEY, now=1061) is None
    signature = token.split(".")[1]
    other = tokens.issue(SECRET, KEY, {"tag_count": 3}, 60, now=1000, extra={"center": [0, 0]}).split(".")[0]
    assert tokens.verify_claims(SECRET, f"{other}.{signature}", KEY, now=1030) is None
    assert tokens.verify_claims(SECRET, token[:-2] + "00", KEY, now=1030) is None
    plain = tokens.issue(SECRET, KEY, {}, 60, now=1000)
    assert tokens.verify_claims(SECRET, plain, KEY, now=1000)["x"] == {}


# --- plausibility check -------------------------------------------------------------------------



def test_expectation_from_snapshot_is_compact_and_signable():
    expected = expectation_from_snapshot(synthetic_snapshot())
    assert set(expected) == {"u", "c"} and isinstance(expected["u"], str)
    assert len(expected["c"]) == 3 and all(isinstance(v, int) for v in expected["c"])
    assert expected["c"] == [10, 20, 30]


def rgb_array(draw):
    import numpy as np
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (512, 512), "white")
    draw(image, ImageDraw.Draw(image))
    return np.asarray(image)


def forged_png():
    import numpy as np
    from io import BytesIO
    from PIL import Image
    out = BytesIO()
    # A horizontal gradient: lossless-compressible (fits the upload limit) but not a synthesized mark.
    Image.fromarray(np.tile(np.linspace(0, 255, 512).astype(np.uint8)[None, :, None], (512, 1, 3))).save(out, "PNG")
    return out.getvalue()


def test_check_plausible_accepts_genuine_render():
    from io import BytesIO
    import numpy as np
    from PIL import Image
    from flockform.browser_synthesis import render_png
    snapshot = synthetic_snapshot()
    png = render_png(snapshot, lambda stage, fraction=0.0: None)
    check_plausible(np.asarray(Image.open(BytesIO(png)).convert("RGB")), expectation_from_snapshot(snapshot))


def test_check_plausible_rejects_forgeries():
    import numpy as np
    from PIL import ImageFont
    expected = expectation_from_snapshot(synthetic_snapshot())
    gradient = np.tile(np.linspace(0, 255, 512).astype(np.uint8)[None, :, None], (512, 1, 3))
    cases = {
        "noise": np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8),
        "gradient": gradient,
        "block in expected colour": rgb_array(lambda i, d: d.rectangle((100, 100, 399, 399), fill=(10, 20, 30))),
        "block in other colour": rgb_array(lambda i, d: d.rectangle((100, 100, 399, 399), fill=(230, 40, 40))),
    }
    try:
        font = ImageFont.truetype("arialbd.ttf", 150)
        cases["bold text"] = rgb_array(lambda i, d: d.text((30, 150), "HELLO", fill=(10, 20, 30), font=font))
    except OSError:
        font = None
    for name, rgb in cases.items():
        with pytest.raises(InvalidResult):
            check_plausible(rgb, expected)
    if font is None:
        pytest.skip("arialbd.ttf is not available; bold-text case not checked (the others passed)")


def test_normalize_result_png_expectation_is_optional_and_enforced():
    expected = expectation_from_snapshot(synthetic_snapshot())
    assert normalize_result_png(png_bytes(), 10 ** 6).startswith(b"\x89PNG")   # expected=None: unchanged
    with pytest.raises(InvalidResult):
        normalize_result_png(forged_png(), 10 ** 6, expected)


# --- upload with token claims -------------------------------------------------------------------

def test_put_result_with_expectation_rejects_forged_image(client):
    http, repo = client
    token = tokens.issue(SECRET, KEY, {"tag_count": 3}, 1800,
                         extra={"expect": expectation_from_snapshot(synthetic_snapshot())})
    assert upload(client, body=forged_png(), token=token).status_code == 422
    repo.store.assert_not_called()


def test_put_result_without_expectation_accepts_and_passes_center_to_store(client):
    http, repo = client
    repo.store.return_value = (GenerationRepository.public((uuid4(), "succeeded", {"tag_count": 3})), True)
    token = tokens.issue(SECRET, KEY, {"tag_count": 3}, 1800, extra={"center": [52.5, 13.4]})
    assert upload(client, token=token).status_code == 201
    assert repo.store.call_args.args[3] == [52.5, 13.4]
    repo.store.reset_mock()
    assert upload(client).status_code == 201   # token without extras
    assert repo.store.call_args.args[3] is None


# --- nearest cached result ----------------------------------------------------------------------

def test_nearest_cached_returns_repository_result(client):
    http, repo = client
    found = {"id": str(uuid4()), "status": "succeeded", "summary": {"tag_count": 3}, "image_url": "/x",
             "center": {"latitude": 52.5, "longitude": 13.4}, "distance_km": 1.23}
    repo.nearest.return_value = found
    response = http.get("/api/cached/nearest", params={"latitude": 52.4, "longitude": 13.3})
    assert response.status_code == 200 and response.json() == found
    repo.nearest.assert_called_once_with(52.4, 13.3)


def test_nearest_cached_404_when_empty(client):
    http, repo = client
    repo.nearest.return_value = None
    assert http.get("/api/cached/nearest", params={"latitude": 1, "longitude": 2}).status_code == 404


@pytest.mark.parametrize("params", [{"latitude": 91, "longitude": 0}, {"latitude": 0, "longitude": 181},
                                    {"latitude": 0}, {"latitude": "x", "longitude": 0}])
def test_nearest_cached_rejects_bad_coordinates(client, params):
    http, repo = client
    assert http.get("/api/cached/nearest", params=params).status_code == 422
    repo.nearest.assert_not_called()
