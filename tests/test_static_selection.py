"""Pure-geometry helpers behind the static site: pin snapping, Mercator and the coverage grid."""
import math

import pytest

from flockform.web import static_selection as ss
from flockform.web.static_selection import (
    MERCATOR_HALF_WORLD,
    MERCATOR_MAX_LATITUDE,
    coverage_grid,
    project,
    snap_selection_point,
)


@pytest.mark.parametrize("latitude,longitude", [(52, 13), (0, 0), (-33.9, 151.2), (80, 20)])
def test_selection_grid_is_stable_and_about_ten_metres(latitude, longitude):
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


@pytest.mark.parametrize("latitude", [-75., -30., 0., 52.52, 80.])
def test_coverage_cells_are_square_in_map_projection(latitude):
    longitude = 13.4
    step, left, _, bottom, _ = coverage_grid(longitude, latitude, longitude + .1, latitude + .1, 14)
    # One photo exactly at the lower-left cell centre.
    centre_x = (left + .5) * step - MERCATOR_HALF_WORLD
    centre_y = (bottom + .5) * step - MERCATOR_HALF_WORLD
    lon, lat = ss.unproject(centre_x, centre_y)
    index = {"photos": [[1, lat, lon]], "tags": [[0, 0]]}
    result = ss.coverage_cells(index, longitude, latitude, longitude + .1, latitude + .1, 14)
    feature = result["features"][0]
    assert feature["properties"] == {"tag_count": 1, "photo_count": 1}
    ring = feature["geometry"]["coordinates"][0]
    projected = [project(x, y) for x, y in ring]
    width = projected[1][0] - projected[0][0]
    height = projected[2][1] - projected[1][1]
    assert width == pytest.approx(step, abs=1e-6)
    assert height == pytest.approx(step, abs=1e-6)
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
    index = {"photos": [], "tags": []}
    local = ss.coverage_cells(index, 13.35, 52.49, 13.5, 52.56, 10)
    overview = ss.coverage_cells(index, -180, -90, 180, 90, 1)
    assert local["grid"]["aggregated"] is False
    assert overview["grid"]["aggregated"] is True
    assert overview["grid"]["cell_size_projected_m"] > local["grid"]["cell_size_projected_m"]
