"""Opt-in SQL checks against PostgreSQL with PostGIS installed.

Set GRAFFITI_TEST_DATABASE_URL to a disposable test database. Each test uses
its own randomly named schema; no application tables are touched.
"""

import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import psycopg
import pytest
from PIL import Image
from psycopg import sql

from flockform.asset_storage import PostgresOriginalStorage
from flockform.database import ExtractionStore, StoredMask


@pytest.fixture
def store():
    dsn = os.environ.get("GRAFFITI_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("GRAFFITI_TEST_DATABASE_URL is not configured")
    conn = psycopg.connect(dsn, autocommit=True, connect_timeout=5)
    schema = f"graffiti_test_{uuid4().hex}"
    conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
    result = ExtractionStore.__new__(ExtractionStore)
    result.conn = conn
    result.originals = PostgresOriginalStorage(conn)
    result.original_backends = {"postgres": result.originals}
    try:
        result._ensure_schema()
        yield result
    finally:
        conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        conn.close()


def original(value=0):
    output = BytesIO()
    Image.fromarray(np.full((16, 16, 3), value, np.uint8)).save(output, format="PNG")
    return output.getvalue()


def mask(index=0):
    image = np.zeros((512, 512), np.uint8)
    cv2.line(image, (50, 250), (460, 250), 255, thickness=9)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    data = encoded.tobytes()
    return StoredMask(index, [0., 0., 16., 16.], data, data, data, 9., [10, 20, 30], "#0A141E", True)


def save(store, data, version, masks):
    digest = sha256(data).hexdigest()
    store.save(digest, version * 64, Path(f"{version}.png"), data, {"version": version}, masks, config={"model": "pinned"})
    return store.photo_id(digest)


def test_originals_are_deduplicated_and_latest_results_replace_old(store):
    data = original()
    photo_id = save(store, data, "a", [mask(0)])
    save(store, data, "b", [mask(2), mask(3)])
    assert store.conn.execute("SELECT count(*) FROM original_assets").fetchone()[0] == 1
    assert store.conn.execute("SELECT count(*) FROM graffiti_photos").fetchone()[0] == 1
    assert store.conn.execute("SELECT count(*) FROM current_extractions").fetchone()[0] == 1
    assert store.get_original(photo_id) == data
    assert store.load(sha256(data).hexdigest(), "a" * 64) is None
    assert [m.index for m in store.load(sha256(data).hexdigest(), "b" * 64)[1]] == [2, 3]
    # Normal photos without GPS must still be usable in batch synthesis.
    rows = store.masks_for_photos([photo_id], 50, 17)
    assert len(rows) == 2 and rows[0].latitude is None


def test_failed_replacement_keeps_previous_extraction(store):
    data = original()
    save(store, data, "a", [mask(0)])
    with pytest.raises(psycopg.errors.UniqueViolation):
        save(store, data, "b", [mask(1), mask(1)])
    assert store.load(sha256(data).hexdigest(), "b" * 64) is None
    assert [m.index for m in store.load(sha256(data).hexdigest(), "a" * 64)[1]] == [0]


def test_spatial_selection_includes_all_boundary_location_tags(store):
    nearer = save(store, original(1), "a", [mask(i) for i in range(48)])
    boundary = [save(store, original(i), "a", [mask(0), mask(1)]) for i in (2, 3)]
    farther = save(store, original(4), "a", [mask(0)])
    for photo_id, lon in [(nearer, 13.), *[(p, 13.01) for p in boundary], (farther, 14.)]:
        store.conn.execute("""
            UPDATE graffiti_photos SET latitude = 52., longitude = %s,
                location = ST_SetSRID(ST_MakePoint(%s, 52.), 4326)::geography WHERE id = %s
        """, (lon, lon, photo_id))
    rows = store.nearest_masks(52., 13., 50, selection_seed=17)
    assert len(rows) == 50
    assert sum(r.image_id == nearer for r in rows) == 48
    assert sum(r.image_id in boundary for r in rows) == 2
    assert all(r.image_id != farther for r in rows)
    assert [(r.image_id, r.tag_index) for r in rows] == [(r.image_id, r.tag_index) for r in store.nearest_masks(52., 13., 50, selection_seed=17)]
