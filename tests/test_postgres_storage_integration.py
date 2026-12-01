"""Opt-in SQL checks against PostgreSQL with PostGIS installed.

Set GRAFFITI_TEST_DATABASE_URL to a disposable test database. Each test uses
its own randomly named schema; no application tables are touched.
"""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image
import psycopg
from psycopg import sql
import pytest

from flockform.asset_storage import PostgresOriginalStorage
from flockform.database import ExtractionStore, StoredMask
from flockform.migrate_storage import migrate_legacy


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


def create_legacy(store, *, corrupt=False):
    store.conn.execute("""
        CREATE TABLE processed_images (
            id bigint PRIMARY KEY, content_sha256 char(64), processing_version char(64),
            original_filename text, original_image bytea, summary jsonb,
            created_at timestamptz DEFAULT now(), updated_at timestamptz DEFAULT now(),
            width integer, height integer, latitude double precision, longitude double precision,
            altitude_m double precision, captured_at_local timestamp, capture_utc_offset varchar(6),
            camera_make text, camera_model text, orientation integer
        );
        CREATE TABLE finished_masks (
            image_id bigint REFERENCES processed_images(id), tag_index integer,
            box_xyxy jsonb, cleaned_png bytea, normalized_png bytea, skeleton_png bytea,
            average_stroke_width_px double precision, dominant_color_rgb jsonb, dominant_color_hex char(7)
        );
    """)
    data = original()
    digest = sha256(data).hexdigest()
    for i in (1, 2):
        store.conn.execute("""
            INSERT INTO processed_images (id, content_sha256, processing_version, original_filename, original_image,
                                          summary, width, height, latitude, longitude)
            VALUES (%s, %s, %s, %s, %s, %s, 16, 16, 52., 13.)
        """, (i, digest, str(i) * 64, f"source{i}.png", b"corrupt" if corrupt and i == 1 else data, json.dumps({"old": i})))
        m = mask(i)
        store.conn.execute("""INSERT INTO finished_masks VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                           (i, m.index, json.dumps(m.box_xyxy), m.cleaned, m.normalized, m.skeleton,
                            m.stroke_width_px, json.dumps(m.color_rgb), m.color_hex))
    return data, digest


def test_legacy_migration_verifies_originals_and_can_resume_before_drop(store):
    data, digest = create_legacy(store)
    assert migrate_legacy(store) == 1
    assert store.get_original(store.photo_id(digest)) == data
    assert store.load(digest, "1" * 64) is None
    assert store.load(digest, "2" * 64)[0] == {"old": 2}
    assert store.conn.execute("SELECT count(*) FROM photo_sources").fetchone()[0] == 2
    assert migrate_legacy(store, drop_legacy=True) == 1
    assert store.conn.execute("SELECT to_regclass('processed_images')").fetchone()[0] is None
    assert store.conn.execute("SELECT latitude, longitude FROM graffiti_photos").fetchone() == (52., 13.)


def test_corrupt_legacy_original_prevents_conversion_and_deletion(store):
    create_legacy(store, corrupt=True)
    with pytest.raises(ValueError, match="checksum mismatch"):
        migrate_legacy(store, drop_legacy=True)
    assert store.conn.execute("SELECT count(*) FROM processed_images").fetchone()[0] == 2
    assert store.conn.execute("SELECT count(*) FROM current_extractions").fetchone()[0] == 0
