"""Explicit, verified conversion of the legacy image/version blob schema."""

from __future__ import annotations

import argparse
from hashlib import sha256
import logging
import os
from pathlib import Path

import cv2
import numpy as np
from .environment import load_project_environment

from .database import ExtractionStore, StoredMask
from .weighted_graph_inputs import graph_from_mask

logger = logging.getLogger(__name__)


def legacy_mask(row: tuple) -> StoredMask:
    index, box, clean, normalized, skeleton, width, color, hex_color = row
    normalized, skeleton = bytes(normalized), bytes(skeleton)
    mask = cv2.imdecode(np.frombuffer(normalized, np.uint8), cv2.IMREAD_GRAYSCALE)
    skel = cv2.imdecode(np.frombuffer(skeleton, np.uint8), cv2.IMREAD_GRAYSCALE)
    cleaned = cv2.imdecode(np.frombuffer(bytes(clean), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or skel is None or cleaned is None:
        raise ValueError(f"Legacy tag {index} contains an invalid mask; migration stopped")
    usable = graph_from_mask(mask, 0, "migration", skel) is not None
    return StoredMask(index, box, bytes(clean), normalized, skeleton, width, color,
                      hex_color.strip() if hex_color else None, usable)


def migrate_legacy(store: ExtractionStore, *, drop_legacy: bool = False) -> int:
    """All-or-nothing copy/verification. Stop old workers before calling.

    Old tables are read-locked until verification completes. Any failure rolls
    back the conversion, and originals in the old tables are never modified.
    """
    conn = store.conn
    if conn.execute("SELECT to_regclass('processed_images')").fetchone()[0] is None:
        logger.info("No legacy tables found; new schema is ready")
        return 0
    with conn.transaction():
        conn.execute("SET LOCAL lock_timeout = '5s'")
        conn.execute("LOCK TABLE processed_images, finished_masks IN SHARE MODE")
        # Only hashes are enumerated; image blobs are read one at a time.
        hashes = conn.execute("SELECT DISTINCT content_sha256 FROM processed_images ORDER BY content_sha256").fetchall()
        for (digest,) in hashes:
            digest = digest.strip()
            versions = conn.execute("""
                SELECT id, processing_version, original_filename, summary, created_at, updated_at
                FROM processed_images WHERE content_sha256 = %s ORDER BY updated_at DESC, id DESC
            """, (digest,)).fetchall()
            latest = versions[0]
            original = None
            for old in versions:
                data = bytes(conn.execute("SELECT original_image FROM processed_images WHERE id = %s", (old[0],)).fetchone()[0])
                if sha256(data).hexdigest() != digest:
                    raise ValueError(f"Legacy original checksum mismatch for row {old[0]}; nothing will be removed")
                if original is None:
                    original = data
            rows = conn.execute("""
                SELECT tag_index, box_xyxy, cleaned_png, normalized_png, skeleton_png,
                       average_stroke_width_px, dominant_color_rgb, dominant_color_hex
                FROM finished_masks WHERE image_id = %s ORDER BY tag_index
            """, (latest[0],)).fetchall()
            masks = [legacy_mask(row) for row in rows]
            existing = conn.execute("""
                SELECT e.processing_version FROM current_extractions e JOIN graffiti_photos p ON p.id = e.photo_id
                WHERE p.content_sha256 = %s
            """, (digest,)).fetchone()
            if existing is not None:
                restored = store.load(digest, latest[1].strip())
                if restored is None or restored[0] != latest[3] or restored[1] != masks:
                    raise RuntimeError(f"Existing extraction differs for {digest}; refusing to overwrite it")
            else:
                store.save(digest, latest[1].strip(), Path(latest[2]), original, latest[3], masks,
                           config={"legacy_processing_version": latest[1].strip(), "configuration_unknown": True})
            photo_id = store.photo_id(digest)
            for old in versions:
                store.record_source(photo_id, Path(old[2]))
            # Preserve searchable metadata exactly, including coordinates entered separately from EXIF.
            conn.execute("""
                UPDATE graffiti_photos p SET
                    width = old.width, height = old.height, latitude = old.latitude, longitude = old.longitude,
                    altitude_m = old.altitude_m, captured_at_local = old.captured_at_local,
                    capture_utc_offset = old.capture_utc_offset, camera_make = old.camera_make,
                    camera_model = old.camera_model, orientation = old.orientation,
                    location = CASE WHEN old.latitude BETWEEN -90 AND 90 AND old.longitude BETWEEN -180 AND 180
                               THEN ST_SetSRID(ST_MakePoint(old.longitude, old.latitude), 4326)::geography END,
                    created_at = %s
                FROM processed_images old WHERE old.id = %s AND p.id = %s
            """, (min(old[4] for old in versions), latest[0], photo_id))
            conn.execute("UPDATE current_extractions SET updated_at = %s WHERE photo_id = %s", (latest[5], photo_id))
            if store.get_original(photo_id) != original:
                raise ValueError(f"Original verification failed for {digest}")
            restored = store.load(digest, latest[1].strip())
            if restored is None or restored[0] != latest[3] or restored[1] != masks:
                raise ValueError(f"Extraction verification failed for {digest}")
            logger.info("Verified photo %s (%d tags; %d old versions)", digest, len(masks), len(versions))
        if conn.execute("SELECT count(*) FROM current_extractions").fetchone()[0] != len(hashes):
            raise ValueError("Extraction count verification failed")
        if drop_legacy:
            # No CASCADE: unexpected external dependencies must stop deletion.
            conn.execute("DROP TABLE finished_masks")
            conn.execute("DROP TABLE processed_images")
        logger.info("Verified %d originals and retained their latest extraction", len(hashes))
    return len(hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop-legacy", action="store_true", help="Remove old tables only after successful verification")
    parser.add_argument("--confirm-backup", action="store_true", help="Confirm a database backup exists")
    args = parser.parse_args()
    if args.drop_legacy and not args.confirm_backup:
        parser.error("--drop-legacy requires --confirm-backup; stop all ingestion workers first")
    load_project_environment()
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        parser.error("DATABASE_URL is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    store = ExtractionStore(dsn, allow_legacy=True)
    try:
        migrate_legacy(store, drop_legacy=args.drop_legacy)
    finally:
        store.close()


if __name__ == "__main__":
    main()
