"""PostgreSQL persistence for completed image extractions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import psycopg
from psycopg import sql

from .config import PipelineConfig
from .image_metadata import extract_image_metadata
from .asset_storage import AssetReference, OriginalStorage, PostgresOriginalStorage, verify_original
from .storage_schema import SCHEMA_SQL

logger = logging.getLogger(__name__)
CONNECT_TIMEOUT_SECONDS = 5


EXTRACTION_ALGORITHM_VERSION = "extraction-v3-storage-and-graph-usability"


def extraction_config(cfg: PipelineConfig) -> dict:
    stages = {name: asdict(getattr(cfg, name)) for name in (
        "preprocessing", "proposals", "birefnet", "postprocessing_cleanup", "normalization")}
    stages["preprocessing"].pop("export_features", None)
    from .clip_gate_config import POSITIVE_TEXTS, NEGATIVE_TEXTS
    stages['clip_gate'] = {**asdict(cfg.clip_gate), 'algorithm': 'whole-crop-cosine-v1',
        'positive_texts': list(POSITIVE_TEXTS),
        'negative_texts': list(NEGATIVE_TEXTS) + list(cfg.clip_gate.additional_negative_texts)}
    for key in ("save_probability_npy", "save_probability_png", "save_per_crop_outputs", "device"):
        stages["birefnet"].pop(key, None)
    return {"algorithm_version": EXTRACTION_ALGORITHM_VERSION, "stages": stages}


def processing_version(cfg: PipelineConfig) -> str:
    return sha256(json.dumps(extraction_config(cfg), sort_keys=True).encode()).hexdigest()


def _png(mask: np.ndarray) -> bytes:
    # Binary masks can be stored as 1-bit PNGs; decoding still gives exact 0/255 pixels.
    binary = mask.ndim == 2 and mask.dtype == np.uint8 and np.all((mask == 0) | (mask == 255))
    ok, encoded = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 9,
                                           cv2.IMWRITE_PNG_BILEVEL, int(binary)])
    if not ok:
        raise ValueError("Could not encode mask")
    return encoded.tobytes()


@dataclass
class StoredMask:
    index: int
    box_xyxy: list[float]
    cleaned: bytes
    normalized: bytes
    skeleton: bytes
    stroke_width_px: float | None
    color_rgb: list[int] | None
    color_hex: str | None
    graph_usable: bool = True

    @classmethod
    def from_arrays(cls, index: int, box_xyxy: list[float], cleaned: np.ndarray,
                    normalized: np.ndarray, skeleton: np.ndarray, metrics: dict) -> StoredMask:
        from .weighted_graph_inputs import graph_from_mask
        usable = graph_from_mask(normalized, 0, "validation", skeleton) is not None
        return cls(index, box_xyxy, _png(cleaned), _png(normalized), _png(skeleton),
                    metrics["average_stroke_width_px"], metrics["dominant_color_rgb"],
                    metrics["dominant_color_hex"], usable)


@dataclass(frozen=True)
class NearbyMask:
    image_id: int
    filename: str
    latitude: float | None
    longitude: float | None
    distance_km: float
    tag_index: int
    normalized_png: bytes
    skeleton_png: bytes
    stroke_width_px: float | None
    color_rgb: list[int] | None
    processing_version: str


def location_weights(distances_km: list[float], distance_scale_km: float,
                     weight_floor: float) -> np.ndarray:
    """Positive distance weights, normalized across the selected images."""
    distances = np.asarray(distances_km, np.float64)
    if not len(distances) or not np.all(np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError("Distances must be finite and non-negative")
    if not math.isfinite(distance_scale_km) or distance_scale_km <= 0:
        raise ValueError("distance_scale_km must be positive")
    if not math.isfinite(weight_floor) or not 0 < weight_floor <= 1:
        raise ValueError("weight_floor must be in (0, 1]")
    weights = weight_floor + (1 - weight_floor) * np.exp(-distances / distance_scale_km)
    return weights / weights.sum()


class ExtractionStore:
    @classmethod
    def from_connection(cls, conn):
        """Borrow an initialized connection; caller owns transaction and lifetime."""
        from psycopg.rows import tuple_row
        class Borrowed:
            def execute(self, query, params=None):
                return conn.cursor(row_factory=tuple_row).execute(query, params)
            def transaction(self):
                return conn.transaction()
        borrowed = Borrowed()
        store = cls.__new__(cls)
        store.dsn, store.conn = None, borrowed
        store.originals = PostgresOriginalStorage(borrowed)
        store.original_backends = {"postgres": store.originals}
        return store

    def __init__(self, dsn: str, *, allow_legacy: bool = False, initialize_schema: bool | None = None):
        self.dsn = dsn
        if initialize_schema is None:
            initialize_schema = os.getenv("DATABASE_SCHEMA_MANAGED") != "1"
        try:
            self.conn = (self._connect_or_create() if initialize_schema else
                         psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS))
        except psycopg.OperationalError as exc:
            raise ConnectionError(
                "PostgreSQL connection failed (5s timeout); check DATABASE_URL host, port and credentials"
            ) from exc
        try:
            if not allow_legacy and self.conn.execute("SELECT to_regclass('processed_images')").fetchone()[0]:
                raise RuntimeError("Legacy storage detected. Back up PostgreSQL, then run python -m flockform.migrate_storage --drop-legacy --confirm-backup")
            logger.info("Connected to PostgreSQL; checking extraction tables")
            if initialize_schema:
                with self.conn.transaction():
                    self.conn.execute("SET LOCAL lock_timeout = '5s'")
                    self.conn.execute("SET LOCAL statement_timeout = '60s'")
                    self._ensure_schema()
            elif not self.conn.execute("""
                SELECT to_regclass('graffiti_tags') IS NOT NULL
                  AND to_regclass('current_extractions') IS NOT NULL
                  AND EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'postgis')
            """).fetchone()[0]:
                raise RuntimeError("Managed database schema is missing; run the deployment init service first")
            logger.info("PostgreSQL extraction tables ready")
            self.originals = PostgresOriginalStorage(self.conn)
            self.original_backends: dict[str, OriginalStorage] = {"postgres": self.originals}
        except Exception:
            self.conn.close()
            raise

    def _connect_or_create(self) -> psycopg.Connection:
        # Check existence through the maintenance DB: libpq can aggregate IPv4
        # and IPv6 "database does not exist" errors into a plain OperationalError.
        parts = urlsplit(self.dsn)
        if parts.scheme not in ("postgresql", "postgres"):
            raise ValueError("DATABASE_URL must be a PostgreSQL URL")
        name = parts.path.lstrip("/")
        if not name or "/" in name:
            raise ValueError("DATABASE_URL must specify a database name")
        maintenance = urlunsplit((parts.scheme, parts.netloc, "/postgres", parts.query, parts.fragment))
        logger.info("Connecting to PostgreSQL maintenance database (timeout=%ds)", CONNECT_TIMEOUT_SECONDS)
        try:
            admin = psycopg.connect(maintenance, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)
        except psycopg.OperationalError:
            # Some installations restrict access to postgres but allow the
            # application database. Let that connection succeed if it can.
            return psycopg.connect(self.dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)
        with admin:
            exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
            if exists is None:
                logger.info("Database %s is missing; creating it", name)
                try:
                    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
                except psycopg.errors.DuplicateDatabase:
                    pass  # Another worker created it first.
        logger.info("Connecting to extraction database (timeout=%ds)", CONNECT_TIMEOUT_SECONDS)
        return psycopg.connect(self.dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)

    def _ensure_schema(self) -> None:
        if not self.conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'postgis'").fetchone():
            try:
                logger.info("Enabling PostGIS in the application database")
                self.conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
            except psycopg.errors.InsufficientPrivilege as exc:
                raise RuntimeError("PostGIS must be enabled by a database administrator: CREATE EXTENSION IF NOT EXISTS postgis;") from exc
            except psycopg.errors.FeatureNotSupported as exc:
                raise RuntimeError("PostGIS server binaries are missing. Install the PostGIS package for this PostgreSQL version; the application will enable it automatically.") from exc
        self.conn.execute(SCHEMA_SQL)

    def has_extraction(self, digest: str, version: str) -> bool:
        return self.conn.execute("""
            SELECT 1 FROM graffiti_photos p JOIN current_extractions e ON e.photo_id = p.id
            WHERE p.content_sha256 = %s AND e.processing_version = %s
        """, (digest, version)).fetchone() is not None

    def load(self, digest: str, version: str, original: bytes | None = None) -> tuple[dict, list[StoredMask]] | None:
        # One snapshot prevents mixing a summary with masks from a concurrent replacement.
        with self.conn.transaction():
            row = self.conn.execute("""
                SELECT p.id, e.summary FROM graffiti_photos p JOIN current_extractions e ON e.photo_id = p.id
                WHERE p.content_sha256 = %s AND e.processing_version = %s FOR SHARE OF e
            """, (digest, version)).fetchone()
            if row is None:
                return None
            masks = self.conn.execute("""
                SELECT tag_index, box_xyxy, cleaned_png, normalized_png, skeleton_png,
                       average_stroke_width_px, dominant_color_rgb, dominant_color_hex, graph_usable
                FROM graffiti_tags WHERE photo_id = %s ORDER BY tag_index
            """, (row[0],)).fetchall()
        return row[1], [StoredMask(i, box, bytes(clean), bytes(normalized), bytes(skeleton),
                                  width, color, color_hex.strip() if color_hex else None, usable)
                        for i, box, clean, normalized, skeleton, width, color, color_hex, usable in masks]

    def nearest_masks(self, latitude: float, longitude: float, count: int,
                      version: str | None = None, *, selection_seed: int = 17) -> list[NearbyMask]:
        """Indexed spherical nearest tags; sample only an overflowing location group.

        KNN finds a small upper-bound radius. ST_DWithin expands the boundary to
        include *all* photos at a tied location before sampling, without blobs.
        `version` is accepted for compatibility; only one extraction exists.
        """
        if (not math.isfinite(latitude) or not -90 <= latitude <= 90 or
                not math.isfinite(longitude) or not -180 <= longitude <= 180):
            raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180]")
        if count < 3:
            raise ValueError("At least three nearby tags are required")
        with self.conn.transaction():
            self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return self._nearest_masks(latitude, longitude, count, selection_seed)

    def _nearest_masks(self, latitude: float, longitude: float, count: int, selection_seed: int) -> list[NearbyMask]:
        rows = self.conn.execute("""
            WITH query AS (SELECT ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography AS point),
            nearest AS MATERIALIZED (
                SELECT p.id, ST_Distance(p.location, q.point, false) AS metres
                FROM graffiti_photos p CROSS JOIN query q
                WHERE p.location IS NOT NULL
                  AND EXISTS (SELECT 1 FROM graffiti_tags t WHERE t.photo_id = p.id AND t.graph_usable)
                ORDER BY p.location <-> q.point LIMIT %s
            ), boundary AS (SELECT max(metres) + 0.000001 AS radius FROM nearest)
            SELECT p.id, t.tag_index, p.latitude, p.longitude,
                   ST_Distance(p.location, q.point, false) / 1000 AS distance_km
            FROM graffiti_photos p CROSS JOIN query q CROSS JOIN boundary b
            JOIN graffiti_tags t ON t.photo_id = p.id AND t.graph_usable
            WHERE ST_DWithin(p.location, q.point, b.radius, false)
            ORDER BY distance_km, p.latitude, p.longitude, p.id, t.tag_index
        """, (longitude, latitude, count)).fetchall()
        selected = select_location_tags(rows, count, selection_seed)
        return self._fetch_masks([(row[0], row[1], row[4]) for row in selected])

    def ensure_photo(self, image_path: Path, original: bytes, *, metadata_overrides: dict | None = None) -> int:
        """Persist the lossless original even if subsequent inference fails."""
        existing = self.conn.execute("SELECT id FROM graffiti_photos WHERE content_sha256 = %s", (sha256(original).hexdigest(),)).fetchone()
        if existing is not None:
            self.record_source(existing[0], image_path)
            return existing[0]
        meta = extract_image_metadata(original)
        if metadata_overrides:
            from dataclasses import replace
            allowed = {"latitude", "longitude", "captured_at_local", "capture_utc_offset"}
            if set(metadata_overrides)-allowed:
                raise ValueError("Unsupported source metadata override")
            meta = replace(meta, **metadata_overrides)
            if (meta.latitude is None) != (meta.longitude is None) or (meta.latitude is not None and
                (not math.isfinite(meta.latitude) or not math.isfinite(meta.longitude) or not -90 <= meta.latitude <= 90 or not -180 <= meta.longitude <= 180)):
                raise ValueError("Invalid source coordinates")
        import mimetypes
        with self.conn.transaction():
            asset = self.originals.put(original, mimetypes.guess_type(image_path.name)[0] or "application/octet-stream")
            verify_original(original, asset)
            if asset.backend != "postgres":
                self.conn.execute("""
                    INSERT INTO original_assets (content_sha256, backend, storage_key, byte_size, media_type)
                    VALUES (%s, %s, %s, %s, %s) ON CONFLICT (content_sha256) DO NOTHING
                """, (asset.sha256, asset.backend, asset.key, asset.byte_size, asset.media_type))
            self.conn.execute("""
                INSERT INTO graffiti_photos
                    (content_sha256, original_filename, width, height, latitude, longitude, altitude_m,
                     captured_at_local, capture_utc_offset, camera_make, camera_model, orientation, location)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        CASE WHEN %s::double precision IS NOT NULL AND %s::double precision IS NOT NULL
                        THEN ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography END)
                ON CONFLICT (content_sha256) DO NOTHING
            """, (asset.sha256, image_path.name, meta.width, meta.height, meta.latitude, meta.longitude,
                  meta.altitude_m, meta.captured_at_local, meta.capture_utc_offset, meta.camera_make,
                  meta.camera_model, meta.orientation, meta.latitude, meta.longitude, meta.longitude, meta.latitude))
            photo_id = self.conn.execute("SELECT id FROM graffiti_photos WHERE content_sha256 = %s", (asset.sha256,)).fetchone()[0]
            self.record_source(photo_id, image_path)
        return photo_id

    def record_source(self, photo_id: int, path: Path) -> None:
        self.conn.execute("INSERT INTO photo_sources (photo_id, source_path) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                          (photo_id, str(path)))

    def photo_id(self, digest: str) -> int:
        return self.conn.execute("SELECT id FROM graffiti_photos WHERE content_sha256 = %s", (digest,)).fetchone()[0]

    def get_original(self, photo_id: int) -> bytes:
        row = self.conn.execute("""
            SELECT a.backend, a.storage_key, a.content_sha256, a.byte_size, a.media_type
            FROM original_assets a JOIN graffiti_photos p USING (content_sha256) WHERE p.id = %s
        """, (photo_id,)).fetchone()
        if row is None:
            raise KeyError(photo_id)
        reference = AssetReference(row[0], row[1], row[2].strip(), row[3], row[4])
        backend = self.original_backends.get(reference.backend)
        if backend is None and reference.backend == "mapillary":
            from .mapillary_storage import MapillaryOriginalStorage
            backend = MapillaryOriginalStorage()
            self.original_backends["mapillary"] = backend
        if backend is None:
            raise ValueError(f"No original storage adapter installed for {reference.backend!r}")
        original = backend.get(reference)
        verify_original(original, reference)
        return original

    def register_original_backend(self, name: str, backend: OriginalStorage, *, use_for_uploads: bool = False) -> None:
        """Allow a future object adapter while existing PostgreSQL assets remain readable."""
        if name == "postgres":
            raise ValueError("The built-in postgres adapter cannot be replaced")
        self.original_backends[name] = backend
        if use_for_uploads:
            self.originals = backend

    def record_error(self, path: Path, digest: str | None, version: str | None, error: str) -> None:
        self.conn.execute("""INSERT INTO ingestion_errors (source_path, content_sha256, processing_version, error)
                             VALUES (%s, %s, %s, %s)""", (str(path), digest, version, error))

    def save(self, digest: str, version: str, image_path: Path, original: bytes,
              summary: dict, masks: list[StoredMask], config: dict | None = None,
              *, photo_id: int | None = None) -> None:
        if sha256(original).hexdigest() != digest:
            raise ValueError("Original does not match the supplied content hash")
        if photo_id is None:
            photo_id = self.ensure_photo(image_path, original)
        # Serialize replacements per photo, leaving the old extraction intact on failure.
        with self.conn.transaction():
            locked = self.conn.execute("SELECT id FROM graffiti_photos WHERE id = %s AND content_sha256 = %s FOR UPDATE",
                                       (photo_id, digest)).fetchone()
            if locked is None:
                raise ValueError('Photo ID does not match the supplied content hash')
            self.conn.execute("""
                INSERT INTO current_extractions (photo_id, processing_version, extraction_config, summary)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (photo_id) DO UPDATE SET processing_version = EXCLUDED.processing_version,
                    extraction_config = EXCLUDED.extraction_config, summary = EXCLUDED.summary, updated_at = now()
            """, (photo_id, version, json.dumps(config or {}), json.dumps(summary)))
            self.conn.execute("DELETE FROM graffiti_tags WHERE photo_id = %s", (photo_id,))
            for start in range(0, len(masks), 500):
                batch = masks[start:start + 500]
                values = []
                for mask in batch:
                    values.extend((photo_id, mask.index, json.dumps(mask.box_xyxy), mask.cleaned,
                        mask.normalized, mask.skeleton, mask.stroke_width_px,
                        json.dumps(mask.color_rgb) if mask.color_rgb is not None else None,
                        mask.color_hex, mask.graph_usable))
                self.conn.execute("""
                    INSERT INTO graffiti_tags
                        (photo_id, tag_index, box_xyxy, cleaned_png, normalized_png, skeleton_png,
                         average_stroke_width_px, dominant_color_rgb, dominant_color_hex, graph_usable)
                    VALUES """ + ','.join(['(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)'] * len(batch)), values)

    def masks_for_photos(self, photo_ids: list[int], count: int, selection_seed: int) -> list[NearbyMask]:
        if not photo_ids:
            return []
        with self.conn.transaction():
            self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return self._masks_for_photos(photo_ids, count, selection_seed)

    def _masks_for_photos(self, photo_ids: list[int], count: int, selection_seed: int) -> list[NearbyMask]:
        rows = self.conn.execute("""
            SELECT photo_id, tag_index FROM graffiti_tags
            WHERE photo_id = ANY(%s) AND graph_usable ORDER BY photo_id, tag_index
        """, (list(set(photo_ids)),)).fetchall()
        if len(rows) > count:
            rng = np.random.default_rng(selection_seed)
            rows = [rows[i] for i in sorted(rng.choice(len(rows), count, replace=False))]
        return self._fetch_masks([(p, t, 0.) for p, t in rows])

    def _fetch_masks(self, selected: list[tuple[int, int, float]]) -> list[NearbyMask]:
        if not selected:
            return []
        rows = self.conn.execute("""
            SELECT p.id, p.original_filename, p.latitude, p.longitude, s.distance_km,
                   t.tag_index, t.normalized_png, t.skeleton_png,
                   t.average_stroke_width_px, t.dominant_color_rgb, e.processing_version
            FROM unnest(%s::bigint[], %s::integer[], %s::double precision[])
                 WITH ORDINALITY AS s(photo_id, tag_index, distance_km, position)
            JOIN graffiti_photos p ON p.id = s.photo_id
            JOIN current_extractions e ON e.photo_id = p.id
            JOIN graffiti_tags t ON t.photo_id = p.id AND t.tag_index = s.tag_index AND t.graph_usable
            ORDER BY s.position
        """, ([r[0] for r in selected], [r[1] for r in selected], [r[2] for r in selected])).fetchall()
        return [NearbyMask(int(r[0]), str(r[1]), r[2], r[3], float(r[4]), int(r[5]),
                           bytes(r[6]), bytes(r[7]), r[8], r[9], str(r[10]).strip()) for r in rows]

    def close(self) -> None:
        self.conn.close()


def select_location_tags(rows: list[tuple], count: int, selection_seed: int) -> list[tuple]:
    """Rows: (photo_id, tag_index, latitude, longitude, distance_km)."""
    groups: dict[tuple[float, float], list[tuple]] = {}
    for row in rows:
        groups.setdefault((row[2], row[3]), []).append(row)
    ordered = sorted(groups.values(), key=lambda group: (group[0][4], group[0][2], group[0][3]))
    rng = np.random.default_rng(selection_seed)
    selected = []
    for group in ordered:
        remaining = count - len(selected)
        if remaining <= 0:
            break
        if len(group) > remaining:
            group = [group[i] for i in sorted(rng.choice(len(group), remaining, replace=False))]
        selected.extend(group)
    return selected
