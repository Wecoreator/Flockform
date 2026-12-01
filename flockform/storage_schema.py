"""PostgreSQL/PostGIS schema for originals, photos and extraction results."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS original_assets (
    content_sha256 char(64) PRIMARY KEY,
    backend text NOT NULL DEFAULT 'postgres',
    storage_key text NOT NULL UNIQUE,
    byte_size bigint NOT NULL CHECK (byte_size > 0),
    media_type text NOT NULL,
    original_bytes bytea,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (backend <> 'postgres' OR original_bytes IS NOT NULL),
    CHECK (original_bytes IS NULL OR octet_length(original_bytes) = byte_size)
);
CREATE TABLE IF NOT EXISTS graffiti_photos (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    content_sha256 char(64) NOT NULL UNIQUE REFERENCES original_assets(content_sha256),
    original_filename text NOT NULL,
    width integer, height integer,
    latitude double precision, longitude double precision, altitude_m double precision,
    captured_at_local timestamp without time zone, capture_utc_offset varchar(6),
    camera_make text, camera_model text, orientation integer,
    location geography(Point, 4326),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (latitude IS NULL OR latitude BETWEEN -90 AND 90),
    CHECK (longitude IS NULL OR longitude BETWEEN -180 AND 180)
);
CREATE INDEX IF NOT EXISTS graffiti_photos_location_idx ON graffiti_photos USING gist(location);
CREATE INDEX IF NOT EXISTS graffiti_photos_captured_idx ON graffiti_photos(captured_at_local);
CREATE TABLE IF NOT EXISTS photo_sources (
    photo_id bigint NOT NULL REFERENCES graffiti_photos(id) ON DELETE CASCADE,
    source_path text NOT NULL,
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (photo_id, source_path)
);
CREATE TABLE IF NOT EXISTS current_extractions (
    photo_id bigint PRIMARY KEY REFERENCES graffiti_photos(id) ON DELETE CASCADE,
    processing_version char(64) NOT NULL,
    extraction_config jsonb NOT NULL,
    summary jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS graffiti_tags (
    photo_id bigint NOT NULL REFERENCES current_extractions(photo_id) ON DELETE CASCADE,
    tag_index integer NOT NULL,
    box_xyxy jsonb NOT NULL,
    cleaned_png bytea NOT NULL, normalized_png bytea NOT NULL, skeleton_png bytea NOT NULL,
    average_stroke_width_px double precision,
    dominant_color_rgb jsonb, dominant_color_hex char(7),
    graph_usable boolean NOT NULL,
    PRIMARY KEY (photo_id, tag_index)
);
CREATE INDEX IF NOT EXISTS graffiti_tags_usable_idx ON graffiti_tags(photo_id, tag_index) WHERE graph_usable;
CREATE TABLE IF NOT EXISTS ingestion_errors (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path text NOT NULL, content_sha256 char(64), processing_version char(64),
    error text NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
"""
