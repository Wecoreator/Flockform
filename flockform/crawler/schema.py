SQL = """
CREATE SCHEMA IF NOT EXISTS crawler;
CREATE TABLE IF NOT EXISTS crawler.schema_version(version integer PRIMARY KEY);
CREATE TABLE IF NOT EXISTS crawler.areas (
 id text PRIMARY KEY, name text NOT NULL, config jsonb NOT NULL, avg_yaml text NOT NULL,
 recipe text NOT NULL, status text NOT NULL DEFAULT 'mapping', created_at timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS crawler.tasks (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, area_id text NOT NULL REFERENCES crawler.areas(id),
 kind text NOT NULL CHECK(kind IN ('map','process')), external_key text NOT NULL, region text NOT NULL,
 ordinal bigint NOT NULL DEFAULT 0, payload jsonb NOT NULL, status text NOT NULL DEFAULT 'ready'
 CHECK(status IN ('ready','leased','done','rejected','retry','dead')),
 attempts integer NOT NULL DEFAULT 0, available_at timestamptz NOT NULL DEFAULT now(),
 lease_token uuid, worker_id uuid, lease_until timestamptz, result jsonb, error text,
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(area_id,kind,external_key));
CREATE INDEX IF NOT EXISTS task_ready_idx ON crawler.tasks(area_id,kind,available_at,ordinal,id) WHERE status IN ('ready','retry');
CREATE INDEX IF NOT EXISTS task_lease_idx ON crawler.tasks(lease_until) WHERE status='leased';
CREATE TABLE IF NOT EXISTS crawler.sources (
 area_id text REFERENCES crawler.areas(id), image_id text, sequence_id text, captured_at timestamptz,
 location geography(Point,4326), metadata jsonb NOT NULL, PRIMARY KEY(area_id,image_id));
CREATE INDEX IF NOT EXISTS source_location_idx ON crawler.sources USING gist(location);
CREATE TABLE IF NOT EXISTS crawler.roads (
 area_id text REFERENCES crawler.areas(id), way_id text, name text, geometry geometry(Geometry,4326),
 metadata jsonb, PRIMARY KEY(area_id,way_id));
CREATE INDEX IF NOT EXISTS road_geometry_idx ON crawler.roads USING gist(geometry);
CREATE TABLE IF NOT EXISTS crawler.samples (
 id text PRIMARY KEY, area_id text REFERENCES crawler.areas(id), region text NOT NULL, ordinal bigint,
 geometry geography(Point,4326), image_id text, state text NOT NULL, details jsonb NOT NULL);
CREATE INDEX IF NOT EXISTS sample_area_idx ON crawler.samples(area_id,region,state);
CREATE INDEX IF NOT EXISTS sample_order_idx ON crawler.samples(area_id,ordinal);
CREATE TABLE IF NOT EXISTS crawler.runs (
 task_id bigint PRIMARY KEY REFERENCES crawler.tasks(id), image_id text NOT NULL,
 photo_id bigint REFERENCES graffiti_photos(id), source_sha256 text NOT NULL,
 processing_version text NOT NULL, summary jsonb NOT NULL, quality jsonb NOT NULL,
 completed_at timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS crawler.crops (
 id text PRIMARY KEY, task_id bigint REFERENCES crawler.tasks(id), tag_index integer NOT NULL,
 photo_id bigint REFERENCES graffiti_photos(id), crop_jpeg bytea NOT NULL,
 crop_sha256 text NOT NULL, geometry jsonb NOT NULL, mask_accepted boolean NOT NULL,
 dedup_features jsonb, duplicate_of text REFERENCES crawler.crops(id),
 identity_state text NOT NULL DEFAULT 'provisional', UNIQUE(task_id,tag_index));
CREATE INDEX IF NOT EXISTS crop_photo_idx ON crawler.crops(photo_id,tag_index,crop_sha256);
CREATE INDEX IF NOT EXISTS run_image_idx ON crawler.runs(image_id,completed_at DESC);
CREATE TABLE IF NOT EXISTS crawler.duplicate_pairs (
 candidate_id text REFERENCES crawler.crops(id), reference_id text REFERENCES crawler.crops(id),
 evidence jsonb NOT NULL, decision text NOT NULL, PRIMARY KEY(candidate_id,reference_id));
CREATE TABLE IF NOT EXISTS crawler.workers (
 id uuid PRIMARY KEY, area_id text, hostname text, device text, heartbeat_at timestamptz DEFAULT now(),
 metrics jsonb NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS crawler.events (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, area_id text, task_id bigint,
 created_at timestamptz DEFAULT now(), event text NOT NULL, detail jsonb NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS crawler.rate_limits (
 key text PRIMARY KEY, next_request timestamptz NOT NULL DEFAULT now());
INSERT INTO crawler.schema_version VALUES (1) ON CONFLICT DO NOTHING;
"""
