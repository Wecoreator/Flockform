# Database guide

Flockform stores originals and extraction results in PostgreSQL with the PostGIS extension.
The ingestion library writes to it (through `ExtractionStore`, see [INGESTION.md](INGESTION.md)),
and the static export reads from it. The website itself never connects to a database. See
[DEPLOYMENT.md](DEPLOYMENT.md) for how the data gets to the site.

## Requirements

- The reference setup is PostgreSQL 16 with PostGIS 3.5 (the `postgis/postgis:16-3.5` image).
  Other versions are untested.
- The **PostGIS server package must be installed once** for that PostgreSQL installation.
  The application then enables the extension in its database with
  `CREATE EXTENSION IF NOT EXISTS postgis`. This normally needs a database administrator;
  a restricted role can instead use a database where an administrator has already enabled
  it.
- If the database does not exist yet, the connecting role needs `CREATEDB`: the store creates
  a missing database. The role also needs permission to create the tables below. The
  application never installs operating-system packages or touches other databases.

## Connecting

Set `DATABASE_URL` in the environment or in a `.env` file in the repository root:

```
DATABASE_URL=postgresql://graffiti_ingestion:CHANGE_ME@127.0.0.1:5432/graffiti_results
```

Connection attempts time out after five seconds with a clear error. Use the host and port the
database server actually listens on.

Schema handling:

- `ExtractionStore(dsn, initialize_schema=True)` connects, creates the database if it is
  missing, enables PostGIS and creates the tables from `flockform/storage/schema.py`. Calling it
  from a deployment step is the usual way to create the schema.
- With `initialize_schema` unset, the store does the same unless `DATABASE_SCHEMA_MANAGED=1`
  is set in the environment.
- With `initialize_schema=False` (or `DATABASE_SCHEMA_MANAGED=1`) the store creates nothing. It
  only checks that the extraction tables and the PostGIS extension exist and raises an error
  otherwise.

## Tables

| Table | Contents |
| --- | --- |
| `original_assets` | Original files, byte for byte, one row per SHA-256. Records backend, storage key, size and media type. |
| `graffiti_photos` | One row per distinct original: filename, size, EXIF latitude/longitude/altitude, capture time and UTC offset, camera make/model, orientation, and a PostGIS `geography(Point, 4326)` column `location` with a GiST index. |
| `photo_sources` | Paths under which each photo was seen. |
| `current_extractions` | Exactly one successful extraction per photo: `processing_version`, the extraction configuration, and a JSON summary (rejected tags, proposal boxes and scores, image geometry, CLIP gate decisions). |
| `graffiti_tags` | The kept tags of each extraction: bounding box, cleaned / normalized / skeleton masks (lossless 1-bit PNG), average stroke width, dominant colour (RGB and hex) and the `graph_usable` flag. A partial index covers usable tags. |
| `ingestion_errors` | Failures recorded during ingestion (path, hash, version, message). |

Details worth knowing:

- Originals are **not resized, re-compressed or stripped of EXIF**. Photo identity is the
  content hash, so the same file is stored once.
- The extraction summary keeps what is useful for later training or export: rejected tags
  with their reasons, proposal scores and boxes, and the original / analysis /
  preprocessed image sizes. Mask boxes are in preprocessed-image pixels.
- EXIF orientation is stored but pixels are not rotated by it.
- GPS is `NULL` when the source has no valid coordinate pair. Capture time keeps the
  camera's local clock and offset instead of guessing a time zone.
- Replacing an extraction deletes the old tag rows and inserts the new ones in one
  transaction. Autovacuum must stay enabled to reclaim the dead rows; backups and WAL may
  still contain old bytes.

Example, a bounding-box search:

```sql
SELECT id, original_filename, latitude, longitude, captured_at_local
FROM graffiti_photos
WHERE latitude BETWEEN 52.0 AND 53.0
  AND longitude BETWEEN 13.0 AND 14.0;
```

## Roles and privileges

Flockform creates no login roles. Which roles connect, and what they may read or write, is
decided by the project that deploys it.

- Ingestion needs read and write access to the tables above.
- `flockform-export` reads only `graffiti_photos`, `current_extractions` and `graffiti_tags`
  (positions, usable tags, normalized and skeleton masks, and colours). It never needs the
  originals, so a read-only role is enough for the export and a good habit.

## Originals and other storage backends

`ExtractionStore.get_original(photo_id)` returns the verified original bytes. Each
`original_assets` row names a backend:

- `postgres` (the default): the bytes are stored in the database.
- `mapillary`: a reference only. `flockform/storage/mapillary_storage.py` re-downloads the
  image from the Mapillary Graph API when it is needed, using `MAPILLARY_ACCESS_TOKEN` (or
  `ACCESS_TOKEN`). The downloaded bytes are never written to disk by Flockform, and the
  checksum must match the stored hash.

`flockform/storage/asset_storage.py` defines an `OriginalStorage` interface and an
`AssetReference` (backend, content-addressed key, checksum, size, media type). Another backend,
for example an object store, can be registered with `register_original_backend(...)`; photos
and extractions reference the content hash, not a file path or bucket. No object-store adapter
or migration tool is included. A migration would copy each original to its
`originals/<hash-prefix>/<hash>` key, verify checksum and size, and only then switch the row's
backend and clear `original_bytes`.

## Backups

Keep backups private: they contain the original photos. Use PostgreSQL's own tools with the
custom format:

```bash
pg_dump -Fc -f graffiti.backup "$DATABASE_URL"            # Linux/macOS
pg_dump -Fc -f graffiti.backup $env:DATABASE_URL          # PowerShell
```

Write the dump to a file with `-f` rather than redirecting standard output with `>`; redirected
binary output can be corrupted on Windows. Keep dated copies, and test a restore into a
**separate** database:

```bash
createdb -h 127.0.0.1 -p 5432 -U USER graffiti_restored    # same server and role as DATABASE_URL
pg_restore --single-transaction --exit-on-error --no-owner --no-privileges \
  -d "postgresql://USER:PASSWORD@127.0.0.1:5432/graffiti_restored" graffiti.backup
```

Never restore over a database you want to keep. Use a PostgreSQL and PostGIS version compatible
with the one that wrote the dump. Keep the `DATABASE_URL` secret with the backups, because it
holds the credentials.

## Tests against a real database

`pytest` skips the PostgreSQL tests by default. To run them, point
`GRAFFITI_TEST_DATABASE_URL` at a **disposable database with PostGIS enabled**:

```bash
GRAFFITI_TEST_DATABASE_URL=postgresql://user:pass@127.0.0.1:5432/scratch \
  python -m pytest tests/test_postgres_storage_integration.py -q
```

Each test creates and drops its own randomly named schema, but never point this variable at
production. These tests cover deduplication, replacement rollback and spatial boundary
selection. A further opt-in test (`FLOCKFORM_PARITY_DB=1`, with `DATABASE_URL`) compares the
static-site selection logic with the SQL query on real data.
