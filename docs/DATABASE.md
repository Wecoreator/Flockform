# Database guide

Flockform stores originals and extraction results in PostgreSQL with the PostGIS extension.
Ingestion writes to it; the static export reads from it. The website itself never connects
to a database. See [INGESTION.md](INGESTION.md) for how data gets in and
[DEPLOYMENT.md](DEPLOYMENT.md) for how it gets out.

## Requirements

- The Docker setup uses PostgreSQL 16 with PostGIS 3.5 (`postgis/postgis:16-3.5`). Other
  versions are untested.
- The **PostGIS server package must be installed once** for that PostgreSQL installation.
  The application then enables the extension in its database with
  `CREATE EXTENSION IF NOT EXISTS postgis`. This normally needs a database administrator;
  a restricted role can instead use a database where an administrator has already enabled
  it.
- The connecting role needs `CREATEDB` if the database does not exist yet (the store
  creates it when it is missing) and permission to create the tables below. The
  application never installs operating-system packages or touches other databases.

## Connecting

Set `DATABASE_URL` in the environment or in a `.env` file in the repository root:

```
DATABASE_URL=postgresql://graffiti_ingestion:CHANGE_ME@127.0.0.1:5432/graffiti_results
```

When running Python directly on the host, use `127.0.0.1` and the published port. A host such
as `db` resolves only inside the Docker network. Connection attempts time out after five
seconds with a clear error.

On first connection the store creates the schema (`flockform/storage_schema.py`) unless
`DATABASE_SCHEMA_MANAGED=1` is set. In that mode it only checks that the tables and the
PostGIS extension exist and refuses to start otherwise. The container setup uses this
mode, with the schema created by the `init` service.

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

## Roles and least privilege (container setup)

`flockform/deployment/bootstrap.py` (the `init` service in `compose.yaml`) creates the schema
and two login roles, `graffiti_ingestion` and `graffiti_synthesis`, from the passwords in
`.env.docker`. It refuses to reuse privileged roles or weak and identical passwords.

- `graffiti_ingestion` can read and write the storage tables.
- `graffiti_synthesis` can read only a few columns: photo id, latitude, longitude and
  location; extraction photo id and processing version; and, per tag, the normalized
  and skeleton masks, stroke width, colour and usable flag. It cannot read originals, source
  paths, extraction summaries or errors (the original filename column is readable for the
  private command-line reports).

The static export reads exactly those columns, so it can run with the `graffiti_synthesis`
role. Using the read-only role for exports is a good habit, since the export machine never
needs the originals.

## Originals and future object storage

`ExtractionStore.get_original(photo_id)` returns the verified original bytes.
`flockform/asset_storage.py` defines an `OriginalStorage` interface and an `AssetReference`
(backend, content-addressed key, checksum, size, media type). PostgreSQL is the only
adapter provided. Another backend, for example an object store, can be registered with
`register_original_backend(...)`; photos and extractions reference the content hash, not a
file path or bucket, and PostgreSQL-stored originals stay readable. A migration would copy
each original to its `originals/<hash-prefix>/<hash>` key, verify checksum and size, and
only then switch the row's backend and clear `original_bytes`. No such adapter or migration
tool is included.

## Backups

Keep backups private: they contain the original photos. With the Docker setup:

```bash
docker compose --env-file .env.docker exec db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f /tmp/graffiti.backup'
docker compose --env-file .env.docker cp db:/tmp/graffiti.backup ./data/database_backups/graffiti.backup
```

Do not redirect `pg_dump` output with `>` in Windows PowerShell; it can corrupt binary
output. Keep dated copies and test restoring into a **separate** database. Back up
`.env.docker` as well; the role passwords are only applied to a fresh data volume.

Restoring into a new database inside the container (never overwrite a database you want to
keep, and use compatible PostgreSQL and PostGIS versions):

```bash
docker compose --env-file .env.docker cp ./data/database_backups/graffiti.backup db:/tmp/restore.backup
docker compose --env-file .env.docker exec db sh -c 'createdb -U "$POSTGRES_USER" graffiti_restored'
docker compose --env-file .env.docker exec db sh -c 'pg_restore --single-transaction --exit-on-error --no-owner --no-privileges -U "$POSTGRES_USER" -d graffiti_restored /tmp/restore.backup'
```

Then set `POSTGRES_DB=graffiti_restored` in `.env.docker` and run
`docker compose --env-file .env.docker run --rm --no-deps init` so the roles and grants
exist for the new database.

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
