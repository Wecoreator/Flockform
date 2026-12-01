# PostgreSQL result and original storage

For a new fully containerized PostgreSQL/PostGIS + workers + web stack, see
[PYCHARM_DOCKER.md](PYCHARM_DOCKER.md). It uses a separate named volume and does not
automatically import or replace an existing database. Container runtime roles use
`DATABASE_SCHEMA_MANAGED=1`: schemas are initialized by the private `init` service,
not by ingestion or synthesis startup.

The ingestion and synthesis workers now have independent entry points and
dependency sets; see [WORKERS.md](WORKERS.md). `flockform.main` remains the combined
compatibility command. No Docker deployment is required.

Install dependencies with `pip install -r requirements.txt`, then set `DATABASE_URL` before running `python -m flockform.main --config flockform/config.yaml` (or `--stdin-images`). For example:

```powershell
$env:DATABASE_URL = 'postgresql://graffiti:password@localhost:5432/graffiti_results'
python -m flockform.main --config flockform/config.yaml
```

The PostgreSQL server must already exist and **the PostGIS server package must be installed once for that PostgreSQL installation**. The application automatically enables the extension in each application database, including newly created databases, with `CREATE EXTENSION IF NOT EXISTS postgis`. This normally requires a database administrator/superuser; a restricted runtime role can instead use a database where an administrator has already enabled it. The connecting role needs `CREATEDB` if the database does not exist, and permission to create the application tables. Minimal ingestion (`debug: false`, the default) requires `DATABASE_URL`; local-only processing is available only with `debug: true`. The application does not silently install operating-system packages or change other databases/templates.

When running Python directly on Windows, set the URL host to `127.0.0.1` and the port published by your PostgreSQL server (commonly `5432`). A host such as `db` is usually only resolvable inside a Docker network. Use the password for the actual PostgreSQL role on that server; the pipeline now times out connection attempts after five seconds and reports connection failures instead of appearing to hang.

Originals are stored **byte-for-byte, once per SHA-256**, in `original_assets`; no resizing, EXIF stripping, or recompression is applied. `graffiti_photos` holds searchable metadata, and `photo_sources` preserves filenames/source paths seen during ingestion. `current_extractions` contains exactly one successful extraction per photo; `graffiti_tags` contains its essential cleaned, normalized, and skeleton masks, bounding boxes, source-pixel stroke widths, and colors. Binary masks use lossless 1-bit PNG compression. Rejected tags, normalization/cleanup metadata, proposal scores/boxes, and image coordinate geometry are retained in the extraction summary for future training/export.

Cache hits skip inference without exporting masks or downloading image blobs from PostgreSQL. Debug mode optionally restores local masks. Both batch and location synthesis consume stored masks directly. Re-ingestion with a different extraction fingerprint atomically replaces the previous results; failure preserves the previous successful extraction and original. An original is persisted before inference, so valid photos remain available even if model processing fails. Errors are stored in `ingestion_errors` and logged; if PostgreSQL is unavailable, stderr is the fallback.

The fingerprint includes result-affecting settings, immutable model commit revisions, and `EXTRACTION_ALGORITHM_VERSION` in `flockform/database.py`. Debug/export flags do not invalidate results. The supplied model revisions are pinned; custom model IDs require an explicit 40-character commit revision. `BIREFNET_MODEL_REVISION` accompanies `BIREFNET_MODEL_ID` when overriding through the environment. Bump the algorithm version when extraction or graph-usability semantics change.

Image dimensions, EXIF GPS latitude/longitude (signed decimal degrees), altitude, capture date/time and UTC offset, camera make/model, and orientation are searchable columns on `graffiti_photos`. GPS is absent (`NULL`) when the source has no valid coordinate pair; capture time retains the camera's local clock and offset rather than guessing a time zone. `location` has a PostGIS GiST index. For example, a bounding-box search:

```sql
SELECT id, original_filename, latitude, longitude, captured_at_local
FROM graffiti_photos
WHERE latitude BETWEEN 52.0 AND 53.0
  AND longitude BETWEEN 13.0 AND 14.0;
```

## Output modes

- **`debug: false`:** ingestion creates no local output directories/files. Synthesis writes only `<run>/average_tag_weighted_graph/final_average_tag.png`.
- **`debug: true`:** ingestion writes detailed diagnostic artifacts; synthesis additionally writes previews, graphs, `report.json`, and `journey.png`. Enable `save_probability_npy` explicitly if raw probability arrays are useful.
- `--stdin-images` returns `output_dir: null` for successful minimal ingestion. Database IDs remain stable across extraction replacements.
- Existing run folders are not removed automatically.

## Migrate existing storage

**Stop all old ingestion workers and take a PostgreSQL backup first.** This command installs/enables PostGIS (the server package must already exist), copies and verifies each original, retains the extraction with greatest `updated_at` (then greatest ID) per hash, preserves searchable metadata and all known filenames, and removes the legacy tables only after verification:

```powershell
python -m flockform.migrate_storage --drop-legacy --confirm-backup
```

Without `--drop-legacy`, the command keeps the old tables for inspection. Re-run with the flags above after inspection; matching copied results are verified again rather than overwritten. Normal workers refuse to start while legacy tables remain, preventing mixed-schema writes. Unexpected existing results, corrupt original checksums, invalid masks, or verification failures stop the migration. Copying/verification/deletion runs in one transaction; failure rolls it back. No `DROP ... CASCADE` is used.

Allow temporary space for **both schemas plus WAL/backups**. Migration holds read locks on old tables and can take time on a large database. Old masks and summaries are preserved exactly; old configuration is marked unknown rather than invented. They are replaced by fully recorded current results when re-ingested. Only obsolete extraction versions are discarded, never photo originals.

## Originals for training and future object storage

Use `ExtractionStore.get_original(photo_id)` to retrieve verified original bytes. Mask boxes refer to preprocessed-image pixels; new extraction summaries record original/preprocessed dimensions and normalization metadata so exporters can map coordinates correctly. Originals retain EXIF orientation; the current pipeline does not transpose pixels using EXIF. Legacy summaries may not include this geometry; do not assume their boxes are original-pixel coordinates.

`flockform/asset_storage.py` defines the `OriginalStorage` interface and `AssetReference` (backend, stable content-addressed key, checksum, byte size, media type). PostgreSQL is the only adapter supplied now. A future adapter can be registered with `register_original_backend(...)`, while existing PostgreSQL assets remain readable. Photos/extractions reference the content hash, not a bucket or filesystem path.

For a future S3 migration: copy each PostgreSQL original to its `originals/<hash-prefix>/<hash>` key, verify object checksum/size, then transactionally switch `original_assets.backend`/`storage_key` and clear `original_bytes` **only after verification**. Maintain a backup until recovery is tested. There is no S3 dependency or automatic external upload in this change.

Normal extraction replacement deletes obsolete tag rows logically; PostgreSQL autovacuum must remain enabled to reclaim/reuse dead tuples. Backups and WAL can still contain historical bytes. Clearing blobs during a future object-storage migration does not instantly shrink existing PostgreSQL files; plan vacuum/maintenance separately.

## Validation

Run `python -m pytest -q`. SQL integration tests are opt-in: set `GRAFFITI_TEST_DATABASE_URL` to a **disposable PostgreSQL database with PostGIS enabled**, then run `python -m pytest tests/test_postgres_storage_integration.py -q`. Each test creates and removes its own randomly named schema; do not point this variable at production. These cover actual deduplication, replacement rollback, spatial boundary selection, and migration verification.

## Generate a location-weighted graffiti

The batch pipeline uses weighted graph assembly and saves its
result at `<run>/average_tag_weighted_graph/final_average_tag.png`; the
eight-step `journey.png` is debug-only. For a location query, supply both
coordinates instead of scanning the input directory:

```powershell
python -m flockform.main --config flockform/config.yaml --latitude 52.52 --longitude 13.40
```

`average_tag_weighted_graph.sample_count` in `flockform/config.yaml` sets the number
of **stored tags** (50 by default), not distinct photos. PostGIS KNN and a spatial
radius filter find nearby usable tags before fetching selected mask bytes. Distance
uses a consistent spherical great-circle metric, including across the dateline.
All tags at identical stored coordinates form a location group. Groups are selected
nearest first; if the boundary group overflows the remaining slots, its tags are
sampled uniformly using `selection_seed`. For example, 48 selected tags plus a
four-tag boundary location produces two randomly sampled boundary tags. No
near-duplicate detection or proximity clustering is performed. Only the current
extraction exists per photo; graph usability is checked when tags are stored.
No detector or segmenter runs for this query. Each selected tag receives a normalized
weight proportional to
`floor + (1 - floor) * exp(-distance_km / distance_scale_km)`.
The configurable positive floor means even the farthest selected image
continues to influence motif selection and snake relaxation. The exact
ordered tags, distances, normalized weights, motif votes and output paths
are saved in `<run>/average_tag_weighted_graph/report.json` when debug is enabled.

Substantial detached strokes can remain separate. In `flockform/config.yaml`,
`seam_gap_px` limits joins between source regions, `min_detached_length_px`
removes short scraps, `max_components` caps retained components, and
`detached_clearance_px` leaves visible space between separate stroke groups.
The report records component lengths and any whole-component spacing moves.

The older force-deformation implementation remains available as a standalone
tool, but the main batch synthesis uses graph assembly and relaxation.
