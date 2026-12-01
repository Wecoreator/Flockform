# Public map and browser-side synthesis

**Active local development in PyCharm:** see [PYCHARM_DEV.md](PYCHARM_DEV.md) for
live frontend updates, API reload, and separate waiting/batch ingestion configurations.

**Recommended full-container setup:** see [PYCHARM_DOCKER.md](PYCHARM_DOCKER.md).
`compose.yaml` runs PostGIS, private ingestion, schema initialization, the website,
and the CLI synthesis tool. The standalone `compose.web.yaml` below remains available when
you intentionally use an existing external database.

The website is a separate React/MapLibre frontend and FastAPI service. There is
**no server-side job queue or worker**: on a cache miss the visitor's browser builds
the mark with Python running in Pyodide (WebAssembly). The first build downloads
the engine (about 26 MB), which the browser then caches. The server only selects
source masks, serves them to capable browsers, and validates and stores the PNG the
browser uploads. **Ingestion has no HTTP endpoint and never communicates with the browser.** Its only handoff is
the existing extraction database.

## Privacy boundary

- Public responses contain only coarse grid polygons/counts, result IDs/status,
  summary counts/distances, and **newly synthesized PNGs**.
- There are no original-photo, thumbnail, mask, graph, upload, or ingestion routes.
- Only the built frontend's `assets/` directory is statically mounted. The repository,
  `data/`, `runs/`, and source storage are never mounted.
- Original filenames, original bytes, EXIF, and source coordinates are not
  serialized to HTTP. Normalized/skeleton masks are sent only to a browser that asks
  for them (`include_snapshot`) on a cache miss. Aggregate cells do not constitute anonymity
  guarantees in very sparse areas; review source-publication permissions.
- A restricted web database role can be denied all access to `original_assets`,
  `photo_sources`, extraction summaries, and ingestion errors.
- Map tiles/styles are fetched directly from the configured public map provider.
  That provider receives viewport requests. Pins are sent only to this API.

## Local setup

Prerequisites: Python 3.12+, Node.js 22+, and the existing populated
PostgreSQL/PostGIS extraction database (see `DATABASE.md`). No GPU is needed here.

```powershell
pip install -r requirements-web.txt
Copy-Item .env.example .env
```

Set `DATABASE_URL` in `.env` to a PostgreSQL URL, for example
`postgresql://user:password@host:5432/graffiti_results?sslmode=require` for a remote
server. Ingestion, synthesis and the API all use this one variable;
libpq `key=value` connection strings are not supported. First run the explicit web
migration with a role allowed to create tables if you want to pre-provision them.
Otherwise, the API automatically creates missing web cache/rate-limit tables at startup. This is additive and transactional: existing tables and data
are never replaced or deleted by initialization. Once both web tables exist,
startup needs no table-creation privileges. Existing extraction tables must
already exist; web startup never creates databases, enables PostGIS, or initializes
ingestion tables.

```powershell
python -m flockform.web.migrate
```

### Remote database TLS

The same `DATABASE_URL` works with local and remote PostgreSQL. TLS options belong
in its query string. For a publicly trusted server certificate, use:

```text
postgresql://user:password@db.example.com:5432/graffiti_results?sslmode=verify-full&sslrootcert=system
```

`sslrootcert=system` requires libpq 17 or newer. For an older client or a private
CA, download the CA certificate from your database provider and use, for example,
`sslmode=verify-full&sslrootcert=C:/certs/provider-ca.pem` instead. URL-encode spaces
and other special characters in URL values and credentials. Use the provider's
database hostname, not an IP address, unless the certificate also covers that IP.

If startup reports that `postgresql/root.crt` does not exist, certificate
verification is enabled without a configured trust root. Set one of the options
above; also check inherited `PGSSLMODE` and `PGSSLROOTCERT` environment variables.
The application does not downgrade TLS automatically. `sslmode=require` encrypts
the connection but does not guarantee server identity verification; it is not an
equivalent fix for a missing CA certificate.

Build the frontend (run these in `web/`):

```powershell
npm ci
npm run build
```

The build runs `npm run vendor`, which downloads the Pyodide runtime wheels from
jsDelivr into `web/public/pyodide` (gitignored) so the site serves them itself.

From the repository root, start the API:

```powershell
uvicorn flockform.web.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Open http://127.0.0.1:8000. For frontend development, `npm run dev` in `web/`
starts Vite with `/api` proxied to port 8000. An empty or ungeotagged dataset shows
no colored cells and generation returns a clear insufficient-data response.

## Public API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/config` | Public map URL, generation limits, and `synthesis_code_url` |
| `GET /api/synthesis/code-{digest}.zip` | Versioned Python bundle run by the browser (immutable cache) |
| `GET /api/health` | Database/schema readiness |
| `GET /api/coverage?west=13&south=52&east=14&north=53&zoom=10` | Aggregated GeoJSON cells |
| `POST /api/locations/assess` | Check a local selection |
| `POST /api/generations` | Cache hit: 200 `succeeded` with `id`/`image_url`. Miss: 200 `needs_compute` with summary; with `include_snapshot: true` also `key`, `snapshot`, `result_token` |
| `PUT /api/results/{key}` | Upload the browser-built PNG (header `X-Result-Token`, raw body); 201 stored, 200 already existed |
| `GET /api/generations/{uuid}` | Status and safe summary (only finished results exist) |
| `GET /api/generations/{uuid}/image` | Synthesized PNG only |

POST bodies: `{"latitude":52.52,"longitude":13.4,"sample_count":50}` (plus optional
`"include_snapshot":true`).
Sample count is optional, defaults to the pipeline configuration, and is restricted
to 3–100 **tags**, not distinct photos. Extra fields are rejected. The ordered
nearest selection and location-group boundary sampling preserve existing semantics.
Selection has a hard `WEB_MAX_RADIUS_KM` limit (10 km by default); it never silently
falls back to distant regions. Insufficient local data returns 409.

API clients receive no internal exceptions. Result UUIDs are
unguessable share capabilities, not account-level authorization. Share links are
public to anyone who possesses them and expire with the cached result.

## Cache correctness and result upload

Location assessment and generation first snap the pin to an approximately 10 × 10
metre geographic cell centre. Pins in the same cell use identical source selection
and weighting. Cell widths account for latitude rather than using distorted map
pixels. Crossing a cell boundary can still change the result. Source content and
settings changes continue to invalidate cached results.

The SHA-256 cache identity includes:

1. **The source tag count and ordered list** of photo IDs + tag indices. Reordering,
   increasing, or decreasing the selection changes the key.
2. Each source extraction version, actual normalized/skeleton mask checksums,
   color, and stroke width. **Distances and distance-derived weights are excluded.**
3. All selection/synthesis settings and `SYNTHESIS_VERSION`.

Nearby queries with the same source count, order, content, and settings reuse the
previous image, even when the pin changes its distances and weights. The first
request's weights determine that result; cache hits retain its original summary.
This is intentional approximate geographic reuse, not an exact weighted-result cache.
Changing the source order or count still causes a miss. Existing entries created
under the older distance-sensitive policy cannot match the new key; the first
request warms the new cache. Bump `SYNTHESIS_VERSION` whenever graph-building,
synthesis, or rendering code changes; the code bundle URL embeds a content digest,
so browsers fetch the matching Python automatically.
Re-ingestion automatically changes keys when source content or extraction revisions
change. Old links remain snapshots until expiration, unless explicitly revoked.

Mask snapshots are built per request from PostgreSQL and are never stored in the
cache; only the final PNG and safe summary are. PostgreSQL stores the PNG itself:
no shared filesystem or public bucket is needed.

Upload trust model:

- The token is HMAC-signed with `WEB_RATE_LIMIT_SECRET`, bound to one server-issued
  recipe key and its summary, and expires after `WEB_RESULT_TOKEN_SECONDS` (1800).
- The upload must be a PNG of at most `WEB_MAX_RESULT_BYTES` (262144), exactly
  512x512, and not blank or implausibly dense. It is decoded and **re-encoded**
  before storage, dropping extra chunks and trailing bytes.
- First write wins: an existing unexpired result is never replaced.
- The server cannot recompute the synthesis, so a malicious client holding a valid
  token could still store a bogus (but plausible) image for that one recipe until it
  expires after `WEB_CACHE_DAYS`. Poisoning is limited to recipes the server issued
  tokens for and is rate limited; revoke by deleting the row.
- Fixed-window rate limits are shared through PostgreSQL: 10 assessment/generation/
  upload requests and 180 coverage/status/image requests per client IP per minute.
- Successful entries expire seven days after storage by default. Set `WEB_CACHE_DAYS`
  to a number of days (fractions allowed, e.g. `0.5`), or to `never` (also `none`,
  `off`, `forever`, `0`) for results that never expire; an empty value means 7.
  Never-expiring rows are stored with `expires_at = infinity` and survive pruning.
  `/api/config` reports `cache_days: null` in that case. The API prunes
  expired rows every minute. Leftover rows from the retired queue are replaced on
  the next upload for the same key.

Upload plausibility check: when a token is issued with a snapshot it also signs a
compact expectation derived from the source tags (the weighted representative ink
colour and a coarse footprint of where the sources have ink). On upload the server
rejects (422) a PNG that does not look like a synthesized mark for those sources:

- **Colour**: every inked pixel must be white blended toward the expected colour.
- **Footprint**: ink must lie inside the union of the source tags (with a small margin).
- **Stroke-width signature**: the renderer draws thick strokes of a characteristic
  width; thin text, photos, noise, gradients and large solid blocks or letters fall
  outside it, as do scattered specks.

Honest limit: the server cannot recompute the synthesis, so a determined attacker
who can render thick single-colour shapes in the right place and colour can still
pass. The check raises the cost from "any image" to "a plausible fake for a recipe
the server issued". A possible mitigation is a sampled background recompute of a
fraction of uploads, deleting the rows that differ.

Weak devices: a device that cannot build new marks is shown the closest cached
result and the pin moves there, via `GET /api/cached/nearest?latitude=&longitude=`
(404 when nothing has been generated, 422 for out-of-range coordinates). The pin
location of each cached result is stored rounded to about 100 m (three decimals)
in the otherwise unused `payload` column, taken from the signed upload token, and
exposed only for the single nearest result (`center` and `distance_km`), never as
a browsable list of locations.

The source imagery is never downloaded from PostgreSQL for web generation—only
private stored normalized masks/skeletons are read. Full source-photo access remains
solely an ingestion/admin concern.

## Coverage semantics

The map uses globally anchored **Web Mercator squares**, colored blue by usable tag
count. Unlike equal latitude/longitude intervals, these remain square in the flat
map view. Local cells have a fixed size of roughly 2.45 km in projected coordinates
(ground distances vary with latitude), so ordinary zooming does not regroup the same
samples into new squares. Only wide overview viewports coarsen the grid to bound
payload size; the legend explicitly labels this grouped overview. Polar data beyond the map's
Mercator latitude limit is not rendered. Density uses four
classes (1–9, 10–49, 50–149, 150+ tags). There are no individual graffiti markers.

Cells indicate **observed data**, not geographic areas guaranteed to have enough
nearby tags. The generation endpoint makes the definitive availability check.
Coverage supports antimeridian viewports, coarsens large views to bound cell counts,
and has a 60-second bounded in-process HTTP cache. New ingestion appears on the next
refresh. Aggregation currently runs against PostGIS for cache misses; at large
dataset/traffic sizes, replace this with precomputed aggregates/vector tiles without
changing the public privacy boundary. No convex hull fills empty gaps.

The default map is OpenFreeMap's public Positron style with provider attribution
rendered by MapLibre. It does not use the community OpenStreetMap tile server.
Review the provider's current policies/availability before launch and override
`WEB_MAP_STYLE_URL` with your chosen compatible public style service if needed.
Provider failures do not prevent manual coordinate input or synthesis.

## Deploy online

Set database credentials and a random `WEB_RATE_LIMIT_SECRET` in `.env` first.
Container services enable production mode and refuse the example/default secret.
For managed databases, use the provider's TLS verification settings and CA certificate.

```powershell
docker compose -f compose.web.yaml build
docker compose -f compose.web.yaml --profile tools run --rm migrate
docker compose -f compose.web.yaml up -d api
```

Use a managed PostgreSQL/PostGIS database or the existing private database. Inside
containers, `.env` must use its reachable hostname (not `127.0.0.1`). Migration
requires a DDL role; runtime services do not. No database or ingestion ports are
published by this Compose file.

The API is bound only to host loopback. Put an HTTPS reverse proxy in front of it.
Enable HSTS at that proxy once HTTPS is correctly configured.
Set a long random `WEB_RATE_LIMIT_SECRET`, shared across replicas. Example generation:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

**Proxy IP handling matters:** the container disables forwarded headers by default.
For a trusted proxy, override its uvicorn command with `--proxy-headers
--forwarded-allow-ips=<actual-proxy-IP>`. Never trust `*` on an internet-reachable API.
Otherwise all visitors may share the proxy's rate-limit bucket. Enforce body/header
limits, connection/idle timeouts, and broader anti-abuse controls at the proxy too.
Disable query-string access logging there to minimize stored viewport/location data.

Containers run non-root, read-only, without Linux capabilities, with CPU/memory
limits and ephemeral scratch space. Synthesis CPU cost is borne by visitors'
browsers, so the API is light; scale replicas for request volume only. Do not mount originals or ingestion directories into API containers.

Example grants, after migrations, for an existing runtime role `graffiti_web`
(adjust schema/database names and provision credentials separately):

```sql
GRANT USAGE ON SCHEMA public TO graffiti_web;
GRANT SELECT (id, latitude, longitude, location)
    ON graffiti_photos TO graffiti_web;
GRANT SELECT (photo_id, processing_version) ON current_extractions TO graffiti_web;
GRANT SELECT (photo_id, tag_index, normalized_png, skeleton_png,
              average_stroke_width_px, dominant_color_rgb, graph_usable)
    ON graffiti_tags TO graffiti_web;
GRANT SELECT, INSERT, UPDATE, DELETE ON web_generations, web_rate_limits TO graffiti_web;
```

Do **not** grant access to `original_assets`, `photo_sources`, `ingestion_errors`,
or extraction summaries. The web migration and runtime roles should be different.
Back up the database, test restoration, monitor latency/cache/storage,
and add a source-rights/takedown procedure before a public launch. Removing a source
must also revoke affected cached snapshots/results; automatic revocation is not
implemented. PostgreSQL/WAL backups can retain historical bytes.

## Verification

```powershell
python -m pytest -q
```

Web tests require the web requirements plus `pytest` and a compatible FastAPI test
client transport (`httpx`/`httpx2`, depending on the installed Starlette version).
Cache SQL integration tests are opt-in: set `GRAFFITI_TEST_DATABASE_URL` to a
**disposable** database, then run `tests/test_web_postgres.py`. Tests create their
own random schema. Never point integration tests at production.

In `web/`, run `npm run build` and `npm audit`. Manual acceptance checks: place a
pin, vary the sample count, generate twice, inspect the cache-hit response, confirm the
second visit reuses the cached engine download, check mobile/keyboard entry, and confirm
the network inspector contains no source imagery or private input payloads.
