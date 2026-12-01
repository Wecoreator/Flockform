# Run the whole project in Docker from PyCharm (Windows)

The recommended local setup now runs **everything in containers**:

| Service | What it runs | Lifetime |
| --- | --- | --- |
| `db` | PostgreSQL 16 + PostGIS | Persistent |
| `init` | Extraction/web schemas and restricted database roles | Exits successfully after setup |
| `api` | FastAPI + the built React/MapLibre website | Persistent |
| `worker` | Cached, queued CPU synthesis | Persistent |
| `ingestion` | Detector, CLIP, segmentation, extraction storage | Run a private batch when needed |
| `synthesis` | Optional private CLI synthesis from stored tags | Run when needed |

Ingestion is intentionally **not a permanently running web service**: there is no
browser upload endpoint. Run it after adding photos to the private input folder.
Existing hashes skip inference; models are reused throughout each batch. The public
CPU worker remains running and processes generation requests from the website.

The frontend is built inside the web image. You do **not** need local Python, pip,
Node.js, npm, or a local PostgreSQL installation for this workflow.

## 1. Prerequisites

1. On Windows x86-64/AMD64, install/update Docker Desktop with the **WSL 2 backend**
   and Linux containers. The selected PostGIS image is an AMD64 image.
2. Start Docker Desktop and wait for its engine to be running.
3. Open this repository in PyCharm.
4. Open PyCharm's **Terminal** at the project root; use PowerShell.
5. Verify the engine:

```powershell
docker version
docker compose version
docker info
```

`docker version` must include a working **Server** section. If the engine reports
an error or a missing named pipe, fix/start Docker Desktop before continuing.
The Docker/Services integration in PyCharm depends on your edition/plugins; the
terminal workflow below works regardless of that integration.

CPU ingestion is memory-intensive and slow. Allow roughly **16–20 GB** for Docker
when possible, plus enough disk space for model downloads, images, originals,
database backups, and the GPU image if used. These are starting recommendations,
not measured guarantees; reduce concurrency or use the GPU option if needed.
With WSL2, resource limits may be controlled through Windows `.wslconfig` rather
than Docker Desktop's sliders. Consult Docker's current WSL2 resource guidance.

## 2. Generate configuration safely

In the PyCharm terminal:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\docker\setup-env.ps1
```

This creates **`.env.docker`** with separate random passwords and a rate-limit
secret. It does not overwrite an existing `.env.docker`, change your old `.env`,
or touch any database. Keep this file private and backed up; do not commit it.

Open `.env.docker` in PyCharm and review:

- `IMAGES_DIR=./data/images`: the existing private photo folder. For another Windows
  folder, use a Docker-readable path such as `C:/Users/Paul/Pictures/Graffiti`.
- `WEB_PORT=8000`: change if occupied.
- `WEB_MAX_RADIUS_KM=10`: maximum distance from a pin; not an unlimited nearest search.
- Database defaults: database `graffiti_results`, admin role `graffiti_admin`.

Make sure the image directory exists before running ingestion. It is mounted
**read-only only into ingestion**. It is not copied into images or mounted into
the website/API/synthesis containers.

**Existing data:** this stack creates a new named Docker database volume. It does
not import, delete, replace, or connect to your existing local database. If you
already have ingested data, back it up and plan an explicit import before doing
heavy re-ingestion. Do not copy a Windows PostgreSQL data directory into the Linux
container; use PostgreSQL logical backup/restore with compatible versions instead.

## 3. Build and start the website, database, and worker

```powershell
docker compose --env-file .env.docker up -d --build
```

The first build downloads frontend/Python dependencies and database images.
Startup is ordered: healthy PostGIS → successful schema/role initialization →
API and CPU worker. `init` exiting with code **0** is expected, not a failure.

Check status and logs:

```powershell
docker compose --env-file .env.docker ps -a
docker compose --env-file .env.docker logs --tail 100 init api worker
```

Open **http://localhost:8000** (or your configured `WEB_PORT`). The map uses the
public OpenFreeMap service. With a fresh database, no areas are colored yet;
local generation correctly reports insufficient data until ingestion completes.

The database is not published to the host by default. Runtime containers use
`db:5432` internally and restricted roles—never the admin password. The API cannot
read original photo bytes, filenames, source paths, or extraction summaries.

## 4. Ingest your photos — CPU option

Keep `flockform/config.yaml` open in PyCharm. Its default paths already match the mounts:
`../data/images` and `../runs`, relative to `/app/flockform/config.yaml` inside Docker.
Keep `debug: false` for normal ingestion.

After adding photos to the configured image folder:

```powershell
docker compose --env-file .env.docker run --rm --build ingestion
```

This builds a separate **CPU inference image**, downloads the pinned model
revisions to the persistent `model_cache` volume, and processes the batch. The
originals and extractions go to PostgreSQL. No synthesis runs during ingestion.
After a later batch, use the same command: already processed content is cached.

For a specific photo (use the **container path**, not `C:\...`):

```powershell
docker compose --env-file .env.docker run --rm ingestion /app/data/images/photo.jpg
```

The process exits after the batch. `--rm` removes the temporary container, **not**
the database or model cache. Empty input folders and failed explicit-file jobs
produce a nonzero exit code. Batch failures remain recorded in ingestion logs and
the database; do not assume every input succeeded from a batch exit alone.

Initial model downloads require outbound internet access and can be large. The
model cache survives container recreation. There is no browser ingestion access.

## 5. Ingest with an NVIDIA GPU — optional, recommended if available

Requirements: compatible NVIDIA GPU, a recent Windows NVIDIA driver supporting
CUDA 12.6, WSL2, and Docker Desktop GPU support. Only **BiRefNet segmentation** uses
the GPU in the current pipeline; the existing detector/CLIP path remains CPU-based.
Non-NVIDIA hardware should use the CPU option.

Build and check GPU access before a large batch:

```powershell
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml build ingestion
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml run --rm --no-deps --entrypoint python ingestion -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected')"
```

Do not proceed expecting acceleration if this prints `False`. Fix driver/WSL/Docker
GPU support first; a CUDA-enabled image does not provide a host GPU driver.

Then run ingestion with the override:

```powershell
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml run --rm ingestion
```

Use **both `-f` files every time** you want GPU ingestion. The base file uses the
CPU image. The GPU image installs a matched PyTorch/torchvision CUDA 12.6 wheel
pair from the official repository; it does not require CUDA toolkit installation
inside your local PyCharm interpreter. API and synthesis remain CPU-only.

## 6. Use the website

1. Wait for ingestion to finish.
2. Reload the website or move the map; coverage refreshes within about 60 seconds.
3. Click an area to place a pin, or type latitude/longitude.
4. Choose the sample count. These are **tags**, not distinct photographs.
5. Click **Generate average graffiti**.
6. Repeat the same request to reuse the cache; download or share the result.

Usable EXIF GPS is needed for map coverage. Photos without GPS can be stored and
used by the private batch CLI, but do not appear in location generation. If fewer
than 50 usable local tags are available, lower the sample count (minimum 3) or
select another location. No arbitrary geographic expansion occurs.

The browser receives coarse coverage polygons and **generated PNGs only**, never
original photos, source masks, graphs, or ingestion job data.

## 7. Private standalone synthesis — optional

You normally do not need this: the persistent `worker` handles the website.
The `synthesis` tool preserves the existing private CLI workflow in a container:

```powershell
docker compose --env-file .env.docker run --rm synthesis --latitude 52.52 --longitude 13.40
```

Or use IDs printed by ingestion:

```powershell
docker compose --env-file .env.docker run --rm synthesis --photo-ids 42 43 44
```

CLI output is written under `/app/runs` in the private `synthesis_output` volume.
To copy it out, retain a named tool container until copying finishes:

```powershell
docker compose --env-file .env.docker run --name graffiti-cli-output synthesis --photo-ids 42 43 44
New-Item -ItemType Directory -Force .\runs\docker-synthesis
docker cp graffiti-cli-output:/app/runs/. .\runs\docker-synthesis
docker rm graffiti-cli-output
```

Use valid IDs from your database and a unique container name if one already exists.
`docker rm` here targets only the explicitly named finished tool container; it does
not remove volumes. The CLI follows existing selection semantics, including its
unbounded nearest-source location search; only the **public web API** enforces the
locality cap. CLI files/reports are private and are never served by the website.

## 8. Manage containers through PyCharm

If Docker support is available in your PyCharm installation:

1. **Settings → Build, Execution, Deployment → Docker**: add Docker Desktop and test
   the connection (names may vary by PyCharm version).
2. Open **Services** and expand Docker/Compose to inspect `db`, `api`, and `worker`.
3. Use the container log panels for troubleshooting.
4. Optionally add a Docker Compose Run Configuration for `compose.yaml` selecting
   `db`, `init`, `api`, and `worker`. Configure **`.env.docker` as the Compose
   interpolation environment file**, equivalent to `--env-file .env.docker`.
   Do not confuse this with setting an application's environment variables.
5. If your UI lacks that option, use the terminal commands above; they are the
   authoritative workflow and do not require a local Python run configuration.

Do not launch `flockform/main.py` through a local `.venv` to run this stack. PyCharm is
the editor, terminal, and container manager; Docker runs the applications.
For Python debugging, a Docker Compose interpreter may require IDE helper mounts
and development-only overrides because these runtime filesystems are read-only.
Those IDE/version-specific debugger changes are optional; the commands above do
not depend on them. Rebuild images when source code changes—the normal stack does
not mount the whole repository or install debugger helpers into production containers.

### Optional: PyCharm database viewer

To enable a **localhost-only** database port on 5433:

```powershell
docker compose --env-file .env.docker -f compose.yaml -f compose.database-access.yaml up -d
```

In PyCharm's Database panel (if available), add PostgreSQL:

- Host: `localhost`, port: `5433`.
- Database: `graffiti_results` (or your `POSTGRES_DB`).
- User/password: `POSTGRES_USER` / `POSTGRES_PASSWORD` from `.env.docker` for private
  administration. Do not embed them in application code or public run configs.

These are administrator credentials. Use the restricted web role if you only need
to inspect job/cache tables. Never publish PostgreSQL to the internet. Subsequent
Compose operations without this override can remove the host-port binding; the
database itself remains in its volume.

## 9. Updating, stopping, and persistence

Rebuild/recreate the normal stack after application/frontend changes:

```powershell
docker compose --env-file .env.docker up -d --build
```

Rebuild ingestion after its code/dependencies change, choosing CPU or GPU as above.
Configuration is mounted read-only from `flockform/config.yaml`; restart the affected
services after editing it. Bump `SYNTHESIS_VERSION` for result-affecting synthesis
changes so old cached outputs are not reused as new ones.

```powershell
docker compose --env-file .env.docker restart api worker
docker compose --env-file .env.docker logs -f api worker
docker compose --env-file .env.docker down
```

`down` stops/removes containers and the network but **preserves named volumes**:

- `postgres_data`: originals, extractions, job queue, cached generated PNGs.
- `model_cache`: downloaded model files.
- `ingestion_output`: private debug output if explicitly enabled.
- `synthesis_output`: private standalone CLI results.

**Never add `-v` to `down` unless you deliberately want to delete those volumes.**
Do not regenerate passwords casually: PostgreSQL initialization variables only
apply to a fresh volume. Keep the original `.env.docker`. Deliberate runtime-role
password rotation requires rerunning `init` with admin access and recreating the
affected containers; changing the admin password requires explicit PostgreSQL
administration, not simply editing an environment variable.

## 10. Database backups (without PowerShell binary redirection)

Keep backups private: they contain original images. Example from PyCharm terminal:

```powershell
New-Item -ItemType Directory -Force .\data\database_backups
docker compose --env-file .env.docker exec db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f /tmp/graffiti.backup'
docker compose --env-file .env.docker cp db:/tmp/graffiti.backup .\data\database_backups\graffiti.backup
```

`pg_dump` creates a consistent logical backup while the database is running. Keep
dated filenames/copies rather than overwriting your only backup. Do not use binary
`pg_dump > file` redirection in Windows PowerShell; it can corrupt binary output.
Back up `.env.docker` securely too and test restoration into a **separate** database.
Containerizing an existing database requires an explicit backup/restore plan;
legacy-schema migration remains the explicit procedure in `DATABASE.md`.

### Optional: import an existing database without overwriting this one

If you already have a **compatible PostgreSQL custom-format backup** from your
old database, you can restore it into a separate new database in this container.
Back up the current Docker database first. Use a new, unused name such as
`graffiti_imported`; `createdb` should fail rather than overwrite an existing name.
Use compatible PostgreSQL/PostGIS versions—do not assume a newer-major database
can be restored into PostgreSQL 16, and never change the database image's major
version on an existing data volume as an "upgrade".

```powershell
docker compose --env-file .env.docker stop api worker
docker compose --env-file .env.docker cp .\data\database_backups\existing.backup db:/tmp/existing.backup
docker compose --env-file .env.docker exec db sh -c 'createdb -U "$POSTGRES_USER" graffiti_imported'
docker compose --env-file .env.docker exec db sh -c 'pg_restore --single-transaction --exit-on-error --no-owner --no-privileges -U "$POSTGRES_USER" -d graffiti_imported /tmp/existing.backup'
```

If restore fails, stop and inspect the error; the single transaction rolls back
the restore, and the other databases remain untouched. Do not run ingestion during
this maintenance step.

After a successful restore, set `POSTGRES_DB=graffiti_imported` in `.env.docker`,
then initialize the current schemas/grants and point the services to it:

```powershell
docker compose --env-file .env.docker run --rm --no-deps init
docker compose --env-file .env.docker up -d
```

If `init` reports a **legacy schema**, follow the explicit backup/migration procedure
in `DATABASE.md` first, using the private admin tool container. Do not bypass that
check or discard the old database. Only the fresh/restored target should be migrated.
The original local database and the previous Docker database are retained; switching
`POSTGRES_DB` selects the active database rather than deleting either one.

## Troubleshooting

- **Docker server/named-pipe error:** start Docker Desktop, select Linux containers,
  verify WSL2, then retry `docker info`.
- **`init` fails:** inspect `docker compose --env-file .env.docker logs init db`;
  do not delete the database volume to hide an error.
- **Image mount error:** check `IMAGES_DIR` exists and Docker Desktop can access it.
- **CUDA unavailable:** verify the GPU smoke check, driver, WSL2 support, and that
  both Compose files were used.
- **CPU ingestion killed / exit 137:** likely insufficient container/WSL memory.
  Check logs and allocated memory before changing the 12 GB ingestion limit.
- **No colored coverage:** verify usable geotagged tags were stored, wait for the
  coverage cache, and pan/reload the map. Not all detected shapes pass usability checks.
- **Insufficient nearby data:** choose fewer samples or a covered location.
- **Port occupied:** change `WEB_PORT`, recreate `api`, and use the new URL.
- **Source/model download fails:** inspect ingestion logs and outbound access to
  Hugging Face/PyTorch registries; retain the model cache.

For public deployment, put an HTTPS reverse proxy in front of the loopback-bound
API, configure trusted proxy IPs/rate limiting, backups, monitoring, and source
rights/takedown procedures. See `WEB.md`. The full Compose setup is a local/single-host
baseline, not a substitute for production operations or an HA database.
