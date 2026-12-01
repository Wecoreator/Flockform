# Development guide

How to work on Flockform locally: the website, the Python package, tests, linting, and the
optional Docker setup. For what the code does, see [ALGORITHM.md](ALGORITHM.md).

## Repository layout

| Path | What it is |
| --- | --- |
| `flockform/` | Python package: ingestion pipeline, database access, selection, synthesis, static export. |
| `flockform/config.yaml` | Default configuration for all stages. |
| `flockform/web/` | `export_static.py` (static export), `static_selection.py` (Python reference for the browser's selection), `bundle.py` (Pyodide code bundle), `demo_data.py` (synthetic data). |
| `flockform/deployment/` | Container entry points: `bootstrap.py` (schema and roles), `run.py` (builds `DATABASE_URL` from `PG*` variables). |
| `web/` | The website: Vite, React, MapLibre, TypeScript. |
| `web/src/data.ts` | TypeScript port of the coverage and candidate selection. |
| `web/src/synth/` | Web Worker that runs Python in Pyodide, device check, progress stages. |
| `web/demo-data/` | Small committed data set so the site runs without a database. |
| `tests/` | pytest suite. |
| `docs/` | Documentation. |

## Python environment

Python 3.12 or 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"                # base package + pytest + ruff
pip install -e ".[ingestion,dev]"      # everything, including the GPU stack
```

The base install is enough for synthesis, the static export and almost all tests. The
`ingestion` extra adds PyTorch, Transformers and friends; the tests that need PyTorch skip
themselves when it is missing.

Console scripts defined in `pyproject.toml`: `flockform-ingest`, `flockform-synthesize`,
`flockform-export`, `flockform-pipeline`.

## Tests

```bash
pytest -q                 # Python tests; run from the repository root
ruff check .              # lint (configuration in pyproject.toml)
cd web && npm ci && npm test
```

- `npm test` (`web/scripts/check-selection.mjs`) checks that the TypeScript selection and
  coverage code in `web/src/data.ts` gives the same results as the Python reference. It runs
  the `.ts` file directly, so it needs Node 22.6 or newer, and it calls Python from the
  repository root. Set `FLOCKFORM_PYTHON` to the interpreter that has `flockform` installed
  (default: `python`):

  ```bash
  FLOCKFORM_PYTHON=/path/to/.venv/bin/python npm test                       # Linux/macOS
  $env:FLOCKFORM_PYTHON = "C:\Projects\Flockform\.venv\Scripts\python.exe"; npm test   # PowerShell
  ```
- PostgreSQL tests are opt-in. See [DATABASE.md](DATABASE.md#tests-against-a-real-database).
- `npm run build` type-checks (`tsc --noEmit`) and builds. Without exported data it needs
  `FLOCKFORM_DEMO=1`.

## The website

```bash
cd web
npm ci
npm run dev        # http://127.0.0.1:5173/
```

Node 22 or newer. `npm run dev` first runs `npm run vendor`
(`web/scripts/vendor-pyodide.mjs`), which copies the Pyodide runtime into the git-ignored
`web/public/pyodide/<version>/` and fetches the four Python wheels the synthesis needs
(numpy, OpenCV, Pillow, tqdm). The wheels are taken from `node_modules` when present and
otherwise downloaded from jsDelivr, with checksum verification; so the first run needs
network access.

Data for the site:

- If `web/public/data/index.json` exists (a real export, git-ignored) it is used.
- Otherwise the dev server serves the committed demo data from `web/demo-data/` (three
  places in Berlin, two photos each, two synthetic tags per photo). This is what makes `npm run dev`
  work without a database. Set `FLOCKFORM_DEMO=1` to force the demo data even when a real
  export exists.

Dev server URLs use base `/`; builds and `npm run preview` use `/Flockform/` unless
`FLOCKFORM_BASE` is set (see [DEPLOYMENT.md](DEPLOYMENT.md#base-path)).

### Editing

| You changed | What to do |
| --- | --- |
| React, CSS, TypeScript in `web/src/` | Save; Vite reloads the browser. |
| Python modules used by synthesis (see `SYNTHESIS_MODULES` in `flockform/web/bundle.py`) | The browser runs a zip built by the export. Rebuild the data (`npm run export`, or regenerate the demo data) and reload. Bump `SYNTHESIS_VERSION` in `flockform/browser_recipe.py` when graph construction, synthesis or rendering semantics change. |
| Extraction (ingestion) behaviour | Bump `EXTRACTION_ALGORITHM_VERSION` in `flockform/database.py` so stored results are not reused as if nothing changed. |
| `web/src/data.ts` or `flockform/web/static_selection.py` | Change both and run `npm test`; they must stay identical. |

Regenerate the committed demo data after changing the synthesis modules, so the bundled
code zip matches the source:

```bash
python -m flockform.web.export_static --demo --out web/demo-data
```

## PyCharm notes

- Use the project virtual environment (Python 3.12 or 3.13) and set the working directory of
  Python run configurations to the repository root, so `flockform/config.yaml` and `.env`
  resolve.
- Suggested run configurations (module name, not script path):

  | Name | Module | Parameters |
  | --- | --- | --- |
  | Ingestion, waiting | `flockform.ingestion_worker` | `--config flockform/config.yaml --stdin-images` |
  | Ingestion, batch | `flockform.ingestion_worker` | `--config flockform/config.yaml` |
  | Synthesis at a point | `flockform.synthesis_worker` | `--config flockform/config.yaml --latitude 52.52 --longitude 13.40` |
  | Static export | `flockform.web.export_static` | `--out web/public/data` |

  The batch configuration starts processing the configured folder immediately; the waiting
  configuration loads no models until you enter an image path. To type into stdin, enable
  "Emulate terminal in output console" or use the PyCharm terminal.
- An npm run configuration on `web/package.json` with the `dev` script replaces the
  terminal for the frontend.
- Progress bars are written to stderr even when the console is not a TTY; enable terminal
  emulation for smoothly updating bars.
- Not every message in the logs is a problem. A MapLibre worker request must return 200 with a
  JavaScript MIME type (a 404 there is a build problem). Source-map and DevTools metadata 404s
  from browser extensions are not app errors.

## Docker and Compose

`compose.yaml` runs PostGIS, a one-off initialisation service and, on demand, the ingestion
and synthesis tools. Nothing needs to be installed locally except Docker, but the
containers are optional; everything also runs directly in a virtual environment.

| Service | What it does | Lifetime |
| --- | --- | --- |
| `db` | PostgreSQL 16 with PostGIS | persistent |
| `init` | Creates the schema and the two restricted roles | exits with code 0 |
| `ingestion` (profile `tools`) | Detector, CLIP, BiRefNet, writes to the database | run per batch |
| `synthesis` (profile `tools`) | Command-line synthesis from stored tags | run on demand |

Images built from `Dockerfile.ingestion`; containers run read-only, as an unprivileged user,
with all capabilities dropped. The photo folder is mounted read-only into `ingestion` only.

### Prerequisites

Docker Desktop with the WSL 2 backend and Linux containers (the PostGIS image is AMD64),
or Docker Engine on Linux. `docker version` must show a working server. CPU ingestion is
memory-hungry; plan for roughly 16 GB for Docker.

### Set up

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\docker\setup-env.ps1
```

This creates `.env.docker` from `.env.docker.example` with separate random passwords. It
never overwrites an existing file. On Linux or macOS copy `.env.docker.example` to
`.env.docker` and set the three passwords yourself. Review the other settings:

- `IMAGES_DIR` is the photo folder on the host (default `./data/images`). On Windows use
  a path Docker can read, for example `C:/Users/you/Pictures/Graffiti`.
- `POSTGRES_DB` (default `graffiti_results`) and `POSTGRES_USER` (default `graffiti_admin`).

Do not commit `.env.docker`.

### Start the database

```bash
docker compose --env-file .env.docker up -d --build
docker compose --env-file .env.docker ps -a
docker compose --env-file .env.docker logs --tail 100 init
```

`init` exiting with code 0 is expected. The database is not published to the host. To use
a database client from the host, add the localhost-only override (port 5433):

```bash
docker compose --env-file .env.docker -f compose.yaml -f compose.database-access.yaml up -d
```

Use the administrator credentials from `.env.docker`, and never expose this port publicly.

### Ingest (CPU)

```bash
docker compose --env-file .env.docker run --rm --build ingestion
docker compose --env-file .env.docker run --rm ingestion /app/data/images/photo.jpg
```

The second form processes one file; use the **container path**, not a host path. Model
files are cached in the `model_cache` volume. `--rm` removes the temporary container, not
the volumes.

### Ingest (NVIDIA GPU)

Needs an NVIDIA GPU, a recent driver, WSL 2 and Docker GPU support. The override builds a
CUDA 12.6 image and sets `BIREFNET_DEVICE=cuda`; pass both files every time:

```bash
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml build ingestion
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml run --rm ingestion
```

Check GPU access first:

```bash
docker compose --env-file .env.docker -f compose.yaml -f compose.gpu.yaml run --rm --no-deps --entrypoint python ingestion -c "import torch; print(torch.cuda.is_available())"
```

As described in [INGESTION.md](INGESTION.md#devices), the detector and CLIP run on the CPU
unless `proposals.device` is set to `cuda` in `flockform/config.yaml`. The compose file mounts
that config read-only, so editing it on the host takes effect on the next run.

### Synthesis tool

```bash
docker compose --env-file .env.docker run --rm synthesis --latitude 52.52 --longitude 13.40
docker compose --env-file .env.docker run --rm synthesis --photo-ids 42 43 44
```

Output goes to the `synthesis_output` volume under `/app/runs`. This is a developer tool;
the website does not use it.

### Stop and persistence

```bash
docker compose --env-file .env.docker down
```

`down` keeps the named volumes: `postgres_data` (originals and extractions), `model_cache`,
`ingestion_output` and `synthesis_output`. **Never add `-v` unless you intend to delete them.**
Do not regenerate the passwords casually: they are applied only when the data volume is
created. For backups see [DATABASE.md](DATABASE.md#backups).

### Troubleshooting

- *Docker server or named-pipe error*: start Docker Desktop, select Linux containers, check
  `docker info`.
- *`init` fails*: read `docker compose --env-file .env.docker logs init db`. Do not delete
  the volume to hide the error.
- *Image mount error*: check that `IMAGES_DIR` exists and Docker can access it.
- *CUDA unavailable*: check the GPU smoke test and that both compose files were used.
- *Exit 137*: out of memory; raise the WSL or Docker memory limit.
- *Port in use*: for the optional database port, edit `compose.database-access.yaml`.
