# Development guide

How to work on Flockform locally: the website, the Python package, tests and linting. For what
the code does, see [ALGORITHM.md](ALGORITHM.md).

## Repository layout

| Path | What it is |
| --- | --- |
| `flockform/` | Python package, split by concern (see below). |
| `flockform/config.py`, `config.yaml`, `environment.py` | Shared configuration: the default pipeline config and its loader, and the `.env` loading. |
| `flockform/ingestion/` | GPU ingestion library: `ReferencePipeline`, `IngestionService`, and the stages in `ingestion/stages/`. Needs the `ingestion` extra. |
| `flockform/masks/` | Pure numpy/OpenCV helpers shared by ingestion and synthesis: skeleton and tag metrics. |
| `flockform/storage/` | PostgreSQL/PostGIS: `database.py` (`ExtractionStore`, identity), `schema.py`, `asset_storage.py`, `mapillary_storage.py`, `image_metadata.py`. |
| `flockform/synthesis/` | Location-weighted synthesis: `service.py`, the `cli.py` command, the graph modules and `browser.py` / `recipe.py` for the browser. |
| `flockform/web/` | `export_static.py` (static export), `static_selection.py` (Python reference for the browser's selection), `bundle.py` (Pyodide code bundle), `demo_data.py` (synthetic data). |
| `flockform/crawler/` | Mapillary crawler (`flockform-crawl`): `discovery/`, `worker/`, `monitoring/`. Needs the `crawler` extra. See [CRAWLER.md](CRAWLER.md). |
| `areas/`, `deploy/`, `scripts/` | Crawler area configs, deployment files (Docker, bundle and host setup), and the area generator. See [AREAS.md](AREAS.md) and [CRAWLER_DEPLOYMENT.md](CRAWLER_DEPLOYMENT.md). |
| `web/` | The website: Vite, React, MapLibre, TypeScript. |
| `web/src/data.ts` | TypeScript port of the coverage and candidate selection. |
| `web/src/synth/` | Web Worker that runs Python in Pyodide, device check, progress stages. |
| `web/demo-data/` | Small committed data set so the site runs without a database. |
| `tests/` | pytest suite; `tests/crawler/` covers the crawler. |
| `docs/` | Documentation. |

## Python environment

Python 3.12 or 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"                # base package + pytest + ruff
pip install -e ".[ingestion,dev]"      # everything, including the GPU stack
pip install -e ".[dev,crawler,monitor]"   # crawler work: flockform-crawl and its terminal monitor
```

The base install is enough for synthesis, the static export and almost all tests. The
`ingestion` extra adds PyTorch, Transformers and friends; the tests that need PyTorch skip
themselves when it is missing.

Console scripts defined in `pyproject.toml`: `flockform-synthesize` (`flockform.synthesis.cli`),
`flockform-export` (`flockform.web.export_static`) and `flockform-crawl` (`flockform.crawler.cli`, see
[CRAWLER.md](CRAWLER.md#12-cli-reference)). Ingestion has no console script; it is a
library (see [INGESTION.md](INGESTION.md)).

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
  The crawler's own PostGIS tests use `GRAFFITI_TEST_DATABASE_URL` or the Compose stack
  `deploy/compose.test.yaml`; see [CRAWLER.md](CRAWLER.md#14-validation-and-testing).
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

- If `web/public/data/index.json` exists (the real export, which is committed to the repository) it is used.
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
| Python modules used by synthesis (`SYNTHESIS_MODULES` and `SYNTHESIS_PACKAGES` in `flockform/web/bundle.py`) | The production build packages the current source automatically; Python must be available on PATH (or set `FLOCKFORM_PYTHON`). For the development server, regenerate the data bundle and reload. Bump `SYNTHESIS_VERSION` in `flockform/synthesis/recipe.py` when graph construction, synthesis or rendering semantics change. |
| Extraction (ingestion) behaviour | Bump `EXTRACTION_ALGORITHM_VERSION` in `flockform/storage/database.py` so stored results are not reused as if nothing changed. |
| `web/src/data.ts` or `flockform/web/static_selection.py` | Change both and run `npm test`; they must stay identical. |

To refresh the demo data bundle for the development server:

```bash
python -m flockform.web.export_static --demo --out web/demo-data
```

### README pipeline figures

The step images in the README (`docs/pipeline/ingestion/` and `docs/pipeline/synthesis/`, one
image per numbered step) come from the pipeline's own intermediate outputs, drawn by
`scripts/pipeline_figures.py`. Ingestion needs the `ingestion` extra (CPU is enough, about three
minutes a photo) and draws one row per photo; synthesis reads the static site data:

```bash
# a new example photo: re-encode the pixels only, which drops EXIF, GPS and XMP
python scripts/pipeline_figures.py strip-exif --photo ORIGINAL.jpg --out docs/pipeline/example-NAME.jpg
python scripts/pipeline_figures.py ingestion --device cpu --out-dir docs/pipeline/ingestion \
    --photo docs/pipeline/example-wall.jpg --photo docs/pipeline/example-pavement.jpg
python scripts/pipeline_figures.py synthesis --lat 52.4993 --lon 13.3792 --count 20 \
    --out-dir docs/pipeline/synthesis
```

Add `--work-dir DIR` to keep the raw artifacts, and `--work-dir DIR --reuse` to redraw the
ingestion images without running the models again.

Never commit an original photo: only the `strip-exif` output.

## PyCharm notes

- Use the project virtual environment (Python 3.12 or 3.13) and set the working directory of
  Python run configurations to the repository root, so `flockform/config.yaml` and `.env`
  resolve.
- Suggested run configurations (module name, not script path):

  | Name | Module | Parameters |
  | --- | --- | --- |
  | Synthesis at a point | `flockform.synthesis.cli` | `--config flockform/config.yaml --latitude 52.52 --longitude 13.40` |
  | Static export | `flockform.web.export_static` | `--out web/public/data` |

  Ingestion has no run configuration of its own: it runs inside the deployment that imports
  `flockform.ingestion`.
- An npm run configuration on `web/package.json` with the `dev` script replaces the
  terminal for the frontend.
- Progress bars are written to stderr even when the console is not a TTY; enable terminal
  emulation for smoothly updating bars.
- Not every message in the logs is a problem. A MapLibre worker request must return 200 with a
  JavaScript MIME type (a 404 there is a build problem). Source-map and DevTools metadata 404s
  from browser extensions are not app errors.
