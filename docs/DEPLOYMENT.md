# Deployment guide

The website is a static site. There is no server, queue or database at runtime: the data are
JSON files, the selection logic is TypeScript, and the synthesis is Python running in the
visitor's browser (Pyodide in a Web Worker). It is deployed to GitHub Pages, but any static
host works.

```mermaid
flowchart LR
    DB[(PostGIS)] -- "npm run export" --> D[web/public/data/]
    D --> B["npm run build<br/>(Vite)"]
    P[Pyodide runtime + wheels] --> B
    B --> DIST[web/dist/]
    DIST -- "GitHub Actions" --> PAGES[GitHub Pages site]
```

## 1. Export the data

The export reads the database and writes the files the site needs. It is the only step that
needs database access. The database is filled by ingestion; to collect Mapillary photos for an
area at scale, use the crawler ([CRAWLER.md](CRAWLER.md), with deployment steps for its workers in
[CRAWLER_DEPLOYMENT.md](CRAWLER_DEPLOYMENT.md)). This guide covers only the static site.

```bash
pip install -e .                     # the base package is enough
cp .env.example .env                 # then set DATABASE_URL
cd web
npm run export
```

`npm run export` runs `python -m flockform.web.export_static --out web/public/data` from the
repository root, so it uses whichever `python` is first on your `PATH`; activate the virtual
environment that has `flockform` installed first. You can also run the command directly, or
use the installed script `flockform-export --out web/public/data`.

If tags were added by areas registered before the CLIP gate's hard negatives existed, first
run `flockform-crawl regate --apply` (needs the `crawler` extra and write access). It removes
pedestrians and painted bike-lane symbols from the stored tags; see
[CRAWLER.md](CRAWLER.md#12-cli-reference).

### Settings

| Setting | Where | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | environment or `.env` | PostgreSQL URL. Required. A read-only role is enough (see [DATABASE.md](DATABASE.md#roles-and-privileges)). |
| `FLOCKFORM_CONFIG` | environment | Path to the pipeline config. Default: the packaged `flockform/config.yaml`. |
| `FLOCKFORM_MAX_RADIUS_KM` | environment | Maximum distance from a pin in kilometres, `0 < x <= 1000`. Default 10. |
| `FLOCKFORM_MAP_STYLE_URL` | environment | HTTPS URL of a MapLibre style. Default `https://tiles.openfreemap.org/styles/positron`. |
| `--coordinate-decimals N` | command line | Decimals kept for photo coordinates. Default 4 (about 11 m). `0` disables rounding; do not publish unrounded data. |
| `--out DIR` | command line | Output directory. Default `web/public/data`. |
| `--demo` | command line | Write a tiny synthetic data set without a database, for example `--demo --out web/demo-data`. |

The default sample count (50) and the synthesis settings (`distance_scale_km`,
`distance_weight_floor`, `seam_gap_px`, `selection_seed`, ...) are read from the
`average_tag_weighted_graph` section of the config and written to `config.json`. Visitors
can choose 3 to 100 samples.

### Output

```
web/public/data/
  index.json                one entry per photo with a usable tag, and the tag list
  masks/10-<x>-<y>.json     mask shards, one per zoom-10 map tile
  config.json               sample count, radius, map style, synthesis settings, code file name
  code-<digest>.zip         the Python modules run in the browser
```

The export deletes old shards and old `code-*.zip` files in the output directory before it
writes new ones. The website build also regenerates the code zip from the current source in its
output directory, without changing the exported data. Python must be available on PATH, or set
`FLOCKFORM_PYTHON` to its executable. Commit `web/public/data/` to `master` so the deployment workflow can build
the site with the current public data.

Check the printed summary (photo, tag and shard counts and file sizes). A site typically
downloads well under 1 MB of mask data per generated mark, plus the engine described below.

## 2. Build

```bash
cd web
npm ci
npm run build
```

`npm run build` runs `npm run vendor` first (copies the Pyodide runtime and wheels into
`web/public/pyodide/<version>/`, with checksum verification), then type-checks and builds
with Vite into `web/dist/`. The build fails with a clear message if
`web/public/data/index.json` is missing, unless you opt into the demo data.

Preview the production build locally with `npm run preview` (serves at
`http://127.0.0.1:4173/Flockform/`).

### Build environment variables

| Variable | Effect |
| --- | --- |
| `FLOCKFORM_BASE` | URL path the site is served from. Default: `/Flockform/` for `build` and `preview`, `/` for `dev`. |
| `FLOCKFORM_DEMO` | `1` builds with the committed demo data in `web/demo-data/` instead of `web/public/data/`. |

### Base path

The default `/Flockform/` matches `https://<user>.github.io/Flockform/`. If you publish
elsewhere, set the base at build time. Leading and trailing slashes are normalized.

```bash
FLOCKFORM_BASE=/ npm run build                  # root of a domain or user site
FLOCKFORM_BASE=/my-fork/ npm run build          # a fork named my-fork
```

```powershell
$env:FLOCKFORM_BASE = "/"; npm run build
```

For GitHub Actions, configure a different base path in the deployment workflow if needed.

## 3. Deploy to GitHub Pages

Push changes to `master`. The Pages workflow builds the site from the committed data and
publishes its build artifact. It can also be started manually from the Actions tab.

One-time repository setting:

1. Open the repository on GitHub, **Settings, Pages**.
2. Under **Build and deployment**, set **Source** to **GitHub Actions**.

The site is then served at `https://<user>.github.io/<repository>/` after a minute or so.
The workflow publishes the generated files directly without Jekyll.

## 4. The data-update loop

When you have ingested more photos or changed settings:

1. Ingest ([INGESTION.md](INGESTION.md)).
2. Export: `cd web && npm run export`.
3. Look at the export summary and, if you like, `npm run preview` to check a few places.
4. Commit the updated `web/public/data/` files and push to `master` to deploy.

Because the code bundle's file name contains a digest, browsers pick up new Python code
without stale caches. Visitors who share links (`?lat=...&lon=...&n=...`) get a different
image after a data update if the selected tags change; that is expected (see
[Determinism](ALGORITHM.md#6-determinism)).

## What gets published, and what does not

Published in `data/`: the numeric photo id, the photo position rounded to about 11 m, and per
tag the normalized mask, the skeleton and the dominant colour. **Never published**: original
photos, file names, source paths, EXIF, timestamps, camera data, extraction summaries,
rejected tags, or the database. The export queries select only those columns. Still, treat
everything in `data/` as public, including positions of areas with very few photos.

Visitors' pins never leave their browser. The only third party contacted at runtime is the
map tile provider (OpenFreeMap by default), which sees map requests. The Pyodide runtime and
wheels are served by your own site, not a CDN, which also allows a strict content security
policy.

## Hosting elsewhere

Copy `web/dist/` to any static file host. Requirements:

- serve `.json` as `application/json` and `.wasm` as `application/wasm`;
- allow the site to load Web Workers and WebAssembly from its own origin;
- keep the base path consistent with `FLOCKFORM_BASE`.

GitHub Pages limits published sites to about 1 GB and individual files to 100 MB; the engine
is about 27 MB and the data grow with the number of tags, so large data sets may need another
host.

## Troubleshooting

- *"No data found: web/public/data/index.json is missing"* during the build: run
  `npm run export`, or build with `FLOCKFORM_DEMO=1`.
- *Blank page or 404 for assets after deploying*: the base path does not match the URL. Set
  `FLOCKFORM_BASE` and rebuild.
- *`npm run export` cannot import `flockform` or `psycopg`*: the `python` on your `PATH` is
  not the environment where you ran `pip install -e .`.
- *Site still shows old data*: wait for GitHub Pages to finish, and hard-reload. Check the
  `generated_at` field in `data/config.json` on the live site.
- *First generation is slow*: the browser downloads the engine (about 27 MB) once, then
  caches it. Later runs start faster.
