# Flockform

Average graffiti tags for any point on a map, computed from geotagged photos.

[![CI](https://github.com/Wecoreator/Flockform/actions/workflows/ci.yml/badge.svg)](https://github.com/Wecoreator/Flockform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Flockform: a map of Berlin with a pin and the generated average tag](docs/screenshot.jpg)

**Live site: <https://wecoreator.github.io/Flockform/>**

Drop a pin on the map. Flockform picks the graffiti tags photographed nearest to that
point, weights them by distance, and builds one new tag that blends their shapes. It is a
creative composite, not a statistical average and not a census of local graffiti. The same
pin and sample count always give the same image.

The whole synthesis runs in your browser. The site is static: there is no server, and your
pin never leaves your device.

Graffiti used by this non-commercial project is not manually reviewed and may contain
offensive or illegal content. Its inclusion is for representation only and does not imply
affiliation with or endorsement of its creators or content.

## How it works

1. **Ingestion (offline, GPU).** Geotagged photos go through a detector for graffiti
   (GroundingDINO), two CLIP checks, and BiRefNet segmentation. Each tag mask is cleaned,
   rotated, scaled onto a 512 x 512 canvas and thinned to a skeleton. Results are stored in
   PostgreSQL/PostGIS.
2. **Export.** Only the tag masks, skeletons and colours, with photo positions rounded to
   about 11 m, are written to static JSON files.
3. **Selection (browser).** For a pin, the nearest photos within 10 km are found, all their
   tags up to the requested count are taken, and each tag gets a weight that decays with
   distance.
4. **Synthesis (browser, Python via Pyodide).** Each skeleton becomes a graph. The graphs
   vote on which left, middle and right parts to combine, the combined graph is relaxed
   towards the ink of all inputs, cleaned up and drawn.

The full description, with parameters and limitations, is in
[docs/ALGORITHM.md](docs/ALGORITHM.md).

## Architecture

```mermaid
flowchart LR
    subgraph private["Private, offline"]
        P[Geotagged photos] --> I["Ingestion<br/>GroundingDINO, CLIP, BiRefNet<br/>(GPU)"]
        I --> DB[("PostgreSQL / PostGIS")]
        DB --> X["flockform-export"]
    end
    X -- "masks, skeletons,<br/>rounded coordinates" --> S["Static files<br/>GitHub Pages"]
    subgraph browser["Visitor's browser"]
        S --> M["Map + selection<br/>(TypeScript)"]
        M --> W["Synthesis<br/>(Python in Pyodide,<br/>Web Worker)"]
        W --> R[PNG]
    end
```

## Quick start

### a) Try the website

Open <https://wecoreator.github.io/Flockform/>, click the map (coloured cells
show where tags exist), then press the generate button. Coordinates and sample count are
available under Advanced settings. The first run
downloads the rendering engine (about 27 MB), which your browser then caches.

### b) Run the site locally with demo data

You need Node.js 22 or newer.

```bash
cd web
npm ci
npm run dev
```

Open <http://127.0.0.1:5173/>. Without a database the dev server uses the small synthetic data
set in `web/demo-data/` (six photos around Berlin). The first start downloads the Python
wheels that run in the browser.

### c) Run the tests

```bash
pip install -e ".[dev]"
pytest

cd web
npm ci
npm test            # needs Python with flockform installed; set FLOCKFORM_PYTHON if needed
```

Python 3.12 or 3.13. `npm test` checks that the TypeScript selection code gives the same
results as the Python reference. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for linting,
editing workflows and PyCharm notes.

### d) Build your own data set (GPU and PostGIS)

The GPU ingestion code is a library, not a command. Use `flockform.ingestion` as a library from
your own worker, which feeds it photos and stores the results in PostgreSQL/PostGIS:

```bash
pip install -e ".[ingestion]"
cp .env.example .env                  # set DATABASE_URL (PostgreSQL with PostGIS)
```

See [docs/INGESTION.md](docs/INGESTION.md) for the API and a usage example, and
[docs/DATABASE.md](docs/DATABASE.md) for the schema and backups.

## Updating data and deploying

```bash
cd web
npm run export      # database -> web/public/data (needs DATABASE_URL and flockform installed)
git add web/public/data && git commit -m "Update site data" && git push origin master
```

In the GitHub repository, set **Settings, Pages, Source** to **GitHub Actions**. The workflow
builds and deploys changes pushed to `master`. Build variables (`FLOCKFORM_BASE`, `FLOCKFORM_DEMO`) and
the full update loop are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Project layout

```
flockform/              Python package
  __init__.py, config.py, config.yaml, environment.py
                          shared configuration and the default pipeline config
  ingestion/              GPU ingestion library (needs the "ingestion" extra)
    stages/               preprocessing, proposals (GroundingDINO, CLIP), clip_gate,
                          segmentation and birefnet (BiRefNet), cleanup, normalization,
                          mask_filter, device selection
  masks/                  skeleton and tag metrics (pure numpy/OpenCV, shared)
  storage/                PostgreSQL/PostGIS: schema, extraction store, original assets, EXIF
  synthesis/              location-weighted synthesis: service, CLI, graph code, browser recipe
  web/                    static export, Pyodide code bundle, demo data
web/                    website (Vite, React, MapLibre, TypeScript)
  src/data.ts             coverage grid and candidate selection
  src/synth/              Web Worker that runs the Python synthesis in Pyodide
  demo-data/              demo data so the site works without a database
docs/                   documentation
tests/                  pytest suite
```

## Privacy

The public site and its data files contain only tag masks and skeletons, one dominant colour
per tag, and photo positions rounded to about 11 m (with an internal numeric photo id).
Original photos, file names, timestamps and EXIF data are stored privately in the database
and are never exported or served. Visitors' pins stay in their browser. Only the map tile
provider (OpenFreeMap) sees map requests. Please still treat the published positions as
public information.

## Data and licences

- **Code**: [MIT](LICENSE).
- **Published mask data** (the files under `data/` on the live site, derived from photos):
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The photos come from
  Mapillary contributors, whose imagery is licensed CC BY-SA 4.0 and which must be
  attributed, and from the author's own photos. Anyone reusing the data must credit
  "Imagery © Mapillary contributors" and the author and share derivatives under the same
  licence.
- **Map**: tiles from [OpenFreeMap](https://openfreemap.org/), map data
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL).

## Credits and third-party software

Flockform builds on numpy, OpenCV, Pillow, PyTorch, Hugging Face Transformers, React,
MapLibre GL JS and Pyodide, and uses the models GroundingDINO (tiny), CLIP ViT-B/32 and
BiRefNet. Licences and versions are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Flockform is by Paul J. L. Ammann. To cite it, see [CITATION.cff](CITATION.cff). Changes are
recorded in [CHANGELOG.md](CHANGELOG.md).
