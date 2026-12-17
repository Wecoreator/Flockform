# Flockform

Average graffiti tags for any point on a map, computed from geotagged photos. A production
crawler can collect those photos from Mapillary at city scale.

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
   PostgreSQL/PostGIS. Your own photos can be fed in through the library, or the
   **crawler** (`flockform.crawler`) can find street-level photos on Mapillary for an area,
   queue them in PostgreSQL, and run disposable GPU workers that ingest them. Source photos
   are never stored.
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

## The algorithm

Flockform has two halves with very different costs. Ingestion turns photos into clean,
comparable tag skeletons and runs offline on a GPU. Synthesis turns the skeletons nearest to
a pin into one new tag and runs in the browser. This section walks through both. Every
number below is a default from [`flockform/config.yaml`](flockform/config.yaml);
[docs/ALGORITHM.md](docs/ALGORITHM.md) has the complete parameter list, the formulas and the
known limitations.

### Ingestion: from photo to tag skeleton

The entry point is `ReferencePipeline` (`flockform/ingestion/reference.py`), which wraps the
staged `IngestionService` (`flockform/ingestion/service.py`). The stages are in
`flockform/ingestion/stages/`. The goal is to find every tag in a photo and reduce each one to
a mask on a 512 x 512 canvas, so that tags from different photos can be compared directly.

<p align="center"><img src="docs/diagrams/ingestion.png" alt="Ingestion flowchart: from photo to tag skeleton" width="380"></p>

**Step images.** Every step below has a collapsible image with two of the author's own photos:
a wall with two black tags, and a pavement with a white spray tag next to a chalk figure. The
panels are the pipeline's own intermediate images (the proposal boxes of steps 3 to 6 are
recorded by the figure script, because the pipeline only logs their counts). The photos were
re-encoded without EXIF, GPS or other metadata. To regenerate the images, see
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#readme-pipeline-figures).

1. **Identity and caching.** A photo is identified by the SHA-256 of its bytes and stored
   once, byte for byte. The `processing_version` is a hash of the algorithm version and of
   every result-affecting setting (model revisions, prompts, thresholds). If the photo
   already has an extraction with the same version, inference is skipped. Otherwise the
   extraction is recomputed and replaces the old one in one transaction.

   <details><summary>Show step 1 for both photos</summary>

   ![Step 1: the photo and the identity that decides whether ingestion runs](docs/pipeline/ingestion/01-identity.png)

   </details>

2. **Preprocessing.** The image is resized so its long side is at most 1024 px (never
   upscaled), then given CLAHE contrast on the lightness channel, an illumination
   correction (a heavily blurred copy estimates the lighting and a clipped per-pixel gain
   evens it out) and an edge-preserving denoise. This makes tags under shade, glare or dusk
   light look more alike to the models. Detection, the first CLIP filter and BiRefNet all see
   this version.

   <details><summary>Show step 2 for both photos</summary>

   ![Step 2: the photo before and after preprocessing, with a detail view](docs/pipeline/ingestion/02-preprocessing.png)

   </details>

3. **Proposals.** GroundingDINO (tiny) is prompted with "graffiti. graffiti tag." and returns
   boxes at a box and text threshold of 0.20. Boxes with an aspect ratio above 10 or an area
   under 64 px are dropped first, because they are frame strips and specks.

   <details><summary>Show step 3 for both photos</summary>

   ![Step 3: all GroundingDINO boxes with their scores](docs/pipeline/ingestion/03-proposals.png)

   </details>

4. **CLIP filter 1.** Each box is cropped (8 % padding) and CLIP scores it against three
   graffiti prompts and four negatives (plain wall, brick wall, door, window). A box stays
   when the softmax probability of the graffiti prompts is at least 0.35 and beats the best
   negative by at least 0.05. This removes the detector's cheap false positives.

   <details><summary>Show step 4 for both photos</summary>

   ![Step 4: boxes kept and dropped by CLIP filter 1, with their crops](docs/pipeline/ingestion/04-clip-filter.png)

   </details>

5. **Box selection.** Non-maximum suppression (IoU 0.60), removal of small or thin boxes cut
   off by the image border, suppression of a large box that merely contains a smaller,
   equally good one, and an adaptive top-k that keeps at most 4 boxes per photo and discards
   boxes covering 85 % or more of the image. Ranking favours confident, smaller boxes.

   <details><summary>Show step 5 for both photos</summary>

   ![Step 5: the selected boxes and the rule that removed each other box](docs/pipeline/ingestion/05-box-selection.png)

   </details>

6. **CLIP gate 2.** The crops BiRefNet would receive (box plus 10 % padding) are letterboxed,
   not centre-cropped, so wide tags stay intact. Cosine similarity is compared against
   4 positive and 12 negative prompts (bins, railings, signs, vegetation, blank walls and so
   on). A crop passes with a positive score of at least 0.20 and a margin over the best
   negative of at least 0.02. Two hard negatives, "a photo of a person" and "a photo of a white
   bicycle pictogram on asphalt", reject a crop when they beat the best graffiti prompt by more
   than 0.02. This removes pedestrians and painted bike-lane symbols, which the detector
   otherwise picks up. It is a deliberately conservative gate placed before the expensive
   model: rejected crops never reach segmentation.

   <details><summary>Show step 6 for both photos</summary>

   ![Step 6: the letterboxed crops the CLIP gate scores, with their margins](docs/pipeline/ingestion/06-clip-gate.png)

   </details>

7. **Segmentation with BiRefNet.** BiRefNet gives a foreground probability map, but a single
   pass is not trusted. A cascade runs a fast 512 px pass, then a strict 1024 px pass, then
   fallbacks that re-threshold at 0.45, 0.40, 0.55 and 0.60 and add a 1280 px pass. The first
   mask that passes the checks wins (area fraction, number of components, share of the
   largest component, mean foreground probability, and stability of the boundary when the
   threshold moves by 0.02). Fallback candidates must also be stable across thresholds or
   resolutions, and the best is chosen by a score. If nothing qualifies, the crop yields no
   tag.

   <details><summary>Show step 7 for both photos</summary>

   ![Step 7: each crop, its BiRefNet probability map and the accepted mask](docs/pipeline/ingestion/07-segmentation.png)

   </details>

8. **Cleanup.** Blobs under 64 px are removed, small compact holes are filled (letter
   counters stay open) and the boundary is smoothed by blurring the signed distance
   function. A guardrail discards the hole filling and smoothing if the mask grew by more
   than 15 % or shrank by more than 35 %.

   <details><summary>Show step 8 for both photos</summary>

   ![Step 8: raw and cleaned mask with the pixels the cleanup changed](docs/pipeline/ingestion/08-cleanup.png)

   </details>

9. **Normalization.** The mask is rotated so its principal axis (PCA) is horizontal, unless
   the axis is unreliable. It is then centred and scaled to fit a 512 x 512 canvas with 24 px
   padding, so every tag fills the canvas. PCA cannot tell a tag from its upside-down
   version, so a vertical ink-profile heuristic picks the orientation. After this the left,
   middle and right of the canvas roughly mean the start, middle and end of a tag.

   <details><summary>Show step 9 for both photos</summary>

   ![Step 9: the cleaned mask with its principal axis and the normalized canvas](docs/pipeline/ingestion/09-normalization.png)

   </details>

10. **Mask quality gates and deduplication.** Filled rectangles and discs (dense blobs) and
    compact solid objects are rejected, because they are usually wall patches. Within one
    photo, masks are ranked by area and a mask is dropped if it overlaps a larger kept mask
    almost completely, adds under 8 % new ink, or is a nested view of it. There is no
    deduplication across photos.

    <details><summary>Show step 10 for both photos</summary>

    ![Step 10: the masks that passed the quality and duplicate checks](docs/pipeline/ingestion/10-quality-dedup.png)

    </details>

11. **Skeleton, stroke width and colour.** The normalized mask is thinned with Zhang-Suen
    thinning to a one-pixel skeleton. The stroke width is twice the median radius along the
    ridge of the distance map. The dominant colour comes from k-means (k = 3) on the interior
    ink of the original, unprocessed crop, choosing the cluster with the most contrast
    against the surrounding wall.

    <details><summary>Show step 11 for both photos</summary>

    ![Step 11: the skeleton on the normalized mask and the measured colour and width](docs/pipeline/ingestion/11-skeleton-colour.png)

    </details>

12. **Usable check.** The mask and skeleton are run through the same graph builder that
    synthesis uses. Only tags that give a graph with at least one edge are marked usable,
    and only usable tags are exported.

    <details><summary>Show step 12 for both photos</summary>

    ![Step 12: the graph built from each tag, with endpoints and junctions](docs/pipeline/ingestion/12-usable.png)

    </details>


### Synthesis: from skeletons to one average tag

Synthesis runs in the visitor's browser. Selection is implemented twice, in TypeScript
(`web/src/data.ts`) and in Python (`flockform/web/static_selection.py`,
`flockform/synthesis/selection.py`), and `npm test` checks that both agree. The drawing code
(`flockform/synthesis/weighted_graph.py`, `graph_core.py`, `graph_render.py`, `recipe.py`)
uses only numpy, OpenCV and Pillow, so the same modules run natively and in Pyodide. Skeleton
and mask helpers live in `flockform/masks/`.

<p align="center"><img src="docs/diagrams/synthesis.png" alt="Synthesis flowchart: from skeletons to one average tag" width="300"></p>

**Step images.** Every step below has a collapsible image for one pin at 52.4993, 13.3792
(Kreuzberg) with 20 samples, computed from the published site data, so the same pin and count on
the live site give the same tag.

1. **Snap the pin.** The pin moves to the centre of a cell of about 10 m, so all pins in one
   cell give the same result.

   <details><summary>Show step 1</summary>

   ![Step 1: clicks inside one cell snapping to its centre](docs/pipeline/synthesis/01-snap.png)

   </details>

2. **Location-weighted selection.** Distances are great-circle distances to every photo
   that has a usable tag within 10 km. The `N` nearest photos define a boundary, and all
   tags of all photos at or inside it are candidates, so ties are never cut arbitrarily.
   Candidates are grouped by photo position and taken nearest group first until `N` tags are
   reached. If the last group overflows, a random subset is drawn with a fixed seed (17).
   Only that group is ever sampled.

   <details><summary>Show step 2</summary>

   ![Step 2: the selected photos around the pin and the boundary](docs/pipeline/synthesis/02-selection.png)

   </details>

3. **Distance weights.** A tag at distance `d` km gets the raw weight
   `0.15 + 0.85 * exp(-d / 1 km)`, normalized over the selection. The floor keeps every
   selected tag influential, while the nearest tags can count about 6.7 times as much as
   the farthest.

   <details><summary>Show step 3</summary>

   ![Step 3: the weight of each selected tag by distance](docs/pipeline/synthesis/03-weights.png)

   </details>

4. **Skeleton to graph.** Each normalized mask is cleaned and its stored skeleton is
   pruned of short spurs. The pixels are traced into a graph: endpoints and junctions are
   nodes, and the pixel chains between them are edges with a polyline. The graph is then
   simplified by merging close nodes, dropping tiny branches, collapsing straight chains and
   smoothing polylines (Douglas-Peucker followed by Chaikin steps).

   <details><summary>Show step 4</summary>

   ![Step 4: normalized mask, stored skeleton and traced graph of three sources](docs/pipeline/synthesis/04-graphs.png)

   </details>

5. **Describe the thirds.** The canvas is cut into three vertical slots (x 0-175, 175-335
   and 335-512). For every graph and slot the code builds a spatial vector (the slot drawn
   as a blurred image) and a 10-number topology vector (endpoints, bends, junctions, loops,
   long edges, length and stroke directions). Similarity between two graphs in a slot mixes
   both, with a floor of 0.08 so no example is ever fully ignored.

   <details><summary>Show step 5</summary>

   ![Step 5: one source cut into thirds and its blurred stroke vectors](docs/pipeline/synthesis/05-thirds.png)

   </details>

6. **Vote for donors.** Every input graph votes for every possible donor in proportion to its
   location weight and its similarity to that donor. A graph that resembles many nearby,
   heavily weighted graphs in a slot scores high for that slot.

   <details><summary>Show step 6</summary>

   ![Step 6: the four best donors per third with their votes](docs/pipeline/synthesis/06-votes.png)

   </details>

7. **Splice three donors.** The best donors per slot form combinations of three different
   graphs. Up to three that differ enough are assembled: the left donor supplies the strokes
   in the left slot, and so on. Strokes are clipped at the borders, free endpoints at each
   seam are joined with a short bowed stroke when at most 24 px apart, and small
   disconnected pieces are removed. The best-scoring assembly (sum of votes, a small bonus
   for one dominant component and for fewer edges) becomes the starting graph.

   <details><summary>Show step 7</summary>

   ![Step 7: the candidate splices with their scores](docs/pipeline/synthesis/07-splice.png)

   </details>

8. **Force field.** For each slot, every input graph pulls each pixel towards its own nearest
   ink with a unit vector, weighted by location weight, similarity to the chosen donor and
   an exponential falloff with distance (scale 35 px). The field is the weighted mean of
   these unit vectors, so no single tag can dominate. A second map records how far any input
   has ink, used as a support measure.

   <details><summary>Show step 8</summary>

   ![Step 8: the force field over the ink of all inputs](docs/pipeline/synthesis/08-force.png)

   </details>

9. **Relax the graph.** Each edge is resampled to 32 points and iterated 145 times. Points
   are pulled along the force field, smoothed (Laplacian and biharmonic terms) and
   weakly anchored to the donor shape, with a step cap of 1.8 px and shared junctions kept
   connected. The effect is modest: donor strokes bend towards where the others have ink.

   <details><summary>Show step 9</summary>

   ![Step 9: the spliced graph before and after relaxation](docs/pipeline/synthesis/09-relax.png)

   </details>

10. **Clean up.** Free tips are snapped onto nearby supported strokes, tiny edges and loops
    are contracted, short unsupported spurs and short detached components are pruned, and
    remaining detached components are nudged apart until they have 6 px of clearance.

    <details><summary>Show step 10</summary>

    ![Step 10: what the cleanup removed and the cleaned graph](docs/pipeline/synthesis/10-cleanup.png)

    </details>

11. **Render.** The graph is drawn with anti-aliased polylines on a white 512 x 512 canvas.
    With `stroke_width: auto`, the width is the location-weighted median of the selected
    tags' measured widths, clipped to 2-24 px (an integer forces a width). The colour is a
    location-weighted blend in Lab space, favouring the strongest hue group and capped in
    lightness to stay visible on white.

    <details><summary>Show step 11</summary>

    ![Step 11: the final render and the observed ink palette](docs/pipeline/synthesis/11-render.png)

    </details>


**Determinism.** The only random choice is the seeded sampling of the last location group.
The rest of the synthesis is a fixed sequence of steps with no random numbers, so the same
pin cell, sample count and data always give the same selection, order and weights, which is
what makes share links reproducible. Pixel-exact equality of the final PNG across different
OpenCV or numpy builds is not guaranteed, because floating-point results can differ in the
last bits.

**In the browser.** The page downloads a small index of photo positions, then only the mask
shards (Web Mercator tiles at zoom 10) near the pin. TypeScript selects the tags and weights,
and a Web Worker runs the Python synthesis in Pyodide through `render_png`
(`flockform/synthesis/browser.py`). The first run downloads about 27 MB (Pyodide, numpy,
OpenCV, Pillow), which the browser caches. The pin and the tags never leave the device.

## Architecture

```mermaid
flowchart TB
    subgraph private["Private, offline"]
        direction TB
        MP[Mapillary] --> CR["Crawler<br/>area, mapping, task queue,<br/>workers (flockform-crawl)"]
        CR --> I["Ingestion<br/>GroundingDINO, CLIP, BiRefNet<br/>(GPU)"]
        P[Your own photos] --> I
        I --> DB[("PostgreSQL / PostGIS")]
        CR <-->|"task queue"| DB
        DB --> X["flockform-export"]
    end
    X -- "masks, skeletons,<br/>rounded coordinates" --> S["Static files<br/>GitHub Pages"]
    subgraph browser["Visitor's browser"]
        direction TB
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
your own worker, which feeds it photos and stores the results in PostgreSQL/PostGIS (or use the
crawler in e below, which is such a worker for Mapillary photos):

```bash
pip install -e ".[ingestion]"
cp .env.example .env                  # set DATABASE_URL (PostgreSQL with PostGIS)
```

See [docs/INGESTION.md](docs/INGESTION.md) for the API and a usage example, and
[docs/DATABASE.md](docs/DATABASE.md) for the schema and backups.

### e) Crawl Mapillary for an area (GPU, PostGIS and a Mapillary token)

The crawler maps an area (`areas/*.yaml`), queues the selected photos in PostgreSQL and runs
workers that lease tasks and ingest them. It is also deployable with Docker:

```bash
pip install -e ".[crawler,monitor]"
cp .env.example .env     # set DATABASE_URL and MAPILLARY_ACCESS_TOKEN
flockform-crawl init
flockform-crawl map --config areas/pilot.example.yaml --max-tasks 0   # no GPU needed; prints the area id
flockform-crawl worker --area walking-pilot --device cuda --limit 10  # then drop --limit
flockform-crawl status --watch
```

```bash
# the same with Docker (GPU: add -f deploy/compose.gpu.yaml to every command)
docker compose -f deploy/compose.yaml build
AREA_CONFIG=../areas/pilot.example.yaml docker compose -f deploy/compose.yaml --profile mapping run --rm map
AREA_NAME=walking-pilot docker compose -f deploy/compose.yaml --profile workers up -d worker
```

How it works: [docs/CRAWLER.md](docs/CRAWLER.md). Deploying workers (Docker CPU, Docker GPU,
any Linux GPU host): [docs/CRAWLER_DEPLOYMENT.md](docs/CRAWLER_DEPLOYMENT.md). The shipped areas
and how to write your own: [docs/AREAS.md](docs/AREAS.md).

## Updating data and deploying

```bash
cd web
npm run export      # database -> web/public/data (needs DATABASE_URL and flockform installed)
git add web/public/data && git commit -m "Update site data" && git push origin master
```

In the GitHub repository, set **Settings, Pages, Source** to **GitHub Actions**. The workflow
builds and deploys changes pushed to `master`. Build variables (`FLOCKFORM_BASE`, `FLOCKFORM_DEMO`) and
the full update loop are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Documentation

| Guide | Contents |
| --- | --- |
| [docs/ALGORITHM.md](docs/ALGORITHM.md) | The synthesis algorithm, parameters and limitations. |
| [docs/INGESTION.md](docs/INGESTION.md) | The GPU ingestion library. |
| [docs/DATABASE.md](docs/DATABASE.md) | PostgreSQL/PostGIS schema, roles and backups. |
| [docs/CRAWLER.md](docs/CRAWLER.md) | The Mapillary crawler: mapping, task queue, workers, monitoring, CLI. |
| [docs/CRAWLER_DEPLOYMENT.md](docs/CRAWLER_DEPLOYMENT.md) | Deploying crawler workers: Docker CPU and GPU, any Linux GPU host. |
| [docs/AREAS.md](docs/AREAS.md) | The shipped areas, additive coverage and writing a new area. |
| [docs/CRAWLER_TIMINGS.md](docs/CRAWLER_TIMINGS.md) | Measuring a running worker. |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Exporting data and deploying the website. |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Working on the code, tests and linting. |

## Project layout

```
flockform/              Python package
  __init__.py, config.py, config.yaml, environment.py
                          shared configuration and the default pipeline config
  ingestion/              GPU ingestion library (needs the "ingestion" extra)
    stages/               preprocessing, proposals (GroundingDINO, CLIP), clip_gate,
                          segmentation and birefnet (BiRefNet), cleanup, normalization,
                          mask_filter, device selection
  crawler/                Mapillary crawler (needs the "crawler" extra; CLI: flockform-crawl)
    cli.py, config.py     the command line and the area config
    discovery/            mapping: coverage tiles, view selection, additive reuse
    worker/               task leasing, staged GPU pipeline, adaptive admission, supervisor
    monitoring/           status, dashboard API, terminal monitor (the "monitor" extra)
    db.py, schema.py      the crawler PostgreSQL schema and queue
  masks/                  skeleton and tag metrics (pure numpy/OpenCV, shared)
  storage/                PostgreSQL/PostGIS: schema, extraction store, original assets, EXIF
  synthesis/              location-weighted synthesis: service, CLI, graph code, browser recipe
  web/                    static export, Pyodide code bundle, demo data
web/                    website (Vite, React, MapLibre, TypeScript)
  src/data.ts             coverage grid and candidate selection
  src/synth/              Web Worker that runs the Python synthesis in Pyodide
  demo-data/              demo data so the site works without a database
areas/                  crawler area configs (berlin, berlin-ring, neukoelln, ...) and schedules/
deploy/                 crawler deployment: Dockerfile, Compose files, bundle builder, host setup
scripts/                build_dense_outer_area.py, generator for an area config
docs/                   documentation
tests/                  pytest suite (tests/crawler/ for the crawler)
```

## Privacy

The public site and its data files contain only tag masks and skeletons, one dominant colour
per tag, and photo positions rounded to about 11 m (with an internal numeric photo id).
Original photos, file names, timestamps and EXIF data are stored privately in the database
and are never exported or served. The only exception is the two example photos in this
README (`docs/pipeline/`), which are the author's own and were re-encoded without metadata.
Visitors' pins stay in their browser. Only the map tile provider (OpenFreeMap) sees map
requests. Please still treat the published positions as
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
