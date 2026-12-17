# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Collapsible step images in the README: one image per ingestion step (two of the author's
  photos, EXIF removed) and per synthesis step (one pin from the site data), drawn from the
  pipelines' own intermediate outputs by `scripts/pipeline_figures.py`.
- Graffiti rendering for the synthesis result (`render_style: piece`, the default). The
  measured stroke width chooses the style: thin strokes stay a tag (marker or spray line with
  drips), medium ones become an outlined handstyle and thick ones a throw-up
  (`tag_max_width_px`, `piece_min_width_px`). All colours are observed ink colours of the
  selected tags (Lab clusters, weighted medoids) or same-hue shades of them. An input hash
  picks only cosmetic details, so results stay reproducible. Documented in
  `docs/ALGORITHM.md` section 5.8.1.
- `average_tag_weighted_graph.render_style: flat` restores the earlier plain drawing of the graph.
- The `flockform.crawler` production crawler (formerly a separate project): maps an area from
  Mapillary coverage tiles, queues photos in PostgreSQL, and runs leased, resumable GPU workers
  that ingest them with `flockform.ingestion`. Includes additive reuse across scans, adaptive
  admission, a multi-GPU supervisor, a dashboard and area configs in `areas/`.
- `flockform-crawl` CLI (`init`, `map`, `worker`, `run`, `status`, `serve`, `monitor`, `retry`).
- `crawler` and `monitor` extras.
- `deploy/`: Docker (CPU and GPU Compose files) and generic Linux GPU host deployment
  (`build_bundle.py`, `host_setup.py`).
- Docs: `docs/CRAWLER.md`, `docs/CRAWLER_DEPLOYMENT.md`, `docs/AREAS.md`, `docs/CRAWLER_TIMINGS.md`.
- CLIP gate hard negatives (`clip_gate.hard_negative_texts`, `hard_negative_margin`). They reject
  pedestrians and painted bike-lane symbols that the detector boxed as graffiti, and they are
  enabled in the shipped config.
- `flockform-crawl regate`: replays the hard negatives on stored crops and, with `--apply`, marks
  matching tags unusable without re-crawling.

### Changed
- The shipped config's `processing_version` changed because the hard negatives are enabled.
  Registered areas keep their frozen config and identity.

### Fixed
- Pedestrians and painted bike-lane symbols appearing as tags. On the current data,
  `flockform-crawl regate --apply` marks 58 such tags unusable (42 pedestrians, plus bike-lane
  symbols, bikes, scooters and similar) before the next export.

## [0.1.0] - 2026-12-01

First public release.

### Added
- Static website: coverage map, location selection and synthesis run entirely in
  the browser (TypeScript + Pyodide), deployable to GitHub Pages.
- `flockform-export`: exports the tag masks from PostGIS to static files, with
  coordinates rounded to about 11 m.
- Demo dataset so the site runs locally without a database.
- Share links (`?lat=…&lon=…&n=…`) and PNG download.
- Algorithm documentation, CI, and third-party notices.
- Device auto-selection: `device: auto` (the default for the detector, CLIP and BiRefNet) uses
  CUDA when it is available and the CPU otherwise. An explicit `cuda` without a GPU is an error.
- Measured stroke width: synthesis measures each selected tag on its normalized mask and renders
  with their location-weighted median (`stroke_width: auto`), or with a fixed width from 2 to 24 px.
- Mapillary reference storage: an original stored as a Mapillary reference can be fetched again
  with `MAPILLARY_ACCESS_TOKEN`.

### Changed
- Project renamed from AvgGraffitiV2 to Flockform. The Python package is `flockform`.
- Dependencies are declared in `pyproject.toml` (extras `ingestion` and `dev`).
- The package is split into `flockform.ingestion`, `storage`, `masks`, `synthesis` and `web`.
- Ingestion is a library (`flockform.ingestion.ReferencePipeline`) driven by a deployment, not a
  command.

### Removed
- The FastAPI server, its result cache, upload tokens and rate limiting.
- The legacy storage migration and the unused force-deform synthesis pipeline.
- The standalone ingestion CLI and worker (`flockform-ingest`, `flockform-pipeline` and their
  modules), the Docker and Compose files, and the container bootstrap.
- TextSnake proposals and other unused branches: preprocessing presets other than
  `clahe_illumination_denoise`, 180-degree flip templates, and the morphological smoothing mode.

[0.1.0]: https://github.com/Wecoreator/Flockform/releases/tag/v0.1.0
