# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-01

First public release.

### Added
- Static website: coverage map, location selection and synthesis run entirely in
  the browser (TypeScript + Pyodide), deployable to GitHub Pages.
- `flockform-export`: exports the tag masks from PostGIS to static files, with
  coordinates rounded to about 10 m.
- Demo dataset so the site runs locally without a database.
- Share links (`?lat=…&lon=…&n=…`) and PNG download.
- Algorithm documentation, CI, and third-party notices.

### Changed
- Project renamed from AvgGraffitiV2 to Flockform. The Python package is `flockform`.
- Dependencies are declared in `pyproject.toml` (extras `ingestion` and `dev`).

### Removed
- The FastAPI server, its result cache, upload tokens and rate limiting.
- The legacy storage migration, the Mapillary storage adapter and the unused
  force-deform synthesis pipeline.

[0.1.0]: https://github.com/Wecoreator/Flockform/releases/tag/v0.1.0
