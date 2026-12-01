# Independent ingestion and synthesis workers

For the full Docker/PyCharm setup (including PostGIS and both workers), see
[PYCHARM_DOCKER.md](PYCHARM_DOCKER.md). The Python commands below remain supported
for non-container workflows.

The project has two independently runnable workers in one repository. No Docker,
HTTP server, or job queue is required. PostgreSQL/PostGIS is the normal handoff:
ingestion stores completed extractions, and synthesis reads them. They can later
be packaged separately without changing that boundary.

## Installation

For an ingestion environment (GPU/CUDA installation of PyTorch should match your machine):

```powershell
pip install -r requirements-ingestion.txt
```

For a separate, CPU-only synthesis environment:

```powershell
pip install -r requirements-synthesis.txt
```

`requirements.txt` still installs everything for development or the compatibility
command. Synthesis does not import PyTorch, Transformers, the detector, or the
segmenter. Both workers currently use `flockform/config.yaml`; ingestion uses the
extraction sections and synthesis uses `average_tag_weighted_graph` and output
settings. Keeping this shared format preserves existing extraction fingerprints.

Run commands from the repository root. Set `DATABASE_URL` in the environment
(or a `.env` discoverable by python-dotenv). Database setup, PostGIS requirements,
and storage guarantees are described in [DATABASE.md](DATABASE.md).
Schema initialization still uses the existing store behavior; this split does not
change database permissions or migrate existing data.

## Ingestion

Scan the configured input directory, **without synthesis**:

```powershell
python -m flockform.ingestion_worker --config flockform/config.yaml
```

The final stdout JSON contains `photo_ids`, which can be submitted to synthesis.
Alternatively, pass explicit image paths:

```powershell
python -m flockform.ingestion_worker --config flockform/config.yaml "data/images/photo.jpg"
```

For persistent upload processing:

```powershell
python -m flockform.ingestion_worker --config flockform/config.yaml --stdin-images
```

Supply one image path per stdin line. Paths belong to the ingestion machine;
they are not URLs or arbitrary remote paths. A single service instance reuses
loaded models across uploads. Each non-empty line produces one stdout JSON result:

```json
{"image":"photo.jpg","status":"ok","photo_id":42,"content_sha256":"...","processing_version":"...","cache_hit":false,"output_dir":null}
```

Errors produce `status: "error"` and `error`; stdin mode continues processing.
Explicit-file mode exits nonzero if any image fails. Database cache/replacement
behavior is unchanged. Minimal mode creates no local ingestion artifacts.
Local-only `debug: true` processing remains supported, but has no photo IDs to
hand off through PostgreSQL.

## Synthesis

Generate from the nearest usable stored tags:

```powershell
python -m flockform.synthesis_worker --config flockform/config.yaml --latitude 52.52 --longitude 13.40
```

Generate from the photo IDs returned by an ingestion batch:

```powershell
python -m flockform.synthesis_worker --config flockform/config.yaml --photo-ids 42 43 44
```

Neither command runs inference. Batch synthesis preserves its existing minimum
of three usable graphs; location synthesis requires the configured sample count.
Results contain `status`, `output_dir`, `final_render`, and optional `journey`.
Minimal output remains `average_tag_weighted_graph/final_average_tag.png`.

For a persistent synthesis worker:

```powershell
python -m flockform.synthesis_worker --config flockform/config.yaml --stdin-jobs
```

Supply one JSON object per line, using exactly one selection mode:

```json
{"latitude":52.52,"longitude":13.40}
{"photo_ids":[42,43,44]}
```

Each request gets a generated `job_id` and an isolated output directory. Failures
return JSON errors without stopping subsequent requests. Logs/progress go to
stderr; stdout carries results. This is a sequential stdin protocol, not a durable
queue: the caller is responsible for submission, retries, and keeping input files
available. Finished extractions are committed before ingestion returns success.

## Python services and compatibility

- `flockform.ingestion.IngestionService`: `ingest_image(...)` returns a JSON-compatible
  extraction result; `run()` returns the batch's photo IDs. No synthesis methods.
- `flockform.synthesis.SynthesisService`: `run_at_location(...)`,
  `run_for_photos(...)`, and `run_from_local_masks(...)` for existing debug masks.
  Use `from_environment(cfg, run_root)` for a database-backed service.
- Service callers own connection lifetime; worker entry points close their
  database connections on shutdown.
- `python -m flockform.main --config flockform/config.yaml` remains a compatibility command
  that explicitly orchestrates ingestion followed by synthesis.
- Its existing `--stdin-images` and location flags continue working. Location
  mode now uses synthesis directly, without importing ingestion.

For future deployment, keep ingestion persistent on the GPU machine and run
synthesis independently on CPU. No shared mask directory is needed; only the
ingestion input files and synthesis output files are local to their respective
worker. These standalone entry points do not require durable scheduling or containers.

The public web deployment now has its own durable PostgreSQL queue, cached CPU
worker, and container definitions; see [WEB.md](WEB.md). The CLI/stdin workers above
remain independent and unchanged. Ingestion is never connected to the browser.
