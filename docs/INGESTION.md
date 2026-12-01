# Ingestion guide

Ingestion turns geotagged photos into tag masks stored in PostgreSQL/PostGIS. It is the
only part of Flockform that needs models and (for reasonable speed) a GPU. It is run
privately and offline; the website never talks to it. What each step does to an image is
described in [ALGORITHM.md](ALGORITHM.md#2-ingestion-from-photo-to-tag-skeleton). This
guide covers how to run it.

The database is described in [DATABASE.md](DATABASE.md). Sending the results to the
website is covered in [DEPLOYMENT.md](DEPLOYMENT.md).

## What you need

- Python 3.12 or 3.13.
- A PostgreSQL server with the PostGIS extension installed (a Docker setup is described
  below and in [DEVELOPMENT.md](DEVELOPMENT.md#docker-and-compose)).
- Photos as ordinary image files (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`,
  `.tiff`) with EXIF GPS coordinates. Photos without a valid GPS pair are stored but
  never shown on the map.
- A CUDA GPU is strongly recommended. Out of the box only BiRefNet runs on the GPU;
  see [Devices](#devices).
- Disk space for the model downloads (Hugging Face cache) and for the originals, which
  are stored in the database.

The repository contains no photo downloader. You supply the image files (for example a
folder of your own photos or images you fetched from a source whose licence permits
this). Respect the licence and terms of whatever source you use.

## Install

```bash
pip install -e ".[ingestion]"
```

This installs PyTorch, Transformers and the other ingestion dependencies on top of the
base package. Install the PyTorch build that matches your GPU first if the default
wheel does not (see the PyTorch site). For a CPU-only or synthesis-only environment,
`pip install -e .` is enough. `docker/constraints-ingestion.txt` lists the exact versions
used for the container image.

## Configure

Copy `.env.example` to `.env` in the repository root and set the database URL. The file
is loaded automatically (a legacy `flockform/.env` is used only if there is no root
`.env`). Real environment variables always take precedence.

```
DATABASE_URL=postgresql://graffiti_ingestion:CHANGE_ME@127.0.0.1:5432/graffiti_results
```

Environment variables read by the ingestion code:

| Variable | Meaning |
| --- | --- |
| `DATABASE_URL` | PostgreSQL URL. Required unless `debug: true` (see below). |
| `DATABASE_SCHEMA_MANAGED` | Set to `1` to skip schema creation at startup (the container setup does this; the schema is then created by an admin step). |
| `BIREFNET_DEVICE` | Overrides `birefnet.device` (`cuda` or `cpu`). |
| `BIREFNET_MODEL_ID`, `BIREFNET_MODEL_REVISION` | Override the BiRefNet model and its pinned revision. |

Everything else is set in [`flockform/config.yaml`](../flockform/config.yaml): input folder
(`in_dir`, default `../data/images`, relative to the config file), preprocessing, detector
and CLIP settings, BiRefNet thresholds, cleanup and normalization. If you override a model
id you must also give an explicit commit revision. Any change to a result-affecting setting
changes the processing version and makes existing photos eligible for re-processing
(see [Re-running and caching](#re-running-and-caching)).

### Devices

`birefnet.device` defaults to `cuda`; if CUDA is not available the code logs a warning and
uses the CPU. The detector (GroundingDINO) and both CLIP stages follow
`proposals.device`, which is **not** set in the shipped config and therefore defaults to
`cpu`. To run them on the GPU as well, add `device: "cuda"` under `proposals:` in your
config. This does not change results, only speed (device is excluded from the processing
version).

### Model downloads

Models are downloaded from Hugging Face on first use and cached in the Hugging Face cache
(`HF_HOME`). They are pinned by commit revision in the config:

| Model | Config key | Revision |
| --- | --- | --- |
| `IDEA-Research/grounding-dino-tiny` | `proposals.gdino_revision` | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| `openai/clip-vit-base-patch32` | `proposals.clip_revision` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| `ZhengPeng7/BiRefNet` | `birefnet.model_revision` | `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4` |

BiRefNet is loaded with `trust_remote_code=True`: its model code is downloaded from the
Hugging Face repository and executed. The pinned revision limits this to the reviewed
commit. Do not change the revision without reviewing the new code.

## Run

All commands run from the repository root.

Process every image in the configured input folder:

```bash
flockform-ingest --config flockform/config.yaml
```

(`python -m flockform.ingestion_worker` is equivalent.) When it finishes it prints a JSON
line with the status and the database ids of the photos.

Process specific files:

```bash
flockform-ingest --config flockform/config.yaml path/to/photo1.jpg path/to/photo2.jpg
```

Explicit-file mode exits with a non-zero status if any image fails. A batch run records
failures in the `ingestion_errors` table and in the log; do not assume every input
succeeded from the exit code alone.

Keep the models loaded and feed paths on standard input, one per line:

```bash
flockform-ingest --config flockform/config.yaml --stdin-images
```

Each line produces one JSON result on stdout; logs and progress bars go to stderr:

```json
{"image":"photo.jpg","status":"ok","photo_id":42,"content_sha256":"...","processing_version":"...","cache_hit":false,"output_dir":null}
```

On failure the result has `"status": "error"` and an `error` message, and processing
continues with the next line. The paths belong to the machine running ingestion; they are
not URLs.

Other options: `--no-progress` turns off progress bars, `--verbose` shows per-stage timings
and HTTP logs. On Windows, ingestion asks the system not to sleep for its lifetime
(`flockform/power.py`); the screen may still turn off, and a closed lid or critical battery
is not overridden.

`flockform-pipeline` (`python -m flockform.main`) is an older combined command that runs
ingestion followed by a local synthesis. It is kept for compatibility; prefer the separate
commands above.

### Output modes

- `debug: false` (default): nothing is written locally. Results go to PostgreSQL only, so
  `DATABASE_URL` is required.
- `debug: true`: detailed diagnostic images and JSON (overlays, proposals, per-crop masks,
  tag summaries) are written under `runs_root/<run_name>/`. Without `DATABASE_URL`, this
  mode processes images locally only. Set `save_probability_npy: true` if you also want raw
  probability arrays.

### Re-running and caching

A photo is identified by the SHA-256 of its bytes. If the database already holds an
extraction for that hash with the same `processing_version`, the photo is skipped and no
model runs. If the version differs (you changed settings, model revisions or the algorithm
version), the photo is processed again and its old extraction is replaced atomically. If
processing fails, the previous extraction and the stored original remain. The original is
saved before inference starts, so a model crash does not lose the photo.

When you change extraction behaviour in code, bump `EXTRACTION_ALGORITHM_VERSION` in
`flockform/database.py`, otherwise stored results will hide the change.

## Docker

`Dockerfile.ingestion` and `compose.yaml` run PostGIS, a one-off schema initialisation and
the ingestion worker in containers. Step-by-step instructions, including GPU use and
backups, are in [DEVELOPMENT.md](DEVELOPMENT.md#docker-and-compose). In short:

```bash
# create .env.docker with random passwords (Windows PowerShell)
powershell -NoProfile -ExecutionPolicy Bypass -File ./docker/setup-env.ps1
docker compose --env-file .env.docker up -d --build          # db + schema/roles
docker compose --env-file .env.docker run --rm --build ingestion
```

## Using the pipeline from your own scheduler

`flockform.reference.ReferencePipeline` wraps `IngestionService` for a caller that manages
its own job queue and transactions (for example a crawler that leases photos to workers). It
keeps the models loaded and returns masks and an extraction summary instead of writing to
the database, so the caller can commit them with `ExtractionStore.from_connection(conn)` in
its own transaction. Highlights:

- `ReferencePipeline(config_yaml, device="cpu", lookup=..., high_resolution_loader=None, ...)`;
  `process(original_bytes, image_id)` is synchronous. `fork()` and `process_steps(...)`
  expose a staged form for schedulers that overlap CPU, I/O and GPU work. Each generator
  must be advanced serially, and the GPU stages must be driven by a single owner thread.
- An optional `high_resolution_loader(image_id)` returns the highest-resolution source bytes
  after detection succeeded. Detection still runs on the analysis image; boxes are mapped
  to the native image and BiRefNet segments native-resolution crops. It never upscales and
  refuses sources whose dimensions do not align with the analysis image. This mode skips the
  512 px fast path and gets its own processing version.
- Source bytes are only ever held in memory by this wrapper; the caller must not persist
  them through logs or JSON hand-offs.

Photo metadata (position, capture time) normally comes from EXIF. `ExtractionStore.ensure_photo`
accepts explicit `metadata_overrides` (latitude, longitude, capture time and offset) for
sources whose position is known from elsewhere.

## Troubleshooting

- **`CUDA is unavailable`**: your PyTorch build or driver cannot use the GPU, so BiRefNet
  falls back to the CPU, which is slow. Install a CUDA build of PyTorch, or set
  `BIREFNET_DEVICE=cpu` to make the choice explicit.
- **Hugging Face 404 messages for optional files** (processor, chat template, safetensors
  variants) can appear while a loader probes for files. If loading continues and extraction
  proceeds, they are harmless.
- **`PostgreSQL connection failed (5s timeout)`**: check the host, port and credentials in
  `DATABASE_URL`. From the host machine use `127.0.0.1` and the published port; a Docker
  service name such as `db` resolves only inside the Docker network.
- **PostGIS missing**: the server needs the PostGIS package installed once; the application
  then enables the extension itself, which normally needs an administrator role. See
  [DATABASE.md](DATABASE.md#requirements).
- **CPU ingestion killed (exit 137) in Docker**: out of memory. Give the container or WSL more
  memory, or use the GPU.
- **Nothing appears on the map**: only photos with valid GPS and at least one usable tag are
  exported. Not every detected shape passes the quality gates.
