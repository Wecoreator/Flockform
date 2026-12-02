# Ingestion guide

Ingestion turns geotagged photos into tag masks stored in PostgreSQL/PostGIS. It is the only
part of Flockform that needs models and, for reasonable speed, a GPU. It runs privately and
offline; the website never talks to it.

Flockform ships ingestion as a **library**, `flockform.ingestion`. It has no command-line
worker of its own. A deployment project (a worker that leases photos from its own job queue,
fetches the imagery and commits the results) imports the library and drives it. The bundled
Mapillary crawler, `flockform.crawler`, is such a worker ([CRAWLER.md](CRAWLER.md)). What each step
does to an image is described in [ALGORITHM.md](ALGORITHM.md#2-ingestion-from-photo-to-tag-skeleton).
The database is described in [DATABASE.md](DATABASE.md).

## What you need

- Python 3.12 or 3.13.
- A PostgreSQL server with the PostGIS extension (see [DATABASE.md](DATABASE.md#requirements)).
- Photos as image files (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`). Position
  and capture time come from EXIF, or from `metadata_overrides` supplied by the caller. A photo
  without a valid position is stored but never shown on the map.
- A CUDA GPU is strongly recommended. The CPU works but is slow.
- Disk space for the model downloads (Hugging Face cache) and for the originals stored in the
  database.

The repository contains no photo downloader. Respect the licence and terms of whatever imagery
source your deployment uses.

## Install

```bash
pip install -e ".[ingestion]"
```

This installs PyTorch, Transformers and the other ingestion dependencies on top of the base
package. Install the PyTorch build that matches your GPU first if the default wheel does not
(see the PyTorch site). The base install (`pip install -e .`) is enough for synthesis and the
static export; it does not include the ingestion library.

The extra declares lower bounds only. A deployment that needs reproducible builds should pin
exact versions in its own project.

## What the library does

For each image, the pipeline runs these stages in order (modules are in
`flockform/ingestion/stages/` unless noted):

1. **Preprocessing** (`image_preprocessing`): resize the long side to at most 1024 px, CLAHE,
   illumination normalization and edge-preserving denoising.
2. **Proposals** (`proposals`): GroundingDINO tiny proposes text-prompted boxes; a first CLIP
   check and the box selection (`boxid`) keep at most four boxes.
3. **Second CLIP gate** (`clip_gate`): the crops that would go to BiRefNet are checked again.
   Hard negatives (`hard_negative_texts`) reject pedestrians and painted bike-lane symbols.
4. **Segmentation** (`segmentation`, `birefnet`): BiRefNet produces a mask per crop through a
   cascade of resolutions and thresholds; a candidate must pass the stability checks.
5. **Cleanup** (`cleanup`) and **normalization** (`normalization`): blob and hole cleanup, then
   rotation and scaling onto a 512 x 512 canvas.
6. **Quality gates** (`mask_filter`) and same-photo de-duplication (`service`).
7. **Skeleton, stroke width and colour** (`flockform/masks`): the skeleton is stored, and a check
   confirms that the tag can be turned into a synthesis graph. Only usable tags are exported.

Device selection for the GPU stages is in `stages/device.py`.

## Devices

`proposals.device` (GroundingDINO and both CLIP stages) and `birefnet.device` both default to
`auto` in `flockform/config.yaml`:

| Value | Meaning |
| --- | --- |
| `auto` | `cuda` when PyTorch sees a CUDA device, otherwise `cpu`. |
| `cpu` | Run on the CPU. |
| `cuda`, `cuda:N` | Run on the GPU. Strict: if CUDA or device N is missing, loading fails with an error. There is no silent fallback to the CPU. |

Devices are resolved when a model is loaded. `ReferencePipeline(..., device=...)` sets both
stages at once. Environment variables such as `BIREFNET_DEVICE` are **not** read by
`ReferencePipeline`; they apply only when a caller loads the configuration with environment
overrides enabled.

The device changes speed, not the method, but `proposals.device` is part of the storage identity;
see [Storage and identity](#storage-and-identity).

## Configuration

The packaged configuration is returned by `flockform.config_path()` and loaded by
`flockform.load_pipeline_config(path)`. Each stage's parameters are grouped by section
(`preprocessing`, `proposals`, `clip_gate`, `birefnet`, `postprocessing_cleanup`,
`normalization`, `average_tag_weighted_graph`). A deployment can pass its own YAML text to
`ReferencePipeline`; start from the packaged file, because missing keys fall back to the defaults
in `flockform/config.py`.

Model identifiers are pinned by commit revision:

| Model | Config keys | Revision |
| --- | --- | --- |
| `IDEA-Research/grounding-dino-tiny` | `proposals.gdino_model_id`, `proposals.gdino_revision` | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| `openai/clip-vit-base-patch32` | `proposals.clip_model_id`, `proposals.clip_revision` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| `ZhengPeng7/BiRefNet` | `birefnet.model_id`, `birefnet.model_revision` | `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4` |

BiRefNet is loaded with `trust_remote_code=True`, so its model code is downloaded and executed.
The pinned revision limits this to the reviewed commit. Do not change a revision without
reviewing the new code. Models are downloaded on first use into the Hugging Face cache (`HF_HOME`).

## Using the library

`flockform.ingestion.ReferencePipeline` is the entry point. It loads the models once, and each
image is processed through a fork of it.

```python
ReferencePipeline(config_yaml, device="auto", lookup=lambda digest, version: None,
                  high_resolution_loader=None, max_source_pixels=100_000_000,
                  native_cache_lookup=None)
```

- `config_yaml`: the configuration as text, for example `config_path().read_text(encoding="utf-8")`.
- `device`: `"auto"`, `"cpu"`, `"cuda"` or `"cuda:N"`, applied to proposals and BiRefNet.
- `lookup(digest, version)`: called with the SHA-256 of the image bytes and the processing
  version. Return `None` when nothing is stored, or a dict with the stored `photo_id` and
  `summary` to reuse that extraction; the pipeline then skips the models for that image.
- `high_resolution_loader(image_id)`: optional; returns the highest-resolution source bytes (see
  [Native high-resolution crops](#native-high-resolution-crops)).
- `native_cache_lookup(image_id, analysis_sha256, version)`: optional; used only with
  `high_resolution_loader`.

Methods:

- `fork()`: a per-image context that borrows the loaded models and has its own store, crop
  buffers and temporary directory. The owner pipeline must outlive its forks.
- `process_steps(original, image_id)`: a generator for one image. Each yielded value names the
  next step (for example `lookup`, `detect`, `segment`, `evaluate`, `finish`), so a scheduler can
  run GPU steps on one owner thread and CPU steps on others. Advance each generator serially. The
  result is the generator's return value (`StopIteration.value`), not a yielded value.
- `close()`: removes the temporary directory.

The result is a dict with `digest`, `version`, `summary`, `masks`, `config`, `crops`, `cache_hit`
and, with a high-resolution loader, `source_bytes` and `source_resolution`. On a cache hit `masks`
is `None`. On a cache miss the same payload is also kept in `child.store.payload`. The library
never writes to the database: the caller stores the result.

Example, one image through a fork, committed by the caller in its own transaction:

```python
from flockform import config_path
from flockform.ingestion import ReferencePipeline
from flockform.storage.database import ExtractionStore

def find_extraction(digest, version):
    ...  # return {"photo_id": ..., "summary": ...} from your database, or None

def run_one(steps):
    # Sequential driver for illustration; a real scheduler sends each step to the lane it names.
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value

pipe = ReferencePipeline(config_path().read_text(encoding="utf-8"), device="cuda:0",
                         lookup=find_extraction)
try:
    result = run_one(pipe.fork().process_steps(image_bytes, image_id))
    if not result["cache_hit"]:
        with conn.transaction():           # conn: your psycopg connection
            store = ExtractionStore.from_connection(conn)
            store.save(result["digest"], result["version"], image_path, image_bytes,
                       result["summary"], result["masks"], result["config"])
finally:
    pipe.close()
```

`ExtractionStore.from_connection` borrows your connection, so the deployment commits the
extraction, photo and tags in its own transaction. `save` creates the photo row when needed; to
store explicit position or capture-time overrides, call `ensure_photo(image_path, original,
metadata_overrides=...)` first and pass its id as `photo_id=` to `save`.

Source bytes stay in memory. Do not write them to logs or to JSON hand-offs.

## Storage and identity

- A photo is identified by the SHA-256 of its original bytes.
- `processing_version` (`flockform.storage.database.processing_version`) hashes
  `EXTRACTION_ALGORITHM_VERSION` and the result-affecting configuration of every stage: model
  revisions, thresholds, prompts and so on.
- `proposals.device` is part of that configuration, so it is part of the identity. The literal
  string `auto` is an identity of its own: a result computed on `cuda` is not reused by a run
  configured with `cpu`, and an `auto` run does not reuse results from an explicit `cuda` run. Pass
  an explicit device for a stable identity.
- `birefnet.device` is excluded from the identity because it only changes speed.
- When a stored photo has a different version from the current one, it is processed again and its
  old extraction is replaced in one transaction. The original is saved before inference starts, so
  a model crash does not lose the photo.
- When you change extraction behaviour in code, bump `EXTRACTION_ALGORITHM_VERSION` in
  `flockform/storage/database.py`, or stored results will hide the change.

## Native high-resolution crops

By default detection and segmentation work on the 1024 px analysis image, and the tags are cropped
from it. With `high_resolution_loader` set, detection still runs on the analysis image, but the
boxes are mapped onto the native image and BiRefNet segments native-resolution crops:

- The loader must return the source bytes for `image_id`. The pipeline never upscales. It refuses
  a source whose aspect ratio does not match the analysis image, or one above `max_source_pixels`;
  there is no silent fallback to a smaller image.
- The 512 px fast path of BiRefNet is turned off in this mode.
- The processing version gets a `native-crops-v2` suffix, so these results are stored separately.
- Crops are saved as JPEG at quality 98 without chroma subsampling, with the source hash in their
  metadata. Without the loader, crops are JPEG quality 92.
- `native_cache_lookup` can reuse a stored native-crop extraction when the analysis image and the
  source bytes still match its manifest. Any mismatch falls back to full processing.

## Mapillary references

Mapillary imagery is referenced, not copied. `flockform/storage/mapillary_storage.py` records a
Mapillary asset by image id and checksum. When the original is needed again,
`ExtractionStore.get_original` re-downloads it with `MAPILLARY_ACCESS_TOKEN` (or
`ACCESS_TOKEN`) and verifies the checksum. The library itself never downloads imagery: the
deployment fetches the bytes and passes them in, or supplies them through `high_resolution_loader`.
Mapillary imagery is CC BY-SA 4.0; credit "Imagery © Mapillary contributors".

## Troubleshooting

- **`Device 'cuda' was requested but CUDA is not available`**: PyTorch cannot see a CUDA device.
  Install a CUDA build of PyTorch and check the driver, or use `device="auto"` (falls back to the
  CPU) or `"cpu"` explicitly.
- **`only N CUDA device(s) are present`**: the requested `cuda:N` index does not exist.
- **Slow runs**: expected on the CPU. `auto` resolves to the CPU when CUDA is missing, so check
  which device your deployment passes.
- **Hugging Face 404 messages for optional files** (processor, chat template, safetensors
  variants) appear while a loader probes for files. If loading continues and extraction proceeds,
  they are harmless.
- **Model download fails or is slow**: models come from Hugging Face on first use and are cached
  in `HF_HOME`. Allow network access once, or copy a populated cache into place. Keep the pinned
  revisions unchanged.
- **Process killed without a traceback**: usually out of memory. Give the process more memory or
  run on a GPU with more memory, and reduce `clip_batch_size` if needed.
- **Nothing appears on the map**: only photos with a valid position and at least one usable tag are
  exported. Not every detected shape passes the quality gates.
