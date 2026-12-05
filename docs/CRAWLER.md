# Crawler guide

`flockform.crawler` is the production crawler that fills the Flockform database at city scale.
Given a geographic area it finds street-level photos on [Mapillary](https://www.mapillary.com/),
queues them in PostgreSQL, and runs a fleet of disposable workers that push each photo through
the GPU ingestion pipeline ([INGESTION.md](INGESTION.md)) and commit the resulting tag crops and
masks. PostgreSQL is the only durable state: workers can be killed, replaced or moved to another
machine at any time without losing work.

To deploy workers, go to [CRAWLER_DEPLOYMENT.md](CRAWLER_DEPLOYMENT.md). To write or pick an
area, see [AREAS.md](AREAS.md). For measuring a running worker, see
[CRAWLER_TIMINGS.md](CRAWLER_TIMINGS.md).

## 1. The process end to end

```mermaid
flowchart TD
    A["Area config (YAML)<br/>areas/*.yaml"] --> R["flockform-crawl map<br/>register area + map tasks"]
    R --> T["Mapillary coverage tiles (zoom 14)<br/>walking, recent, non-panorama IDs"]
    T --> V["Graph metadata check<br/>on_foot, quality, width, date"]
    V --> S["Sequence sampling<br/>one 20 m / 30 degree pass per sequence"]
    S --> AD{"Already processed<br/>with the same settings?"}
    AD -- yes --> RE["Linked, not queued again"]
    AD -- no --> Q[("process tasks<br/>crawler.tasks")]
    Q --> W["flockform-crawl worker / run<br/>lease, fetch, staged pipeline"]
    W --> C["Fenced commit<br/>crops, masks, provenance"]
    C --> DB[("PostgreSQL / PostGIS<br/>graffiti_tags, crawler.crops")]
    DB --> X["flockform-export<br/>static website data"]
    DB --> M["status / serve / monitor"]
```

1. **Configure** an area as a YAML file ([section 2](#2-area-config)).
2. **Map** it (`flockform-crawl map`). Mapping needs the Mapillary API and the database, but no
   GPU. It writes one *map task* per zoom-14 coverage tile, fetches the candidate photos, selects
   views, and finally writes one *process task* per selected photo. The area is then `ready`.
3. **Process**: workers (`flockform-crawl worker`, or `flockform-crawl run` which supervises
   one worker per GPU) lease process tasks, download the photo, run detection, CLIP gating and
   segmentation, and commit the results.
4. **Observe** progress with `status`, the `serve` dashboard or the `monitor` terminal UI.
5. **Recover**: crashed workers lose their leases, the tasks are retried, and tasks that keep
   failing become `dead` until you requeue them with `retry`.

The Mapillary images themselves are never stored. The database keeps a *reference* (image id and
SHA-256, see [INGESTION.md](INGESTION.md#mapillary-references)), the tag crops (JPEG), the masks
and skeletons, and the metadata needed to explain every decision.

## 2. Area config

An area is a polygon plus the settings for mapping, processing and workers. The file is
validated with pydantic (`flockform/crawler/config.py`); unknown keys are rejected.

```yaml
area:
  name: walking-pilot
  bbox: [13.416, 52.496, 13.423, 52.501]   # west, south, east, north; or geometry: {GeoJSON}
mapping:
  selection_mode: coverage
  sample_spacing_m: 20
workers:
  device: auto
```

| Section | Controls | Key fields (default) |
| --- | --- | --- |
| `area` | Where to crawl. Exactly one of `bbox` or GeoJSON `geometry` (Polygon or MultiPolygon, WGS84, no dateline). | `name`, `bbox`, `geometry` |
| `mapping` | Which photos are selected. | `selection_mode` (`coverage`), `additive` (`true`), `sample_spacing_m` (20), `view_heading_tolerance_deg` (30), `minimum_quality` (0.5), `minimum_capture_year` (2022), `minimum_image_width` (1024), `request_interval_seconds` (0.2), `include_roads` (`false`) |
| `processing` | How a photo is analysed. | `resolution` (2048; 512, 1024 or 2048), `high_resolution_crops` (`true`), `min_sharpness` (50), `max_exposure_fraction` (0.4), byte and pixel limits |
| `workers` | Scheduling and resources. | `device` (`auto`, `cpu`, `cuda`), `precision` (`fp32`, `fp16`), `pipeline_capacity` (4), `cpu_workers` (2), `download_threads` (8), `persistence_workers` (2), `claim_batch` (4), `lease_seconds` (180), `max_attempts` (5), `idle_exit_seconds` (120), `adaptive.*` |

See `areas/example.yaml` for a complete file with every section and [AREAS.md](AREAS.md) for the
shipped areas.

**Identity.** The area id is a SHA-256 over the whole config *and* the Flockform pipeline config
(`flockform/config.yaml`, saved into the area row as `avg_yaml`). Mapping the same file again
resumes the same area. Changing any value, even in `workers`, makes a different area. To tune
scheduling on an already mapped area use a [scheduling profile](#9-scheduling-and-performance)
instead of editing the file.

`mapping.selection_mode: coverage` (the default) has no photo budgets. The older `budgeted` mode
needs explicit `max_metadata_images` and `max_gpu_images`, and `coverage` mode rejects them; it
exists for small pilots only.

## 3. Mapping

```mermaid
flowchart LR
    P["Area polygon"] --> TC["Zoom-14 tiles<br/>sorted by distance to centre"]
    TC --> MT[("map tasks<br/>one per tile")]
    MT --> F["Tile filter<br/>foot = true, not a panorama,<br/>inside polygon, quality, year"]
    F --> B["Graph metadata in batches of 50<br/>checkpoint after every batch"]
    B --> SRC[("crawler.sources")]
    SRC --> RT["Per-tile route planning<br/>sequence_routes()"]
    RT --> SM[("crawler.samples<br/>one row per camera position")]
    RT --> PT[("process tasks")]
    PT --> RDY["area status = ready"]
```

### Coverage tiles

Mapillary publishes vector coverage tiles. The crawler reads the zoom-14 tiles that intersect the
area polygon. Each tile record carries a `foot` flag (the capture was made on foot), `is_pano`,
capture time and quality. Records outside the polygon, with `foot` not true, panoramas, captures
before `minimum_capture_year` and quality below `minimum_quality` are dropped locally, before any
per-image API call. A tile without the `foot` field at all fails the task instead of falling
back to an unbounded metadata scan.

### Verification and sampling

The surviving ids are looked up in the Graph API in batches of 50. A photo is kept only when
Mapillary reports `on_foot` true, `is_pano` false, quality and capture year above the
thresholds, and a width of at least `minimum_image_width`. The kept records go to
`crawler.sources`. Every batch is checkpointed in PostgreSQL, so an interrupted mapping continues
where it stopped.

When all tiles are mapped, `finalize` plans each tile in its own transaction. Within each capture
**sequence** it takes **one sampling pass**: a frame is suppressed only if an already kept frame
from the same sequence lies within `sample_spacing_m` (20 m) and its heading differs by less
than `view_heading_tolerance_deg` (30 degrees). Different sequences, dates and headings are all
kept. A frame with a missing heading or sequence is kept. This is a position and heading
proxy, not visual duplicate detection, and it says nothing about whether a wall is visible.

Every camera position becomes a row in `crawler.samples` with a state (`pending`,
`same-sequence-nearby-view`, `previously-processed`, `prior-result-incompatible`,
`no-eligible-on-foot-imagery`). Each retained photo becomes one `process` task keyed by its
Mapillary image id. When no unfinished map task or unplanned tile remains, the area is `ready`
and workers may start.

### Additive reuse

With `mapping.additive: true` (the default) mapping never reprocesses work that is already
done:

- A selected image id with a successful earlier extraction, in **any** area, is not queued again
  when the extraction policy and the `processing` settings match. Zero-detection results count.
  Device placement (CPU or GPU) is ignored for this comparison.
- A prior result with different settings is **kept** and reported as
  `prior-result-incompatible`. It is never silently overwritten and never inferred twice.
- Failures and quality rejections are not treated as reusable successful work.
- Creating a new discovery revision never resets queues, crops or masks.

Workers re-check this under a per-image advisory lock *before* downloading, so two overlapping
revisions do not process the same image twice, and the fenced commit locks the photo again. Two
different ids with identical original bytes reuse an existing same-version extraction by
reference. With `additive: false` mapping logs a warning and existing extractions can be
replaced.

### Refresh, resume, roads

- `map --config FILE` registers (or resumes) the area for that exact config.
- `map --area ID --max-tasks 0` resumes an interrupted mapping from the database snapshot, with
  no local file.
- `map --config FILE --refresh` creates a **new** additive revision (a new area id) to discover
  imagery uploaded since. Old results are untouched; images already processed are linked, only
  new ones are queued. Do not use `--refresh` to resume.
- `mapping.include_roads: true` additionally fetches OpenStreetMap streets from an Overpass
  endpoint. They are only used by the legacy budgeted modes; coverage mode does not need them.

## 4. The task queue

All coordination goes through the table `crawler.tasks` (see [section 10](#10-database-tables)).
Each row is a `map` or `process` task with a status:

```mermaid
stateDiagram-v2
    [*] --> ready
    ready --> leased: claim (SKIP LOCKED)
    retry --> leased: claim
    leased --> done: fenced commit
    leased --> rejected: quality gate / additive reuse
    leased --> retry: error, released task, expired lease
    retry --> dead: attempts >= max_attempts
    leased --> dead: attempts >= max_attempts
    dead --> retry: flockform-crawl retry
    done --> [*]
    rejected --> [*]
```

- **Lease.** A worker claims tasks with `SELECT ... FOR UPDATE SKIP LOCKED`, so concurrent
  workers on any number of machines receive disjoint tasks. The claim also sets `lease_until`
  (`workers.lease_seconds`, default 180) and a fresh `lease_token`, and counts an attempt.
  `claim_batch` (4) tasks are leased per transaction to save round trips.
- **Heartbeat.** A background thread extends the lease of every task the worker holds, every
  `min(15, lease/3)` seconds, and writes a row to `crawler.workers` with live metrics.
- **Fencing.** Completion happens in a transaction that first locks the task row *where the
  lease token still matches and the lease has not expired*. A worker that lost its lease
  (stalled, partitioned, replaced) cannot commit; its results are discarded (`LeaseLost`).
- **Expiry.** Leases that expire without a heartbeat are swept at the next claim: the task
  becomes `retry`, or `dead` once `max_attempts` (5) is reached.
- **Failure.** A failing task is set to `retry` with exponential backoff (`min(900, 5 * 2^attempts)`
  seconds) and the error text, or `dead` when attempts are used up. A task that was claimed but
  never started (graceful stop) is released at once and its attempt refunded.
- **Terminal states.** `done` (committed), `rejected` (failed the input quality gate, or reused
  an earlier result; the reason is stored in `result`) and `dead`.
- **Retry dead tasks** after fixing the cause: `flockform-crawl retry --area AREA`.

## 5. The worker

A worker is `flockform-crawl worker` (one process, one device) or `flockform-crawl run` (a
supervisor that starts one worker per detected GPU, [section 7](#7-supervisor-and-multiple-gpus)).
One process owns **one set of models** on one device and overlaps everything else around it.

```mermaid
flowchart LR
    CL["Queue control<br/>claim, prefetch URLs"] --> IO1["I/O pool<br/>download thumbnail,<br/>quality gate, cache lookup"]
    IO1 --> CPU1["CPU pool<br/>prepare image"]
    CPU1 --> GPU1["GPU owner thread<br/>detect: GroundingDINO + CLIP"]
    GPU1 --> IO2["I/O pool<br/>download original<br/>(only when something was detected)"]
    IO2 --> GPU2["GPU owner thread<br/>segment: BiRefNet on native crops"]
    GPU2 --> CPU2["CPU pool<br/>clean, normalise, skeleton,<br/>crop JPEG"]
    CPU2 --> PW["Persistence pool<br/>fenced commit"]
    PW --> DB[("PostgreSQL")]
    HB["Heartbeat thread"] -.-> DB
```

| Lane | Work |
| --- | --- |
| Queue control (1 thread) | Leases tasks, prefetches Graph image URLs for each batch, off the GPU thread. |
| I/O pool (`download_threads`) | Thumbnail and original downloads, input quality check, extraction-cache lookups, source rows, additive history. |
| CPU pool (`cpu_workers`) | Pre-processing, mask cleanup and filtering, normalisation, skeletonisation, crop JPEG encoding. |
| GPU owner (calling thread) | Setup, detection, CLIP gate and BiRefNet segmentation. The only thread that touches the models. |
| Persistence pool (`persistence_workers`) | Fenced database commits. |

Each image is a generator that yields the lane it needs next; the scheduler in
`worker/stages.py` advances it there. Different images overlap, so while one image waits for a
download or a commit another uses the GPU. Ready segmentation is run first, so large decoded
originals are retired quickly. The models come from `flockform.ingestion.ReferencePipeline`, built
from the area's saved pipeline config, so every worker of an area extracts identically.

### What happens to one photo

1. **Lease and prefetch.** The control thread claims a batch and resolves the image URLs.
2. **Additive check.** The worker takes an advisory lock on the image id and looks at the
   history. A compatible earlier result finishes the task immediately (`done` or `rejected`
   with `additive` set in the result) without downloading anything. A contended id is deferred
   for 10 seconds.
3. **Download and quality gate.** The analysis image (`processing.resolution`, default 2048)
   is downloaded and checked: pixel budget, minimum size, sharpness, exposure. A failing image
   is finished as `rejected` with reasons such as `blur-or-insufficient-texture`.
4. **Detect.** GroundingDINO proposes graffiti boxes, CLIP checks them.
5. **Native crops.** Only if there are detections is the original image downloaded
   (`processing.high_resolution_crops`), and BiRefNet segments the crops at native resolution.
   The extraction cache is consulted first, so a known photo reuses its masks.
6. **Commit.** One fenced transaction (4 round trips, 6 with masks) writes:
   - the photo, the *reference* to its source, the extraction summary (shared tables, see
     [DATABASE.md](DATABASE.md));
   - accepted masks (cleaned, normalised, skeleton) into `graffiti_tags`;
   - every detection crop as a JPEG into `crawler.crops`, with mask-based duplicate features;
   - a `crawler.runs` row (summary, quality, `processing_version`) and a `done` event;
   - proposals into `crawler.duplicate_pairs` and `identity_state = 'review'` for crops that
     look like earlier ones (nearby, similar perceptual hash, ORB matches). These are review
     evidence only; nothing is merged or deleted automatically.
   If the lease is gone, the whole transaction rolls back.

The source image bytes are discarded after the commit. Re-downloading an original later works
through the stored reference and `MAPILLARY_ACCESS_TOKEN`.

### Stopping

`SIGINT` or `SIGTERM` stops new claims and lets admitted images finish and commit; unstarted
leased tasks are handed back immediately. A worker also exits by itself after
`workers.idle_exit_seconds` (120) without work, and after `--limit N` committed images. A CUDA
out-of-memory error ends the process after recording the retry state; the supervisor or your
process manager restarts it. A hard kill is safe but may repeat inference for the photos that
were in flight.

## 6. Adaptive admission

With `workers.adaptive.enabled: true` (default), `worker/adaptive.py` decides how many images
may be in flight at once, between `adaptive.min_inflight` (2) and `adaptive.max_inflight` (12,
also capped by `max_batch_claim`). It never adds model replicas. The rules are deliberately
conservative:

| Signal (sampled every 5 s, smoothed) | Reaction |
| --- | --- |
| Memory above `max_memory_fraction` (0.80) or less than `min_available_memory_bytes` (2 GiB) free | Pause admission and halve the target at once. cgroup v1/v2 limits are used when visible, so container limits count. |
| API throttling (HTTP 429, Graph "request limit") or download errors | Halve the target and the I/O gate. |
| Commits waiting for a writer (`max_persist_backlog`) | Reduce by one and stop claiming. A slow database never causes more writers. |
| CPU above `max_cpu_percent` (90) | Reduce the target and the CPU gate by one. |
| The GPU thread is waiting for input (starvation) while memory and CPU have headroom | Grow by one, at most once per 15 s cooldown. |
| No telemetry available | No growth. |

Images that have finished inference but are waiting to commit sit in a separate commit buffer, capped
by `adaptive.max_persist_backlog`, and do not count against the GPU in-flight limit. When that buffer
is full, admission stops. GPU idle time while only commits are in flight is reported as
`gpu.idle.blocked_on_persist`. Each buffered image keeps its database connection, so a worker can hold
up to `max_persist_backlog` more connections than before; check `max_connections` for large fleets.

Waiting work, not running work, counts towards the backlog thresholds. Memory limits are
admission guards, not hard reservations: images already admitted can still allocate. Each change
is logged with its reason (`Adaptive limits: ... reason=...`) and exposed in the heartbeat
metrics (`adaptive_reason`, `admission_paused`, queue depths).

## 7. Supervisor and multiple GPUs

`flockform-crawl run --area AREA` requires a `ready` area and a usable device. It starts **one
worker process per visible GPU** (`cuda:0`, `cuda:1`, ...) or one CPU worker, using the `spawn`
start method. Every 30 seconds it:

- stops when no `process` task is `ready`, `retry` or `leased`;
- counts workers that exited with an error and gives up after `workers.max_attempts` restarts
  per device (queued tasks are untouched);
- restarts workers if all of them exited while work remains.

There is always exactly one worker per GPU. A worker already overlaps downloads, CPU stages
and persistence with its GPU stage, so a second model copy on the same GPU would only cost
memory. `workers.max_gpu_processes` is ignored; it stays in the config schema only because area
IDs hash the full config. `flockform-crawl run --device cpu|cuda|auto` overrides the area's saved
`workers.device` for one run, for example to work through a `device: cuda` area on a CPU host.
To use a second machine, run another supervisor or worker there with the same `DATABASE_URL`.

Select GPUs with `CUDA_VISIBLE_DEVICES`. Do not run two supervisors on the same GPU.

## 8. Resume, retry and provenance

- **Resume mapping**: rerun `map` (same config) or `map --area ID`.
- **Resume processing**: just start a worker again. Done tasks are never repeated; expired leases
  become `retry`.
- **Requeue dead tasks**: `flockform-crawl retry --area AREA` sets them back to `retry` with
  zero attempts.
- **Provenance.** Every area row stores the pipeline config used (`avg_yaml`) and a code
  provenance string, `flockform <version>[+<git sha>]`, in `recipe`. It is informational: it is
  logged by workers and never compared or enforced. `crawler.runs` stores the
  `processing_version` and the full quality and extraction summary for each photo, and
  `crawler.events` records every completion. Mapillary attribution (CC BY-SA) is kept in the
  stored source metadata.

## 9. Scheduling and performance

Throughput is usually limited by **database round trips**, not by the GPU. On a worker 160 ms
from its database, every SQL statement costs a full round trip, a photo needs dozens of them, and
two writer threads capped a T4 worker at about 0.5 photos/s with the GPU more than half idle. What
the code does about it, and what is still true:

- **Few-round-trip commit**: 4 round trips (6 with masks) instead of about 22, verified to write
  exactly the same rows as the original commit (`tests/crawler/test_commit_equivalence.py`).
- **Batched claims** (`claim_batch`) and **prefetching Graph image URLs** per batch.
- **One-statement rate limiter**: the shared Mapillary limiter (`crawler.rate_limits`, one row
  per access token across all workers) reserves a slot in a single autocommitted statement.
- **Backlog counts waiting work only**, so many writers do not trigger back-pressure by merely
  running.
- **Put the database near the GPU.** This is the largest single lever; it makes the settings below
  nearly irrelevant.
- **More writers help when latency is high.** `areas/schedules/fast.yaml` is a ready scheduling
  profile (8 persistence workers, backlog 8, up to 16 in flight, 300 s leases) that measured
  about 80% more throughput at 160 ms RTT. Use it for remote databases:

  ```bash
  flockform-crawl worker --area AREA --device cuda --scheduling-profile areas/schedules/fast.yaml
  ```

  A scheduling profile applies **only** its `workers:` section to the saved area. It cannot
  change `workers.precision`, because precision changes numerics (see below).
- **fp16** (`workers.precision: fp16`, CUDA only): runs GroundingDINO and BiRefNet forward
  passes under autocast and casts outputs back to fp32. It changes results slightly, so it is part
  of the mapped area, never a scheduling switch. Its speed-up and agreement with fp32 have not been
  measured; try it on a small area first.
- **Crops dominate storage.** In a measured 17,000-photo area, `crawler.crops` was about 19 GB of
  a 20 GB database: roughly 2 crops per photo at about 400 KB each, while only around 12% of photos
  ended with an accepted mask. Plan disk and backups for it.
- **Opt-in transport flags.** `--optimize-rate-limit` forces the one-statement limiter (already
  the default for ordinary worker connections). `--pipeline-writes` wraps store writes in
  psycopg pipelines and measured **no gain**; `--optimize-io` turns both on. Leave them off unless
  you are benchmarking.
- **Measure before tuning**: `--timings` prints bounded stage and SQL summaries, see
  [CRAWLER_TIMINGS.md](CRAWLER_TIMINGS.md).

## 10. Database tables

The crawler adds the schema `crawler` next to the shared Flockform tables. Created by
`flockform-crawl init` (idempotent).

| Table | Purpose |
| --- | --- |
| `crawler.areas` | One row per mapped area: id, name, full config (`config`), pipeline config (`avg_yaml`), code provenance (`recipe`), status `mapping` or `ready`. |
| `crawler.tasks` | The queue. `kind` (`map`/`process`), `external_key` (tile or image id), `region`, `ordinal`, `payload`, `status`, `attempts`, `available_at`, lease columns, `result`, `error`. Unique per (area, kind, key). |
| `crawler.sources` | Verified Mapillary image metadata (position, sequence, capture time) per area. No image bytes. |
| `crawler.samples` | Camera positions with selection state, for coverage maps and review. |
| `crawler.roads` | Optional OpenStreetMap streets. |
| `crawler.runs` | One row per committed photo: source SHA-256, `processing_version`, extraction summary, input quality. |
| `crawler.crops` | Every detection crop (JPEG), geometry, whether its mask was accepted, duplicate features and `identity_state`. |
| `crawler.duplicate_pairs` | Duplicate proposals with evidence and decision, for review. |
| `crawler.workers` | Heartbeats and live metrics per worker. |
| `crawler.events` | Append-only completion log. |
| `crawler.rate_limits` | Shared Mapillary request limiter, one row per credential. |
| `crawler.schema_version` | Schema version (currently 1); a mismatch stops every command. |

Shared tables written by the commit: `original_assets` (source references), `graffiti_photos`,
`photo_sources`, `current_extractions` and `graffiti_tags` (the masks the website export reads),
and `ingestion_errors`. See [DATABASE.md](DATABASE.md). Table, column and version names are stable
identifiers of live databases; they are not renamed.

`flockform-crawl init` creates the schemas and PostGIS, and (if `DATABASE_URL` names a role that
does not exist) a least-privilege login role with the grants it needs. Normal runs with only
`DATABASE_URL` just verify the schema and need no DDL rights.

## 11. Monitoring

| Tool | What it is | Needs |
| --- | --- | --- |
| `flockform-crawl status [--area A] [--watch] [--json]` | Progress table from the database: task counts per kind and state, crops and masks, selection states, live workers with GPU and pipeline metrics. `--json` adds `scan_state` (`discovery-incomplete`, `processing`, `processing-errors`, `prior-results-need-review`, `selected-images-complete`). | `DATABASE_URL` |
| `flockform-crawl serve [--host H] [--port P]` | Authenticated HTTP dashboard and JSON API (default `127.0.0.1:8080`). | `MANAGEMENT_TOKEN`, `crawler` extra |
| `flockform-crawl monitor` | Read-only terminal UI. | `monitor` extra |

`selected-images-complete` means the *selected* photos are finished. It is camera-sample coverage,
not proof that every wall was seen.

### Dashboard

`serve` refuses to start without `MANAGEMENT_TOKEN`. The page at `/` is public but empty; it asks
for the token, keeps it in memory only, and calls the API under `/private/...` with
`Authorization: Bearer <token>`. Endpoints: `/health`, `/api/status`,
`/api/areas/{id}/coverage` (paginated GeoJSON), `/regions`, `/crops`, `/duplicate-pairs`, and
`/api/crops/{id}.jpg`. Keep it on localhost or behind a TLS reverse proxy; the crops are
street-level imagery derivatives.

### Terminal monitor

```bash
pip install -e ".[monitor]"
flockform-crawl monitor                 # pick a run
flockform-crawl monitor --latest        # most recent run
flockform-crawl monitor --area berlin-ring --interval 15
```

It has tabs for overview, coverage, quality (yield of detections and masks), workers and errors
(keys `1` to `5`; `r` refresh, `p` pause, `+`/`-` interval, `s` select run, `a` next area, `q`
quit). The connection is forced read-only on the server with a 10 s statement timeout, so it can
run on a laptop with a read-only role and cannot change queues. It does not initialise the schema.

## 12. CLI reference

All commands read `.env` from the current directory (without overriding real environment
variables). Install with `pip install -e ".[crawler]"` (add `monitor` for the TUI).

| Command | Purpose |
| --- | --- |
| `flockform-crawl init` | Create or verify PostGIS and the Flockform and `crawler` schemas. Uses `DATABASE_ADMIN_URL` if set. |
| `flockform-crawl map` | Map an area. One of `--config FILE` (register or resume) or `--area ID` (resume). |
| `flockform-crawl worker` | One persistent worker on one device. |
| `flockform-crawl run` | Supervisor: one worker per GPU until the queue is empty. `--device` overrides the saved device policy. |
| `flockform-crawl status` | Progress from the database. |
| `flockform-crawl serve` | Dashboard and API. |
| `flockform-crawl monitor` | Read-only terminal UI. |
| `flockform-crawl retry --area A` | Requeue dead tasks. |
| `flockform-crawl regate` | Replay the CLIP gate's hard negatives on stored crops. Dry run unless `--apply`. |

Every command except `init` and `monitor` initialises (verifies) the schema first. `--area`
accepts an area id or a name; if omitted and the database holds exactly one named area, that
one is used.

**`map`**

| Flag | Meaning |
| --- | --- |
| `--config FILE` | Area YAML. Registers the area or resumes it if this exact config exists. |
| `--area ID` | Resume from the database snapshot, no local file needed. Mutually exclusive with `--config`. |
| `--max-tasks N` | Map-task batches to process (default 20). `0` means all. |
| `--region R` | Only work on one region (ids are shown by the monitor and `/regions`). |
| `--refresh` | New additive revision of the area. Requires `--config`. |

It prints `{"area_id": ...}` first and `{"area_id", "mapping_ready", "task_batches"}` at the end.
Ctrl+C is safe: progress is committed and leases expire by themselves.

**`worker`**

| Flag | Meaning |
| --- | --- |
| `--area A`, `--region R` | Which area, and optionally one region. |
| `--limit N` | Stop after N committed images (0 = until idle). |
| `--device cpu\|cuda\|auto` | Override the saved device for this process. `cuda` without a GPU is an error; there is no silent CPU fallback. |
| `--scheduling-profile FILE` | Use only the `workers:` section of this file. |
| `--timings`, `--timings-every N` | Print bounded timing tables every N tasks (default 100). |
| `--optimize-io`, `--optimize-rate-limit`, `--pipeline-writes` | Opt-in transport changes, [section 9](#9-scheduling-and-performance). |

**`status`**: `--area A`, `--watch` (refresh every 2 s), `--json`.
**`serve`**: `--host` (default `127.0.0.1`), `--port` (default 8080).
**`monitor`**: `--area`, `--latest`, `--interval SECONDS` (minimum 5, default 15), `--detail-every N`.
**`run`**, **`retry`**: `--area` (required for `retry`).

**`regate`** re-scores the stored crop (`crawler.crops`) of every graph-usable tag with
`clip_gate.hard_negative_texts`, or with the recommended pedestrian and bike-lane-symbol
prompts if the config lists none. It applies only the hard-negative rule
([ALGORITHM.md, section 2.3](ALGORITHM.md#23-second-clip-gate)). Stored crops come from the native
photo, not the contrast-corrected image the gate saw, so replaying the whole gate would reject
about 1 % of tags at random. It runs on CPU in a few minutes and needs no re-crawl.
With `--apply` it sets `graph_usable = false` in one transaction and records each change under
`current_extractions.summary -> 'hard_negative_backfill'`. The module docstring of
`flockform/crawler/regate.py` has the SQL to revert. Run it before `npm run export` when
older areas, whose frozen YAML has no hard negatives, have added tags.

| Flag | Meaning |
| --- | --- |
| `--apply` | Write the changes (default: dry run). |
| `--out FILE` | Write the full report, every rejected tag with its prompt and margin, as JSON. |
| `--limit N` | Score at most N tags. |
| `--device D` | Torch device for CLIP (`auto`, `cpu`, `cuda:0`, ...). |

## 13. Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | all | Runtime PostgreSQL/PostGIS URL. Must be outside the disposable worker host. Verified TLS (`sslmode=verify-full`) uses the bundled public CA roots unless you set `sslrootcert` or `PGSSLROOTCERT`. |
| `DATABASE_ADMIN_URL` | `init` | Optional administrator URL for first-time setup. Must target the same database. Workers do not need it. |
| `MAPILLARY_ACCESS_TOKEN` | map, worker | Mapillary Graph API token (`ACCESS_TOKEN` is accepted as an alias). |
| `MANAGEMENT_TOKEN` | `serve` | Bearer token for the dashboard API. Required. |
| `HF_HOME`, `HF_TOKEN` | worker | Hugging Face model cache directory, and an optional token for model downloads. Persist the cache; it is only a download optimisation. |
| `PGSSLMODE`, `PGSSLROOTCERT`, `PGHOST`, `PGOPTIONS` | all | Standard libpq settings. |
| `CUDA_VISIBLE_DEVICES` | run, worker | Restrict the GPUs used. |
| `PYTORCH_INDEX` | `deploy/install.py` | Torch wheel index (CPU or CUDA) at install time. |
| `GRAFFITI_TEST_DATABASE_URL` | tests | Disposable PostGIS database whose name ends in `_test`. |

Never commit a `.env` file or put tokens in an area YAML.

## 14. Validation and testing

```bash
pip install -e ".[dev,crawler,monitor]"
pytest -q tests/crawler       # or pytest -q for the whole repository
ruff check .
```

The suite runs without model weights. It covers configuration and bounding-box validation, tile
and view selection, coverage-first sampling and additive reuse, task leasing and fencing,
the staged pipeline (lane overlap, bounds, graceful drain, cleanup, OOM handling, one shared
model initialisation), byte-identical staged and sequential output, adaptive admission limits,
timings, the dashboard (including unauthenticated rejection), the deploy bundle and host setup.

### Tests against real PostGIS

About a dozen tests need a real database: concurrent claims, lease expiry and stale completions,
commit rollback, the 10-table equivalence of the fast commit, bootstrap with a non-superuser role,
pagination and spatial subdivision checkpoints, the shared rate limiter. They skip unless
`GRAFFITI_TEST_DATABASE_URL` is set to a disposable PostGIS database **whose name ends in
`_test`**; each test creates its own UUID-named schema and removes only that. Never point it at
production.

```bash
# any disposable PostGIS
GRAFFITI_TEST_DATABASE_URL=postgresql://tester:pw@127.0.0.1:5432/crawler_test pytest -q tests/crawler

# or the self-contained stack (Docker): a throwaway postgis/postgis container plus the tests image
docker compose -f deploy/compose.test.yaml up --build --abort-on-container-exit --exit-code-from tests
docker compose -f deploy/compose.test.yaml down
```

The GitHub workflow `crawler-verify.yml` runs the same Compose stack when started manually.

### Gates before a first production run

Unit tests do not prove a GPU deployment. Before a large area:

1. Build the image or prepare the host on the real hardware; confirm `torch.cuda.is_available()`.
2. Map a small area with a real token and check the tile and metadata counts.
3. Run a bounded worker (`--limit 10`) and inspect crops and masks.
4. Kill a worker mid-run and confirm the tasks come back and nothing is committed twice.
5. Restore a backup and test your database TLS and least-privilege role.

No precision or recall figures are claimed for the detector, and the duplicate proposals are not a
guarantee of unique physical graffiti.
