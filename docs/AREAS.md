# Areas

An *area* is a YAML file that tells the crawler where to look and how to select and process photos.
Location is configuration, not code: adding a file under `areas/` maps nothing and costs nothing. Work
starts only when you run `flockform-crawl map` on it ([CRAWLER.md](CRAWLER.md#3-mapping)).

## 1. The shipped areas

| File | Where | Size | Tiles | Policy |
| --- | --- | --- | --- | --- |
| `areas/berlin.yaml` | Bounding box around Berlin | about 1,700 km2 | 832 | Wide, permissive: 2022 and later, quality 0.5, `device: auto`. The all-city reference, not a recommended first run. |
| `areas/berlin-ring.yaml` | Inside the S-Bahn Ringbahn | about 85 km2 | 53 | Strict, 2024 and later, quality 0.65, tuned for a GPU worker. |
| `areas/berlin-outer-dense.yaml` | Densely populated Berlin outside the Ring | about 100 km2 in 163 fragments | 229 | Same policy as the Ring, different polygon. Generated. |
| `areas/neukoelln.yaml` | The Neukoelln locality (Ortsteil) | about 12 km2 | 11 | Same strict policy, small enough for a first full run. |
| `areas/example.yaml` | Same bounding box as `berlin.yaml` | | | A fully commented template with every section. Copy it to start a new area. |
| `areas/pilot.example.yaml` | A tiny bounding box (about 480 m by 560 m) in central Berlin | about 0.3 km2 | 2 | The smallest sensible smoke test: a handful of settings, everything else default. |
| `areas/schedules/fast.yaml` | | | | Not an area: a [scheduling profile](#6-scheduling-profiles). |

Tile counts are zoom-14 coverage tiles that intersect the polygon; they decide how many map tasks
are created. Photo and GPU work scales with polygon area and local Mapillary density, not with the
tile count (the Ring has about 17,000 selected photos).

## 2. The shared selection policy

The Ring, outer-dense and Neukoelln areas share one policy (`selection_mode: coverage`):

- **Walking imagery only.** Candidates come from Mapillary coverage tiles with `foot = true` and
  are confirmed by the Graph API field `on_foot`. Mapillary describes `on_foot` as a model
  prediction, not ground truth. Panoramas are excluded.
- **Recent and sharp.** Captured in 2024 or later, `quality_score` at least 0.65, image width at
  least 1024.
- **No photo budgets.** Every eligible id from every tile is verified. There is no cap on photos,
  no per-tile cap and no two-directions-per-cell quota.
- **One sampling pass within each sequence.** Frames are thinned to one per 20 m and 30 degrees of
  heading *inside the same capture sequence*. Different sequences, dates and headings are all kept;
  missing heading or sequence data keeps the frame.
- **Analyse at 2048, crop at native resolution.** Detection runs on the 2048 px image; the
  original is downloaded only when something was detected.
- **Additive.** Photos already processed with the same settings (in any area) are reused, not
  reprocessed ([section 4](#4-additive-coverage)).

This is coverage of *eligible imagery*, not of every Mapillary image and not proof that every wall
was visible. A 20 m pass can still miss occluded graffiti.

### Worker settings in the shipped areas

The Ring and outer-dense files carry GPU worker defaults: `device: cuda` (override with `flockform-crawl run --device cpu`), 4 CPU
workers, `pipeline_capacity: 6` and up to 16 images in flight, 8 persistence workers (commits are
latency-bound, not load-bound), `claim_batch: 4`, 300 s leases. Neukoelln uses the smaller
`cpu_workers: 2`, `pipeline_capacity: 4`. These came from a performance review
([CRAWLER.md](CRAWLER.md#9-scheduling-and-performance)); if your database is close to your GPU you
can use smaller values. Remember that changing *any* value makes a new area id, so tune on
a profile with `--scheduling-profile` when you already mapped.

## 3. How each area was selected

### `berlin-ring`: inside the S-Bahn Ring

The **Ringbahn** circle line, not the much larger A10 motorway ring and not all of Berlin. The polygon
is hand drawn through approximate station positions (Gesundbrunnen, Ostkreuz, Suedkreuz, Westkreuz
and so on) joined by straight chords. It is a practical sampling boundary, not an official boundary or
a track trace; narrow strips near the railway may be included or excluded. Tempelhof uses the
station coordinates published for Berlin-Tempelhof; all other points are approximate. The polygon is
validated before mapping (valid WGS84 polygon, no dateline wrap).

### `berlin-outer-dense`: densely populated Berlin outside the Ring

Built from the Berlin Umweltatlas *Einwohnerdichte 2023* (population density, block level, open
data from the GDI Berlin WFS) by `scripts/build_dense_outer_area.py`:

1. Keep blocks with at least 150 inhabitants per hectare **and** a residential structure type
   (Gruenderzeit courtyard blocks, 1920s to 1940s perimeter blocks, 1950s to 1970s row buildings,
   1990s and later rental flats, high-rise estates).
2. Exclude villas and detached or row houses, commercial and industrial land, hospitals, schools,
   parks and other low-density land, even where a block is dense.
3. Buffer the blocks so streets join them (about 30 m margin), subtract the Ring polygon, drop
   fragments under 5 ha, simplify by 10 m.

The result is a MultiPolygon of 163 fragments, about 100 km2, not an official boundary. Rule of
thumb for the threshold before the fragment filter: 100 per ha is about 141 km2, 150 about 105
km2, 200 about 77 km2. The high-rise estates (Marzahn, Hellersdorf, Gropiusstadt) hold roughly a
third of the people in the selection; raise `--min-density` or edit `EXCLUDE` in the script if you
do not want them.

Its 229 tiles are cheap to download; only photos inside the polygon are verified and processed. The
mapping step reports the real count before any GPU work, so review it and run a small pilot
first.

### `neukoelln`: one locality

The **Ortsteil Neukoelln** (the inner-city locality), not the larger borough that includes Britz,
Buckow and Rudow. The polygon is the GeoNames 2864695 shape from the *blackmad/neighborhoods*
`gn-berlin.geojson` (a 2013 snapshot, simplified by 0.00005 degrees, about 3 to 6 m). It is not a
current cadastral boundary. Geography is entirely configurable; it is a convenient 12 km2 area
for a first complete run.

Neukoelln was also the reason for the tile-first design. The coverage tiles carry a boolean `foot`
field, while the Graph API offers `on_foot` only as a returned field, not as a search filter.
Filtering on `foot` locally discards non-walking imagery before any per-image API call or GPU work.
On one inspected Neukoelln tile, 12,685 of 75,422 records were flagged walking, and ten ids from each
group checked against Graph `on_foot` all agreed. That supports the early filter; it is not a claim
of universal accuracy.

### `berlin` and `example`

Both use the whole Berlin bounding box (`[13.088, 52.338, 13.762, 52.675]`), which is far larger
than the city and includes much of Brandenburg. They are permissive (2022 and later, quality 0.5)
and meant as a template. Start from a small area instead.

## 4. Additive coverage

Earlier crawls used *budgeted* pilots (for example 2,000 photos for a city). Those were samples,
not scans. The current default is coverage-first and additive, so a larger or newer scan builds on
the previous ones without redoing any work:

- `mapping.additive: true` links each selected Mapillary id to a successful earlier extraction in
  any area when the extraction policy and the `processing` settings match. It is not queued again.
  Device placement is ignored in this comparison.
- A prior result with different settings, or one whose extraction data is missing, is preserved and
  reported as `prior-result-incompatible`. It is never overwritten, never relabelled as new and
  never inferred repeatedly. Inspect these before deciding on a separate reprocessing policy.
- Workers re-check history under a per-image lock before downloading, and the commit locks the photo,
  so overlapping revisions cannot process an id twice.
- Creating a new revision never resets queues, crops or masks. Reuse is visible through task and
  photo references, not by duplicating old masks as new output.
- Setting `additive: false` replaces existing extractions and is not a normal policy.

### Run an additional-coverage pass

Do not restart a finished queue: the selection changed, so map a new revision. With Docker or a
host ([CRAWLER_DEPLOYMENT.md](CRAWLER_DEPLOYMENT.md)) the equivalent CLI is:

```bash
flockform-crawl map --config areas/berlin-ring.yaml --refresh --max-tasks 0
```

This does mapping, API and database work but starts **no** inference. It discovers imagery again,
creates a new area id (keep the printed id), and enqueues only ids not already processed
compatibly. Inspect the new, reused, suppressed and incompatible counts (`flockform-crawl status --json`)
before allocating GPU time, then run a bounded pilot (`worker --area NEW_ID --limit 10`) and then the
rest. Resume an *interrupted* mapping with `map --area NEW_ID --max-tasks 0`, never with another
`--refresh`.

Status values worth knowing: `previously-processed`, `prior-result-incompatible`,
`same-sequence-nearby-view` (suppressed by the 20 m rule), `no-eligible-on-foot-imagery`. The final
scan state `selected-images-complete` means the selected photos are done, not that all walls were
scanned.

On a large existing database you can add the lookup index for history queries; it is optional for
correctness:

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS run_image_idx
ON crawler.runs(image_id, completed_at DESC);
```

## 5. Writing a new area

1. Copy `areas/example.yaml` (or start from `areas/pilot.example.yaml`) to `areas/my-area.yaml`.
2. Set `area.name` and either a `bbox` (`[west, south, east, north]`) or a GeoJSON `geometry`
   (`Polygon` or `MultiPolygon`, WGS84 longitude/latitude, no dateline wrapping). `bbox` and `geometry`
   are mutually exclusive. Latitude must lie within 85 degrees.
3. Choose the policy. Copy the strict one from `berlin-ring.yaml` (`minimum_capture_year`,
   `minimum_quality`, `sample_spacing_m`) unless you have a reason to be more permissive. Unknown keys
   are rejected, so typos fail early.
4. Check it parses and see how many tiles it touches:

   ```bash
   python -c "from flockform.crawler.config import load; from flockform.crawler.discovery.coverage_tiles import tile_cells; c = load('areas/my-area.yaml'); print(c.area.name, len(tile_cells(c)), 'tiles')"
   ```

5. Map a tiny area first (a few hundred metres across), run a bounded worker (`--limit 10`), look at
   the crops and masks, and only then scale up.
6. Commit the YAML with a header comment explaining where the polygon came from. The deploy bundle
   includes everything under `areas/`.

Remember that `workers.*` values are part of the area id. If you only want different scheduling
later, use a [scheduling profile](#6-scheduling-profiles) rather than editing the area.

Polygon sources that work well: a GeoJSON boundary you trust (administrative areas, with attribution and
simplification), a hand-drawn polygon from a tool such as geojson.io, or a generated one like the
outer-dense area below.

### Generating an area: `scripts/build_dense_outer_area.py`

The generator for `berlin-outer-dense.yaml`. It downloads the population-density blocks from the
GDI Berlin WFS, applies the rules in [section 3](#berlin-outer-dense-densely-populated-berlin-outside-the-ring)
and writes a config that reuses every non-area setting from the Ring file. It makes no Mapillary
calls and starts no work. It needs the base `flockform` dependencies plus `shapely`, `numpy` and
`pyyaml` (the `crawler` extra) and network access.

```bash
python scripts/build_dense_outer_area.py                       # defaults: 150 per ha, 5 ha fragments
python scripts/build_dense_outer_area.py --min-density 200     # stricter, about 77 km2
python scripts/build_dense_outer_area.py --min-fragment-ha 10 --out areas/my-dense-area.yaml
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--min-density` | 150 | Minimum inhabitants per hectare. |
| `--min-fragment-ha` | 5 | Drop fragments smaller than this. |
| `--ring` | `areas/berlin-ring.yaml` | Polygon to subtract; its mapping, processing and workers sections are copied. |
| `--out` | `areas/berlin-outer-dense.yaml` | Output file. |

It overwrites the output file, writes a header comment with the thresholds, and prints the geometry
type, the number of parts and the area. Review the result on a map before mapping it. Use the script
as a pattern for other cities: replace the WFS URL, the property names (`ew_ha_2023`, `etypklar`)
and the exclusion list.

## 6. Scheduling profiles

`areas/schedules/fast.yaml` is a regular config file whose only meaningful part is the `workers:`
section; its `area:` block is a placeholder that makes the file valid. Use it on an already mapped
area to tune scheduling without remapping:

```bash
flockform-crawl worker --area AREA --device cuda --scheduling-profile areas/schedules/fast.yaml
```

The profile replaces the saved `workers` settings for that process only; the saved selection and
processing settings stay as mapped. It must have the same `workers.precision` as the area, because
precision changes numerics. The values (8 persistence workers, backlog threshold 8, up to 16 in
flight, 300 s leases, claim batches of 4) fit a high-latency database; see
[CRAWLER.md](CRAWLER.md#9-scheduling-and-performance).
