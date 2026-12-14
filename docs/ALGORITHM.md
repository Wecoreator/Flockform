# How Flockform works

This document describes what the code actually does, step by step, with the parameters
from [`flockform/config.yaml`](../flockform/config.yaml). It is meant for people who want
to understand, reproduce or criticise the method. File names in `code font` are relative
to the repository root.

Contents:

1. [Overview](#1-overview)
2. [Ingestion: from photo to tag skeleton](#2-ingestion-from-photo-to-tag-skeleton)
3. [Export and the coverage grid](#3-export-and-the-coverage-grid)
4. [Location selection](#4-location-selection)
5. [Synthesis: from tag skeletons to one average tag](#5-synthesis-from-tag-skeletons-to-one-average-tag)
6. [Determinism](#6-determinism)
7. [Known limitations and failure modes](#7-known-limitations-and-failure-modes)

## 1. Overview

Flockform answers one question: *what would a graffiti tag look like if it were shaped
by the tags around a given point on the map?* The result is a **creative composite**, not
a pixel average and not a statistical estimate of local style.

```mermaid
flowchart LR
    A[Geotagged photos] --> B[Ingestion<br/>GPU, offline]
    B --> C[(PostgreSQL / PostGIS<br/>originals + masks)]
    C --> D[Static export<br/>masks only]
    D --> E[Static website]
    E --> F[Pin + count]
    F --> G[Select nearby tags<br/>TypeScript]
    G --> H[Weighted graph synthesis<br/>Python in Pyodide]
    H --> I[PNG, 512 x 512]
```

Three stages with very different costs and trust levels:

- **Ingestion** is slow, needs a GPU for reasonable speed, and runs privately. It turns
  each photo into zero or more *tags*, each stored as three 512 x 512 binary images
  (cleaned, normalized, skeleton) plus a colour and a stroke width.
- **Export** copies only the normalized mask, the skeleton and the colour of each usable
  tag, together with a rounded photo position, into static JSON files.
- **Synthesis** runs in the visitor's browser. It selects the nearest tags for a pin,
  converts their skeletons into graphs, lets the graphs vote on which shapes to combine,
  relaxes the combined graph towards the local ink of all inputs, and draws the result.

## 2. Ingestion: from photo to tag skeleton

Entry point: `ReferencePipeline` in `flockform/ingestion/reference.py`, which wraps the staged
`IngestionService` in `flockform/ingestion/service.py`. The library is driven by a deployment
that supplies one image's bytes and an image id at a time; it does not scan folders. Position
and capture time are read from EXIF; photos without a valid GPS pair are stored but never
exported.

```mermaid
flowchart TD
    P[Photo file] --> H{SHA-256 and processing<br/>version already stored?}
    H -- yes --> Z[Skip: reuse stored result]
    H -- no --> S[Store original byte for byte]
    S --> R[Preprocess: resize, CLAHE,<br/>illumination, denoise]
    R --> G[GroundingDINO tiny<br/>proposes boxes]
    G --> F1[Geometry reject]
    F1 --> F2[CLIP filter 1]
    F2 --> F3[NMS, edge, containment,<br/>top 4]
    F3 --> C[Crop each box<br/>10 % padding]
    C --> GATE[CLIP gate 2<br/>before BiRefNet]
    GATE --> BR[BiRefNet<br/>multi-pass segmentation]
    BR --> CL[Cleanup]
    CL --> N[Normalize to 512 x 512]
    N --> Q[Mask quality gates]
    Q --> D[Same-photo dedup]
    D --> SK[Skeletonize,<br/>stroke width, colour]
    SK --> U{Graph usable?}
    U --> DB[(PostGIS)]
```

### 2.1 Preprocessing

`flockform/ingestion/stages/image_preprocessing.py`, preset `clahe_illumination_denoise`:

1. **Resize** so the long side is at most 1024 px (`INTER_AREA`; images are never
   upscaled).
2. **CLAHE** on the L channel in Lab space (clip limit 2.0, 8 x 8 tiles).
3. **Illumination normalization**: estimate the lighting with a Gaussian blur of the
   grey image (sigma 35 px, computed on a 4x downsampled copy for speed), then multiply
   the image by a per-pixel gain `clip((gray / illum * 128) / gray, 0.5, 2)`.
4. **Edge-preserving denoise** (`cv2.edgePreservingFilter`, `sigma_r` 0.12).

Detection, the first CLIP filter and BiRefNet all see this preprocessed image. EXIF
orientation is **not** applied (see [limitations](#7-known-limitations-and-failure-modes)).

### 2.2 Proposal detection

`flockform/ingestion/stages/proposals.py`, `flockform/ingestion/stages/boxid.py`. All thresholds below are in the
`proposals:` section of the config.

1. **GroundingDINO** (`IDEA-Research/grounding-dino-tiny`) is prompted with the text
   `"graffiti. graffiti tag."` and returns boxes with `box_threshold = 0.20` and
   `text_threshold = 0.20`.
2. **Geometry reject**: drop boxes with an aspect ratio above 10 or an area below 64 px
   (`early_reject_*`). This removes frame strips and specks before the more expensive
   CLIP call.
3. **CLIP filter 1** (`openai/clip-vit-base-patch32`): each box is cropped with 8 %
   padding and scored against three positive prompts (`graffiti`, `graffiti tag`,
   `street art`) and four negative prompts (`plain wall`, `brick wall`, `door`,
   `window`). With `p` the softmax over all seven prompts (CLIP's learned logit scale
   applied to the cosine similarities), a box is kept when

   ```
   p_pos = sum(p over positive prompts)
   p_pos >= 0.35   and   p_pos - max(p over negative prompts) >= 0.05
   ```
4. **Box selection** (`BoxID`):
   - Non-maximum suppression at IoU 0.60.
   - **Edge-cut removal**: drop boxes that touch the image border (1 % margin) and are
     small (area at most 8 % of the image) or thin (shorter side at most 10 % of the image).
   - **Containment suppression**: drop a larger box `j` that contains at least 92 % of a
     smaller box `i`, is at least 1.7 times larger, and is not meaningfully better (score
     at most `score_i + 0.03` and CLIP probability at most `p_i + 0.03`).
   - **Adaptive top-k**: keep boxes with score at least 0.20, rank them by
     `score * (1 - area_fraction)^0.35`, discard boxes covering 85 % or more of the
     image, and keep at most 4. One huge box is kept as a fallback only when every
     remaining box is a small fragment (under 12 % of the image).

### 2.3 Second CLIP gate

`flockform/ingestion/stages/clip_gate.py`; its settings are the `clip_gate:` section of the config. The crops
BiRefNet would receive (box padded by `birefnet.crop_padding_frac = 0.10`) are letterboxed
to CLIP's input size with grey padding, so wide or tall tags are not centre-cropped.
Cosine similarity is computed against 4 positive prompts (for example "a close-up photo
of a handwritten graffiti tag") and 12 negative prompts (bins, bollards, railings, blank
walls, signs, vegetation, litter, park or street scenes without graffiti, utility boxes, printed text, plain painted surfaces,
and the extra `additional_negative_texts` entry "a photo of a street or bicycle track").

```
positive = max cosine over positive prompts
negative = max cosine over negative prompts
keep if positive >= 0.20 and (positive - negative) >= 0.02
```

There is one exception: if the strongest negative is "a photo of a blank wall without
graffiti", the margin test is waived, but the 0.20 positive floor still applies. Crops
rejected here never reach BiRefNet. The gate is deliberately conservative; it can miss
graffiti on signs or utility boxes.

**Hard negatives.** GroundingDINO, prompted with "graffiti", also boxes pedestrians and
the white bicycle symbols painted on bike lanes. BiRefNet segments both cleanly, and their
masks pass every shape gate, so they used to reach the site. In one 50-tag sample in central
Berlin, 8 were people and 4 were bike-lane symbols. `clip_gate.hard_negative_texts` lists
prompts for such objects ("a photo of a person", "a photo of a white bicycle pictogram on
asphalt"). They are scored with the other prompts but follow a stricter rule:

```
reject if max cosine over hard negatives - positive > hard_negative_margin (0.02)
```

They are kept apart from the ordinary negatives on purpose. Those only need to come within
0.02 *below* the positive to reject a crop, and a prompt as broad as "a person" would then
cost real tags. The rule was tuned on the stored crops of all 3,669 exported tags plus 419
hand-labelled masks:

| Hard negatives (margin 0.02) | People caught | Bike symbols caught | Real tags lost | Export rejected |
| --- | --- | --- | --- | --- |
| "a photo of a person" | 11 / 12 | 0 / 11 | 0 / 328 | 42 (all correct) |
| + "a photo of a white bicycle pictogram on asphalt" | 11 / 12 | 4 / 11 | 2 / 328 | 58 (54 correct) |

Adding the same prompts as ordinary negatives was much worse: 3–7 % of real tags lost for
the same catch. Classifying the normalized silhouettes with CLIP, without colour, caught
only about half the people at 1 % tags lost. Bike-lane symbols remain hard. CLIP ViT-B/32
puts them close to white tags painted on the ground, so at this margin it catches roughly
a third of them. A person standing in front of large lettering is kept.

Existing data can be cleaned without re-crawling: `flockform-crawl regate` replays the
hard-negative rule on the crops stored in `crawler.crops` (see
[CRAWLER.md](CRAWLER.md#12-cli-reference)).

### 2.4 Segmentation with BiRefNet

`flockform/ingestion/stages/segmentation.py`, `flockform/ingestion/stages/birefnet.py` (`ZhengPeng7/BiRefNet`). BiRefNet
produces a foreground probability map for each crop. The code does not trust a single
pass; it runs a cascade and accepts the first mask that passes a set of checks.

Every candidate mask (a probability map thresholded at `t`) is checked:

| Check | Setting |
| --- | --- |
| Area fraction of the crop | between 0.0005 and 0.80 |
| Connected components | at most 40 |
| Largest component share of the ink | at least 0.35 (relaxed to 0.22 when there are 10 or more components and mean foreground probability is at least 0.90) |
| Mean foreground probability inside the mask | at least 0.55 |
| Boundary stability: IoU of the masks at `t - 0.02` and `t + 0.02` | at least 0.55 |

A mask that fails only the largest-component check can still be *soft accepted* when
mean probability and boundary IoU are both at least 0.90 and the area is at least 1 % of
the crop.

The cascade:

1. **Fast path**: run BiRefNet at 512 px, threshold 0.50. Accept if the mask passes the
   checks, is not a dense blob (area at least 30 % of the crop, bounding-box fill at least 0.70 and
   a single component holding at least 98 % of the ink), and is not a soft-accepted mask with 10 or more fragments.
2. **Strict pass**: run at 1024 px, threshold 0.50. Accept if it passes the checks.
3. **Fallback passes**: re-threshold the 1024 px map at 0.45, 0.40, 0.55 and 0.60 and run
   a 1280 px pass at the same thresholds. A candidate is only eligible when it passes the
   checks **and** is stable: its IoU with another threshold at the same resolution is at
   least 0.50, or its IoU with the same threshold at the other resolution is at least
   0.45. The winner maximizes
   `2.5 * largest_component_fraction + 1.5 * stability + 0.5 * mean_fg_prob - 0.01 * components`.
4. If nothing qualifies, the crop yields no tag.

### 2.5 Cleanup

`flockform/ingestion/stages/cleanup.py`, applied to each accepted crop mask:

- remove connected blobs smaller than 64 px;
- fill small holes (at most 24 px) that are compact (compactness at least 0.28, aspect
  ratio at most 2.8), so letter counters stay open but pinholes close;
- smooth the boundary by blurring the signed distance function (Gaussian, sigma 1.0)
  and thresholding at zero;
- **guardrail**: if the result grew by more than 15 % or shrank by more than 35 %
  relative to the mask after blob removal, the hole filling and smoothing are discarded.

### 2.6 Normalization

`flockform/ingestion/stages/normalization.py`. Every tag is mapped onto a 512 x 512 canvas so that tags
from different photos are directly comparable:

1. **Rotate** so the principal axis of the ink pixels (PCA) is horizontal. Rotation is
   skipped when the axis is unreliable: PCA confidence `(l1 - l2) / (l1 + l2)` below 0.30.
2. **Centre** the ink centroid on the canvas centre.
3. **Scale** the rotated bounding box to fit the canvas minus 24 px padding on each
   side (`scale = min(464 / bbox_w, 464 / bbox_h)`). Upscaling is allowed, so every tag
   fills the canvas. When shrinking, the mask is blurred first (sigma
   `0.8 * (1 / scale - 1)`) to avoid aliasing. The warp is bilinear (bicubic when
   enlarging).
4. **Resolve the 180 degree ambiguity**: PCA cannot tell a tag from its upside-down
   version. The code compares both orientations by their vertical ink profile (64 bins),
   scoring how much more ink sits in the bottom quarter than the top quarter plus half
   the centre-of-mass skew. It flips when the flipped score exceeds the original by
   more than 0.06 and is itself above 0.12. This is a heuristic, not a reader of
   handwriting.
5. Threshold the soft result at 0.5 to get the binary normalized mask.

### 2.7 Mask quality gates and same-photo deduplication

After normalization (`flockform/ingestion/stages/mask_filter.py`, `flockform/ingestion/service.py`):

- **Dense blob**: reject when the bounding-box fill ratio is at least 0.68, there is a
  single component, no holes, and circularity is at least 0.35. This catches filled
  rectangles and discs, which are usually wall patches.
- **Solid object**: reject when at least 80 % of the ink belongs to components whose
  solidity (ink area divided by convex hull area) is at least 0.80. Hollow or concave
  lettering has lower solidity.

Then **deduplication within one photo** (`_dedup_segmentation_crops`). Masks are ranked by
area, largest first, and a mask is dropped when any of these holds:

- its IoU with an already kept mask is at least 0.90;
- less than 8 % of its ink lies outside the union of kept masks;
- it is a nested view of a kept mask: box containment at least 0.95, box and mask area
  ratios at most 2.5, overlap of the smaller mask at least 0.80 and IoU at least 0.50.

There is no deduplication *across* photos.

### 2.8 Skeleton, stroke width and colour

- **Skeleton** (`flockform/masks/skeleton.py`): Zhang-Suen thinning of the normalized mask,
  implemented with a 256-entry lookup table and iterated until nothing changes (at most
  512 iterations). The skeleton is stored as a 512 x 512 binary PNG.
- **Stroke width** (`flockform/masks/metrics.py`): the median radius along the ridge of the
  Euclidean distance map of the mask, `width = 2 * median_radius - 1`. Ingestion stores it in
  the pixels of the original crop as `average_stroke_width_px`; this value is provenance only.
  Synthesis measures every selected tag again on its normalized 512 px mask (`stroke_width_px`)
  and uses those measurements for the rendered width (section 5.8).
- **Dominant colour**: take the interior ink pixels of the original (not preprocessed)
  crop, run k-means with k = 3, and choose the cluster that maximizes
  `count * max(contrast - 8, 0)^1.5`, where `contrast` is the Lab distance to the median
  colour of a ring just outside the mask. Clusters with under 5 % of the pixels are
  ignored. The result is the median RGB of that cluster.

### 2.9 Usable-tag filter

Each stored tag gets a `graph_usable` flag: the normalized mask and skeleton are run
through the same graph builder that synthesis uses ([section 5.1](#51-skeleton-to-graph)).
A tag is usable if that builder returns a graph with at least one edge. Only usable tags
are exported and selectable. Rejected tags (failed gates, duplicates) are kept only as
diagnostics in the extraction summary.

### 2.10 Versioning and deduplication of photos

- A photo is identified by the SHA-256 of its original bytes. The same file is stored
  once, however often it is encountered; the paths seen are recorded separately.
- `processing_version` is the SHA-256 of a JSON document holding
  `EXTRACTION_ALGORITHM_VERSION` (`flockform/storage/database.py`) and the result-affecting
  configuration of every stage, including model revisions and CLIP prompts. The
  `proposals.device` setting is part of it, so a result made on one device is not reused for
  another device setting; the BiRefNet device, debug flags and output flags are excluded.
- If a photo already has an extraction with the same `processing_version`, inference is
  skipped. If the version differs, the extraction is recomputed and replaces the old one
  in a single transaction. There is exactly one current extraction per photo.

## 3. Export and the coverage grid

`flockform-export` (`flockform/web/export_static.py`) reads only usable tags with a
location and writes:

- `index.json`: every photo that has a usable tag, as `[photo_id, lat, lon]`, and the list
  of `[photo_row, tag_index]` pairs. Coordinates are rounded to 4 decimals (about 11 m).
- `masks/<z>-<x>-<y>.json`: the normalized mask, skeleton and colour of each tag, base64
  PNG, sharded by Web Mercator tile at zoom 10, so the browser downloads only the shards
  near the chosen pin.
- `config.json`: sample count (default 50), maximum radius (10 km), map style, synthesis
  settings, and the name of the Python code bundle.
- `code-<digest>.zip`: the Python modules that run in Pyodide.

### Coverage grid

The coloured cells on the map are computed in the browser from `index.json`
(`web/src/data.ts`, a port of `flockform/web/static_selection.py`).

- Cells are squares in Web Mercator at level 14 (the size of a zoom-14 map tile). They
  split into level 15 cells at map zoom 15, halving each side.
- If the current view would need more than about 5000 cells, the level is lowered one
  step at a time (cells double in size) until the count fits. The legend then says
  "Grouped overview".
- Each cell counts the usable tags and photos whose rounded position falls inside it.
  Colour steps are at 10, 50 and 150 tags.
- The grid shows what has been *observed*. It does not promise that a pin there will
  find enough tags, because selection uses a 10 km radius and a requested sample count.

## 4. Location selection

Implemented twice and kept identical: TypeScript in `web/src/data.ts` and Python in
`flockform/web/static_selection.py` (candidates) plus `flockform/synthesis/selection.py` (final
choice and weights). `npm test` checks that both produce the same output.

```mermaid
flowchart TD
    A[Pin lat, lon] --> B[Snap to 10 m cell centre]
    B --> C[Distance to every photo with a usable tag]
    C --> D[Keep photos within max radius, 10 km]
    D --> E[Sort by distance]
    E --> F[Boundary = distance of the N-th nearest photo]
    F --> G[All photos at or inside boundary]
    G --> H[All their usable tags = candidates]
    H --> I[Group by photo position, nearest first]
    I --> J[Take whole groups until N tags]
    J --> K[Last group overflows? sample with seed 17]
    K --> L[Distance weights]
```

1. **Pin snapping.** The pin is snapped to the centre of a cell of about 10 m x 10 m on a
   latitude/longitude grid. The number of longitude cells per row shrinks with
   `cos(latitude)` so cells stay roughly square, and longitudes -180 and +180 map to the
   same cell. All pins in the same cell give the same result.
2. **Distances** are great-circle distances on a sphere with the WGS84 mean radius
   `(2a + b) / 3`, from the snapped point to each photo position. This matches PostGIS
   `ST_Distance(..., use_spheroid => false)`.
3. **Nearest-photo boundary.** Among photos with at least one usable tag and within
   `max_radius_km` (default 10), take the `N` nearest, where `N` is the requested sample
   count. The farthest of them defines a boundary (plus a 1 micrometre tolerance, capped
   at the radius). The candidates are **all usable tags of all photos at or inside that
   boundary**. Including ties means a group of photos at one spot is never cut
   arbitrarily by sort order.
4. **Ordering and grouping.** Candidates are sorted by
   `(distance, latitude, longitude, photo_id, tag_index)` and grouped by identical photo
   position. Groups are ordered nearest first.
5. **Seeded sampling of the last group.** Whole groups are taken until `N` tags are
   reached. If the next group is larger than the remaining slots, a random subset of that
   group is drawn without replacement using `numpy.random.default_rng(selection_seed)`
   (seed 17 in the config), and kept in original order. Only that one group is ever
   sampled.
6. If fewer than `N` candidate tags exist, selection fails with a message asking for fewer
   samples or another location.

The chosen tags can come from fewer than `N` photos, because one photo can hold several
tags. The summary shown in the interface reports tags, photos, locations and the
farthest distance used.

### Distance weights

`flockform/synthesis/selection.py: location_weights`. For a tag at distance `d` kilometres:

```
raw(d)    = floor + (1 - floor) * exp(-d / distance_scale_km)
weight(d) = raw(d) / sum of raw over all selected tags
```

with `floor = distance_weight_floor = 0.15` and `distance_scale_km = 1.0`. The floor keeps
every selected tag's influence strictly positive. Raw weights, relative to a tag at the pin:

| Distance | Raw weight |
| --- | --- |
| 0 km | 1.00 |
| 0.5 km | 0.66 |
| 1 km | 0.46 |
| 2 km | 0.27 |
| 5 km | 0.16 |
| 10 km | 0.15 |

So the nearest tags can count up to about 6.7 times as much as the farthest.

## 5. Synthesis: from tag skeletons to one average tag

Entry point: `render_png` in `flockform/synthesis/browser.py`; the main work is in
`flockform/synthesis/weighted_graph.py` and `flockform/synthesis/graph_core.py`. The
modules use only numpy, OpenCV and Pillow, so the same code runs natively (CLI, tests)
and in Pyodide. No randomness is used in this stage: given the same ordered input and
weights, the algorithm is a fixed sequence of steps.

```mermaid
flowchart TD
    A[N skeletons + normalized masks] --> B[5.1 Build a graph per tag]
    B --> C[5.2 Describe left, middle, right thirds]
    C --> D[5.3 Weighted vote for motifs]
    D --> E[5.4 Splice three donor regions]
    E --> F[5.5 Local force field from all inputs]
    F --> G[5.6 Relax the graph, 145 iterations]
    G --> H[5.7 Clean up topology]
    H --> I[5.8 Render piece, PNG]
```

### 5.1 Skeleton to graph

`flockform/synthesis/graph_inputs.py: graph_from_mask`, helpers in
`flockform/synthesis/graph_render.py`.

1. Clean the normalized mask (close with a 3 px ellipse, drop fragments under 56 px, fill
   enclosed holes up to 72 px). If 24 px or fewer remain, the tag is unusable.
2. Take the **stored** skeleton, prune spurs (terminal branches shorter than 12 px that
   end at a junction, up to 8 passes) and drop skeleton fragments under 8 px.
3. **Trace** the skeleton pixels into a graph: endpoints and junction pixel clusters
   become nodes (a junction cluster becomes one node at its centroid), and each pixel
   chain between nodes becomes an edge with its polyline (`path_xy`) and length. A pure
   loop gets one anchor node and an edge returning to it.
4. **Simplify** (`_simplify_graph_hard`): merge nodes within 4 px, remove terminal edges
   shorter than 12 px, collapse degree-2 chains into single edges, simplify polylines
   (Douglas-Peucker, epsilon 1.55 px, then two Chaikin smoothing steps), remove
   components with total length under 36 px, and remove terminal edges under 10 px.

The result for each tag is a small graph of strokes in 512 x 512 canvas coordinates.

### 5.2 Describing the left, middle and right thirds

The canvas is cut into three vertical slots at x = 175 and x = 335: columns 0-175, 175-335
and 335-512. Because normalization puts the long axis of every tag horizontally, these
slots roughly correspond to the beginning, middle and end of a tag.

For every graph and every slot the code builds two vectors (`slot_features`):

- a **spatial vector**: the slot of the graph drawn 2 px thick, resized to 48 x 64,
  blurred (sigma 2) and L2-normalized;
- a **topology vector** of 10 numbers: counts of endpoints, bends and junctions; the
  number of self-loops; the number of long edges (over 80 px); total stroke length; and
  a 4-bin histogram of stroke directions. The vector is square-rooted and L2-normalized.

### 5.3 Weighted voting for motifs

For each slot `s` the similarity between graph `i` and graph `j` is

```
cos_s(i, j)  = max(0, spatial_i . spatial_j)
topo_s(i, j) = max(0, topology_i . topology_j)
S_s(i, j)    = 0.08 + 0.92 * (0.68 * cos_s^3 + 0.32 * topo_s)
```

Every input graph, including those that will never be copied, votes for every possible
donor `j` in proportion to its location weight `w_i`:

```
vote_s(j) = sum over i of  w_i * S_s(i, j)
```

A graph that resembles many nearby, heavily weighted graphs in the left slot scores high
for that slot. The 0.08 floor means no example is ever completely ignored by the vote.

### 5.4 Splicing three donors

`candidate_triples` takes the 10 best donors per slot and forms every combination of
three **different** graphs (left, middle, right donors). Combinations are ranked by the
sum of their three votes, and up to three are kept such that no two kept triples agree in
more than one position.

For each kept triple, `splice` builds one graph:

- from the left donor, keep the strokes in x 0-175; from the middle donor 175-335; from
  the right donor 335-511. Strokes are clipped at the slot borders and clipped pieces
  shorter than 3 px are dropped;
- **join across seams**: at each border, free endpoints (degree 1, within 1 px of the
  border) of the left and right donors are paired, nearest in y first, and connected
  with a gently bowed three-point stroke if they are at most `seam_gap_px = 24` apart;
- trim dangling pieces shorter than 14 px;
- keep the largest `max_components = 8` connected components, and only those with a
  total length of at least `min_detached_length_px = 90`.

Each assembly scores `sum of votes + 0.02 * (largest component share) - 0.0003 * edges`;
the best assembly becomes the starting graph. The slight preference for one dominant
component and fewer edges favours legible marks over scribbles.

### 5.5 Local force field

`weighted_force`. For each slot, every input graph is rendered 2 px thick and a distance
transform with nearest-pixel labels is computed (using the slot plus 16 px on each side).
For every canvas pixel in that slot, graph `i` exerts a unit-length pull towards its
nearest ink pixel, with strength

```
relevance_i = w_i * S_slot(chosen donor of that slot, i)
strength_i  = relevance_i * exp(-d_i / 35)
```

where `d_i` is the distance in pixels to graph `i`'s nearest ink. The field is the
strength-weighted mean of the unit vectors, blurred with sigma 3. Because it is a mean of
unit vectors, no single strong tag can dominate; the field only says "which way is the
nearest agreement". A second map stores the distance to the nearest ink of **any** input;
later steps use it as a "support" measure (small means some input has ink here).

### 5.6 Relaxing the graph

`solve_distance`. Each edge is resampled to 32 equally spaced points and iterated for
145 steps. Per step and per point:

```
move = 0.095 * field(p) * exp(-support(p) / 55)         # pull towards local agreement
     + 0.21  * (p[i-1] - 2 p[i] + p[i+1])               # smoothness (Laplacian)
     - 0.018 * (p - p_original)                         # anchor to the donor shape
     + 0.10  * biharmonic smoothing of the displacement # keep the donor's curvature
```

The step is capped at 1.8 px. Edge endpoints are then replaced by the mean of all
incident edges' endpoints so junctions stay connected, node displacement is capped at
90 px from the starting position, and points stay at least 2 px inside the canvas. The
effect is modest: donor shapes are bent towards where the other examples have ink, not
redrawn.

### 5.7 Topology clean-up

Applied to the relaxed graph, in this order:

1. **Snap tips** (`snap_tips`, at most 24 edits): a free endpoint is attached to a nearby
   stroke of the same connected component, splitting that stroke into a junction, if the
   gap is 2-16 px, the tip points towards the target (cosine at least 0.45) and the target
   has input support (distance at most 4 px).
2. **Contract short edges** (`compact_nodes`, threshold 13 px): tiny edges and tiny
   self-loops collapse into a single node; large loops are kept.
3. **Prune** (`prune_fragments`): remove terminal spurs shorter than 22 px that no input
   supports (mean support distance above 3.5 px), longest first; then remove whole
   components shorter than `min_detached_length_px`.
4. **Separate detached components** (`separate_detached_components`): the longest
   component stays put. Every other component is moved the smallest distance, on a 5 px
   grid within 120 px, until its drawn strokes have at least `detached_clearance_px = 6`
   of clear space around them and stay inside the canvas. If there is no room, it stays
   where it is.

### 5.8 Rendering, stroke width and colour

- The final graph is drawn with anti-aliased polylines on a 512 x 512 canvas. The width is set
  by `average_tag_weighted_graph.stroke_width` in the config. `auto` (the default) measures each
  selected tag on its normalized mask, takes the location-weighted median of those widths, rounds
  it and clips it to 2-24 px. An integer from 2 to 24 forces that width. If no tag can be
  measured, the width is 9 px. The synthesis summary reports the rendered width, the measured
  median and the setting. In the default `piece` style the measured median also chooses between
  tag, handstyle and throw-up, and the width sets the stroke thickness before framing (5.8.1).
- **Colour**: stored ink colours contribute to a location-weighted lightness average in Lab.
  Hue votes favour chromatic samples and taper over a 45-degree neighbourhood. The synthesis
  averages the strongest hue group's directions and strengthens its chroma when the evidence
  supports it. Lightness is capped for the white canvas, and chroma is reduced to fit sRGB.
  Neutral inputs retain their weighted lightness. Missing colours fall back to neutral grey.
  This average is used by the `flat` style. The `piece` style uses observed ink colours
  instead (5.8.1).

### 5.8.1 Piece rendering

`flockform/synthesis/piece_render.py` draws the final graph as a graffiti piece. The style is
selected by `average_tag_weighted_graph.render_style`: `piece` (default) or `flat`, which gives
the earlier plain drawing. The graph itself is the same in both; only the drawing changes.

1. **Framing.** The final graph is scaled and centred so that the whole drawing, including any
   outline, 3D and keyline, fills the 512 x 512 canvas with a margin.
2. **Style from stroke width.** The location-weighted median of the selected tags' measured
   stroke widths (5.8) decides what is drawn. Most inputs are tags, so most results stay tags:
   - below `tag_max_width_px` (default 14 px): a **tag**, a single-ink stroke drawn either as a
     chisel marker (darker where strokes cross) or as a spray line (soft edge, light overspray),
     with tapered free ends and up to four drips. No fill pattern, outline or 3D;
   - below `piece_min_width_px` (default 24 px): an **outlined handstyle**, chisel-nib strokes
     with an outline and a 3D block or drop shadow;
   - from 24 px: a **throw-up**, fat rounded bubble strokes with an outline and 3D.

   If no width was measured, the result is a tag. On the Berlin export (median stroke width
   13 px) roughly half the results are tags.
3. **Colours from observed ink** (`ink_palette` in `flockform/masks/metrics.py`). The selected
   tags' stored ink colours are clustered in Lab, heaviest location weight first, with a
   delta E of at most 14 to the cluster seed. Each cluster is represented by its weighted
   medoid, a colour that actually occurred. Colour roles (`piece_roles` in
   `flockform/synthesis/piece_render.py`):
   - **main** (fill, or the tag's ink): the heaviest cluster, as observed, with no boost;
   - **second** (outline): the next cluster with at least 12 % of the weight that contrasts
     with the main ink (Lab lightness differs by 30 or delta E is at least 35). Without one, a
     shade of the main ink with the same hue: much darker for light ink, lighter for dark ink;
   - **3D**: a darker shade of the outline colour; the fill's split or fade colour is a shade
     of the main ink.

   Shades change only Lab lightness, never hue, so grey ink stays grey. Outline and fill
   differ by at least 30 in Lab lightness. A tag whose ink is lighter than L 80 gets a thin
   dark outline so that it stays visible on white. Apart from white highlights, the keyline
   band and the canvas, every colour drawn is an observed ink colour or a shade of one.
4. **Cosmetic details from the input hash** (see [section 6](#6-determinism)): marker or spray
   and the drips for tags; 3D block or drop shadow and its direction; fill (flat, split with a
   wavy cut, or vertical fade); keyline; placement of the shines. The hash never chooses a
   colour or the style.
5. **Layer order** for handstyles and throw-ups, back to front: keyline, block outline, 3D
   block or drop shadow, outline, fill, bottom inner shading, white shines at the top left of
   each letter blob. The anatomy follows common graffiti practice: a fill with a heavy
   outline, a 3D in a darker tone, and light from the top left.

The output is an opaque 512 x 512 RGB PNG on white. With `flat`, the output is the earlier
512 x 512 RGBA PNG: the colour in every pixel and the ink coverage as alpha.

Parameters you can tune in `average_tag_weighted_graph:` in the config:
`sample_count`, `distance_scale_km`, `distance_weight_floor`, `seam_gap_px`,
`min_detached_length_px`, `max_components`, `detached_clearance_px`, `selection_seed`,
`stroke_width`, `render_style`, `tag_max_width_px`, `piece_min_width_px`. The relaxation constants (145 iterations, gains 0.095 / 0.21 / 0.018 / 0.10) and
the canvas size (512) are in code. The `canvas_size` and `out_dir_name` entries in the config are
only used by the local command-line tools.

### 5.9 Command-line variant

`flockform-synthesize` (`flockform/synthesis/cli.py`) runs the same synthesis against
PostGIS. Its location query (`ExtractionStore.nearest_masks`) uses the same
nearest-photo boundary rule and the same weights, but it does **not** snap the pin to a
10 m cell and has **no radius limit**. It is a developer tool, not the website path.

## 6. Determinism

For the website, the output depends on only these inputs:

1. the exported data set (`index.json`, mask shards, `config.json`);
2. the snapped pin cell (the ~10 m cell containing the pin);
3. the requested sample count `N`;
4. the synthesis settings and code version in `config.json` and the code bundle.

The only random choice is the sampling of the last location group, and it uses a fixed
seed (`selection_seed = 17`). The rest of the synthesis uses no random numbers. The piece
cosmetic details (marker or spray, drips, 3D, fill, keyline, shine) are derived from a SHA-256
hash of the input graphs' rounded edge coordinates in input order, not from random numbers. So
the same pin cell and count against the same data give the same selection, in the same order,
with the same weights, the same piece style, and therefore the same image. This is what makes share links
(`?lat=...&lon=...&n=...`) reproducible.

Caveats:

- Re-exporting after ingesting more photos changes the data and therefore the results.
- Selection is exactly reproducible. Pixel-exact equality of the final PNG across
  different OpenCV or numpy builds (for example native Python versus Pyodide) is not
  guaranteed, because floating-point operations can differ in the last bits. The
  algorithm has no randomness, but this has not been tested bit for bit across platforms.
- The sampled subset depends on the size of the overflowing group and on `N`; changing
  `N` can change which tags of that group are drawn.

## 7. Known limitations and failure modes

**Method**

- The output is a stylised blend of three donor regions, shaped by the others. It is not
  an average in a statistical sense and it says nothing about the "typical" tag of a
  place beyond the sampled data.
- The synthesis works on skeleton geometry only. The piece render (5.8.1) chooses tag,
  handstyle or throw-up from the measured stroke widths and takes its colours from the
  observed inks, but outlines, 3D and fills are not measured from the inputs, so they are
  not a statement about the local pieces. The stroke width is one value for the
  whole image (by default the weighted median of the selected
  tags' widths). Bubble letters and filled pieces thin
  down to a skeleton that no longer looks like the original.
- The left/middle/right split assumes a horizontal, left-to-right tag after
  normalization. The 180 degree resolver is a heuristic and can orient a tag upside down.
- Tags with very few strokes can fail the 24 px and 36 px size checks and are not
  usable. Complex pieces with many strokes can produce graphs that are simplified
  heavily.
- Very sparse data (3-10 tags) gives a result that is mostly one tag with small changes.

**Detection and segmentation**

- GroundingDINO tiny and the CLIP gates are statistical models. They miss tags
  (especially on signs and utility boxes), and they accept some non-graffiti such as
  stencils, murals, painted lettering or shop signs. In a small trial on fresh photos the
  second CLIP gate kept 14 of 18 clearly visible graffiti crops and rejected 26 of 26
  clear negatives. That is a small sample, not a validated recall figure.
- The hard negatives remove most pedestrians but only about a third of painted bike-lane
  symbols, and they reject a few white or coloured tags painted on the ground.
- The solid-object and dense-blob gates reject legitimate dense or filled graffiti.
- EXIF orientation is not applied. A portrait photo stored with an orientation flag can be
  analysed sideways, which weakens detection.
- Only one tag per proposal box is extracted, and at most 4 boxes per photo.

**Location data**

- The position is the *camera's* position, not the tag's. Street-level imagery can be tens
  of metres off, and the tag may be across the street.
- Positions are rounded to about 11 m in the export and the pin to about 10 m, so
  distances are only that precise.
- Photos taken in sequences (for example street-level imagery) can show the same wall
  many times. There is no cross-photo duplicate detection, so one tag can appear several
  times in a selection.
- The 10 km maximum radius and the "N nearest photos" rule mean dense areas are dominated
  by the closest few hundred metres, while sparse areas can reach far.
- Coverage cells are Web Mercator squares, so their ground size shrinks towards the poles.
  The coverage colours say where samples exist, not that a pin there has enough.

**Browser**

- The first run downloads about 27 MB (Pyodide, numpy, OpenCV, Pillow), which the browser
  then caches. A build takes about 20 seconds on a fast desktop and more on phones; the
  page tests the device first and declines on very slow or memory-poor devices or when
  Data Saver is on.
- Synthesis fails with a message if fewer than `N` tags are available within the radius,
  if fewer than three graphs can be built, or if no assembled graph survives the
  component-length filter.

**Privacy and data**

- The export contains no original photos, file names, timestamps or EXIF, but it does
  contain the numeric photo id, a position rounded to about 11 m, and the tag silhouette.
  Treat the published positions as public. See the data licence notes in the
  [README](../README.md#data-and-licences).
