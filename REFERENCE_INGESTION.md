# Reference-backed full ingestion API

Existing CLI device/storage defaults are unchanged: DINO/CLIP run on CPU, originals go to
PostgreSQL, and existing segmentation/cleanup/normalization/skeleton quality rules
remain authoritative. The optional public package is installed with `pip install .`.

`flockform.reference.ReferencePipeline(config_yaml, device, lookup)` delegates to
`IngestionService`. It keeps model instances alive and defers persistence to its
caller, returning masks, extraction summaries and JPEG detection crops. The caller
must fence its durable job lease and use `ExtractionStore.from_connection(conn)`
inside its own transaction. No transaction should span inference or network I/O.
The processing API is sequential per instance; use one instance per process.

`ExtractionStore.save(..., photo_id=...)` may reuse an already ensured photo.
It still verifies the original SHA256 and locks/verifies the supplied photo's
content hash before replacing an extraction. Mask inserts are batched (up to
500 rows per statement) within the same replacement transaction. Omitting
`photo_id` retains the existing ensure-photo behavior. BiRefNet computes logit
min/max diagnostics only when debug logging is enabled, avoiding unnecessary
CUDA synchronization during normal inference; mask calculations are unchanged.

`IngestionService` accepts optional `store_override` and `crop_sink` arguments.
Neither affects existing callers. Detection crops are taken from the unenhanced
source RGB at the selected boxes, with coordinate metadata linking native-input
and preprocessed pixels. All selected detection crops can be retained even when
BiRefNet later rejects their masks. Both source modes use the same final rejection
policy described below; rejected detection crops remain available as diagnostics.

## Optional highest-resolution crop source

`ReferencePipeline(..., high_resolution_loader=callable, max_source_pixels=100_000_000)`
invokes `callable(image_id)` ONLY after retained DINO/CLIP proposals exist. It must
return the highest-resolution source bytes. The opt-in service hook is
`IngestionService.segmentation_source_loader`; ordinary CLI callers do not set it.

Detection still runs on the analysis/preprocessed image. Boxes are mapped to the
native source, and `BiRefNetCropStage.run(..., crop_source_rgb=..., crop_callback=...)`
segments the unenhanced native padded crops. The saved JPEG is that same crop at
quality 98/subsampling 0. Per-crop masks retain native dimensions; only the cheap
merged/overlap-dedup canvas stays detector-sized. Stored `box_xyxy` retains the
preprocessed-pixel contract; crop metadata separately records native
`source_box_xyxy`, source dimensions and SHA256. Stroke/color metrics use native
RGB aligned to the native mask, without double-scaling stroke widths.

Native mode skips the 512px fast-mask shortcut but preserves the configured
1024/1280 base/fallback protocol and the final mask rejection policy. It gets a separate
processing version. Missing/misaligned/oversized originals fail explicitly; no
silent thumbnail fallback or source upscaling is performed. The current mode
does not reuse the initial analysis-thumbnail cache entry because persistence
is keyed by the native source SHA256.

When a native source was fetched, the deferred result includes **ephemeral**
`source_bytes` and `source_resolution='original'`. The caller must remove these
from any JSON/logging handoff and use them only for reference-backed persistence.
Do not store the full bytes. The reference service clears its own copy after
processing. With no detections, it never requests the native source.

`MapillaryOriginalStorage` now also accepts resolution `'original'` and resolves
`thumb_original_url`, with byte-size/SHA256 verification and a 128 MiB fetch limit.
Existing numeric-resolution references remain valid. This is the largest image
Mapillary exposes, not a promise of an unblurred/uncompressed camera original.

## Staged reference execution

The synchronous `ReferencePipeline.process` API remains supported. A worker can
initialize the owner's stages once, then call `fork()` for each admitted image
and advance `child.process_steps(bytes, image_id)` according to the yielded lane.
Detection/segmentation/setup require the single GPU owner thread and an inference
context; lookup/source steps use I/O threads, preparation/finish use CPU threads.
Each generator must be advanced serially and closed on cancellation; the owner
must outlive every fork. Forks have private stores, temporary files, source bytes,
crop buffers and result state. Model/CPU-stage instances are borrowed, not loaded
again. Crop encoding is deferred to finish, not performed in the GPU callback.

The real `IngestionService.process_image_steps` implements these boundaries;
it is not a duplicated detector/segmenter/postprocessor. Sequential and staged
paths share all thresholds and native geometry. The production scheduler bounds
the entire admitted set and owns lease/error/commit handling. This interface does
not imply model thread safety or allow concurrent calls to the shared GPU stages.

## Native retry cache

`ReferencePipeline(..., native_cache_lookup=...)` optionally looks up a committed
extraction by image ID, analysis-byte SHA256 and processing version. Native mode
now uses `native-crops-v2`; old recipes/results are not migrated. Fresh native
results include a small `summary.native_cache` manifest (hashes, dimensions,
crop metadata), without source image bytes or CDN URLs.

A hit verifies freshly fetched original bytes, source dimensions/alignment,
native crop bounds, reconstructed JPEG hashes, accepted-mask indices, cleaned
mask sizes and mask hashes before skipping all inference. Missing/incompatible
entries fall back to normal ingestion. Entries without detection crops are not
reused. A failed verification may fetch the original again during normal
ingestion. Callers must pin/recheck the exact extraction and masks in their
completion transaction, as the production worker does. Lookup/network failures
remain ordinary task failures/retries; the cache is not a new durable queue.
Only already committed results can be reused, not inference lost before commit.

## Cleanup efficiency

Small-blob cleanup uses a label lookup table rather than scanning the full mask
for each component. Hole cleanup filters candidates by area/border first, traces
contours only inside each component's bounding box, and fills accepted labels in
one pass. Connectivity, contour mode, thresholds, smoothing, guardrails and
diagnostic counts are unchanged. Equivalence checks cover synthetic/random masks
and all nine frozen production masks (identical pixels and cleanup diagnostics).

## Box suppression

The extra 0.95-IoU pre-segmentation dedup gate was removed: the current detector
already applies NMS at IoU 0.60. Its module/config/debug fields are no longer used.
The detector's original NMS/selection, semantic CLIP gate below, and post-mask
dedup remain. Existing saved recipe fingerprints are not migrated or bypassed.

## Pre-BiRefNet semantic CLIP gate

Full ingestion now enables `clip_gate.enabled: true`. `flockform/clip_gate.py` reuses
the detector's existing CLIP model/processor/device (or loads one if the earlier
proposal CLIP filter is disabled). It batches the same padded RGB crops BiRefNet
would receive, including native pixels in native mode, and letterboxes them so
wide/tall crop edges are not lost. Text features are cached per worker instance.

Defaults reproduce the tested recipe: positive cosine >=0.20, strongest-negative
margin >=0.02, street/bicycle-track negative, and a blank-wall margin exception.
That exception does not bypass the positive similarity floor. No masked-foreground
gate was added. `clip_gate.additional_negative_texts` accepts extra negative
prompts; the shared base prompts live in `flockform/clip_gate_config.py`.

Rejected crops never call BiRefNet, including fallback passes. Detection crops
and original crop indices are preserved; rejected crops do not produce masks.
`summary.clip_gate` records kept/rejected counts, elapsed seconds, per-crop
similarities/margins, strongest negative and decision reason. Empty/all-rejected
inputs produce zero segmentation crop calls. Inference errors fail the task,
rather than silently bypassing the gate. Final mask quality and dedup remain.

Disable only this gate with `clip_gate: {enabled: false}` in the pipeline YAML.
Gate configuration, prompts and algorithm identity participate in extraction
versioning. Existing stored results are not overwritten automatically. A crawler
with a pinned mapped recipe still requires an explicit compatible mapping revision;
these changes do not bypass its fingerprint checks or rewrite its queue snapshots.

The small fresh-photo trial retained 14/18 visually clear graffiti crops and
rejected 26/26 clear negatives; sign/utility-box graffiti can still be missed.
This is a conservative filter, not proof of graffiti and not broad recall validation.

## Final object-mask rejection and same-photo deduplication

Final ingestion defaults to `birefnet.reject_solid_object_masks: true`. The public
evaluator flag `reject_solid_objects` remains false by default, so intermediate
fast-mask selection and unrelated callers do not change or incur extra inference.
Final ingestion opts in explicitly, after cleanup/normalization.

The `solid_object_dominated_mask` gate rejects when >=80% of foreground area
belongs to significant components with ink-pixel/convex-hull-area solidity >=80%.
It catches near-convex wall strips with tiny holes and disconnected solid street
objects that evade the old global fill/circularity rule. Thin/hollow/concave
lettering usually has lower solidity. This is a conservative geometric heuristic,
not semantic proof; valid dense/filled graffiti can be rejected. Reasons and
metrics are saved in tag summaries. Thresholds/opt-out are in the BiRefNet config.

Post-mask dedup still supports IoU >=0.90 and low new-ink area, and also recognizes
comparable nested captures: box containment >=0.95, box/mask area ratios <=2.5,
overlap of the smaller mask >=0.80 and IoU >=0.50. Disjoint ink in overlapping boxes
does not qualify. It records `same_image_duplicate` evidence and no longer rescues
a largest mask when every candidate has invalid support. This is **within one
source photo only**, not automatic cross-photo identity merging. These are
post-segmentation guards; they do not claim to skip duplicate GPU forwards.

`MapillaryOriginalStorage(image_id, resolution)` stores an `AssetReference` only.
The existing `original_assets` schema already supports non-PostgreSQL backends with
NULL `original_bytes`. `get_original()` resolves fresh Mapillary URLs and verifies
the original recorded byte size and SHA256. Missing or changed imagery is an error,
not a transparent replacement. MAPILLARY_ACCESS_TOKEN (or ACCESS_TOKEN) is needed
when retrieving source images; no access token/CDN URL is persisted in asset keys.

`ensure_photo(..., metadata_overrides=...)` allows explicit source camera GPS and
capture-time metadata without rewriting image bytes. Existing EXIF behaviour is
unchanged; the full pipeline still does not transpose pixels using EXIF orientation.

`ProposalStageConfig.device` defaults to `cpu`. The same device is forwarded to
DINO and CLIP; their prompts, thresholds and box selection are unchanged. A caller
may override proposal/BiRefNet devices to CUDA. Actual GPU operation must be tested
on a compatible CUDA/PyTorch installation; this API does not emulate CUDA on CPU.

All reference-backed source bytes and temporary files belong to the caller's
ephemeral processing lifetime. Do not mislabel analysis thumbnails as full-resolution
originals. Compatible accepted masks remain in the existing AvgGraffitiV2 tables.
