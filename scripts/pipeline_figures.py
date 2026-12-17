"""Render the per-step README figures for ingestion and synthesis.

    python scripts/pipeline_figures.py strip-exif --photo IN.jpg --out docs/pipeline/example-NAME.jpg
    python scripts/pipeline_figures.py ingestion --photo docs/pipeline/example-wall.jpg \\
        --photo docs/pipeline/example-pavement.jpg --out-dir docs/pipeline/ingestion
    python scripts/pipeline_figures.py synthesis --lat 52.4993 --lon 13.3792 --count 20 \\
        --out-dir docs/pipeline/synthesis

Ingestion writes one image per README step (01 to 12), with one row per photo. It needs the
"ingestion" extra (torch, transformers; CPU works), downloads the models on first use and never
touches the database. The proposal stages only report counts, so this script wraps
GroundingDINO, the geometry filter, CLIP filter 1 and BoxID with pass-through recorders to keep
the boxes of every stage; results are unchanged. Everything else comes from the pipeline's own
debug outputs. Synthesis reads the static site data and writes one image per step (01 to 11).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABEL_H = 34
GAP = 10
TILE_H = 300
BACKGROUND = "#f4f4f2"
INK = "#1d1d1b"
KEEP = (34, 160, 70)
DROP = (215, 45, 45)
MUTED = (150, 150, 150)
ACCENT = (20, 85, 160)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _as_image(tile) -> Image.Image:
    if isinstance(tile, Image.Image):
        return tile.convert("RGB")
    arr = np.asarray(tile)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=2)
    if arr.shape[2] == 4:  # composite transparent renders on white
        alpha = arr[:, :, 3:4].astype(np.float32) / 255
        arr = (arr[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(np.asarray(arr, np.uint8)).convert("RGB")


def compose_rows(rows: list[list[tuple[str, object]]], tile_height: int = TILE_H,
                 title: str | None = None, notes: list[str] | None = None,
                 max_width: int = 1600) -> Image.Image:
    """Lay labelled tiles out in rows; every tile keeps its aspect ratio at `tile_height`.

    A row wider than `max_width` is shrunk to fit if that keeps at least 60 % of its height,
    otherwise it wraps onto the next line, so labels stay readable.
    """
    font, title_font = _font(17), _font(22)
    room = max_width - 2 * GAP

    def sized(row, height):
        tiles = []
        for label, tile in row:
            image = _as_image(tile)
            width = max(1, round(image.width * height / image.height))
            image = image.resize((width, height), Image.LANCZOS)
            label_width = round(font.getlength(label)) + 8
            if label_width > width:  # pad narrow tiles so labels never overlap
                padded = Image.new("RGB", (label_width, height), BACKGROUND)
                padded.paste(image, ((label_width - width) // 2, 0))
                image = padded
            tiles.append((label, image))
        return tiles

    def span(tiles):
        return sum(t.width for _, t in tiles) + GAP * (len(tiles) - 1)

    lines = []
    for row in rows:
        tiles = sized(row, tile_height)
        if span(tiles) > room:
            height = int(tile_height * room / span(tiles))
            if height >= .6 * tile_height:
                tiles = sized(row, height)
                while span(tiles) > room and height > 1:  # label padding can still overflow
                    height -= 4
                    tiles = sized(row, height)
                lines.append(tiles)
                continue
        line = []
        for label, image in tiles:
            if line and span(line) + GAP + image.width > room:
                lines.append(line)
                line = []
            line.append((label, image))
        lines.append(line)
    width = max(span(line) for line in lines) + 2 * GAP
    top = (LABEL_H + 6) if title else 0
    bottom = len(notes or []) * 24 + (GAP if notes else 0)
    height = top + sum(line[0][1].height + LABEL_H + GAP for line in lines) + GAP + bottom
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((GAP, GAP), title, fill=INK, font=title_font)
    y = top + GAP
    for line in lines:
        x = GAP
        for label, tile in line:
            draw.text((x + 2, y + 6), label, fill=INK, font=font)
            sheet.paste(tile, (x, y + LABEL_H))
            x += tile.width + GAP
        y += line[0][1].height + LABEL_H + GAP
    for note in notes or []:
        draw.text((GAP, y), note, fill="#555", font=font)
        y += 24
    return sheet


def stack_vertically(images: list[Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images)), BACKGROUND)
    y = 0
    for image in images:
        sheet.paste(image, (0, y))
        y += image.height
    return sheet


def text_tile(lines: list[str], width: int = 420, height: int = TILE_H) -> Image.Image:
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    y = 24
    for line in lines:
        draw.text((20, y), line, fill=INK, font=_font(18))
        y += 30
    return tile


def swatch(rgb, width_px, size: int = TILE_H) -> Image.Image:
    tile = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(tile)
    if rgb is not None:
        draw.rounded_rectangle((30, 30, size - 30, size - 110), radius=18, fill=tuple(int(c) for c in rgb))
        draw.text((30, size - 92), "rgb " + ", ".join(str(int(c)) for c in rgb), fill=INK, font=_font(18))
    if width_px is not None:
        draw.text((30, size - 60), f"stroke width {width_px:.1f} px", fill=INK, font=_font(18))
    return tile


def save_figure(image: Image.Image, out: Path, max_width: int = 1600) -> None:
    if image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, optimize=True)


def draw_boxes(image, boxes, colors, labels=None, width=None, dashed=None) -> Image.Image:
    """Boxes in the image's own pixel coordinates, with an optional label above each."""
    out = _as_image(image).copy()
    draw = ImageDraw.Draw(out)
    width = width or max(2, round(max(out.size) / 300))
    font = _font(max(16, round(max(out.size) / 30)))
    for k, box in enumerate(boxes):
        x1, y1, x2, y2 = (float(v) for v in box)
        color = tuple(colors[k])
        if dashed is not None and dashed[k]:
            step = 4 * width
            for a in np.arange(x1, x2, 2 * step):
                draw.line((a, y1, min(a + step, x2), y1), fill=color, width=width)
                draw.line((a, y2, min(a + step, x2), y2), fill=color, width=width)
            for a in np.arange(y1, y2, 2 * step):
                draw.line((x1, a, x1, min(a + step, y2)), fill=color, width=width)
                draw.line((x2, a, x2, min(a + step, y2)), fill=color, width=width)
        else:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        if labels and labels[k]:
            tx, ty = x1 + width, max(0, y1 - font.size - 2 * width)
            bbox = draw.textbbox((tx, ty), labels[k], font=font)
            draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=color)
            draw.text((tx, ty), labels[k], fill="white", font=font)
    return out


def crop_box(image: np.ndarray, box, pad_frac: float) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    x1, y1 = max(0, int(math.floor(x1 - px))), max(0, int(math.floor(y1 - py)))
    x2, y2 = min(w, int(math.ceil(x2 + px))), min(h, int(math.ceil(y2 + py)))
    return image[y1:y2, x1:x2]


def letterbox(image: np.ndarray, size: int = 224) -> Image.Image:
    """The same letterbox the CLIP gate uses before scoring a crop."""
    return ImageOps.pad(_as_image(image), (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))


def mask_overlay(base: np.ndarray, mask: np.ndarray, color, alpha: float = .55) -> np.ndarray:
    out = np.array(_as_image(base), np.float32)
    m = np.asarray(mask) > 127
    out[m] = out[m] * (1 - alpha) + np.asarray(color, np.float32) * alpha
    return out.astype(np.uint8)


def graph_tile(graph: dict, size: int = 512, ink=(30, 30, 30), nodes: bool = True) -> np.ndarray:
    """A graph drawn as polylines on white, endpoints in red and junctions in blue."""
    canvas = np.full((size, size, 3), 255, np.uint8)
    for edge in graph["edges"]:
        pts = np.rint(np.asarray(edge["path_xy"], np.float32)).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, ink, 2, cv2.LINE_AA)
    if nodes:
        for node in graph["nodes"]:
            degree = int(node.get("degree", 2))
            if degree == 2:
                continue
            color = DROP if degree <= 1 else ACCENT
            cv2.circle(canvas, (int(round(node["x"])), int(round(node["y"]))), 6, color, -1, cv2.LINE_AA)
    return canvas


def with_seams(image, color=(200, 200, 200)) -> np.ndarray:
    out = np.array(_as_image(image))
    for x in (175, 335):
        out[:, x - 1:x + 1] = color
    return out


def _read(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


# --------------------------------------------------------------------------- EXIF

def strip_exif(source: Path, out: Path, max_side: int = 2048) -> None:
    """Re-encode pixels only (orientation applied first), so no EXIF, GPS or XMP survives."""
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        clean = Image.new("RGB", im.size)
        clean.paste(im)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.save(out, "JPEG", quality=88, optimize=True, exif=b"")


# ---------------------------------------------------------------------- ingestion

def _list(a) -> list:
    return np.asarray(a).tolist()


class ProposalRecorder:
    """Pass-through wrappers that keep the boxes of every proposal stage for one photo."""

    def __init__(self):
        self.data: dict = {}

    def install(self):
        import flockform.ingestion.stages.proposals as proposals

        recorder = self
        forward, geometry = proposals.groundingdino_forward, proposals.early_reject_by_geometry
        decide, boxid_run = proposals.ClipFilter.decide, proposals.BoxID.run

        def forward_recorded(*args, **kwargs):
            boxes, scores, labels = forward(*args, **kwargs)
            recorder.data["raw"] = {"boxes": _list(boxes), "scores": _list(scores)}
            return boxes, scores, labels

        def geometry_recorded(*args, **kwargs):
            result = geometry(*args, **kwargs)
            recorder.data["geometry_keep"] = _list(result[3])
            return result

        def decide_recorded(self, batches, n):
            decision = decide(self, batches, n)
            recorder.data["clip1"] = {"keep": _list(decision.keep_mask), "pos_prob": _list(decision.pos_prob),
                                      "best_neg_prob": _list(decision.best_neg_prob)}
            return decision

        def boxid_recorded(self, boxes_xyxy, scores, labels, clip_pos_prob, H, W):
            result = boxid_run(self, boxes_xyxy, scores, labels, clip_pos_prob, H, W)
            opt = (lambda a: None if a is None else _list(a))
            recorder.data["boxid"] = {"boxes": _list(boxes_xyxy), "scores": _list(scores),
                                      "keep_nms": opt(result.keep_nms), "keep_edge": opt(result.keep_edge_mask),
                                      "keep_cont": opt(result.keep_cont), "sel_idx": opt(result.sel_idx),
                                      "selected": _list(result.boxes_xyxy)}
            return result

        proposals.groundingdino_forward = forward_recorded
        proposals.early_reject_by_geometry = geometry_recorded
        proposals.ClipFilter.decide = decide_recorded
        proposals.BoxID.run = boxid_recorded


def run_ingestion(photo: Path, work: Path, config: Path, device: str, recorder: ProposalRecorder) -> Path:
    from flockform.config import load_pipeline_config
    from flockform.ingestion.artifacts import RunArtifactWriter
    from flockform.ingestion.reference import DeferredStore
    from flockform.ingestion.service import IngestionService

    cfg, _ = load_pipeline_config(config, environment_overrides=False)
    cfg = replace(cfg, debug=True, proposals=replace(cfg.proposals, device=device),
                  birefnet=replace(cfg.birefnet, device=device))
    recorder.data = {}
    service = IngestionService(cfg, work, RunArtifactWriter(cfg, work), show_progress=False,
                               store_override=DeferredStore(lambda digest, version: None))
    steps = service.process_image_steps(photo, image_id=photo.stem)
    try:
        while True:
            next(steps)
    except StopIteration:
        pass
    root = work / "results" / photo.stem
    record = dict(recorder.data, sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),
                  processing_version=service.processing_version,
                  clip1_pad=cfg.proposals.clip_crop_pad_frac, clip1_threshold=cfg.proposals.clip_pos_prob_threshold,
                  clip1_margin=cfg.proposals.clip_margin_over_neg, crop_pad=cfg.birefnet.crop_padding_frac,
                  gate_margin=cfg.clip_gate.minimum_margin, gate_similarity=cfg.clip_gate.minimum_similarity)
    (root / "proposal_record.json").write_text(json.dumps(record))
    return root


class IngestionSample:
    """One ingested photo: its debug artifacts plus the recorded proposal boxes."""

    def __init__(self, root: Path, name: str):
        self.root, self.name, self.stem = root, name, root.name
        self.record = json.loads((root / "proposal_record.json").read_text())
        self.summary = json.loads(self.file("05_tags_summary.json").read_text())
        self.seg_meta = json.loads(self.file("03_segmentation_meta.json").read_text())
        self.photo = _read(self.file("00_input.png"))
        self.pre = _read(self.file("01_preprocessed.png"))

    def file(self, suffix: str) -> Path:
        return self.root / f"{self.stem}__{suffix}"

    def tag_file(self, index: int, suffix: str) -> Path:
        return self.root / "05_tags" / f"tag_{index:03d}" / f"{self.stem}__05_tag_{suffix}"

    @property
    def kept(self) -> list[dict]:
        return sorted((t for t in self.summary["tags"] if not t.get("rejected")), key=lambda t: t["index"])

    def after_geometry(self) -> np.ndarray:
        raw = np.asarray(self.record["raw"]["boxes"], np.float32).reshape(-1, 4)
        keep = self.record.get("geometry_keep")
        return raw if keep is None else raw[np.asarray(keep, bool)]


def _ingestion_steps(samples: list[IngestionSample]) -> dict[str, list[list[tuple[str, object]]] | tuple]:
    from flockform.synthesis.graph_inputs import graph_from_mask

    steps: dict = {}

    def per_sample(fn):
        rows = []
        for sample in samples:
            result = fn(sample)
            if result and isinstance(result[0], list):
                rows.extend(result)
            else:
                rows.append(result)
        return rows

    # 1. Identity and caching
    steps["01-identity"] = per_sample(lambda s: [
        (f"{s.name}: photo", s.photo),
        ("Identity", text_tile([f"SHA-256 {s.record['sha256'][:16]}...",
                                f"processing_version {s.record['processing_version'][:12]}...",
                                "no stored extraction with this version",
                                "-> run every stage below"], width=520))])

    # 2. Preprocessing
    def preprocessing(s):
        h, w = s.pre.shape[:2]
        resized = cv2.resize(s.photo, (w, h), interpolation=cv2.INTER_AREA)
        y0, x0 = h // 3, w // 4
        zoom = (slice(y0, y0 + h // 3), slice(x0, x0 + w // 2))
        return [(f"{s.name}: resized to {w} x {h}", resized), ("CLAHE, illumination, denoise", s.pre),
                ("Detail before", resized[zoom]), ("Detail after", s.pre[zoom])]
    steps["02-preprocessing"] = per_sample(preprocessing)

    # 3. Proposals
    def proposals(s):
        raw = np.asarray(s.record["raw"]["boxes"], np.float32).reshape(-1, 4)
        keep = np.asarray(s.record.get("geometry_keep", [True] * len(raw)), bool)
        scores = s.record["raw"]["scores"]
        colors = [ACCENT if k else MUTED for k in keep]
        labels = [f"{sc:.2f}" for sc in scores]
        return [(f"{s.name}: {len(raw)} GroundingDINO boxes, {int((~keep).sum())} dropped by shape",
                 draw_boxes(s.pre, raw, colors, labels, dashed=~keep))]
    steps["03-proposals"] = per_sample(proposals)

    # 4. CLIP filter 1
    def clip1(s):
        boxes = s.after_geometry()
        c = s.record.get("clip1")
        if c is None or not len(boxes):
            return [(f"{s.name}: no boxes to score", s.pre)]
        keep = np.asarray(c["keep"], bool)
        labels = [f"{p:.2f}" for p in c["pos_prob"]]
        row = [(f"{s.name}: {int(keep.sum())} of {len(boxes)} kept (graffiti prob >= {s.record['clip1_threshold']:.2f})",
                draw_boxes(s.pre, boxes, [KEEP if k else DROP for k in keep], labels))]
        order = np.argsort(-np.asarray(c["pos_prob"]))[:6]
        for i in order:
            row.append((f"{'kept' if keep[i] else 'dropped'} {c['pos_prob'][i]:.2f}",
                        crop_box(s.pre, boxes[i], s.record["clip1_pad"])))
        return row
    steps["04-clip-filter"] = per_sample(clip1)

    # 5. Box selection
    def box_selection(s):
        b = s.record["boxid"]
        boxes = np.asarray(b["boxes"], np.float32).reshape(-1, 4)
        if not len(boxes):
            return [(f"{s.name}: no boxes", s.pre)]
        reasons = ["NMS"] * len(boxes)
        alive = list(range(len(boxes))) if b["keep_nms"] is None else [int(i) for i in b["keep_nms"]]
        for i in alive:
            reasons[i] = "border"
        if b["keep_edge"] is not None:
            alive = [i for i, k in zip(alive, b["keep_edge"]) if k]
        for i in alive:
            reasons[i] = "contains smaller"
        if b["keep_cont"] is not None:
            alive = [alive[int(j)] for j in b["keep_cont"]]
        for i in alive:
            reasons[i] = "top-k / size"
        for j in b["sel_idx"] or []:
            reasons[alive[int(j)]] = "selected"
        colors = [KEEP if r == "selected" else DROP for r in reasons]
        kept = sum(r == "selected" for r in reasons)
        legend = text_tile([f"{k}: {r}" for k, r in enumerate(reasons)], width=300,
                           height=max(TILE_H, 40 + 30 * len(reasons)))
        order = sorted(range(len(boxes)), key=lambda k: reasons[k] == "selected")  # selected on top
        return [(f"{s.name}: {kept} of {len(boxes)} selected",
                 draw_boxes(s.pre, boxes[order], [colors[k] for k in order], [str(k) for k in order])),
                ("Box: rule that removed it", legend)]
    steps["05-box-selection"] = per_sample(box_selection)

    # 6. CLIP gate 2
    def clip_gate(s):
        selected = np.asarray(s.record["boxid"]["selected"], np.float32).reshape(-1, 4)
        decisions = {d["index"]: d for d in s.seg_meta.get("debug", {}).get("clip_gate", {}).get("decisions", [])}
        keep = [decisions.get(i, {}).get("keep", True) for i in range(len(selected))]
        row = [(f"{s.name}: {sum(keep)} of {len(selected)} pass (margin >= {s.record['gate_margin']:.2f})",
                draw_boxes(s.pre, selected, [KEEP if k else DROP for k in keep],
                           [f"{i}" for i in range(len(selected))]))]
        for i, box in enumerate(selected):
            d = decisions.get(i, {})
            margin = d.get("margin")
            label = f"{i}: {'kept' if keep[i] else 'dropped'}" + (f" {margin:+.3f}" if margin is not None else "")
            row.append((label, letterbox(crop_box(s.pre, box, s.record["crop_pad"]))))
        return row
    steps["06-clip-gate"] = per_sample(clip_gate)

    # 7. Segmentation
    def segmentation(s):
        row = []
        crop_debug = {c["index"]: c for c in s.seg_meta.get("debug", {}).get("crop_debug", [])}
        for path in sorted((s.root / "03_crops").glob(f"{s.stem}__03_crop_*_input.png")):
            index = int(path.name.split("_crop_")[1][:3])
            prefix = path.name[:-len("input.png")]
            info = crop_debug.get(index, {})
            pass_name = f"{info.get('selected_pass', '?')} pass, threshold {info.get('selected_threshold', 0):.2f}"
            row.append([(f"{s.name}: crop {index}", _read(path)),
                        ("BiRefNet probability", _read(path.with_name(prefix + "prob.png"))),
                        (f"Mask ({pass_name})", _read(path.with_name(prefix + "overlay.png")))])
        return row or [(f"{s.name}: no crop reached BiRefNet", s.pre)]
    steps["07-segmentation"] = per_sample(segmentation)

    # 8. Cleanup
    def cleanup(s):
        row = []
        for tag in s.kept:
            i = tag["index"]
            source, clean = _gray(s.tag_file(i, "source_mask.png")), _gray(s.tag_file(i, "clean_mask.png"))
            diff = np.stack([clean] * 3, axis=2) // 3
            diff[(clean > 127) & (source <= 127)] = KEEP
            diff[(source > 127) & (clean <= 127)] = DROP
            c = tag.get("cleanup", {})
            row += [[(f"{s.name}: tag {i} raw mask", source), ("Cleaned", clean),
                    (f"Change: +{max(0, c.get('delta_area_px', 0))} / blobs {c.get('small_blobs_removed', 0)}"
                     f" / holes {c.get('small_holes_filled', 0)}", diff)]]
        return row
    steps["08-cleanup"] = per_sample(cleanup)

    # 9. Normalization
    def normalization(s):
        row = []
        for tag in s.kept:
            i = tag["index"]
            clean = _gray(s.tag_file(i, "clean_mask.png"))
            n = tag.get("normalization", {})
            axis = np.stack([clean] * 3, axis=2).copy()
            ys, xs = np.nonzero(clean > 127)
            if len(xs) > 2:
                mean, vectors = cv2.PCACompute(np.stack([xs, ys], 1).astype(np.float32), mean=None)
                cx, cy = mean[0]
                dx, dy = vectors[0] * max(clean.shape)
                cv2.line(axis, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), DROP, 3, cv2.LINE_AA)
            flipped = n.get("flip_resolution", {}).get("flipped_180", False)
            row += [[(f"{s.name}: tag {i} with principal axis", axis),
                    (f"512 x 512: rotated {n.get('applied_rotation_degrees', 0):+.1f} deg"
                     + (", flipped 180" if flipped else ""), _gray(s.tag_file(i, "normalized_mask.png")))]]
        return row
    steps["09-normalization"] = per_sample(normalization)

    # 10. Quality gates and deduplication
    def quality(s):
        overlay = np.array(s.pre)
        boxes, colors, labels = [], [], []
        for tag in s.summary["tags"]:
            box = tag["box_xyxy"]
            rejected = bool(tag.get("rejected"))
            if not rejected:
                mask = _gray(s.tag_file(tag["index"], "clean_mask.png"))
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                h, w = overlay.shape[:2]
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    region = cv2.resize(mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                    overlay[y1:y2, x1:x2] = mask_overlay(overlay[y1:y2, x1:x2], region, KEEP)
            boxes.append(box)
            colors.append(DROP if rejected else KEEP)
            labels.append(", ".join(tag.get("reject_reasons", [])) if rejected else f"tag {tag['index']} kept")
        dropped = sum(bool(t.get("rejected")) for t in s.summary["tags"])
        return [(f"{s.name}: {len(s.kept)} kept, {dropped} dropped by quality or duplicate checks",
                 draw_boxes(overlay, boxes, colors, labels))]
    steps["10-quality-dedup"] = per_sample(quality)

    # 11. Skeleton, stroke width and colour
    def skeleton(s):
        row = []
        for tag in s.kept:
            i = tag["index"]
            mask, skel = _gray(s.tag_file(i, "normalized_mask.png")), _gray(s.tag_file(i, "normalized_skeleton.png"))
            both = np.full((*mask.shape, 3), 255, np.uint8)
            both[mask > 127] = (205, 205, 205)
            both[cv2.dilate(skel, np.ones((3, 3), np.uint8)) > 127] = DROP
            row += [[(f"{s.name}: tag {i} skeleton on mask", both),
                     ("Colour, width", swatch(tag.get("dominant_color_rgb"), tag.get("average_stroke_width_px")))]]
        return row
    steps["11-skeleton-colour"] = per_sample(skeleton)

    # 12. Usable check
    def usable(s):
        row = []
        for tag in s.kept:
            i = tag["index"]
            graph = graph_from_mask(_gray(s.tag_file(i, "normalized_mask.png")), i, "figure",
                                    _gray(s.tag_file(i, "normalized_skeleton.png")))
            if graph is None:
                row.append((f"{s.name}: tag {i} has no graph edge (not usable)", text_tile(["not exported"])))
            else:
                row.append((f"{s.name}: tag {i} graph, {len(graph['nodes'])} nodes, {len(graph['edges'])} edges",
                            graph_tile(graph)))
        return row
    steps["12-usable"] = per_sample(usable)
    return steps


INGESTION_NOTES = {
    "03-proposals": ["Blue: kept, grey dashed: dropped for aspect ratio or area. Labels: detector score."],
    "04-clip-filter": ["Green: kept, red: dropped. Labels: softmax probability of the graffiti prompts."],
    "05-box-selection": ["Labels say which rule removed a box, in the order the rules run."],
    "06-clip-gate": ["Each crop is letterboxed like the gate sees it. Label: margin over the best negative prompt."],
    "11-skeleton-colour": ["Red: one-pixel skeleton. The colour is measured on the original crop, not the mask."],
    "12-usable": ["Red: endpoints, blue: junctions. A tag needs at least one edge to be exported."],
}


def ingestion_figures(samples: list[IngestionSample], out_dir: Path) -> list[Path]:
    written = []
    for name, rows in _ingestion_steps(samples).items():
        rows = [row for row in rows if row]
        height = TILE_H
        if all(len(row) == 1 for row in rows):  # one big image per photo: put them side by side
            rows, height = [[row[0] for row in rows]], 640
        elif name == "05-box-selection":  # photo and legend per sample, all in one row
            rows, height = [[tile for row in rows for tile in row]], 560
        if name == "04-clip-filter":  # annotated photos large, their crops as a compact strip
            photos = compose_rows([[row[0] for row in rows]], tile_height=560)
            crops = compose_rows([[(f"{sample.name}: {label}" if k == 0 else label, tile)
                                   for k, (label, tile) in enumerate(row[1:])]
                                  for sample, row in zip(samples, rows) if len(row) > 1],
                                 tile_height=170, notes=INGESTION_NOTES.get(name))
            figure = stack_vertically([photos, crops])
        else:
            figure = compose_rows(rows, tile_height=height, notes=INGESTION_NOTES.get(name))
        out = out_dir / f"{name}.png"
        save_figure(figure, out)
        written.append(out)
    return written


# ---------------------------------------------------------------------- synthesis

def load_static_data(data_dir: Path) -> tuple[dict, dict, dict]:
    index = json.loads((data_dir / "index.json").read_text())
    config = json.loads((data_dir / "config.json").read_text())
    masks = {}
    for shard in sorted((data_dir / "masks").glob("*.json")):
        masks.update(json.loads(shard.read_text()))
    return index, config, masks


def _decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_GRAYSCALE)


def run_synthesis(lat: float, lon: float, count: int, data_dir: Path, work: Path) -> dict:
    from flockform.synthesis.graph_inputs import graph_from_mask
    from flockform.synthesis.recipe import build_recipe
    from flockform.synthesis.weighted_graph import synthesize_weighted_graph
    from flockform.web.static_selection import candidates

    index, config, masks = load_static_data(data_dir)
    settings = config["settings"]
    found = candidates(index, lat, lon, count, config["max_radius_km"])
    recipe = build_recipe(found, masks, count, settings)
    snapshot = recipe["snapshot"]
    graphs, sources = [], []
    for i, source in enumerate(snapshot["sources"]):  # same decoding as synthesis/browser.py
        mask, skeleton = _decode(source["normalized"]), _decode(source["skeleton"])
        graph = graph_from_mask(mask, i, "private", skeleton)
        if graph is None:
            raise ValueError("Stored source did not produce a graph")
        graphs.append(graph)
        sources.append({"mask": mask, "skeleton": skeleton, "color_rgb": source.get("color_rgb")})
    weights = np.asarray(snapshot["weights"], np.float64)
    report = synthesize_weighted_graph(
        graphs, weights, work,
        sources=[{"color_rgb": s.get("color_rgb")} for s in snapshot["sources"]], debug=True,
        seam_gap_px=settings["seam_gap_px"], min_detached_length_px=settings["min_detached_length_px"],
        max_components=settings["max_components"], detached_clearance_px=settings["detached_clearance_px"],
        stroke_width=settings.get("stroke_width", "auto"), render_style=settings.get("render_style", "piece"),
        tag_max_width_px=settings.get("tag_max_width_px", 14),
        piece_min_width_px=settings.get("piece_min_width_px", 24))
    selected_ids = {(p, t) for p, t in recipe["selected"]}
    selected = [c for c in found if (c["photo_id"], c["tag_index"]) in selected_ids]
    return {"work": work, "report": report, "summary": recipe["summary"], "graphs": graphs, "sources": sources,
            "weights": weights, "selected": selected, "index": index, "pin": (lat, lon), "settings": settings}


def _local_xy(lat0, lon0, lat, lon):
    return ((lon - lon0) * 111_320 * math.cos(math.radians(lat0)), (lat - lat0) * 110_540)


def snap_tile(lat: float, lon: float, size: int = 420) -> Image.Image:
    from flockform.web.static_selection import snap_selection_point

    clat, clon = snap_selection_point(lat, lon)
    tile = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(tile)
    scale = size / 40  # 40 m across
    centre = size / 2
    cx, cy = _local_xy(lat, lon, clat, clon)
    gx0, gy0 = centre + cx * scale, centre - cy * scale
    cell = 10 * scale
    for k in range(-3, 4):
        for v in (gx0 + (k + .5) * cell,):
            draw.line((v, 0, v, size), fill=(220, 220, 220))
        for v in (gy0 + (k + .5) * cell,):
            draw.line((0, v, size, v), fill=(220, 220, 220))
    draw.rectangle((gx0 - cell / 2, gy0 - cell / 2, gx0 + cell / 2, gy0 + cell / 2), outline=ACCENT, width=3)
    # The figure's pin, plus two other clicks inside the same cell: all three snap to its centre.
    for ox, oy in ((0, 0), (-3.5, 3), (3.5, -2.5)):
        px, py = gx0 + ox * scale, gy0 - oy * scale
        if (ox, oy) == (0, 0):
            px, py = centre, centre
        draw.line((px, py, gx0, gy0), fill=INK, width=2)
        draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=DROP)
    draw.ellipse((gx0 - 6, gy0 - 6, gx0 + 6, gy0 + 6), fill=ACCENT)
    font = _font(16)
    draw.text((10, size - 52), "red: clicks inside one cell", fill=DROP, font=font)
    draw.text((10, size - 28), "blue: the centre they all snap to", fill=ACCENT, font=font)
    return tile


def selection_tile(info: dict, size: int = 520) -> Image.Image:
    lat0, lon0 = info["pin"]
    selected = info["selected"]
    far_m = max(c["distance_km"] for c in selected) * 1000
    extent = max(far_m * 1.6, 200)
    tile = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(tile)
    scale = size / (2 * extent)
    c = size / 2
    tagged = {row for row, _ in info["index"]["tags"]}
    for row, (_, lat, lon) in enumerate(info["index"]["photos"]):
        if row not in tagged:
            continue
        x, y = _local_xy(lat0, lon0, lat, lon)
        if abs(x) < extent and abs(y) < extent:
            px, py = c + x * scale, c - y * scale
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(190, 190, 190))
    r = far_m * scale
    draw.ellipse((c - r, c - r, c + r, c + r), outline=ACCENT, width=2)
    for cand in selected:
        x, y = _local_xy(lat0, lon0, cand["latitude"], cand["longitude"])
        px, py = c + x * scale, c - y * scale
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=KEEP)
    draw.ellipse((c - 7, c - 7, c + 7, c + 7), fill=DROP)
    font = _font(16)
    draw.text((10, 10), f"green: {len(selected)} selected tags, grey: other photos", fill=INK, font=font)
    draw.text((10, size - 28), f"blue circle: boundary at {far_m:.0f} m", fill=ACCENT, font=font)
    return tile


def weights_tile(info: dict, width: int = 760, height: int = 360) -> Image.Image:
    distances = np.array([c["distance_km"] for c in info["selected"]]) * 1000
    weights = np.asarray(info["weights"]) * len(distances)
    order = np.argsort(distances, kind="stable")
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    font = _font(15)
    left, bottom, top = 50, height - 40, 30
    top_w = max(1.6, float(weights.max()) * 1.1)
    bar = (width - left - 20) / len(distances)
    for k, i in enumerate(order):
        h = (bottom - top) * weights[i] / top_w
        x = left + k * bar
        draw.rectangle((x + 2, bottom - h, x + bar - 2, bottom), fill=ACCENT)
        if k % max(1, len(order) // 8) == 0:
            draw.text((x, bottom + 6), f"{distances[i]:.0f} m", fill=INK, font=font)
    y1 = bottom - (bottom - top) * 1 / top_w
    draw.line((left, y1, width - 20, y1), fill=MUTED, width=1)
    draw.text((6, y1 - 9), "1.0x", fill=INK, font=font)
    draw.text((left, 6), "relative weight per tag, nearest first", fill=INK, font=font)
    return tile


def synthesis_steps(info: dict) -> dict:
    from flockform.synthesis.graph_render import _render_graph_basic
    from flockform.synthesis.weighted_graph import SIZE, SLOTS, slot_features, vote_motifs

    work, graphs, weights = info["work"], info["graphs"], np.asarray(info["weights"], np.float64)
    weights = weights / weights.sum()
    report = info["report"]
    chosen = report["selected_motif_sources"]
    steps: dict = {}
    lat, lon = info["pin"]
    steps["01-snap"] = [[(f"Pin {lat:.4f}, {lon:.4f}", snap_tile(lat, lon))]]
    steps["02-selection"] = [[("Nearest photos inside the boundary", selection_tile(info))]]
    steps["03-weights"] = [[("0.15 + 0.85 exp(-d / 1 km), normalized", weights_tile(info))]]
    order = np.argsort(-weights)[:3]
    steps["04-graphs"] = [[(f"Source {i}: normalized mask", info["sources"][i]["mask"]),
                           ("Stored skeleton", info["sources"][i]["skeleton"]),
                           (f"Graph: {len(graphs[i]['nodes'])} nodes, {len(graphs[i]['edges'])} edges",
                            graph_tile(graphs[i]))] for i in order]

    masks = [_render_graph_basic(g, SIZE, thickness=2) for g in graphs]
    spatial, structure = slot_features(masks, graphs)
    votes, _ = vote_motifs(spatial, structure, weights)
    first = int(order[0])
    row = [(f"Source {first} cut into thirds", with_seams(graph_tile(graphs[first], nodes=False), (120, 160, 220)))]
    for slot, name in enumerate(("left", "middle", "right")):
        vec = spatial[first, slot].reshape(64, 48)
        vec = np.uint8(255 - 255 * vec / max(float(vec.max()), 1e-6))
        row.append((f"{name}: blurred stroke vector", cv2.resize(vec, (192, 256), interpolation=cv2.INTER_NEAREST)))
    steps["05-thirds"] = [row]

    rows = []
    for slot, name in enumerate(("Left", "Middle", "Right")):
        lo, hi = SLOTS[slot]
        top = list(np.argsort(-votes[slot])[:4])
        if chosen[slot] not in top:
            top[-1] = chosen[slot]
        rows.append([(f"{name}: graph {i}, vote {votes[slot, i]:.3f}" + (" WINNER" if i == chosen[slot] else ""),
                      graph_tile(graphs[i], nodes=False)[:, lo:hi]) for i in top])
    steps["06-votes"] = rows

    sheet = _read(work / "03_candidates.png")
    splice_row = []
    for k, (ids, score) in enumerate(zip(report["candidate_sources"], report["candidate_scores"])):
        tile = 255 - sheet[40:, k * SIZE:(k + 1) * SIZE]
        splice_row.append((f"Candidate {k + 1}: graphs {ids[0]} / {ids[1]} / {ids[2]}, score {score:.3f}"
                           + (" (winner)" if k == 0 else ""), with_seams(tile)))
    steps["07-splice"] = [splice_row]

    force = _read(work / "05_weighted_force.png").copy()
    ink = np.zeros((SIZE, SIZE), np.float32)
    for m in masks:
        ink += m > 0
    shade = np.uint8(255 - 120 * np.clip(cv2.GaussianBlur(ink, (0, 0), 3) / max(ink.max() * .5, 1), 0, 1))
    under = np.stack([shade] * 3, axis=2)
    arrows = np.any(force < 250, axis=2)
    under[arrows] = force[arrows]
    steps["08-force"] = [[("Pull towards nearby ink (grey: all inputs)", under)]]

    assembled, relaxed, fused = (_gray(work / n) for n in ("04_assembly.png", "06_relaxed.png", "07_fused.png"))

    def compare(before, after):
        out = np.full((SIZE, SIZE, 3), 255, np.uint8)
        out[before > 127] = (190, 190, 190)
        out[(after > 127) & (before <= 127)] = ACCENT
        out[(after > 127) & (before > 127)] = (60, 60, 60)
        return out
    steps["09-relax"] = [[("Before (grey) and moved ink (blue)", compare(assembled, relaxed)),
                          ("Relaxed", 255 - relaxed)]]
    removed = np.full((SIZE, SIZE, 3), 255, np.uint8)
    removed[fused > 127] = (60, 60, 60)
    removed[(relaxed > 127) & (fused <= 127)] = DROP
    topo = report["topology"]
    steps["10-cleanup"] = [[(f"Removed (red): {topo['pruned_spurs']} spurs, {topo['contracted']} contractions",
                             removed), ("Cleaned", 255 - fused)]]
    palette = (report.get("piece") or {}).get("palette", [])
    swatches = Image.new("RGB", (260, TILE_H), "white")
    d = ImageDraw.Draw(swatches)
    for k, p in enumerate(palette[:5]):
        d.rectangle((20, 20 + k * 54, 90, 64 + k * 54), fill=tuple(p["rgb"]))
        d.text((104, 32 + k * 54), f"share {p['share']:.2f}", fill=INK, font=_font(16))
    steps["11-render"] = [[(f"Stroke width {report['rendered_stroke_width_px']} px, style "
                            f"{(report.get('piece') or {}).get('style', report['render_style'])}",
                            _read(work / "final_average_tag.png")), ("Observed ink palette", swatches)]]
    return steps


def synthesis_figures(info: dict, out_dir: Path) -> list[Path]:
    written = []
    for name, rows in synthesis_steps(info).items():
        out = out_dir / f"{name}.png"
        height = 480 if len(rows) == 1 and len(rows[0]) <= 2 else TILE_H  # few tiles: draw them larger
        save_figure(compose_rows(rows, tile_height=height), out)
        written.append(out)
    return written


# ---------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("strip-exif", help="re-encode a photo without any metadata")
    s.add_argument("--photo", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("ingestion", help="run ingestion on photos and draw one image per step")
    i.add_argument("--photo", type=Path, action="append", required=True,
                   help="repeatable; the row name is the file name without 'example-'")
    i.add_argument("--out-dir", type=Path, required=True)
    i.add_argument("--device", default="auto")
    i.add_argument("--config", type=Path, default=ROOT / "flockform" / "config.yaml")
    i.add_argument("--work-dir", type=Path, help="keep the debug artifacts here")
    i.add_argument("--reuse", action="store_true", help="redraw from --work-dir without running the models")
    y = sub.add_parser("synthesis", help="synthesize one pin from the static data and draw one image per step")
    y.add_argument("--lat", type=float, required=True)
    y.add_argument("--lon", type=float, required=True)
    y.add_argument("--count", type=int, default=20)
    y.add_argument("--data", type=Path, default=ROOT / "web" / "public" / "data")
    y.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "strip-exif":
        strip_exif(args.photo, args.out)
        return
    with tempfile.TemporaryDirectory(prefix="flockform-figure-") as directory:
        work = getattr(args, "work_dir", None) or Path(directory)
        if args.command == "ingestion":
            if args.reuse and not args.work_dir:
                parser.error("--reuse needs --work-dir")
            recorder = ProposalRecorder()
            if not args.reuse:
                recorder.install()
            samples = []
            for photo in args.photo:
                photo_work = work / photo.stem
                root = (photo_work / "results" / photo.stem if args.reuse else
                        run_ingestion(photo.resolve(), photo_work, args.config.resolve(), args.device, recorder))
                samples.append(IngestionSample(root, photo.stem.removeprefix("example-").capitalize()))
            written = ingestion_figures(samples, args.out_dir)
        else:
            info = run_synthesis(args.lat, args.lon, args.count, args.data, work / "synthesis")
            written = synthesis_figures(info, args.out_dir)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
