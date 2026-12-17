"""Render the step-by-step README figures for ingestion and synthesis.

    python scripts/pipeline_figures.py strip-exif --photo IN.jpg --out docs/pipeline/photo.jpg
    python scripts/pipeline_figures.py ingestion --photo docs/pipeline/photo.jpg --out docs/pipeline/ingestion.png
    python scripts/pipeline_figures.py synthesis --lat 52.4993 --lon 13.3792 --count 20 --out docs/pipeline/synthesis.png

Ingestion needs the "ingestion" extra (torch, transformers; CPU works) and downloads the models on
first use. It never touches the database. Synthesis reads the static site data and needs no GPU.
Both use the pipeline's own debug outputs, so every panel is a real intermediate image.
"""
from __future__ import annotations

import argparse
import base64
import json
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
BACKGROUND = "#f4f4f2"
INK = "#1d1d1b"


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


def compose_rows(rows: list[list[tuple[str, object]]], tile_height: int = 300,
                 title: str | None = None, notes: list[str] | None = None) -> Image.Image:
    """Lay labelled tiles out in rows; every tile keeps its aspect ratio at `tile_height`."""
    font, title_font = _font(17), _font(22)
    rendered = []
    for row in rows:
        tiles = []
        for label, tile in row:
            image = _as_image(tile)
            width = max(1, round(image.width * tile_height / image.height))
            image = image.resize((width, tile_height), Image.LANCZOS)
            label_width = round(font.getlength(label)) + 8
            if label_width > width:  # pad narrow tiles so labels never overlap
                padded = Image.new("RGB", (label_width, tile_height), BACKGROUND)
                padded.paste(image, ((label_width - width) // 2, 0))
                image = padded
            tiles.append((label, image))
        rendered.append(tiles)
    widths = [sum(t.width for _, t in tiles) + GAP * (len(tiles) - 1) for tiles in rendered]
    width = max(widths) + 2 * GAP
    top = (LABEL_H + 6) if title else 0
    bottom = len(notes or []) * 24 + (GAP if notes else 0)
    height = top + len(rendered) * (tile_height + LABEL_H + GAP) + GAP + bottom
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((GAP, GAP), title, fill=INK, font=title_font)
    y = top + GAP
    for tiles in rendered:
        x = GAP
        for label, tile in tiles:
            draw.text((x + 2, y + 6), label, fill=INK, font=font)
            sheet.paste(tile, (x, y + LABEL_H))
            x += tile.width + GAP
        y += tile_height + LABEL_H + GAP
    for note in notes or []:
        draw.text((GAP, y), note, fill="#555", font=font)
        y += 24
    return sheet


def swatch(rgb, width_px, size: int = 300) -> Image.Image:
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

def _read(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def run_ingestion(photo: Path, work: Path, config: Path, device: str) -> Path:
    from flockform.config import load_pipeline_config
    from flockform.ingestion.artifacts import RunArtifactWriter
    from flockform.ingestion.reference import DeferredStore
    from flockform.ingestion.service import IngestionService

    cfg, _ = load_pipeline_config(config, environment_overrides=False)
    cfg = replace(cfg, debug=True, proposals=replace(cfg.proposals, device=device),
                  birefnet=replace(cfg.birefnet, device=device))
    service = IngestionService(cfg, work, RunArtifactWriter(cfg, work), show_progress=False,
                               store_override=DeferredStore(lambda digest, version: None))
    steps = service.process_image_steps(photo, image_id=photo.stem)
    try:
        while True:
            next(steps)
    except StopIteration:
        pass
    return work / "results" / photo.stem


def ingestion_figure(root: Path, stem: str, title: str | None = None) -> Image.Image:
    """Compose the debug artifacts of one ingested photo (see RunArtifactWriter)."""
    summary = json.loads((root / f"{stem}__05_tags_summary.json").read_text())
    proposals = json.loads((root / f"{stem}__02_proposals.json").read_text())
    rows = [[("1. Photo", _read(root / f"{stem}__00_input.png")),
             ("2. Preprocessed", _read(root / f"{stem}__01_preprocessed.png")),
             (f"3-6. Proposals kept: {proposals['count']}", _read(root / f"{stem}__02_proposals.png")),
             ("7. BiRefNet masks", _read(root / f"{stem}__03_merged_overlay.png"))]]
    kept = [t for t in summary["tags"] if not t.get("rejected")]
    for tag in sorted(kept, key=lambda t: t["index"]):
        tag_root = root / "05_tags" / f"tag_{int(tag['index']):03d}"
        rows.append([
            (f"Tag {tag['index']}: crop + raw mask", _read(tag_root / f"{stem}__05_tag_raw_overlay.png")),
            ("8. Cleaned", _read(tag_root / f"{stem}__05_tag_clean_mask.png")),
            ("9. Rotated, 512 canvas", _read(tag_root / f"{stem}__05_tag_normalized_mask.png")),
            ("11. Skeleton", _read(tag_root / f"{stem}__05_tag_normalized_skeleton.png")),
            ("11. Colour, width", swatch(tag.get("dominant_color_rgb"), tag.get("average_stroke_width_px"))),
        ])
    notes = []
    meta_path = root / f"{stem}__03_segmentation_meta.json"
    if meta_path.exists():
        gate = json.loads(meta_path.read_text()).get("debug", {}).get("clip_gate", {})
        for d in gate.get("decisions", []):
            if not d.get("keep", True):
                notes.append(f"6. CLIP gate dropped box {d['index']}: margin {d['margin']:+.3f} over "
                             f"\"{d['best_negative']}\" (needs {gate.get('min_margin', 0.02):+.2f} or more)")
    notes += [f"10. Dropped after segmentation: mask {t['index']} ({', '.join(t.get('reject_reasons', []))})"
              for t in summary["tags"] if t.get("rejected")]
    if not kept:
        notes.append("No tag passed every gate in this photo.")
    return compose_rows(rows, title=title, notes=notes)


# ---------------------------------------------------------------------- synthesis

def load_static_data(data_dir: Path) -> tuple[dict, dict, dict]:
    index = json.loads((data_dir / "index.json").read_text())
    config = json.loads((data_dir / "config.json").read_text())
    masks = {}
    for shard in sorted((data_dir / "masks").glob("*.json")):
        masks.update(json.loads(shard.read_text()))
    return index, config, masks


def run_synthesis(lat: float, lon: float, count: int, data_dir: Path, work: Path) -> tuple[Path, dict]:
    from flockform.synthesis.graph_inputs import graph_from_mask
    from flockform.synthesis.recipe import build_recipe
    from flockform.synthesis.weighted_graph import synthesize_weighted_graph
    from flockform.web.static_selection import candidates

    index, config, masks = load_static_data(data_dir)
    settings = config["settings"]
    found = candidates(index, lat, lon, count, config["max_radius_km"])
    recipe = build_recipe(found, masks, count, settings)
    snapshot = recipe["snapshot"]
    graphs = []
    for i, source in enumerate(snapshot["sources"]):  # same decoding as synthesis/browser.py
        images = [cv2.imdecode(np.frombuffer(base64.b64decode(source[key]), np.uint8), cv2.IMREAD_GRAYSCALE)
                  for key in ("normalized", "skeleton")]
        graph = graph_from_mask(images[0], i, "private", images[1])
        if graph is None:
            raise ValueError("Stored source did not produce a graph")
        graphs.append(graph)
    report = synthesize_weighted_graph(
        graphs, np.asarray(snapshot["weights"], np.float64), work,
        sources=[{"color_rgb": s.get("color_rgb")} for s in snapshot["sources"]], debug=True,
        seam_gap_px=settings["seam_gap_px"], min_detached_length_px=settings["min_detached_length_px"],
        max_components=settings["max_components"], detached_clearance_px=settings["detached_clearance_px"],
        stroke_width=settings.get("stroke_width", "auto"), render_style=settings.get("render_style", "piece"),
        tag_max_width_px=settings.get("tag_max_width_px", 14),
        piece_min_width_px=settings.get("piece_min_width_px", 24))
    return work, {"report": report, "summary": recipe["summary"], "graphs": graphs}


def _with_seams(image: np.ndarray) -> np.ndarray:
    out = np.array(_as_image(image))
    for x in (175, 335):
        out[:, x - 1:x + 1] = (200, 200, 200)
    return out


def donor_tile(graph: dict, slot: int) -> np.ndarray:
    """The donor graph with every part outside its winning third dimmed."""
    from flockform.synthesis.graph_render import _render_graph_basic
    from flockform.synthesis.weighted_graph import SIZE, SLOTS

    ink = _render_graph_basic(graph, SIZE, thickness=3).astype(np.float32)
    lo, hi = SLOTS[slot]
    dim = np.full(SIZE, .22, np.float32)
    dim[lo:hi] = 1.
    return _with_seams(np.uint8(ink * dim[None, :]))


def synthesis_figure(work: Path, title: str | None = None, summary: dict | None = None,
                     graphs: list[dict] | None = None, chosen: list[int] | None = None) -> Image.Image:
    middle = [("7. Candidate splices", _read(work / "03_candidates.png"))]
    if graphs is not None and chosen is not None:
        names = ("left", "middle", "right")
        middle = [(f"5-6. Vote winner, {names[k]}: graph {g}", donor_tile(graphs[g], k))
                  for k, g in enumerate(chosen)] + middle
    else:
        middle.insert(0, ("5-6. Votes per third", _read(work / "02_motif_votes.png")))
    rows = [
        [("4. Source graphs (label: id, relative weight)", _read(work / "01_inputs.png"))],
        middle,
        [("7. Spliced graph", _with_seams(_read(work / "04_assembly.png"))),
         ("8. Force field", _read(work / "05_weighted_force.png")),
         ("9. Relaxed", _read(work / "06_relaxed.png")),
         ("10. Cleaned up", _read(work / "07_fused.png")),
         ("11. Render", _read(work / "final_average_tag.png"))],
    ]
    notes = []
    if summary:
        notes.append(f"{summary['tag_count']} tags from {summary['photo_count']} photos, "
                     f"farthest {summary['max_distance_km']:.2f} km from the pin.")
    sheet_rows = [compose_rows([row], tile_height=h) for row, h in zip(rows, (300, 300, 300))]
    width = max(s.width for s in sheet_rows)
    scaled = [s.resize((width, round(s.height * width / s.width)), Image.LANCZOS) for s in sheet_rows]
    head = (LABEL_H + 6) if title else 0
    tail = 24 * len(notes) + (GAP if notes else 0)
    figure = Image.new("RGB", (width, head + sum(s.height for s in scaled) + tail), BACKGROUND)
    draw = ImageDraw.Draw(figure)
    if title:
        draw.text((GAP, GAP), title, fill=INK, font=_font(22))
    y = head
    for s in scaled:
        figure.paste(s, (0, y))
        y += s.height
    for note in notes:
        draw.text((GAP, y), note, fill="#555", font=_font(17))
        y += 24
    return figure


# ---------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("strip-exif", help="re-encode a photo without any metadata")
    s.add_argument("--photo", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("ingestion", help="run ingestion on one photo and draw every stage")
    i.add_argument("--photo", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--device", default="auto")
    i.add_argument("--config", type=Path, default=ROOT / "flockform" / "config.yaml")
    i.add_argument("--title")
    i.add_argument("--work-dir", type=Path, help="keep the raw debug artifacts here")
    y = sub.add_parser("synthesis", help="synthesize one pin from the static data and draw every stage")
    y.add_argument("--lat", type=float, required=True)
    y.add_argument("--lon", type=float, required=True)
    y.add_argument("--count", type=int, default=20)
    y.add_argument("--data", type=Path, default=ROOT / "web" / "public" / "data")
    y.add_argument("--out", type=Path, required=True)
    y.add_argument("--title")
    args = parser.parse_args(argv)

    if args.command == "strip-exif":
        strip_exif(args.photo, args.out)
        return
    with tempfile.TemporaryDirectory(prefix="flockform-figure-") as directory:
        work = getattr(args, "work_dir", None) or Path(directory)
        if args.command == "ingestion":
            root = run_ingestion(args.photo.resolve(), work, args.config.resolve(), args.device)
            figure = ingestion_figure(root, args.photo.stem, args.title)
        else:
            out_dir, info = run_synthesis(args.lat, args.lon, args.count, args.data, work / "synthesis")
            figure = synthesis_figure(out_dir, args.title, info["summary"], info["graphs"],
                                      info["report"]["selected_motif_sources"])
        save_figure(figure, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
