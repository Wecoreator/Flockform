"""The README step-image script: synthesis on demo data, ingestion steps from fake artifacts, EXIF removal."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pipeline_figures", ROOT / "scripts" / "pipeline_figures.py")
figures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(figures)


def test_synthesis_writes_one_image_per_step(tmp_path):
    figures.main(["synthesis", "--lat", "52.52", "--lon", "13.405", "--count", "6",
                  "--data", str(ROOT / "web" / "demo-data"), "--out-dir", str(tmp_path)])
    names = sorted(p.stem for p in tmp_path.glob("*.png"))
    assert len(names) == 11 and names[0] == "01-snap" and names[-1] == "11-render"
    for path in tmp_path.glob("*.png"):
        with Image.open(path) as image:
            assert image.width <= 1600 and image.height > 100


def _fake_ingestion(root: Path, stem: str) -> None:
    root.mkdir(parents=True)
    rgb = np.full((200, 150, 3), 128, np.uint8)
    canvas = np.zeros((512, 512), np.uint8)
    canvas[230:280, 100:420] = 255  # a bar: thick enough for a graph with an edge
    skeleton = np.zeros((512, 512), np.uint8)
    skeleton[255, 110:410] = 255
    for name in ("00_input", "01_preprocessed"):
        Image.fromarray(rgb).save(root / f"{stem}__{name}.png")
    crops = root / "03_crops"
    crops.mkdir()
    for name in ("input", "prob", "overlay"):
        Image.fromarray(rgb[:40, :60]).save(crops / f"{stem}__03_crop_000_{name}.png")
    tag_root = root / "05_tags" / "tag_000"
    tag_root.mkdir(parents=True)
    small = np.zeros((40, 60), np.uint8)
    small[10:30, 5:55] = 255
    for name in ("source_mask", "clean_mask"):
        Image.fromarray(small).save(tag_root / f"{stem}__05_tag_{name}.png")
    Image.fromarray(canvas).save(tag_root / f"{stem}__05_tag_normalized_mask.png")
    Image.fromarray(skeleton).save(tag_root / f"{stem}__05_tag_normalized_skeleton.png")
    (root / f"{stem}__05_tags_summary.json").write_text(json.dumps({"tags": [
        {"index": 0, "rejected": False, "box_xyxy": [10, 20, 70, 60], "dominant_color_rgb": [30, 90, 200],
         "average_stroke_width_px": 7.5, "cleanup": {}, "normalization": {"applied_rotation_degrees": 3.0}},
        {"index": 1, "rejected": True, "box_xyxy": [80, 90, 140, 150], "reject_reasons": ["dense_blob"]}]}))
    (root / f"{stem}__03_segmentation_meta.json").write_text(json.dumps({"debug": {
        "clip_gate": {"decisions": [{"index": 0, "keep": True, "margin": .04},
                                    {"index": 1, "keep": False, "margin": .01}]},
        "crop_debug": [{"index": 0, "selected_pass": "fast", "selected_threshold": .5}]}}))
    boxes = [[10, 20, 70, 60], [80, 90, 140, 150], [0, 0, 150, 200]]
    (root / "proposal_record.json").write_text(json.dumps({
        "raw": {"boxes": boxes + [[5, 5, 6, 90]], "scores": [.5, .4, .3, .2]}, "geometry_keep": [1, 1, 1, 0],
        "clip1": {"keep": [1, 1, 0], "pos_prob": [.8, .6, .2], "best_neg_prob": [.1, .2, .7]},
        "boxid": {"boxes": boxes[:2], "scores": [.5, .4], "keep_nms": [0, 1], "keep_edge": [1, 1],
                  "keep_cont": [0, 1], "sel_idx": [0, 1], "selected": boxes[:2]},
        "sha256": "ab" * 32, "processing_version": "cd" * 32, "clip1_pad": .08, "clip1_threshold": .35,
        "clip1_margin": .05, "crop_pad": .1, "gate_margin": .02, "gate_similarity": .2}))


def test_ingestion_writes_twelve_steps_from_artifacts(tmp_path):
    _fake_ingestion(tmp_path / "work" / "example-wall", "example-wall")
    sample = figures.IngestionSample(tmp_path / "work" / "example-wall", "Wall")
    written = figures.ingestion_figures([sample, sample], tmp_path / "out")
    assert [p.stem[:2] for p in written] == [f"{n:02d}" for n in range(1, 13)]
    for path in written:
        with Image.open(path) as image:
            assert image.width <= 1600 and image.height > figures.TILE_H


def test_strip_exif_removes_metadata_and_applies_orientation(tmp_path):
    source = tmp_path / "in.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    exif[0x010F] = "PhoneMaker"
    Image.new("RGB", (40, 20), "red").save(source, exif=exif.tobytes())
    out = tmp_path / "out.jpg"
    figures.strip_exif(source, out)
    with Image.open(out) as image:
        assert image.size == (20, 40)
        assert not image.getexif()
        assert "exif" not in image.info
