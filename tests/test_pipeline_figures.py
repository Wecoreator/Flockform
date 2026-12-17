"""The README figure script: synthesis on demo data, ingestion layout from fake artifacts, EXIF removal."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pipeline_figures", ROOT / "scripts" / "pipeline_figures.py")
figures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(figures)


def test_synthesis_figure_from_demo_data(tmp_path):
    out = tmp_path / "synthesis.png"
    figures.main(["synthesis", "--lat", "52.52", "--lon", "13.405", "--count", "6",
                  "--data", str(ROOT / "web" / "demo-data"), "--out", str(out)])
    with Image.open(out) as image:
        assert image.width == 1600 and image.height > 600


def _fake_ingestion(root: Path, stem: str) -> None:
    rgb = np.full((40, 30, 3), 128, np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    mask[20:40, 10:50] = 255
    for name in ("00_input", "01_preprocessed", "02_proposals", "03_merged_overlay"):
        Image.fromarray(rgb).save(root / f"{stem}__{name}.png")
    (root / f"{stem}__02_proposals.json").write_text(json.dumps({"count": 2}))
    tag_root = root / "05_tags" / "tag_000"
    tag_root.mkdir(parents=True)
    for name in ("raw_overlay", "clean_mask", "normalized_mask", "normalized_skeleton"):
        Image.fromarray(mask).save(tag_root / f"{stem}__05_tag_{name}.png")
    (root / f"{stem}__05_tags_summary.json").write_text(json.dumps({"tags": [
        {"index": 0, "rejected": False, "dominant_color_rgb": [30, 90, 200], "average_stroke_width_px": 7.5},
        {"index": 1, "rejected": True, "reject_reasons": ["dense_blob"]}]}))


def test_ingestion_figure_has_one_row_per_kept_tag(tmp_path):
    _fake_ingestion(tmp_path, "photo")
    figure = figures.ingestion_figure(tmp_path, "photo", title="Example")
    one_row = figures.compose_rows([[("x", np.zeros((10, 10), np.uint8))]])
    assert figure.height > 2 * (300 + figures.LABEL_H)  # header row, one tag row, title and note
    assert figure.height < 3 * one_row.height + 100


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
