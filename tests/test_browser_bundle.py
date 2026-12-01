"""The Pyodide code bundle and the native render of a recipe snapshot."""
import base64
import zipfile
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from flockform.config import AverageTagWeightedGraphConfig
from flockform.synthesis.browser import render_png
from flockform.synthesis.recipe import snapshot_from_sources
from flockform.web.bundle import SYNTHESIS_MODULES, SYNTHESIS_PACKAGES, build_code_bundle


def test_code_bundle_is_deterministic_and_complete():
    data, digest = build_code_bundle()
    assert (data, digest) == build_code_bundle()
    names = set(zipfile.ZipFile(BytesIO(data)).namelist())
    assert "flockform/__init__.py" in names
    expected = {"flockform/__init__.py"}
    expected |= {f"flockform/{package}/__init__.py" for package in SYNTHESIS_PACKAGES}
    expected |= {"flockform/" + module.replace(".", "/") + ".py" for module in SYNTHESIS_MODULES}
    assert names == expected
    assert not any(part in name for name in names for part in ("storage", "ingestion", "config", "web"))


def test_site_build_updates_bundle_without_changing_other_data(tmp_path):
    import json
    import runpy

    script = Path(__file__).resolve().parents[1] / "web" / "scripts" / "build-code-bundle.py"
    (tmp_path / "config.json").write_text(json.dumps({"code_url": "code-old.zip", "sample_count": 50}))
    (tmp_path / "code-old.zip").write_bytes(b"old")
    (tmp_path / "index.json").write_text("data")
    runpy.run_path(str(script))["update_bundle"](tmp_path)
    data, digest = build_code_bundle()
    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {"code_url": f"code-{digest}.zip", "sample_count": 50}
    assert (tmp_path / config["code_url"]).read_bytes() == data
    assert not (tmp_path / "code-old.zip").exists()
    assert (tmp_path / "index.json").read_text() == "data"


def test_browser_render_png_produces_512_png():
    image = np.zeros((512, 512), dtype=np.uint8)
    cv2.line(image, (60, 100), (420, 400), 255, 8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    b64 = base64.b64encode(encoded.tobytes()).decode()
    sources = [{"normalized": b64, "skeleton": b64, "color_rgb": [10, 20, 30]} for _ in range(3)]
    settings = asdict(AverageTagWeightedGraphConfig(sample_count=3))
    payload = snapshot_from_sources(settings, [1.0, 1.0, 1.0], sources)
    stages = []
    png = render_png(payload, lambda stage, fraction=0.0: stages.append(stage))
    assert Image.open(BytesIO(png)).size == (512, 512)
    assert "graphs" in stages
    previews = []
    assert render_png(payload, preview=lambda stage, frame: previews.append((stage, frame))) == png
    assert [stage for stage, _ in previews] == ["assembly", "relaxed"]
    assert all(Image.open(BytesIO(frame)).size == (256, 256) for _, frame in previews)


def test_code_bundle_runs_standalone_without_database_gpu_or_config_code(tmp_path):
    """Unpack the zip like Pyodide does and import/render with every non-bundle module blocked."""
    import subprocess
    import sys
    data, _ = build_code_bundle()
    zipfile.ZipFile(BytesIO(data)).extractall(tmp_path / "bundle")
    code = r'''
import importlib.abc, sys, base64
sys.path.insert(0, sys.argv[1])
BLOCKED = ("torch", "psycopg", "yaml", "dotenv", "transformers", "tqdm")
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise AssertionError("not available in the browser: " + fullname)
        if root == "flockform" and fullname.split(".")[1:2] not in ([], ["synthesis"], ["masks"]):
            raise AssertionError("not part of the bundle: " + fullname)
sys.meta_path.insert(0, Block())
import cv2, numpy as np
from flockform.synthesis.recipe import snapshot_from_sources
from flockform.synthesis.browser import render_png
image = np.zeros((512, 512), np.uint8)
cv2.line(image, (60, 100), (420, 400), 255, 8)
b64 = base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()
sources = [{"normalized": b64, "skeleton": b64, "color_rgb": None} for _ in range(3)]
settings = dict(distance_scale_km=1.0, distance_weight_floor=.15, seam_gap_px=24, min_detached_length_px=90.,
                max_components=8, detached_clearance_px=6, stroke_width="auto")
assert render_png(snapshot_from_sources(settings, [1., 1., 1.], sources)).startswith(b"\x89PNG")
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "bundle")], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
