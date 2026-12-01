"""The Pyodide code bundle and the native render of a recipe snapshot."""
import base64
import zipfile
from dataclasses import asdict
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from flockform.browser_recipe import snapshot_from_sources
from flockform.browser_synthesis import render_png
from flockform.config import AverageTagWeightedGraphConfig
from flockform.web.bundle import SYNTHESIS_MODULES, build_code_bundle


def test_code_bundle_is_deterministic_and_complete():
    data, digest = build_code_bundle()
    assert (data, digest) == build_code_bundle()
    names = set(zipfile.ZipFile(BytesIO(data)).namelist())
    assert "flockform/__init__.py" in names
    assert {f"flockform/{m}.py" for m in SYNTHESIS_MODULES} <= names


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
