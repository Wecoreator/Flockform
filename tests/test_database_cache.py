from hashlib import sha256
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import psycopg
import pytest

from flockform.artifacts import RunArtifactWriter
from flockform.config import load_pipeline_config
from flockform.database import ExtractionStore, StoredMask, processing_version
from flockform.pipeline import GraffitiPipelineV2


def test_cache_hit_restores_masks_without_initializing_models():
    cfg, _ = load_pipeline_config(Path(__file__).resolve().parents[1] / "flockform/config.yaml")
    cfg = replace(cfg, debug=True)
    mask = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    stored = StoredMask.from_arrays(2, [0, 0, 2, 2], mask, mask, mask, {
        "average_stroke_width_px": 3.5,
        "dominant_color_rgb": [12, 34, 56],
        "dominant_color_hex": "#0C2238",
    })
    with TemporaryDirectory() as directory:
        root = Path(directory)
        image = root / "photo.png"
        Image.fromarray(np.full((2, 2, 3), 127, dtype=np.uint8)).save(image)
        original = image.read_bytes()
        with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/cache"}):
            with patch("flockform.database.ExtractionStore") as store_class:
                store = store_class.return_value
                store.load.return_value = ({"tag_count": 1, "tags": [{"index": 2}]}, [stored])
                writer = RunArtifactWriter(cfg, root / "run")
                pipeline = GraffitiPipelineV2(cfg, root / "run", writer)
                assert pipeline.preprocessing_stage is None
                output = pipeline.process_image(image, image_id="upload_1")
                store.load.assert_called_once_with(sha256(original).hexdigest(), processing_version(cfg), original)
                assert pipeline.preprocessing_stage is None
                result = output / "05_tags/tag_002/photo__05_tag_normalized_mask.png"
                assert np.array_equal(cv2.imread(str(result), cv2.IMREAD_GRAYSCALE), mask)
                assert (output / "photo__05_tags_summary.json").exists()
                assert (output / "photo__00_input.png").exists()


def test_unreachable_database_fails_fast_with_actionable_error():
    with patch("flockform.database.psycopg.connect", side_effect=psycopg.OperationalError("unreachable")) as connect:
        with pytest.raises(ConnectionError, match="DATABASE_URL host, port and credentials"):
            ExtractionStore("postgresql://localhost:5433/graffiti_results")
        assert connect.call_count == 2
        assert all(call.kwargs["connect_timeout"] == 5 for call in connect.call_args_list)
