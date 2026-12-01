"""Independent worker boundaries and their JSON handoff contracts."""

import json
import subprocess
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from flockform import ingestion_worker, synthesis_worker
from flockform.artifacts import RunArtifactWriter
from flockform.config import load_pipeline_config
from flockform.ingestion import IngestionService
from flockform.synthesis import SynthesisService

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_pipeline_config(ROOT / "flockform/config.yaml")[0]


def test_synthesis_import_and_render_without_model_dependencies(tmp_path):
    # Use a fresh interpreter: test collection may already have imported torch.
    code = r'''
import importlib.abc
import sys
from pathlib import Path
class BlockModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'transformers', 'huggingface_hub', 'timm', 'kornia', 'einops'}:
            raise AssertionError('GPU dependency imported: ' + fullname)
        if fullname in {'flockform.ingestion', 'flockform.pipeline', 'flockform.bounding_boxes', 'flockform.segmentation'}:
            raise AssertionError('Ingestion imported: ' + fullname)
sys.meta_path.insert(0, BlockModels())
from flockform import SynthesisService
from flockform import synthesis_worker
from flockform.main import parse_args
from flockform.average_tag_weighted_graph import synthesize_weighted_graph
from flockform.weighted_graph_inputs import graph_from_mask
from flockform.config import load_pipeline_config
import numpy as np
import cv2
import copy
cfg, _ = load_pipeline_config(Path('flockform/config.yaml'))
mask = np.zeros((512, 512), dtype=np.uint8)
cv2.line(mask, (60, 100), (420, 400), 255, 8)
graph = graph_from_mask(mask, 0, 'test')
assert graph is not None
graphs = [copy.deepcopy(graph) for _ in range(3)]
for i, graph in enumerate(graphs):
    graph['graph_id'] = i
report = synthesize_weighted_graph(graphs, np.ones(3) / 3, Path(sys.argv[1]), debug=False)
assert Path(report['outputs']['final_rendered_average_tag']).is_file()
assert synthesis_worker.parse_args(['--photo-ids', '1', '2', '3']).photo_ids == [1, 2, 3]
assert parse_args(['--latitude', '52', '--longitude', '13']).latitude == 52
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_ingestion_batch_does_not_synthesize(tmp_path):
    cfg = replace(config(), debug=True)
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        service = IngestionService(cfg, tmp_path, RunArtifactWriter(cfg, tmp_path))
    def process(path):
        service.photo_ids.append(42)
    with patch("flockform.ingestion.iter_images", return_value=[tmp_path / "photo.jpg"]):
        with patch.object(service, "process_image", side_effect=process):
            with patch("flockform.synthesis.SynthesisService.run_for_photos") as synth:
                assert service.run() == [42]
    synth.assert_not_called()
    assert not hasattr(service, "run_at_location")


def test_ingestion_cache_hit_returns_handoff(tmp_path):
    image = tmp_path / "image.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(image)
    cfg = config()
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore") as store:
            store.return_value.has_extraction.return_value = True
            store.return_value.photo_id.return_value = 42
            service = IngestionService(cfg, tmp_path / "run", RunArtifactWriter(cfg, tmp_path / "run"))
            result = service.ingest_image(image)
    assert result["photo_id"] == 42 and result["cache_hit"] is True
    assert len(result["content_sha256"]) == 64
    assert result["processing_version"] == service.processing_version
    assert result["output_dir"] is None
    assert service.proposal_stage is None


@pytest.mark.parametrize("argv", [[], ["--latitude", "52"],
                                  ["--stdin-jobs", "--photo-ids", "1"],
                                  ["--latitude", "52", "--longitude", "13", "--photo-ids", "1"]])
def test_synthesis_cli_rejects_ambiguous_requests(argv):
    with pytest.raises(SystemExit):
        synthesis_worker.parse_args(argv)


@pytest.mark.parametrize("payload", [[], {}, {"latitude": 52}, {"photo_ids": []},
                                     {"photo_ids": [True]}, {"photo_ids": [-1]},
                                     {"photo_ids": [1], "latitude": 52, "longitude": 13}])
def test_synthesis_rejects_invalid_jobs(payload, tmp_path):
    service = SynthesisService(config(), tmp_path, Mock())
    with pytest.raises(ValueError):
        synthesis_worker.run_request(service, payload)
    assert service.store.mock_calls == []


def test_synthesis_stdin_isolates_outputs_and_recovers_after_error(tmp_path, capsys):
    service = SynthesisService(config(), tmp_path, Mock())
    jobs = StringIO('not json\n{"photo_ids": [1, 2, 3]}\n{"latitude": 52, "longitude": 13}\n')
    report = {"outputs": {"final_rendered_average_tag": "final.png"}}
    paths = []
    def render(*args):
        paths.append(service.run_root)
        return report
    with patch("flockform.synthesis_worker.load_pipeline_config", return_value=(config(), {})):
        with patch.object(SynthesisService, "from_environment", return_value=service):
            with patch.object(service, "run_for_photos", side_effect=render) as photos:
                with patch.object(service, "run_at_location", side_effect=render) as location:
                    with patch("sys.stdin", jobs):
                        synthesis_worker.main(["--stdin-jobs"])
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["status"] for r in results] == ["error", "ok", "ok"]
    assert len({r["job_id"] for r in results}) == 3
    assert paths[0] != paths[1]
    photos.assert_called_once_with([1, 2, 3])
    location.assert_called_once_with(52., 13.)
    service.store.conn.close.assert_called_once()


def test_ingestion_stdin_reuses_service_and_continues_after_error(tmp_path, capsys):
    service = Mock()
    service.ingest_image.side_effect = [RuntimeError("bad upload"), {"photo_id": 42, "output_dir": None}]
    with patch("flockform.ingestion_worker.load_pipeline_config", return_value=(config(), {})):
        with patch("flockform.ingestion_worker.IngestionService", return_value=service) as factory:
            with patch("sys.stdin", StringIO("bad.png\ngood.png\n")):
                ingestion_worker.main(["--stdin-images"])
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["status"] for r in results] == ["error", "ok"]
    assert results[1]["photo_id"] == 42
    factory.assert_called_once()
    assert service.ingest_image.call_count == 2
    service.run.assert_not_called()
    service.store.conn.close.assert_called_once()


def test_ingestion_stdin_without_input_does_not_scan_or_load_models(tmp_path):
    service = Mock()
    with patch("flockform.ingestion_worker.load_pipeline_config", return_value=(config(), {})):
        with patch("flockform.ingestion_worker.IngestionService", return_value=service):
            with patch("sys.stdin", StringIO("")):
                ingestion_worker.main(["--stdin-images"])
    service.run.assert_not_called()
    service.ingest_image.assert_not_called()
    service._initialize_stages.assert_not_called()
    service.store.conn.close.assert_called_once()


def test_synthesis_stdin_explains_it_does_not_consume_web_jobs(tmp_path, caplog):
    import logging
    service = Mock()
    caplog.set_level(logging.INFO)
    with patch("flockform.synthesis_worker.load_pipeline_config", return_value=(config(), {})):
        with patch.object(SynthesisService, "from_environment", return_value=service):
            with patch("sys.stdin", StringIO("")):
                synthesis_worker.main(["--stdin-jobs"])
    assert "does not consume website jobs" in caplog.text
    assert "visitor's browser" in caplog.text
    service.run_at_location.assert_not_called()
    service.run_for_photos.assert_not_called()


def test_ingestion_progress_is_visible_on_non_tty_and_stays_off_stdout(tmp_path, capsys):
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        service = IngestionService(replace(config(), debug=True), tmp_path, Mock())
    with service._progress(total=2, desc="Ingestion", unit="image") as bar:
        bar.update(2)
    captured = capsys.readouterr()
    assert "Ingestion" in captured.err and "100%" in captured.err and "2/2" in captured.err
    assert captured.out == ""


def test_ingestion_progress_can_be_disabled(tmp_path, capsys):
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        service = IngestionService(replace(config(), debug=True), tmp_path, Mock(), show_progress=False)
    with service._progress(total=1, desc="Ingestion") as bar:
        bar.update()
    assert capsys.readouterr().err == ""


def test_ingestion_model_setup_progress_has_four_real_stages(tmp_path):
    pytest.importorskip("torch")
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        service = IngestionService(replace(config(), debug=True), tmp_path, Mock())
    context = Mock()
    bar = Mock()
    context.__enter__ = Mock(return_value=bar)
    context.__exit__ = Mock(return_value=False)
    names = ("PreprocessingStage", "BoundingBoxStage", "BiRefNetCropStage", "PostprocessingCleanupStage",
             "NormalizationStage", "SkeletonizationStage")
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(patch.object(service, "_progress", return_value=context))
        for name in names:
            stack.enter_context(patch(f"flockform.ingestion.{name}"))
        service._initialize_stages()
    assert bar.update.call_count == 4
    assert "Detector + CLIP" in str(bar.set_postfix_str.call_args_list)
    assert "BiRefNet" in str(bar.set_postfix_str.call_args_list)


def test_ingestion_cli_no_progress_sets_service_mode(tmp_path):
    service = Mock()
    with patch("flockform.ingestion_worker.load_pipeline_config", return_value=(config(), {})):
        with patch("flockform.ingestion_worker.IngestionService", return_value=service):
            with patch("sys.stdin", StringIO("")):
                ingestion_worker.main(["--stdin-images", "--no-progress"])
    assert service.show_progress is False


def test_ingestion_image_progress_includes_saving_results(tmp_path):
    from types import SimpleNamespace
    image = tmp_path / "photo.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(image)
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        service = IngestionService(replace(config(), debug=True), tmp_path, Mock(), show_progress=False)
    service.preprocessing_stage = Mock()
    service.preprocessing_stage.run.return_value = SimpleNamespace(
        image_rgb=np.zeros((8, 8, 3), np.uint8), applied_steps=[], features={})
    service.proposal_stage = Mock()
    service.proposal_stage.run.return_value = SimpleNamespace(boxes_xyxy=np.empty((0, 4)))
    service.segmentation_stage = Mock()
    service.segmentation_stage.run.return_value = SimpleNamespace(crops=[])
    bar = Mock()
    service._run_one(image, tmp_path / "output", progress=bar)
    assert bar.update.call_count == 5
    phases = [call.args[0] for call in bar.set_postfix_str.call_args_list]
    assert phases == ["Preprocessing", "Detecting", "Segmenting", "Processing tags", "Saving results", "Saved"]
