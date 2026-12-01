"""Package boundaries (synthesis never loads ingestion/GPU code) and the synthesis CLI contracts."""

import json
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from flockform.config import load_pipeline_config
from flockform.ingestion.artifacts import RunArtifactWriter
from flockform.ingestion.service import IngestionService
from flockform.synthesis import cli as synthesis_worker
from flockform.synthesis.service import SynthesisService

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_pipeline_config(ROOT / "flockform/config.yaml")[0]


def ingestion_service(tmp_path, **kwargs):
    cfg = replace(config(), debug=True)
    return IngestionService(cfg, tmp_path, Mock(), store_override=Mock(), **kwargs)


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
        if fullname == 'flockform.ingestion' or fullname.startswith('flockform.ingestion.'):
            raise AssertionError('Ingestion imported: ' + fullname)
sys.meta_path.insert(0, BlockModels())
from flockform import SynthesisService
from flockform.synthesis import cli as synthesis_worker
from flockform.synthesis.weighted_graph import synthesize_weighted_graph
from flockform.synthesis.graph_inputs import graph_from_mask
from flockform.storage.database import ExtractionStore, NearbyMask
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
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_ingestion_package_exports_are_resolvable():
    code = r'''
import flockform.ingestion as ingestion
assert set(ingestion.__all__) == {"ReferencePipeline", "IngestionService", "DeferredStore",
                                  "resolve_device", "config_path", "load_pipeline_config", "PipelineConfig"}
for name in ingestion.__all__:
    assert getattr(ingestion, name) is not None, name
assert ingestion.ReferencePipeline.__module__ == "flockform.ingestion.reference"
assert ingestion.IngestionService.__module__ == "flockform.ingestion.service"
import flockform
assert flockform.ReferencePipeline is ingestion.ReferencePipeline
assert flockform.config_path().is_file()
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_removed_standalone_entry_points_are_gone():
    import importlib.util
    for name in ("flockform.main", "flockform.pipeline", "flockform.ingestion_worker", "flockform.power",
                 "flockform.deployment"):
        assert importlib.util.find_spec(name) is None, name
    scripts = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "flockform-synthesize" in scripts and "flockform-export" in scripts
    assert "flockform-ingest" not in scripts and "flockform-pipeline" not in scripts


def test_ingestion_cache_hit_returns_handoff(tmp_path):
    image = tmp_path / "image.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(image)
    cfg = config()
    store = Mock()
    store.has_extraction.return_value = True
    store.photo_id.return_value = 42
    service = IngestionService(cfg, tmp_path / "run", RunArtifactWriter(cfg, tmp_path / "run"),
                               show_progress=False, store_override=store)
    steps = service.process_image_steps(image)
    assert next(steps) == "lookup"
    with pytest.raises(StopIteration):
        next(steps)
    result = service.last_result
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
    with patch("flockform.synthesis.cli.load_pipeline_config", return_value=(config(), {})):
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


def test_synthesis_stdin_explains_it_does_not_consume_web_jobs(tmp_path, caplog):
    import logging
    service = Mock()
    caplog.set_level(logging.INFO)
    with patch("flockform.synthesis.cli.load_pipeline_config", return_value=(config(), {})):
        with patch.object(SynthesisService, "from_environment", return_value=service):
            with patch("sys.stdin", StringIO("")):
                synthesis_worker.main(["--stdin-jobs"])
    assert "does not consume website jobs" in caplog.text
    assert "visitor's browser" in caplog.text
    service.run_at_location.assert_not_called()
    service.run_for_photos.assert_not_called()


def test_ingestion_progress_is_visible_on_non_tty_and_stays_off_stdout(tmp_path, capsys):
    service = ingestion_service(tmp_path)
    with service._progress(total=2, desc="Ingestion", unit="image") as bar:
        bar.update(2)
    captured = capsys.readouterr()
    assert "Ingestion" in captured.err and "100%" in captured.err and "2/2" in captured.err
    assert captured.out == ""


def test_ingestion_progress_can_be_disabled(tmp_path, capsys):
    service = ingestion_service(tmp_path, show_progress=False)
    with service._progress(total=1, desc="Ingestion") as bar:
        bar.update()
    assert capsys.readouterr().err == ""


def test_ingestion_model_setup_progress_has_four_real_stages(tmp_path):
    pytest.importorskip("torch")
    service = ingestion_service(tmp_path)
    context = Mock()
    bar = Mock()
    context.__enter__ = Mock(return_value=bar)
    context.__exit__ = Mock(return_value=False)
    names = ("PreprocessingStage", "BoundingBoxStage", "BiRefNetCropStage", "PostprocessingCleanupStage",
             "NormalizationStage", "SkeletonizationStage")
    with ExitStack() as stack:
        stack.enter_context(patch.object(service, "_progress", return_value=context))
        for name in names:
            stack.enter_context(patch(f"flockform.ingestion.service.{name}"))
        service._initialize_stages()
    assert bar.update.call_count == 4
    assert "Detector + CLIP" in str(bar.set_postfix_str.call_args_list)
    assert "BiRefNet" in str(bar.set_postfix_str.call_args_list)


def test_ingestion_image_progress_includes_saving_results(tmp_path):
    from types import SimpleNamespace
    image = tmp_path / "photo.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(image)
    service = ingestion_service(tmp_path, show_progress=False)
    service.preprocessing_stage = Mock()
    service.preprocessing_stage.run.return_value = SimpleNamespace(
        image_rgb=np.zeros((8, 8, 3), np.uint8), applied_steps=[], features={})
    service.proposal_stage = Mock()
    service.proposal_stage.run.return_value = SimpleNamespace(
        backend="test", boxes_xyxy=np.empty((0, 4)), scores=np.empty(0), labels=[])
    service.segmentation_stage = Mock()
    def run_steps(*args, **kwargs):
        return SimpleNamespace(crops=[], debug={})
        yield  # pragma: no cover
    service.segmentation_stage.run_steps.side_effect = run_steps
    bar = Mock()
    steps = service._run_one_steps(image, tmp_path / "output", progress=bar,
                                   original=image.read_bytes(), digest="0" * 64)
    while True:
        try:
            next(steps)
        except StopIteration:
            break
    assert bar.update.call_count == 5
    phases = [call.args[0] for call in bar.set_postfix_str.call_args_list]
    assert phases == ["Preprocessing", "Detecting", "Segmenting", "Processing tags", "Saving results", "Saved"]
