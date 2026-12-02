"""Hard-negative CLIP gate rule and its replay on stored crops (flockform-crawl regate)."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from flockform import config_path
from flockform.config import (NEGATIVE_TEXTS, POSITIVE_TEXTS, RECOMMENDED_HARD_NEGATIVE_TEXTS, GateConfig,
                              load_pipeline_config)
from flockform.crawler.regate import apply_rejections, hard_negative_rejections

FIXTURE = Path(__file__).parent / "fixtures" / "hard_negative_features.json"
HARD = ("a photo of a person", "a photo of a white bicycle pictogram on asphalt")


def config(**changes):
    return replace(GateConfig(enabled=True, additional_negative_texts=("extra",), hard_negative_texts=HARD), **changes)


def row(positive, negative, hard):
    """A score row in gate_texts() order."""
    negatives = len(NEGATIVE_TEXTS) + 1
    return [positive] * len(POSITIVE_TEXTS) + [negative] * negatives + list(hard)


def test_hard_negative_rejects_only_when_it_beats_the_positive_by_the_margin():
    from flockform.ingestion.stages.clip_gate import decide_scores

    decisions = decide_scores([
        row(.30, .20, [.33, .10]),  # person wins by .03 > .02
        row(.30, .20, [.315, .10]),  # person close but within the margin: a tag with a figure stays
        row(.30, .20, [.10, .325]),  # bike pictogram wins by .025
    ], config())
    assert [d["keep"] for d in decisions] == [False, True, False]
    assert decisions[0]["reason"] == "hard_negative_object"
    assert decisions[0]["hard_negative"] == HARD[0] and decisions[2]["hard_negative"] == HARD[1]
    assert decisions[1]["reason"] == "passed"


def test_hard_negatives_do_not_take_part_in_the_ordinary_negative_margin():
    from flockform.ingestion.stages.clip_gate import decide_scores

    # Hard negative columns above the positive but within the margin must not count as ordinary
    # negatives (those reject when they merely come within minimum_margin of the positive).
    decision, = decide_scores([row(.30, .10, [.31, .31])], config())
    assert decision["keep"] and decision["best_negative"] != HARD[0]


def test_without_hard_negatives_the_gate_is_unchanged():
    from flockform.ingestion.stages.clip_gate import decide_scores, gate_texts

    cfg = config(hard_negative_texts=())
    decision, = decide_scores([row(.30, .20, [])], cfg)
    assert decision["keep"] and "hard_negative" not in decision
    assert gate_texts(cfg) == POSITIVE_TEXTS + NEGATIVE_TEXTS + ("extra",)


def test_default_config_ships_the_tuned_hard_negatives_and_they_change_the_version():
    from flockform.storage.database import processing_version

    cfg, _ = load_pipeline_config(config_path(), environment_overrides=False)
    assert cfg.clip_gate.hard_negative_texts == HARD == RECOMMENDED_HARD_NEGATIVE_TEXTS
    assert cfg.clip_gate.hard_negative_margin == .02
    without = replace(cfg, clip_gate=replace(cfg.clip_gate, hard_negative_texts=()))
    looser = replace(cfg, clip_gate=replace(cfg.clip_gate, hard_negative_margin=.03))
    assert len({processing_version(cfg), processing_version(without), processing_version(looser)}) == 3


def test_invalid_hard_negative_margin_is_rejected():
    with pytest.raises(ValueError, match="hard_negative_margin"):
        GateConfig(hard_negative_margin=-.1)


def test_replay_picks_rows_by_hard_negative_only():
    keys = [(1, 0), (1, 1), (2, 0)]
    scores = [row(.30, .40, [.20, .10]),  # ordinary negative wins: replay ignores it on purpose
              row(.30, .10, [.34, .10]),
              row(.30, .10, [.10, .30])]
    assert hard_negative_rejections(keys, scores, config()) == [
        {"photo_id": 1, "tag_index": 1, "hard_negative": HARD[0], "margin": .04}]


class FakeConn:
    def __init__(self):
        self.calls = []

    def transaction(self):
        from contextlib import nullcontext
        return nullcontext()

    def execute(self, sql, params=()):
        self.calls.append((" ".join(sql.split()), params))
        from types import SimpleNamespace
        return SimpleNamespace(rowcount=len(params[0]) if "graph_usable = false" in sql else 1)


def test_apply_marks_tags_unusable_and_logs_each_change_per_photo():
    conn = FakeConn()
    rejections = [{"photo_id": 7, "tag_index": 0, "hard_negative": HARD[0], "margin": .05},
                  {"photo_id": 7, "tag_index": 2, "hard_negative": HARD[1], "margin": .03},
                  {"photo_id": 9, "tag_index": 1, "hard_negative": HARD[0], "margin": .06}]
    assert apply_rejections(conn, rejections, config()) == 3
    update, *logs = conn.calls
    assert update[1] == ([7, 7, 9], [0, 2, 1])
    assert [params[1] for _, params in logs] == [7, 9]
    logged = json.loads(logs[0][1][0])
    assert [e["tag_index"] for e in logged] == [0, 2] and logged[0]["hard_negative_margin"] == .02
    assert apply_rejections(FakeConn(), [], config()) == 0


def test_cli_regate_is_a_dry_run_unless_apply(monkeypatch, capsys):
    from flockform.crawler import cli, regate

    calls = []
    monkeypatch.setattr(cli.db, "initialize", lambda: None)
    monkeypatch.setattr(regate, "run", lambda **kwargs: calls.append(kwargs) or {"scanned": 3, "rejections": []})
    monkeypatch.setattr("sys.argv", ["flockform-crawl", "regate", "--limit", "5"])
    cli.main()
    assert calls == [{"apply": False, "limit": 5, "device": "auto", "out": None}]
    assert "Dry run" in capsys.readouterr().out


def test_frozen_crop_features_keep_tags_and_reject_pedestrians():
    """Real CLIP text features of the shipped prompts against frozen image features of stored crops."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from flockform.ingestion.stages.clip_gate import decide_scores, gate_texts

    cfg, _ = load_pipeline_config(config_path(), environment_overrides=False)
    data = json.loads(FIXTURE.read_text())
    assert data["clip_revision"] == cfg.proposals.clip_revision
    try:
        kwargs = dict(revision=cfg.proposals.clip_revision, local_files_only=True)
        model = transformers.CLIPModel.from_pretrained(cfg.proposals.clip_model_id, **kwargs).eval()
        processor = transformers.CLIPProcessor.from_pretrained(cfg.proposals.clip_model_id, **kwargs)
    except OSError:
        pytest.skip("CLIP weights are not cached locally")
    with torch.inference_mode():
        out = model.get_text_features(**processor(text=list(gate_texts(cfg.clip_gate)), return_tensors="pt", padding=True))
    text = torch.nn.functional.normalize(getattr(out, "pooler_output", out), dim=-1).numpy()
    features = np.array([case["features"] for case in data["cases"]])
    decisions = decide_scores(features @ text.T, cfg.clip_gate)
    assert [d["keep"] for d in decisions] == [case["keep"] for case in data["cases"]], \
        [(c["tag"], d["reason"]) for c, d in zip(data["cases"], decisions)]
    assert sum(not case["keep"] for case in data["cases"]) >= 5
