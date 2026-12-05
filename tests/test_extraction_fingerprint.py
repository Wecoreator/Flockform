import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "extraction_fingerprint", Path(__file__).parents[1] / "scripts" / "extraction_fingerprint.py"
)
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def test_compare_detects_differences():
    a = {"images": {"x.jpg": {"masks": {"0": {"cleaned": "aa"}}, "scores": [0.5]}}}
    assert fp.compare(a, json.loads(json.dumps(a))) == []
    b = {"images": {"x.jpg": {"masks": {"0": {"cleaned": "bb"}}, "scores": [0.5]}, "y.jpg": {}}}
    diffs = fp.compare(a, b)
    assert any("/x.jpg/masks/0/cleaned" in d for d in diffs)
    assert any("y.jpg: only in B" in d for d in diffs)


def test_compare_cli_exit_codes(tmp_path):
    same = tmp_path / "a.json"
    same.write_text(json.dumps({"images": {"x": {"v": 1}}}))
    other = tmp_path / "b.json"
    other.write_text(json.dumps({"images": {"x": {"v": 2}}}))
    assert fp.main(["--compare", str(same), str(same)]) == 0
    assert fp.main(["--compare", str(same), str(other)]) == 1
