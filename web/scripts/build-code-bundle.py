"""Build the browser code bundle into a site output directory without re-exporting data."""
import json
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
build_code_bundle = runpy.run_path(str(root / "flockform" / "web" / "bundle.py"))["build_code_bundle"]


def update_bundle(directory: Path) -> None:
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data, digest = build_code_bundle()
    name = f"code-{digest}.zip"
    (directory / name).write_bytes(data)
    config["code_url"] = name
    config_path.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
    for old in directory.glob("code-*.zip"):
        if old.name != name:
            old.unlink()


if __name__ == "__main__":
    update_bundle(Path(sys.argv[1]))
