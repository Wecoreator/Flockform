import json
import zipfile

from deploy_modules import load_deploy_module

build_bundle = load_deploy_module("build_bundle")


def test_bundle_contains_the_single_repo_but_no_local_credentials_or_state(tmp_path):
    output = tmp_path / "worker.zip"
    build_bundle.package(output)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        for expected in (
            "pyproject.toml",
            "README.md",
            "deploy/constraints.txt",
            "deploy/install.py",
            "deploy/host_setup.py",
            "deploy/build_bundle.py",
            "flockform/config.yaml",
            "flockform/ingestion/reference.py",
            "flockform/storage/schema.py",
            "flockform/crawler/cli.py",
            "flockform/crawler/worker/stages.py",
            "flockform/crawler/discovery/mapping.py",
            "areas/berlin-ring.yaml",
            "areas/example.yaml",
            "areas/schedules/fast.yaml",
        ):
            assert expected in names
        assert not any(n.startswith("graffiti-") for n in names)  # no sibling-project prefix
        assert not any(
            n.split("/")[-1].startswith(".env")
            or "/weights/" in n
            or "/.venv/" in n
            or n.endswith((".jpg", ".png"))
            or "__pycache__" in n
            for n in names
        )
        assert not any(n.startswith(("tests/", "web/", "dist/", "test-results/")) for n in names)
        manifest = json.loads(archive.read("manifest.json"))
        assert "recipe" not in manifest and len(manifest["release"]) == 64
        assert set(manifest["files"]) == set(names) - {"manifest.json"}


def test_default_output_is_dist_bundle():
    assert build_bundle.DEFAULT_OUTPUT == "dist/crawler-bundle.zip"
