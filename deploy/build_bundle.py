"""Build an allowlisted, secret-free zip of this repository for deployment to a worker host.

    python deploy/build_bundle.py [--output dist/crawler-bundle.zip]

Only the listed source and configuration files are included, so ``.env`` files, tokens, model
weights, virtual environments, images and results can never end up in the archive. The archive
gets a ``manifest.json`` with the SHA-256 of every file; deploy/host_setup.py verifies it before
extracting a release.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = "dist/crawler-bundle.zip"

# Single files that are always included.
ALLOWED_FILES = ("pyproject.toml", "README.md", "LICENSE", "deploy/constraints.txt", "docs/CRAWLER_DEPLOYMENT.md")
# (directory, suffixes or None for all files, recurse)
ALLOWED_TREES = (
    ("flockform", (".py", ".yaml"), True),
    ("areas", None, True),
    ("deploy", (".py",), False),
)
EXCLUDED = "All .env files, tokens, model weights, virtual environments, source photos and prior results"


def _is_clean(path: Path, relative: Path) -> bool:
    """True for regular files that are neither bytecode caches nor .env files."""
    return path.is_file() and "__pycache__" not in relative.parts and not path.name.startswith(".env")


def collect_files(root: Path = ROOT) -> list[tuple[Path, str]]:
    """(path on disk, archive name) pairs for every allowlisted file that exists."""
    files = {name: root / name for name in ALLOWED_FILES if (root / name).is_file()}
    for directory, suffixes, recurse in ALLOWED_TREES:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*") if recurse else base.glob("*")):
            relative = path.relative_to(root)
            if _is_clean(path, relative) and (suffixes is None or path.suffix in suffixes):
                files[relative.as_posix()] = path
    return [(path, name) for name, path in sorted(files.items())]


def package(output: str | Path = DEFAULT_OUTPUT, root: Path = ROOT) -> Path:
    """Write the zip (files plus manifest.json) and return its path."""
    files = collect_files(root)
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for path, name in files}
    # Informational fingerprint (file names + hashes) that labels a release; it enforces nothing.
    release = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = {"release": release, "files": hashes, "excluded": EXCLUDED}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(f"Created {output} ({output.stat().st_size:,} bytes), {len(files)} files; release {release[:12]}")
    return output


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"zip path (default: {DEFAULT_OUTPUT})")
    package(parser.parse_args().output)


if __name__ == "__main__":
    main()
