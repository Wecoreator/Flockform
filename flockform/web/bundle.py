"""The pure-compute Python modules that the browser runs inside Pyodide."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

# Everything synthesis.browser and synthesis.recipe import. Keep this free of database, config,
# web, storage, ingestion and GPU code. Dotted paths relative to the `flockform` package; each
# package's __init__ ships too, the top-level flockform/__init__.py is a stub.
SYNTHESIS_MODULES = (
    "synthesis.browser", "synthesis.recipe", "synthesis.selection", "synthesis.weighted_graph",
    "synthesis.graph_core", "synthesis.graph_render", "synthesis.graph_inputs", "synthesis.piece_render",
    "masks.skeleton", "masks.metrics",
)
SYNTHESIS_PACKAGES = ("synthesis", "masks")


def _path(module: str) -> str:
    return module.replace(".", "/") + ".py"


def build_code_bundle(src_dir: Path | None = None) -> tuple[bytes, str]:
    """Return (zip bytes, short digest). The zip unpacks to a stub `flockform` package."""
    src_dir = src_dir or Path(__file__).resolve().parents[1]
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        entries = [("flockform/__init__.py", b'"""Browser synthesis bundle."""\n')]
        entries += [(f"flockform/{package}/__init__.py",
                     (src_dir / package / "__init__.py").read_bytes().replace(b"\r\n", b"\n"))
                    for package in SYNTHESIS_PACKAGES]
        entries += [(f"flockform/{_path(module)}", (src_dir / _path(module)).read_bytes().replace(b"\r\n", b"\n"))
                    for module in SYNTHESIS_MODULES]
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))  # stable bytes -> stable digest
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    data = out.getvalue()
    return data, sha256(data).hexdigest()[:16]
