"""The pure-compute Python modules that the browser runs inside Pyodide."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

# Everything browser_synthesis imports. Keep this free of database, config, web and GPU code.
SYNTHESIS_MODULES = (
    "browser_synthesis", "average_tag_weighted_graph", "average_tag_graph", "weighted_graph_core",
    "weighted_graph_inputs", "average_tag_force_deform", "skeleton", "tag_metrics",
    "progress", "tag_mask_filter", "io_utils", "selection", "browser_recipe",
)


def build_code_bundle(src_dir: Path | None = None) -> tuple[bytes, str]:
    """Return (zip bytes, short digest). The zip unpacks to a stub `flockform` package."""
    src_dir = src_dir or Path(__file__).resolve().parents[1]
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        entries = [("flockform/__init__.py", b'"""Browser synthesis bundle."""\n')]
        entries += [(f"flockform/{name}.py", (src_dir / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
                    for name in SYNTHESIS_MODULES]
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))  # stable bytes -> stable digest
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    data = out.getvalue()
    return data, sha256(data).hexdigest()[:16]
