"""Byte-level fingerprints of the reference extraction, to prove two commits give identical output.

Run on a GPU host at the old commit and at the new commit, then compare:

    python scripts/extraction_fingerprint.py SAMPLES_DIR -o old.json [--originals ORIG_DIR] [--device cuda]
    python scripts/extraction_fingerprint.py SAMPLES_DIR -o new.json [--originals ORIG_DIR] [--device cuda]
    python scripts/extraction_fingerprint.py --compare old.json new.json     # exit 1 on any difference

SAMPLES_DIR holds the analysis-size JPEGs (what the crawler downloads as the thumbnail). With
--originals, a file of the same name in ORIG_DIR is served as the native-resolution source, so the
native high-resolution crop path is exercised exactly as the crawler worker does. Images without a
matching original use the classic path. Uses the packaged default config unless --config is given.
Needs the model weights (downloaded on first use); no extra dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

SUFFIXES = {".jpg", ".jpeg"}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def fingerprint_result(result: dict) -> dict:
    """Reduce one pipeline result to hashes plus the human-readable boxes/scores."""
    summary = result["summary"]
    proposals = summary.get("proposals", {})
    masks = {}
    for mask in result.get("masks") or []:
        masks[str(mask.index)] = {"normalized": _sha(mask.normalized), "cleaned": _sha(mask.cleaned)}
    crops = {str(c["index"]): {"jpeg_sha256": _sha(c["jpeg"]), "geometry": c["geometry"]} for c in result["crops"]}
    return {
        "version": result.get("version"),
        "boxes_xyxy": proposals.get("boxes_xyxy"),
        "scores": proposals.get("scores"),
        "labels": proposals.get("labels"),
        # CLIP filter and gate scores live in the summary; hash it whole so nothing slips by.
        "clip_filter": {k: v for k, v in summary.items() if "clip" in k.lower() and k != "clip_gate"},
        "clip_gate": summary.get("clip_gate"),
        "summary_sha256": _sha(_canonical(summary).encode()),
        "masks": masks,
        "crops": crops,
    }


def compare(a: dict, b: dict) -> list[str]:
    """Return human-readable differences between two fingerprint documents (empty if identical)."""
    diffs: list[str] = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y), key=str):
                if key not in x:
                    diffs.append(f"{path}/{key}: only in B")
                elif key not in y:
                    diffs.append(f"{path}/{key}: only in A")
                else:
                    walk(x[key], y[key], f"{path}/{key}")
        elif x != y:
            diffs.append(f"{path}: {_canonical(x)[:120]} != {_canonical(y)[:120]}")

    walk(a.get("images", {}), b.get("images", {}), "")
    return diffs


def run(args) -> dict:
    from flockform import config_path
    from flockform.ingestion import ReferencePipeline

    samples = sorted(p for p in Path(args.samples).iterdir() if p.suffix.lower() in SUFFIXES)
    originals = Path(args.originals) if args.originals else None
    config_yaml = Path(args.config or config_path()).read_text(encoding="utf-8")

    def load_original(image_id):
        return (originals / image_id).read_bytes()

    pipeline = ReferencePipeline(
        config_yaml, args.device, high_resolution_loader=load_original if originals else None
    )
    images = {}
    try:
        for path in samples:
            native = originals is not None and (originals / path.name).exists()
            if originals is not None and not native:
                print(f"{path.name}: no original, skipped", file=sys.stderr)
                continue
            # image_id doubles as the original's file name for the loader above.
            steps = pipeline.process_steps(path.read_bytes(), path.name)
            try:
                while True:
                    next(steps)
            except StopIteration as done:
                result = done.value
            images[path.name] = fingerprint_result(result)
            print(f"{path.name}: {len(result['crops'])} crops", file=sys.stderr)
    finally:
        pipeline.close()
    return {"device": args.device, "images": images}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="?", help="directory of sample JPEGs")
    ap.add_argument("-o", "--output", help="fingerprint JSON to write")
    ap.add_argument("--originals", help="directory of native-resolution originals, same file names")
    ap.add_argument("--config", help="pipeline config YAML (default: packaged config)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda[:N]")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two fingerprint files")
    args = ap.parse_args(argv)

    if args.compare:
        a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)
        diffs = compare(a, b)
        for line in diffs:
            print(line)
        print("IDENTICAL" if not diffs else f"{len(diffs)} difference(s)")
        return 1 if diffs else 0
    if not args.samples or not args.output:
        ap.error("samples directory and -o/--output are required (or use --compare A B)")
    doc = run(args)
    Path(args.output).write_text(json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8")
    print(f"wrote {args.output} ({len(doc['images'])} images)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
