"""Regenerate configs/camera_real.yaml from the calibration JSON files.

    uv run python scripts/make_camera_real.py [--intrinsics configs/calib/microduck_intrinsics.json]
                                              [--extrinsics configs/calib/microduck_extrinsics_provisional.json]

Reads the intrinsics JSON (image size, K, OpenCV k1 k2 p1 p2 k3, RMS, date) and the provisional
extrinsics JSON (copied verbatim, marked "not used for simulation"); keeps the processing
settings already in camera_real.yaml (upright rotation, model crop / resize, patch grid); records
the JSON files' sha256. The JSON layout is not fixed, so common key spellings are accepted
(K / camera_matrix / intrinsics{fx,fy,cx,cy}; dist / distortion / dist_coeffs; image_size /
width + height). Anything it cannot find is an error, not a guess.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duckrt.config import CONFIG_DIR, ROOT  # noqa: E402

OUT = CONFIG_DIR / "camera_real.yaml"


def find(d: dict, *names):
    """First value whose key (case-insensitive) is in names, searching nested dicts."""
    low = {n.lower() for n in names}
    stack = [d]
    while stack:
        x = stack.pop(0)
        if isinstance(x, dict):
            for k, v in x.items():
                if k.lower() in low:
                    return v
            stack += [v for v in x.values() if isinstance(v, dict)]
    return None


def parse_intrinsics(d: dict) -> dict:
    K = find(d, "K", "camera_matrix", "cameraMatrix", "intrinsic_matrix", "mtx")
    if K is not None:
        K = K["data"] if isinstance(K, dict) and "data" in K else K
        flat = [float(v) for row in K for v in (row if isinstance(row, list) else [row])]
        fx, cx, fy, cy = flat[0], flat[2], flat[4], flat[5]
    else:
        vals = [find(d, k) for k in ("fx", "fy", "cx", "cy")]
        if any(v is None for v in vals):
            raise SystemExit("intrinsics JSON: no K / camera_matrix and no fx, fy, cx, cy")
        fx, fy, cx, cy = map(float, vals)
    dist = find(d, "dist", "distortion", "dist_coeffs", "distortion_coefficients", "D", "coeffs")
    dist = dist["data"] if isinstance(dist, dict) and "data" in dist else dist
    if isinstance(dist, dict):
        dist = [dist[k] for k in ("k1", "k2", "p1", "p2", "k3")]
    dist = [float(v) for v in (dist[0] if dist and isinstance(dist[0], list) else dist)]
    if len(dist) < 5:
        raise SystemExit(f"intrinsics JSON: expected k1 k2 p1 p2 k3, got {dist}")
    size = find(d, "image_size", "imageSize", "resolution", "size")
    if size is None and find(d, "width") is not None:
        size = [find(d, "width"), find(d, "height")]
    if isinstance(size, dict):
        size = [size.get("width"), size.get("height")]
    if size is None:
        raise SystemExit("intrinsics JSON: no image size")
    size = [int(size[0]), int(size[1])]
    return {"size": size, "K": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "distortion": {"model": "opencv_brown_conrady", "coeffs": dist[:5]},
            "reprojection_rms_px": find(d, "rms", "reprojection_error", "rms_px", "reproj_rms"),
            "date": find(d, "date", "calibration_date", "timestamp", "created")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intrinsics", type=Path, default=CONFIG_DIR / "calib" / "microduck_intrinsics.json")
    ap.add_argument("--extrinsics", type=Path, default=CONFIG_DIR / "calib" / "microduck_extrinsics_provisional.json")
    args = ap.parse_args()
    if not args.intrinsics.exists():
        raise SystemExit(f"{args.intrinsics} not found: put the calibration files in configs/calib/")
    cur = yaml.safe_load(OUT.read_text())
    d = json.loads(args.intrinsics.read_text())
    p = parse_intrinsics(d)
    if p["size"] != cur["mode"]["output_size"]:
        raise SystemExit(f"intrinsics are for {p['size']}, the capture mode outputs {cur['mode']['output_size']}")
    cur["source"] = {"status": "generated_from_calibration_json",
                     "intrinsics_json": str(args.intrinsics.resolve().relative_to(ROOT)),
                     "intrinsics_sha256": hashlib.sha256(args.intrinsics.read_bytes()).hexdigest(),
                     "extrinsics_json": str(args.extrinsics.resolve().relative_to(ROOT)) if args.extrinsics.exists() else None,
                     "extrinsics_sha256": hashlib.sha256(args.extrinsics.read_bytes()).hexdigest() if args.extrinsics.exists() else None,
                     "calibration_date": p.pop("date")}
    cur["raw"].update({k: v for k, v in p.items()})
    if args.extrinsics.exists():
        ex = json.loads(args.extrinsics.read_text())
        cur["extrinsics_provisional"]["T_base_from_camera"] = ex.get("T_base_from_camera", ex)
    header = [ln for ln in OUT.read_text().splitlines() if ln.startswith("#")][:2]
    body = yaml.safe_dump(cur, sort_keys=False, allow_unicode=True, width=120)
    OUT.write_text("\n".join(header + ["# Regenerated by scripts/make_camera_real.py from configs/calib/.", ""]) + "\n" + body)
    print(f"wrote {OUT} from {args.intrinsics}")


if __name__ == "__main__":
    main()
