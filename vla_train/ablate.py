"""Ablations: short trainings with one change each, same evaluation (evaluate.py on the held-out splits).

    env -u PYTHONPATH uv run python ablate.py --data <dataset root> --minutes 10 --out runs/ablations [--only att_imu ...]
Variants: base (cam_att_meas, streams fixed+latest, augmentation on), att_imu (imu_pitch_roll), att_none, no_aug,
stream_sel_tg (fixed + sel_trunk_gyro, evaluated on sel_trunk_gyro), stream_sel_fk (fixed + sel_camera_fk, evaluated on
sel_camera_fk), data_25pct / data_50pct (first 750 / 1500 train episodes; only with --only). Pass
`--max-steps N` for equal-step comparisons. The shake-multiplier bins come out of every evaluation (evaluate.py breakdown). Writes <out>/ablations.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "base": ([], ["latest"]),
    "att_imu": (["--att", "imu_pitch_roll_rad"], ["latest"]),
    "att_none": (["--att", "none"], ["latest"]),
    "no_aug": (["--no-aug"], ["latest"]),
    "stream_sel_tg": (["--streams", "fixed", "sel_trunk_gyro"], ["sel_trunk_gyro"]),
    "stream_sel_fk": (["--streams", "fixed", "sel_camera_fk"], ["sel_camera_fk"]),
    "data_25pct": (["--max-episodes", "750"], ["latest"]),
    "data_50pct": (["--max-episodes", "1500"], ["latest"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--max-steps", type=int, default=0, help="equal-step comparison (forwarded to train.py)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    if (out / "ablations.json").exists():
        rows = json.loads((out / "ablations.json").read_text())
    for name, (targs, eval_streams) in VARIANTS.items():
        if (a.only and name not in a.only) or (not a.only and name.startswith("data_")):
            continue
        run = out / name
        if not (run / "model.pt").exists() or name not in rows:
            cmd = [sys.executable, "train.py", "--data", *a.data, "--minutes", str(a.minutes), "--workers", str(a.workers),
                   "--eval-every", "100000", "--out", str(run), *targs, *a.extra,
                   *(["--max-steps", str(a.max_steps)] if a.max_steps else [])]
            subprocess.run(cmd, check=True, stdout=open(run.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)
            subprocess.run([sys.executable, "evaluate.py", "--ckpt", str(run / "model.pt"), "--data", *a.data, "--streams", *eval_streams,
                            "--out", str(run / "eval_holdout.json")], check=True, stdout=open(str(run) + "_eval.log", "w"),
                           stderr=subprocess.STDOUT)
        r = json.loads((run / "eval_holdout.json").read_text())
        rows[name] = {"overall": {k: r["overall"][k] for k in ("n", "patch_hit", "patch_hit_1", "pix_err_p50", "pix_err_p95", "skill_acc")},
                      "shake": {k[6:]: v for k, v in r["breakdown"].items() if k.startswith("shake:")}}
        (out / "ablations.json").write_text(json.dumps(rows, indent=1))
    L = ["# Ablations", "", f"Each: {f'{a.max_steps} steps' if a.max_steps else f'{a.minutes:g} min'} training {' '.join(a.extra)} on `{' '.join(a.data)}` (train split), evaluation on the held-out splits.", "",
         "| variant | n | patch hit | within 1 patch | pixel p50 / p95 | skill acc | hit1 by shake 0.5-1 / 1-1.5 / 1.5-2 |", "|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        o, s = r["overall"], r["shake"]
        sh = " / ".join(f"{s[b]['patch_hit_1']:.2f}" if b in s else "-" for b in ("0.5-1", "1-1.5", "1.5-2"))
        L.append(f"| {name} | {o['n']} | {o['patch_hit']:.3f} | {o['patch_hit_1']:.3f} | {o['pix_err_p50']:.1f} / {o['pix_err_p95']:.1f} | "
                 f"{o['skill_acc']:.3f} | {sh} |")
    (out / "ablations.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
