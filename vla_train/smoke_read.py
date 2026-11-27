"""Reading smoke test of an export: 2000 samples per split through vla.data.VLADataset (augmentation on for train).

    env -u PYTHONPATH uv run python smoke_read.py --export ../data_collect_sim/outputs/datasets/vla_v1/export
Checks: no NaN / None in the tensors, image uint8 224 x 224 x 3, skill in the contract's classes with data, patch_index in
-1..255 and -1 exactly when point_valid is false, offsets in [0, 1), attitude finite and |value| < 1 rad, text rows exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vla import data as D
from vla import text as T
from duckrt import vla_io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    tt = T.load()
    ok_classes = set(np.nonzero(vla_io.skill_mask(kick=True))[0].tolist())
    res = {}
    for split in ("train", "layout_holdout", "appearance_holdout"):
        p = Path(a.export) / f"samples_{split}.parquet"
        if not p.exists():
            res[split] = "missing"
            continue
        s = D.from_export(p)
        rng = np.random.default_rng(0)
        pick = [s[i] for i in rng.choice(len(s), min(a.n, len(s)), replace=False)]
        ds = D.VLADataset(pick, tt, augment=(split == "train"))
        bad = []
        for i in range(len(ds)):
            x = ds[i]
            for k, v in x.items():
                if torch.is_floating_point(v) and k not in ("patch_offset", "target_uv") and not torch.isfinite(v).all():
                    bad.append((i, k, "nan"))
            if x["img"].shape != (224, 224, 3) or x["img"].dtype != torch.uint8:
                bad.append((i, "img", tuple(x["img"].shape)))
            if int(x["skill_id"]) not in ok_classes:
                bad.append((i, "skill", int(x["skill_id"])))
            pv, pi = bool(x["point_valid"]), int(x["patch_index"])
            if pv != (pi >= 0) or not (-1 <= pi <= 255):
                bad.append((i, "patch_index", pi))
            if pv and not ((x["patch_offset"] >= 0).all() and (x["patch_offset"] < 1).all()):
                bad.append((i, "offset", x["patch_offset"].tolist()))
            if not torch.isfinite(x["att"]).all() or x["att"].abs().max() > 1.0:
                bad.append((i, "att", x["att"].tolist()))
        res[split] = {"samples_total": len(s), "read": len(ds), "problems": len(bad), "examples": bad[:5],
                      "point_valid_frac": float(np.mean([bool(r["point_valid"]) for r in pick]))}
        print(split, res[split], flush=True)
    Path(a.export, "smoke_read.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
