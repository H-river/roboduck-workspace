"""Offline evaluation of a checkpoint on held-out data, with breakdowns.

    env -u PYTHONPATH uv run python evaluate.py --ckpt runs/v1/model.pt --data <dataset root> [--splits layout_holdout appearance_holdout]
        [--streams latest] [--max-n 6000] [--out runs/v1/eval_holdout.json]
Metrics (vla/metrics.py) overall, per split, per template, per shake-multiplier bin (0.5-1, 1-1.5, 1.5-2) and per stream.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from train import collate
from vla import data as D
from vla import metrics as MET
from vla import model as M
from vla import text as T


def predict(model, samples, tt, att_key, no_att, dev, bs=64):
    ds = D.VLADataset(samples, tt, augment=False, att_key=att_key, no_att=no_att)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2, collate_fn=collate)
    preds = []
    with torch.no_grad():
        for b in dl:
            o = model(b["img"].to(dev), b["text"].to(dev), b["att"].to(dev))
            for i in range(len(b["img"])):
                preds.append({k: o[k][i].float().cpu().numpy() for k in ("pos_logits", "offsets", "skill_logits")})
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--splits", nargs="*", default=["layout_holdout", "appearance_holdout"])
    ap.add_argument("--streams", nargs="*", default=["latest"])
    ap.add_argument("--max-n", type=int, default=6000)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, weights_only=False)
    meta = ck["meta"]
    args = meta["args"]
    model = M.VLA(M.VisionEncoder(random="RANDOM" in meta["vision"])).to(dev)
    model.head.load_state_dict(ck["head"])
    model.eval()
    mask = np.array(meta["skill_mask"], bool)
    kick = bool(mask[3]) if len(mask) > 3 else True
    samples = D.from_episodes(a.data, streams=tuple(a.streams), splits=a.splits, kick=bool(mask[4]))
    rng = np.random.default_rng(0)
    if len(samples) > a.max_n:
        samples = [samples[i] for i in rng.choice(len(samples), a.max_n, replace=False)]
    att = args.get("att", "cam_att_meas_rad")
    preds = predict(model, samples, T.load(), att if att != "none" else "cam_att_meas_rad", att == "none", dev)
    res = {"ckpt": a.ckpt, "n": len(samples), "overall": MET.compute(preds, samples, mask)}
    groups = defaultdict(list)
    for p, s in zip(preds, samples):
        groups[f"split:{s['split']}"].append((p, s))
        groups[f"stream:{s['stream']}"].append((p, s))
        tmpl = Path(s["image"]).parts[-3].split("_", 2)[-1] if "_s" in Path(s["image"]).parts[-3] else "?"
        groups[f"template:{tmpl.split('_', 1)[-1] if tmpl.startswith('s') else tmpl}"].append((p, s))
        sh = s.get("shake")
        if sh is not None:
            groups["shake:" + ("0.5-1" if sh < 1 else "1-1.5" if sh < 1.5 else "1.5-2")].append((p, s))
    keep = ("n", "n_point", "patch_hit", "patch_hit_1", "pix_err_p50", "pix_err_p95", "skill_acc")
    res["breakdown"] = {g: {k: MET.compute([x[0] for x in v], [x[1] for x in v], mask)[k] for k in keep} for g, v in sorted(groups.items())}
    out = Path(a.out or Path(a.ckpt).with_name("eval_holdout.json"))
    out.write_text(json.dumps(res, indent=1, default=float))
    o = res["overall"]
    print(json.dumps({k: o[k] for k in keep}), flush=True)
    for g, v in res["breakdown"].items():
        print(f"  {g:28s} n {v['n']:5d} hit {v['patch_hit']:.3f} hit1 {v['patch_hit_1']:.3f} pix50 {v['pix_err_p50']:.1f} skill {v['skill_acc']:.3f}")


if __name__ == "__main__":
    main()
