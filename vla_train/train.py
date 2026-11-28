"""Train the VLA (vla/model.py) on oracle data.

    env -u PYTHONPATH uv run python train.py --data ../data_collect_sim/outputs/datasets/vla_v1 --out runs/v1 --minutes 35
    ... --overfit 200            # pipeline check: 200 samples, no augmentation, until < 1 px and all skills right
Options: --export <samples_train.parquet> [...] (instead of --data; each export's stats.json kick gate applies), --val-data / --val-export (held-out), --streams fixed latest,
--att cam_att_meas_rad | imu_pitch_roll_rad | none, --no-aug, --no-kick (mask approach_kick_left), --random-vision,
--max-steps, --max-episodes N (data-size curve).
Writes <out>/model.pt (head weights + metadata: contract version / sha, vision / text sources, args), log.jsonl,
metrics_val.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from vla import data as D
from vla import metrics as MET
from vla import model as M
from vla import text as T
from duckrt import vla_io


def collate(b):
    return {k: torch.stack([x[k] for x in b]) for k in b[0]}


def evaluate(model, samples, ds_args, mask, device, max_n=4000, bs=64):
    if not samples:
        return {}
    rng = np.random.default_rng(0)
    if len(samples) > max_n:
        samples = [samples[i] for i in rng.choice(len(samples), max_n, replace=False)]
    ds = D.VLADataset(samples, augment=False, **ds_args)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2, collate_fn=collate)
    preds = []
    model.eval()
    with torch.no_grad():
        for b in dl:
            out = model(b["img"].to(device), b["text"].to(device), b["att"].to(device))
            for i in range(len(b["img"])):
                preds.append({k: out[k][i].float().cpu().numpy() for k in ("pos_logits", "offsets", "skill_logits")})
    model.train()
    return MET.compute(preds, samples, mask)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--export", nargs="*", default=[], help="one or more samples_train.parquet (each export's own kick gate applies)")
    ap.add_argument("--val-data", nargs="*", default=[])
    ap.add_argument("--val-export", nargs="*", default=[])
    ap.add_argument("--streams", nargs="*", default=["fixed", "latest"])
    ap.add_argument("--att", default="cam_att_meas_rad")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-kick", action="store_true")
    ap.add_argument("--random-vision", action="store_true")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=35.0)
    ap.add_argument("--max-steps", type=int, default=10 ** 9)
    ap.add_argument("--max-episodes", type=int, default=0, help="keep the first N train episodes (sorted ids); 0 = all")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="start from this checkpoint's head weights (model.pt), e.g. to continue a training")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kick = not a.no_kick

    def export_kick(p) -> bool:
        # each export keeps approach_kick_left frames only if ITS kick gate passed (stats.json next to the table;
        # Mo 2026-11-28: a template whose kick fails the gate is collected, its kick frames are not trained)
        st = Path(p).parent / "stats.json"
        return kick and (json.loads(st.read_text()).get("kick_gate_passed", True) if st.exists() else True)

    if a.export:
        train = []
        for p in a.export:
            train += D.from_export(p, streams=a.streams, kick=export_kick(p))
        kick = kick and any(export_kick(p) for p in a.export)   # the class keeps its logit if any source has data
    else:
        train = D.from_episodes(a.data, streams=a.streams, splits=["train"], kick=kick)
    if a.max_episodes:
        keep = set(sorted({r["episode_id"] for r in train})[: a.max_episodes])
        train = [r for r in train if r["episode_id"] in keep]
    val = []
    for p in a.val_export:
        val += D.from_export(p, streams=["latest"], kick=export_kick(p))
    if a.val_data:
        val += D.from_episodes(a.val_data, streams=["latest"], splits=["layout_holdout", "appearance_holdout"], kick=kick)
    if a.overfit:
        rng = np.random.default_rng(a.seed)
        train = [train[i] for i in rng.choice(len(train), min(a.overfit, len(train)), replace=False)]
        val = train
    print(f"train samples {len(train)}, val {len(val)}; device {dev}", flush=True)
    tt = T.load()
    ds_args = {"text_table": tt, "att_key": a.att if a.att != "none" else "cam_att_meas_rad", "no_att": a.att == "none"}
    ds = D.VLADataset(train, augment=not (a.no_aug or a.overfit), seed=a.seed, **ds_args)
    sampler = torch.utils.data.WeightedRandomSampler(D.balanced_weights(train), num_samples=10 ** 7, replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    vision = M.VisionEncoder(random=a.random_vision).to(dev)
    model = M.VLA(vision).to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        model.head.load_state_dict(ck["head"])
        print(f"init from {a.init} (step {ck['meta'].get('step')})", flush=True)
    mask = vla_io.skill_mask(kick=kick)
    mask_t = torch.as_tensor(mask, device=dev)
    opt = torch.optim.AdamW([p for p in model.head.parameters()], lr=a.lr, weight_decay=0.05)
    n_tr = M.n_trainable(model.head)
    print(f"trainable parameters {n_tr}; vision {vision.source}; text {tt['source']}", flush=True)
    t0 = time.time()
    log = open(out / "log.jsonl", "a")
    step = 0
    budget = a.minutes * 60
    best = None

    def save(tag="model.pt", metrics=None):
        torch.save({"head": model.head.state_dict(), "meta": {"contract": vla_io.contract_info(), "vision": vision.source,
                    "text": tt["source"], "args": vars(a), "step": step, "skill_mask": mask.tolist(), "n_train": len(train),
                    "trainable_params": n_tr, "metrics": metrics}}, out / tag)

    # the loader workers fork from here: freeze the GC so their collections do not write to (= copy) the parent's
    # sample dicts (see vla.data.VLADataset)
    gc.collect()
    gc.freeze()
    for b in dl:
        el = time.time() - t0
        if el > budget or step >= a.max_steps:
            break
        # cosine progress = the larger of elapsed time / budget and step / max-steps (a speed estimate from the first
        # steps is wrong with many loader workers: those steps consume the prefetched queue)
        frac = max(el / budget, step / a.max_steps if a.max_steps < 10 ** 9 else 0.0)
        lr = a.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        for g in opt.param_groups:
            g["lr"] = lr
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        o = model(b["img"], b["text"], b["att"])
        loss, parts = M.loss_fn(o, b, mask_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "t": round(el, 1), "lr": lr, "loss": float(loss), **parts}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if a.overfit and step % 100 == 0:
            m = evaluate(model, val, ds_args, mask, dev)
            print({"step": step, "pix_p95": m["pix_err_p95"], "pix_p50": m["pix_err_p50"], "skill_acc": m["skill_acc"]}, flush=True)
            if m["pix_err_p95"] < 1.0 and m["skill_acc"] == 1.0:
                print("OVERFIT OK", flush=True)
                break
        elif not a.overfit and step % a.eval_every == 0 and val:
            m = evaluate(model, val, ds_args, mask, dev, max_n=1500)
            log.write(json.dumps({"step": step, "val": {k: m[k] for k in ("patch_hit", "patch_hit_1", "pix_err_p50", "skill_acc")}}) + "\n")
            print({"val": {k: round(m[k], 4) for k in ("patch_hit", "patch_hit_1", "pix_err_p50", "skill_acc")}}, flush=True)
            save()
    m = evaluate(model, val, ds_args, mask, dev) if val else {}
    save(metrics={k: m.get(k) for k in ("patch_hit", "patch_hit_1", "pix_err_p50", "pix_err_p95", "skill_acc")})
    (out / "metrics_val.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: m.get(k) for k in ("n", "patch_hit", "patch_hit_1", "pix_err_p50", "pix_err_p95", "skill_acc", "ground_err_m")}), flush=True)
    print(f"done: {step} steps in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
