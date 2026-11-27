"""Overlay the model's position heat map and chosen point on recorded frames -> one video per episode.

    env -u PYTHONPATH uv run python visualize.py --ckpt runs/v1/model.pt --episodes <ep dir> [<ep dir> ...] --out runs/v1/viz
Per frame (fixed-interval stream): model image | same with the softmax heat map over the 16 x 16 patches, the model's point
(red cross) and the ground-truth label point (green circle); text: predicted skill (p_skill), true skill, p_point, phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from vla import model as M
from vla import text as T
from duckrt import vla_io
from duckrt.preprocess import Preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stream", default="fixed")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, weights_only=False)
    model = M.VLA(M.VisionEncoder(random="RANDOM" in ck["meta"]["vision"])).to(dev)
    model.head.load_state_dict(ck["head"])
    model.eval()
    mask = np.array(ck["meta"]["skill_mask"], bool)
    tt = T.load()
    pp = Preprocess()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import imageio

    names = vla_io.skill_names()
    summary = []
    for ep in a.episodes:
        ep = Path(ep)
        meta = json.loads((ep / "meta.json").read_text())
        rows = [r for r in pq.read_table(ep / "labels.parquet").to_pylist() if r["stream"] == a.stream]
        w = imageio.get_writer(str(out / f"{ep.name}.mp4"), fps=5, codec="libx264", quality=7, macro_block_size=8)
        agree = n = 0
        for r in rows:
            sub = "frames" if r["stream"] == "fixed" else "decision_frames"
            img = cv2.cvtColor(cv2.imread(str(ep / sub / r["image_file"])), cv2.COLOR_BGR2RGB)
            mi = pp.upright_to_model(img)
            with torch.no_grad():
                o = model(torch.from_numpy(mi[None]).to(dev), tt["emb"][r["subinstr_id"]][None].to(dev),
                          torch.tensor([r["cam_att_meas_rad"]], dtype=torch.float32, device=dev))
            pl, off, sl = (o[k][0].float().cpu().numpy() for k in ("pos_logits", "offsets", "skill_logits"))
            d = vla_io.decode_outputs(pl, off, sl, mask)
            n += 1
            agree += d["skill_id"] == r["skill_id"]
            p = np.exp(pl - pl.max())
            p /= p.sum()
            heat = cv2.resize((p.reshape(16, 16) / p.max() * 255).astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
            hm = cv2.applyColorMap(heat, cv2.COLORMAP_JET)[..., ::-1]
            ov = (0.55 * mi + 0.45 * hm).astype(np.uint8)
            if vla_io.needs_point(d["skill_id"]):
                u, v = (int(round(x)) for x in d["uv"])
                cv2.drawMarker(ov, (u, v), (255, 0, 0), cv2.MARKER_CROSS, 12, 2)
            if r["point_valid"]:
                cv2.circle(ov, (int(round(r["target_uv"][0])), int(round(r["target_uv"][1]))), 6, (0, 255, 0), 2)
            big = np.hstack([cv2.resize(mi, (448, 448)), cv2.resize(ov, (448, 448))])
            cv2.putText(big, f"pred {names[d['skill_id']]} {d['p_skill']:.2f} | true {r['skill_name']} | p_point {d['p_point']:.2f} | {r['phase']}",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(big, r["subinstr_text"], (6, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            w.append_data(big)
        w.close()
        summary.append({"episode": ep.name, "frames": n, "skill_agreement": agree / max(n, 1), "ok": meta["success"]})
        print(summary[-1], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
