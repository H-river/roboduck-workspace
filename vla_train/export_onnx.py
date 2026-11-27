"""Export a trained VLA (vision encoder + heads) to ONNX and the sub-instruction lookup table to .npz.

    env -u PYTHONPATH uv run python export_onnx.py --ckpt runs/v1/model.pt [--out runs/v1/vla.onnx] [--bench]
Inputs: image uint8 [1, 224, 224, 3] (model image), text float [1, 512] (row of text_table.npz), att float [1, 2] (rad).
Outputs: pos_logits [1, 256], offsets [1, 256, 2] (in [0, 1)), skill_logits [1, 8]. Decode with duckrt.vla_io.decode_outputs
and the checkpoint's skill mask (stored in the .npz). --bench: CPU single-frame latency with onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vla import model as M
from vla import text as T


class Wrapped(torch.nn.Module):
    def __init__(self, vla):
        super().__init__()
        self.vla = vla

    def forward(self, image, text, att):
        o = self.vla(image, text, att, amp=False)
        return o["pos_logits"], o["offsets"], o["skill_logits"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, weights_only=False)
    meta = ck["meta"]
    vision = M.VisionEncoder(random="RANDOM" in meta["vision"])
    model = M.VLA(vision)
    model.head.load_state_dict(ck["head"])
    model.eval()
    out = Path(a.out or Path(a.ckpt).with_name("vla.onnx"))
    img = torch.zeros(1, 224, 224, 3, dtype=torch.uint8)
    txt, att = torch.zeros(1, 512), torch.zeros(1, 2)
    torch.onnx.export(Wrapped(model), (img, txt, att), str(out), input_names=["image", "text", "att"],
                      output_names=["pos_logits", "offsets", "skill_logits"], opset_version=17, dynamo=False)
    tt = T.load()
    np.savez(out.with_name("text_table.npz"), vocab=np.array(tt["vocab"]), emb=tt["emb"].numpy(), skill_mask=np.array(meta["skill_mask"]),
             meta=json.dumps({"contract": meta["contract"], "vision": meta["vision"], "text": tt["source"], "ckpt": str(a.ckpt)}))
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB), {out.with_name('text_table.npz')}")
    import onnxruntime as ort

    so = ort.SessionOptions()
    s = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    feed = {"image": np.random.randint(0, 255, (1, 224, 224, 3), np.uint8), "text": tt["emb"][:1].numpy(), "att": np.zeros((1, 2), np.float32)}
    with torch.no_grad():
        ref = Wrapped(model)(torch.from_numpy(feed["image"]), torch.from_numpy(feed["text"]), torch.from_numpy(feed["att"]))
    o = s.run(None, feed)
    err = max(float(np.abs(o[i] - ref[i].numpy()).max()) for i in range(3))
    print(f"onnx vs torch max abs diff {err:.2e}")
    res = {"onnx": str(out), "max_abs_diff_vs_torch": err}
    if a.bench:
        for _ in range(3):
            s.run(None, feed)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            s.run(None, feed)
            ts.append(time.perf_counter() - t0)
        res.update({"cpu_ms_p50": 1000 * float(np.median(ts)), "cpu_ms_p95": 1000 * float(np.percentile(ts, 95)),
                    "threads": so.intra_op_num_threads})
        print(f"CPU latency p50 {res['cpu_ms_p50']:.1f} ms, p95 {res['cpu_ms_p95']:.1f} ms")
    out.with_name("onnx_export.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
