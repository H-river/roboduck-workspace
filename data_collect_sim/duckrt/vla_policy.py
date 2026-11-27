"""A trained VLA (ONNX, vla_train/export_onnx.py) in place of the ideal VLA (closed-loop evaluation, scripts/run_vla.py).

    pol = OnnxVLA("../vla_train/runs/v1/vla.onnx")      # + text_table.npz next to it
    skill_id, uv, info = pol(model_image_uint8, subinstr_text, att_rad)
Decoding through duckrt.vla_io.decode_outputs with the checkpoint's skill mask; a skill that needs no point returns uv None.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from duckrt import vla_io


class OnnxVLA:
    def __init__(self, onnx_path: str | Path, threads: int = 2):
        import onnxruntime as ort

        p = Path(onnx_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        t = np.load(p.with_name("text_table.npz"))
        self.vocab = [str(v) for v in t["vocab"]]
        self.emb = t["emb"].astype(np.float32)
        self.mask = t["skill_mask"].astype(bool)
        self.meta = json.loads(str(t["meta"]))
        if self.vocab != list(vla_io.instruction_vocab()):
            raise ValueError("text table vocabulary differs from duckrt.vla_io.instruction_vocab()")
        if self.meta["contract"]["version"] != vla_io.contract_info()["version"]:
            raise ValueError("model trained on another contract version")

    def __call__(self, model_img: np.ndarray, subinstr_text: str, att_rad) -> tuple[int, tuple | None, dict]:
        feed = {"image": np.ascontiguousarray(model_img[None].astype(np.uint8)),
                "text": self.emb[self.vocab.index(subinstr_text)][None],
                "att": np.asarray(att_rad, np.float32).reshape(1, 2)}
        pl, off, sl = self.sess.run(None, feed)
        d = vla_io.decode_outputs(pl[0], off[0], sl[0], self.mask)
        uv = d["uv"] if vla_io.needs_point(d["skill_id"]) else None
        return d["skill_id"], uv, d
