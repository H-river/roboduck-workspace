"""Offline metrics on held-out samples (decoding through duckrt.vla_io)."""

from __future__ import annotations

import math

import numpy as np

from vla import DCS  # noqa: F401
from duckrt import vla_io


def _ground(uv, K_model, T_wc):
    """Pixel ray -> world plane z = 0 (same formula as duckrt.camera.pixel_to_ground, which needs mujoco)."""
    T = np.asarray(T_wc, float).reshape(4, 4)
    d = T[:3, :3] @ np.linalg.solve(np.asarray(K_model, float), np.array([uv[0], uv[1], 1.0]))
    if d[2] >= -1e-9:
        return None
    s = -T[2, 3] / d[2]
    return (T[:3, 3] + s * d)[:2] if s > 0 else None


def compute(preds: list[dict], samples: list[dict], mask: np.ndarray) -> dict:
    """preds: per sample {pos_logits (256,), offsets (256, 2), skill_logits (8,)} (numpy); samples: their labels
    (+ optional K_model / T_world_cam for the ground error)."""
    G = 16
    n_pt = hit = hit1 = 0
    pix, ground = [], {"<0.5": [], "0.5-1": [], "1-2": [], ">2": []}
    conf = np.zeros((8, 8), int)
    calib_pt, calib_sk = [], []
    for p, s in zip(preds, samples):
        d = vla_io.decode_outputs(p["pos_logits"], p["offsets"], p["skill_logits"], mask)
        conf[int(s["skill_id"]), d["skill_id"]] += 1
        calib_sk.append((d["p_skill"], d["skill_id"] == int(s["skill_id"])))
        if not s["point_valid"]:
            continue
        n_pt += 1
        ti = int(s["patch_index"])
        hit += d["patch_index"] == ti
        r0, c0, r1, c1 = ti // G, ti % G, d["patch_index"] // G, d["patch_index"] % G
        ok1 = max(abs(r0 - r1), abs(c0 - c1)) <= 1
        hit1 += ok1
        e = math.hypot(d["uv"][0] - s["target_uv"][0], d["uv"][1] - s["target_uv"][1])
        pix.append(e)
        calib_pt.append((d["p_point"], ok1))
        if s.get("T_world_cam") is not None and s.get("K_model") is not None:
            gt, gp = _ground(s["target_uv"], s["K_model"], s["T_world_cam"]), _ground(d["uv"], s["K_model"], s["T_world_cam"])
            if gt is not None and gp is not None:
                cam = np.asarray(s["T_world_cam"]).reshape(4, 4)[:2, 3]
                dist = float(np.linalg.norm(gt - cam))
                band = "<0.5" if dist < 0.5 else "0.5-1" if dist < 1 else "1-2" if dist < 2 else ">2"
                ground[band].append(float(np.linalg.norm(gp - gt)))
    names = vla_io.skill_names()
    per = {}
    for k in range(8):
        tp, fp, fn = conf[k, k], conf[:, k].sum() - conf[k, k], conf[k, :].sum() - conf[k, k]
        if conf[k, :].sum() or conf[:, k].sum():
            per[names[k]] = {"n": int(conf[k, :].sum()), "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1))}

    def calib(pairs):
        if not pairs:
            return []
        a = np.array(pairs, float)
        out = []
        for lo in np.arange(0, 1, 0.2):
            sel = (a[:, 0] >= lo) & (a[:, 0] < lo + 0.2 + (1e-9 if lo >= 0.8 else 0))
            if sel.any():
                out.append({"bin": f"{lo:.1f}-{lo + 0.2:.1f}", "n": int(sel.sum()), "conf": float(a[sel, 0].mean()), "acc": float(a[sel, 1].mean())})
        return out

    return {"n": len(samples), "n_point": n_pt, "patch_hit": hit / max(n_pt, 1), "patch_hit_1": hit1 / max(n_pt, 1),
            "pix_err_p50": float(np.median(pix)) if pix else math.nan, "pix_err_p95": float(np.percentile(pix, 95)) if pix else math.nan,
            "ground_err_m": {k: {"n": len(v), "p50": float(np.median(v)) if v else math.nan, "p95": float(np.percentile(v, 95)) if v else math.nan}
                             for k, v in ground.items()},
            "skill_acc": float(np.trace(conf) / max(conf.sum(), 1)), "per_skill": per, "confusion": conf.tolist(), "skill_names": list(names),
            "calibration_p_point": calib(calib_pt), "calibration_p_skill": calib(calib_sk)}
