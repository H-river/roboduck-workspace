"""Augmentation self-test and comparison images (phase 3 supplement, step 3.1).

    uv run python scripts/augment_demo.py      # -> outputs/hd1910/augment/{report.md, report.json, *.png}

1. checkerboard (upright 360 x 640, 40 px squares) with known camera angular velocities, exposure
   0 / 11.4 / 22.9 ms, rolling shutter 20.6 ms: every inner corner found in the augmented image
   (sub-pixel, started from the original position) vs map_points -> max / mean error (< 0.5 px);
2. omega = 0 -> identical image;
3. a simulated walking frame (hd1910, flat_single_flag) at a tick with a p95-like camera angular
   velocity: original / rolling shutter only / blur only / both / full pipeline, side by side.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from duckrt.augment import Augmenter, checker_corner_errors, checkerboard, motion  # noqa: E402
from duckrt.config import CONFIG_DIR, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.testing import md_table  # noqa: E402


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def sim_frame():
    from duckrt.config import load_camera_cfg, load_sim_cfg
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime
    from duckrt.scene.builder import load_layout

    rt = SimRuntime(load_sim_cfg(), layout=load_layout("flat_single_flag"), camera_cfg=load_camera_cfg(), render_head=False, seed=0)
    best = None
    nxt = 0.0
    while rt.t < 4.0:
        if rt.t >= nxt - 1e-9:
            rt.send(Mode.WALK_FLAT, (0.3, 0.0, 0.0))
            nxt += rt.upper_period
        rt.tick()
        if rt.t > 2.0:
            w = rt.camera.angular_velocity(rt.backend.data)
            if best is None or np.linalg.norm(w) > np.linalg.norm(best[1]):
                best = (rt.t, w, rt.camera.capture().image)
    rt.backend.close()
    return best


def main() -> None:
    set_robot("hd1910")
    cfg = load_yaml(CONFIG_DIR / "augment.yaml")
    rs = cfg["motion"]["rolling_shutter"]
    out = output_dir("hd1910", "augment")
    pp = Preprocess()
    W, H = 360, 640
    K = pp.K_upright_at(W)
    rows, rep, ok = [], {"checkerboard": []}, True
    for om in cfg["selftest"]["omegas_rad_s"]:
        for e in [0.0, *cfg["selftest"]["exposures_ms"]]:
            err, shift, r = checker_corner_errors(K, np.array(om, float), e / 1000, rs["readout_ms"] / 1000, rs["readout_from"], h=H, w=W)
            if not np.any(om):
                img, _ = checkerboard(H, W, 40)
                ident = bool(np.array_equal(r.image, img))
                good = ident
                rows.append([str(om), e, "—", "—", "图像完全不变" if ident else "图像变了", "✔" if good else "✘"])
            else:
                good = bool(err.max() < cfg["selftest"]["tolerance_px"])
                rows.append([str(om), e, len(err), f"{shift.max():.1f}", f"{err.max():.3f} / {err.mean():.3f}", "✔" if good else "✘"])
            ok &= good
            rep["checkerboard"].append({"omega": om, "exposure_ms": e, "n": int(len(err)), "max_shift_px": float(shift.max()) if len(shift) else 0.0,
                                        "max_err_px": float(err.max()) if len(err) else 0.0, "ok": good})
    # checkerboard comparison image
    om = np.array([1.2, -0.8, 1.5])
    img, _ = checkerboard(H, W, 40)
    panels = [label(img, "original"),
              label(motion(img, K, om, 0.0, rs["readout_ms"] / 1000, rs["readout_from"]).image, "rolling shutter"),
              label(motion(img, K, om, 0.0229, 0.0, rs["readout_from"]).image, "blur 22.9 ms"),
              label(motion(img, K, om, 0.0229, rs["readout_ms"] / 1000, rs["readout_from"]).image, "both")]
    cv2.imwrite(str(out / "checkerboard_motion.png"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
    # a walking frame
    t, w, frame = sim_frame()
    aug = Augmenter(cfg)
    full = aug(frame, K, w, np.random.default_rng(0))
    panels = [label(frame, f"sim t={t:.2f}s |w|={np.linalg.norm(w):.2f}rad/s"),
              label(motion(frame, K, w, 0.0, rs["readout_ms"] / 1000, rs["readout_from"]).image, "rolling shutter 20.6 ms"),
              label(motion(frame, K, w, 0.0114, 0.0, rs["readout_from"]).image, "blur 11.4 ms"),
              label(motion(frame, K, w, 0.0229, rs["readout_ms"] / 1000, rs["readout_from"]).image, "blur 22.9 ms + RS"),
              label(full.image, "pipeline (seed 0)")]
    cv2.imwrite(str(out / "sim_frame_motion.png"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
    rep["sim_frame"] = {"t": t, "omega": w.tolist(), "pipeline_params": full.params}
    # blur length at this omega in model pixels (224 / 720 of the upright width 720; here 360 wide)
    f_up = K[0, 0]
    blur_px_model = float(np.linalg.norm(w[:2]) * 0.0114 * f_up * (224 / 720) * (720 / W))
    rep["pass"] = ok
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    md = [f"# 在线增强自测：{'PASS' if ok else 'FAIL'}", "",
          f"竖直图 {W}×{H}（K 由标定缩放），棋盘格 40 px；卷帘读出 {rs['readout_ms']} ms，方向 `{rs['readout_from']}`（假设，见 configs/augment.yaml）。"
          "每个内角点在增强后的图里用亚像素角点细化（从原位置出发）找出来，和 `map_points` 预测的位置比。", "",
          md_table(["ω rad/s（相机系）", "曝光 ms", "角点数", "最大位移 px", "映射误差 最大 / 平均 px", "< 0.5 px"], rows), "",
          f"对比图：`checkerboard_motion.png`（ω = {om.tolist()}）、`sim_frame_motion.png`（仿真 vx 0.3 行走里 |ω| 最大的一帧，"
          f"ω = {np.round(w, 2).tolist()} rad/s；11.4 ms 曝光下模糊长度约 {blur_px_model:.1f} 个模型像素）。"]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
