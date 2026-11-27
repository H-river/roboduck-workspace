"""Choose the model-image crop row r0 by rule (phase 3 supplement, step 1).

    uv run python scripts/choose_crop.py [--write]      # --write puts r0 + provenance into configs/camera_real.yaml

Rule (configs/crop.yaml): with the hd1910 robot standing on its own (walk, zero command), the
crop's top edge sits `horizon_margin_deg` above the horizon:
    e = standing camera pitch-down + horizon_margin_deg,   r0 = round(cy_up - fy_up tan(e)),
clamped to [0, 1280 - 720] (duckrt.preprocess.Preprocess.r0_for_pitch). The standing pitch is
measured here (camera with its nominal mount, no perturbation).

Report (outputs/hd1910/crop/report.md): for standing and each walking speed, from the camera
pose at every policy tick, for r0 at each margin in `margins_deg`:
  camera pitch p5 / p50 / p95; share of frames with the horizon inside the model image and the
  horizon row range (image centre column); nearest visible ground (bottom-centre pixel, robot
  frame, p50 / p95); 40 x 40 cm mats fully visible at 0.5 / 1 / 2 / 3 m; pole tops (0.25 and
  0.30 m high) visible at 1 / 2 / 3 m; rows above the horizon (no ground content).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt.camera import ground_to_pixel  # noqa: E402
from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.evaluation import cam_angles, hold  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.testing import md_table  # noqa: E402


def collect(rt: SimRuntime, mode: Mode, cmd, seeds, settle_s, measure_s) -> list[np.ndarray]:
    """T_robot_cam (4x4) of the nominal camera at every policy tick."""
    out = []
    for seed in seeds:
        rt.reset(seed=seed)
        hold(rt, settle_s, mode, cmd)
        hold(rt, measure_s, mode, cmd, per_tick=lambda r: out.append(r.camera.extrinsics().T_robot_cam.copy()))
    return out


def analyse(Ts: list[np.ndarray], K: np.ndarray, n: int, cc: dict) -> dict:
    pitch = np.array([cam_angles(T)[0] for T in Ts])
    hz_rows, near = [], []
    mats = {d: 0 for d in cc["mat_distances_m"]}
    poles = {(d, h): 0 for d in cc["pole_distances_m"] for h in cc["pole_heights_m"]}
    wasted = []
    uc = (n - 1) / 2.0
    Kinv = np.linalg.inv(K)
    half = cc["mat_size_m"] / 2
    for T in Ts:
        R, t = T[:3, :3], T[:3, 3]
        # horizon row at the centre column: world-z of the ray = 0
        a = R[2] @ Kinv @ np.array([uc, 0.0, 1.0])
        b = R[2] @ Kinv @ np.array([0.0, 1.0, 0.0])
        vh = -a / b if abs(b) > 1e-12 else np.inf
        hz_rows.append(vh)
        wasted.append(float(np.clip(vh + 0.5, 0, n)) / n)
        d = R @ (Kinv @ np.array([uc, n - 0.5, 1.0]))     # bottom edge centre
        near.append(t[0] + d[0] * (-t[2] / d[2]) if d[2] < -1e-9 else np.inf)
        for dist in mats:
            corners = [np.array([dist + ex * half, ey * half, 0.0]) for ex in (-1, 1) for ey in (-1, 1)]
            mats[dist] += all(ground_to_pixel(c, K, T, n, n) is not None for c in corners)
        for (dist, h) in poles:
            poles[(dist, h)] += ground_to_pixel([dist, 0.0, h], K, T, n, n) is not None
    hz = np.array(hz_rows)
    inside = (hz >= -0.5) & (hz <= n - 0.5)
    N = len(Ts)
    near = np.array(near)
    return {"n_frames": N,
            "pitch_p5_p50_p95": np.percentile(pitch, [5, 50, 95]).round(2).tolist(),
            "horizon_in_image": float(inside.mean()),
            "horizon_row_p5_p95": np.percentile(hz, [5, 95]).round(1).tolist(),
            "nearest_ground_m_p50_p95": np.percentile(near, [50, 95]).round(3).tolist(),
            "mat_fully_visible": {f"{d:g}": c / N for d, c in mats.items()},
            "pole_top_visible": {f"{d:g}@{h:g}": c / N for (d, h), c in poles.items()},
            "rows_above_horizon": float(np.mean(wasted))}


def write_config(r0: int, src: dict) -> None:
    p = CONFIG_DIR / "camera_real.yaml"
    s = p.read_text()
    s = re.sub(r"^  crop_r0: .*$", f"  crop_r0: {r0}   # {src['rule']}", s, count=1, flags=re.M)
    line = "  crop_r0_source: " + json.dumps(src, ensure_ascii=False)
    if re.search(r"^  crop_r0_source: .*$", s, flags=re.M):
        s = re.sub(r"^  crop_r0_source: .*$", lambda _m: line, s, count=1, flags=re.M)
    else:
        s = re.sub(r"^(  crop_r0: .*)$", lambda m: m.group(1) + "\n" + line, s, count=1, flags=re.M)
    p.write_text(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write the rule's r0 into configs/camera_real.yaml")
    args = ap.parse_args()
    set_robot("hd1910")
    cc = load_yaml(CONFIG_DIR / "crop.yaml")
    cam_cfg = load_camera_cfg()
    pp = Preprocess(load_yaml(cam_cfg["head_camera"]["intrinsics_from"]))
    rt = SimRuntime(load_sim_cfg(), camera_cfg=cam_cfg, seed=0)
    seeds = list(range(cc["seeds"]))
    print("[stand]")
    stand = collect(rt, Mode.STAND, (0, 0, 0), seeds, cc["settle_s"], cc["measure_s"])
    pitch_stand = float(np.median([cam_angles(T)[0] for T in stand]))
    cases = {"stand": stand}
    for v in cc["walk_speeds"]:
        print(f"[walk vx {v}]")
        cases[f"walk_vx_{v:g}"] = collect(rt, Mode.WALK_FLAT, (v, 0, 0), seeds, cc["settle_s"], cc["measure_s"])
    margin0 = float(cc["horizon_margin_deg"])
    margins = sorted(set(cc["margins_deg"]) | {margin0})
    table = {}
    for mg in margins:
        r0 = pp.r0_for_pitch(pitch_stand, mg)
        K = pp.K_model_for_r0(r0)
        table[f"{mg:g}"] = {"r0": r0, "K_model": K.round(3).tolist(),
                            "cases": {k: analyse(v, K, pp.model_size, cc) for k, v in cases.items()}}
    r0 = table[f"{margin0:g}"]["r0"]
    src = {"rule": f"top edge {margin0:g} deg above the horizon while standing (scripts/choose_crop.py)",
           "horizon_margin_deg": margin0, "standing_pitch_down_deg": round(pitch_stand, 2),
           "measured_on": "sim --robot hd1910, walk zero command, median over "
                          f"{len(seeds)} seeds x {cc['measure_s']} s after {cc['settle_s']} s",
           "date": str(dt.date.today()), "to_be_replaced_by": "standing pitch measured on the real robot (scripts/real_ground_check.py)"}
    rep = {"standing_pitch_down_deg": pitch_stand, "rule": src, "r0": r0, "table": table,
           "previous_r0": pp.r0, "reference_r0_from_task": cc["reference_r0"]}
    out = output_dir("hd1910", "crop")
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    md = report(rep, cc, pp)
    (out / "report.md").write_text(md)
    print(md)
    if args.write:
        write_config(r0, src)
        print(f"configs/camera_real.yaml: crop_r0 {pp.r0} -> {r0}")


def report(rep, cc, pp) -> str:
    m0 = f"{float(cc['horizon_margin_deg']):g}"
    r0 = rep["r0"]
    K = rep["table"][m0]["K_model"]
    L = [f"# 截取位置 r0（`scripts/choose_crop.py`，{dt.date.today()}）", "",
         f"规则：站立时截取窗口上沿在水平线上方 {m0}°。仿真站立俯角（hd1910 walk 零命令，相机名义安装）= **{rep['standing_pitch_down_deg']:.2f}°**，"
         f"e = {rep['standing_pitch_down_deg'] + float(m0):.2f}°，r0 = round({pp.K_upright[1, 2]:.2f} − {pp.K_upright[1, 1]:.2f} × tan e) = **{r0}**"
         f"（题目估计约 {rep['reference_r0_from_task']}；上一版 {rep['previous_r0']}）。",
         f"model K：fx {K[0][0]:.2f}、fy {K[1][1]:.2f}、cx {K[0][2]:.2f}、cy {K[1][2]:.2f}。", ""]
    for mg, t in rep["table"].items():
        L += [f"## 余量 {mg}°（r0 = {t['r0']}）", ""]
        rows = []
        for case, a in t["cases"].items():
            rows.append([case, " / ".join(f"{x:+.1f}" for x in a["pitch_p5_p50_p95"]), f"{a['horizon_in_image']:.0%}",
                         " / ".join(f"{x:.0f}" for x in a["horizon_row_p5_p95"]),
                         " / ".join(f"{x:.2f}" for x in a["nearest_ground_m_p50_p95"]),
                         " ".join(f"{v:.0%}" for v in a["mat_fully_visible"].values()),
                         " ".join(f"{v:.0%}" for v in a["pole_top_visible"].values()), f"{a['rows_above_horizon']:.0%}"])
        L += [md_table(["情况", "俯角 p5/p50/p95 °", "水平线在图内", "水平线行 p5/p95", "最近可见地面 m（p50/p95）",
                        f"旗垫完整 {'/'.join(f'{d:g}' for d in cc['mat_distances_m'])} m",
                        "旗杆顶可见 " + "/".join(f"{d:g}m@{h:g}" for d in cc["pole_distances_m"] for h in cc["pole_heights_m"]),
                        "水平线以上行"], rows), ""]
    L += ["说明：水平线行和浪费行按画面中心列算（横滚时水平线是斜的）；最近可见地面是画面下沿中点的视线和地面的交点在机器人系里的前向距离（机器人系原点 = 躯干投影）；"
          "旗垫正对机器人航向、中心在前方 d 处；旗杆顶点在前方 d、高 0.25 / 0.30 m。0.5 m 的旗垫在任何 r0 下都不完整，是左右视场窄（左 21.6°），不是 r0 的问题。"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
