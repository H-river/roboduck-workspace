"""Frame selection vs the latest frame (phase 3 supplement, step 4.4).

    uv run python scripts/frame_select_report.py [--quick]   # -> outputs/hd1910/frame_select/report.{md,json}

For each walking / turning command (configs/frame_select.yaml report), dynamic shake multiplier,
and window (0.2 / 0.3 / 0.5 s): decisions every 0.1 s (statistics; the rule does not depend on the
rate), the frame duckrt.frame_select picks vs the latest frame (what is used without selection):
  * true camera angular speed at the exposure (p50 / p95 / max);
  * blur length at the image centre in model pixels at report.exposure_ms (|omega_xy| e f_model);
  * timing sensitivity: largest |delta| keeping the 1 m ground-point p95 < 5 cm (attitude-only
    misalignment, as scripts/timing_sensitivity.py);
  * staleness (decision time - exposure) mean / max, and what it implies: how far a target 1 m ahead
    of the robot at the exposure has moved in the robot frame by the decision time (mean / max).
Selection metrics compared: the default (measured trunk gyro pitch + roll rate), + head joint
velocities (the config option), and camera_fk (camera pitch + pan rate from the trunk gyro and the
head joint rates through the head kinematics; measurable on the robot).
Decision instants are jittered against the camera clock (the latest frame is 0-33 ms old).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.frame_select import SimCandidates, select_frame  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.shake import ShakeInjector  # noqa: E402
from duckrt.testing import md_table  # noqa: E402
from timing_sensitivity import decision_grid, errors, record_poses, threshold_ms  # noqa: E402


def target_offset(items, t_exp: float, t_d: float, dist: float) -> float:
    """A target `dist` ahead of the robot at t_exp: change of its robot-frame position by t_d [m]."""
    t = np.array([c["t"] for c in items])
    xy = np.array([c["base_pos"][:2] for c in items])
    yaw = np.unwrap(np.array([c["base_yaw"] for c in items]))

    def pose(tq):
        return np.array([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])]), float(np.interp(tq, t, yaw))

    p0, y0 = pose(t_exp)
    p1, y1 = pose(t_d)
    P = p0 + dist * np.array([math.cos(y0), math.sin(y0)])
    c, s = math.cos(-y1), math.sin(-y1)
    q = np.array([[c, -s], [s, c]]) @ (P - p1)
    return float(np.linalg.norm(q - np.array([dist, 0.0])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    set_robot("hd1910")
    fs = load_yaml(CONFIG_DIR / "frame_select.yaml")
    rc = fs["report"]
    sh = load_yaml(CONFIG_DIR / "shake.yaml")
    tcfg = load_yaml(CONFIG_DIR / "timing.yaml")
    one = {**tcfg, "distances_m": [tcfg["goal"]["distance_m"]]}
    out = output_dir("hd1910", "frame_select")
    pp = Preprocess()
    Km, n = pp.K_model, pp.model_size
    f_m = float(Km[0, 0])
    e = rc["exposure_ms"] / 1000
    fine_ms = np.arange(-rc["fine_max_ms"], rc["fine_max_ms"] + 1e-9, tcfg["fine_step_ms"])
    fine_ms = fine_ms[fine_ms != 0]
    rt = SimRuntime(load_sim_cfg(), camera_cfg=load_camera_cfg(), seed=0)
    dt = rt.policies["walk_flat"].period
    sc = SimCandidates(rt, fs)
    seeds = list(range(1 if args.quick else rc["seeds"]))
    measure = rc["measure_s"] / (4 if args.quick else 1)
    windows = rc["windows_s"]
    w_def = float(fs["window_s"])
    tie = float(fs.get("tie_tol_rad_s", 0.0))
    # methods: (key, label, metric name, window); metric names -> per-candidate arrays below
    methods = [("nosel", "不挑（最新帧）", None, None)]
    methods += [(f"trunk_w{w:g}", f"默认度量 {w:g} s", "trunk", w) for w in windows]
    methods += [(f"head_w{w_def:g}", f"+头部关节 {w_def:g} s", "trunk_head", w_def)]
    methods += [(f"fk_w{w:g}", f"相机俯仰+平摆 {w:g} s", "camera_fk", w) for w in windows]
    rep = {"config": fs, "methods": [m_[:2] for m_ in methods], "results": {}}
    tables = {}
    for m in rc["multipliers"]:
        rt.camera.enable_shake(ShakeInjector(sh, seed=0, multiplier=m, dt=dt) if m != 1.0 else None)
        rows = []
        for name in rc["commands"]:
            cmd = sh["stats"]["commands"][name]
            acc = {k: {"w": [], "blur": [], "stale": [], "off": [], "fine": []} for k, *_ in methods}
            for s in seeds:
                if rt.camera.shake is not None:
                    rt.camera.shake.seed = s
                run = record_poses(rt, cmd, s, rc["settle_s"], measure, cands=sc)
                items = sc.items
                ct = np.array([c["t"] for c in items])
                mc = fs["metric"]
                metrics = {"trunk": sc.metric_array({**fs, "metric": {**mc, "source": "trunk_gyro", "head_joint_vel": False}}),
                           "trunk_head": sc.metric_array({**fs, "metric": {**mc, "source": "trunk_gyro", "head_joint_vel": True}}),
                           "camera_fk": sc.metric_array({**fs, "metric": {**mc, "source": "camera_fk", "camera_axes_weight": [1.0, 1.0, 0.0]}})}
                tds = decision_grid(rc["settle_s"] + max(windows), run["t"][-1] - 0.11, rc["stats_decision_hz"], float(fs["camera_fps"]), s)
                for key, _lab, mname, w in methods:
                    times = []
                    for td in tds:
                        if mname is None:
                            sel = select_frame(ct, metrics["trunk"], td, w_def, tie)
                            idx = None if sel is None else sel.latest_index
                        else:
                            sel = select_frame(ct, metrics[mname], td, w, tie)
                            idx = None if sel is None else sel.index
                        if idx is None:
                            continue
                        c = items[idx]
                        a = acc[key]
                        a["w"].append(float(np.linalg.norm(c["cam_w"])))
                        a["blur"].append(float(np.hypot(c["cam_w"][0], c["cam_w"][1]) * e * f_m))
                        a["stale"].append(td - c["t"])
                        a["off"].append(target_offset(items, c["t"], td, rc["target_distance_m"]))
                        times.append(c["t"])
                    acc[key]["fine"].append(errors(run, fine_ms / 1000, one, Km, n, times=times)["attitude"].reshape(len(fine_ms), -1))
            res = {}
            for key, lab, _mn, _w in methods:
                a = acc[key]
                wv, bl, st, of = (np.array(a[k]) for k in ("w", "blur", "stale", "off"))
                thr = threshold_ms(np.concatenate(a["fine"], 1), fine_ms, tcfg["goal"]["p95_m"])
                r = res[key] = {"n": int(len(wv)), "w_p50": float(np.percentile(wv, 50)), "w_p95": float(np.percentile(wv, 95)),
                                "w_max": float(wv.max()), "blur_p50_px": float(np.percentile(bl, 50)), "blur_p95_px": float(np.percentile(bl, 95)),
                                "stale_mean_ms": 1000 * float(st.mean()), "stale_max_ms": 1000 * float(st.max()),
                                "offset_mean_cm": 100 * float(of.mean()), "offset_max_cm": 100 * float(of.max()),
                                "timing_threshold_ms": [float(x) for x in thr]}
                lim = min(r["timing_threshold_ms"])
                rows.append([name, lab, f"{r['w_p50']:.2f} / {r['w_p95']:.2f} / {r['w_max']:.2f}",
                             f"{r['blur_p50_px']:.1f} / {r['blur_p95_px']:.1f}",
                             f"±{lim:.0f}" + ("+" if lim >= rc["fine_max_ms"] else ""),
                             f"{r['stale_mean_ms']:.0f} / {r['stale_max_ms']:.0f}", f"{r['offset_mean_cm']:.1f} / {r['offset_max_cm']:.1f}"])
            rep["results"][f"m{m:g}/{name}"] = res
            d = res[f"trunk_w{w_def:g}"]
            h = res[f"head_w{w_def:g}"]
            print(f"  m {m:g} {name}: |w| p95 {res['nosel']['w_p95']:.2f} -> {d['w_p95']:.2f} (head {h['w_p95']:.2f}); "
                  f"timing ±{min(res['nosel']['timing_threshold_ms']):.0f} -> ±{min(d['timing_threshold_ms']):.0f} (head ±{min(h['timing_threshold_ms']):.0f}) ms; "
                  f"stale {d['stale_mean_ms']:.0f}/{d['stale_max_ms']:.0f} ms")
        tables[m] = rows
    rt.backend.close()

    def agg(m, key, field, f):
        return f([rep["results"][f"m{m:g}/{c}"][key][field] for c in rc["commands"]])

    summ = []
    for m in rc["multipliers"]:
        for key, lab, _mn, _w in methods:
            summ.append([f"×{m:g}", lab, f"{agg(m, key, 'w_p95', max):.2f}", f"{agg(m, key, 'blur_p95_px', max):.1f}",
                         f"±{min(min(rep['results'][f'm{m:g}/{c}'][key]['timing_threshold_ms']) for c in rc['commands']):.0f}",
                         f"{agg(m, key, 'stale_mean_ms', max):.0f} / {agg(m, key, 'stale_max_ms', max):.0f}",
                         f"{agg(m, key, 'offset_mean_cm', max):.1f} / {agg(m, key, 'offset_max_cm', max):.1f}"])
    hdr = ["|ω| p50 / p95 / max rad/s", f"中心模糊 p50 / p95 模型 px（曝光 {rc['exposure_ms']} ms）", "1 m p95 < 5 cm 允许错位 ms",
           "陈旧 均值 / 最大 ms", f"{rc['target_distance_m']:g} m 目标偏移 均值 / 最大 cm"]
    md = [f"# 挑帧 vs 用最新帧（hd1910，{len(seeds)} seed × {measure:g} s；决策每 {1 / rc['stats_decision_hz']:.1f} s 统计一次，"
          f"决策时刻相对相机时钟随机；并列容差 {tie} rad/s）", "",
          "「不挑」= 决策时刻最新的一帧（30 fps，陈旧 0–33 ms）。「默认度量」= 实测躯干陀螺的俯仰 + 横滚角速度（configs/frame_select.yaml 的默认）；"
          "「+头部关节」= 再加头部 4 个关节角速度的模（权重 1，可配置）；「相机俯仰+平摆」= metric.source camera_fk："
          "用躯干陀螺 + 头部关节角速度经头部运动学算出的相机角速度，取俯仰和平摆两轴（画面中心模糊就是这两轴造成的；仿真里它和相机真值一致）。"
          "角速度是相机系真值；模糊 = |ω_xy| × 曝光 × 模型焦距（画面中心）；"
          "允许错位 = 图像 / IMU 时间错多少还能让 1 m 处地面点 p95 < 5 cm（只算姿态错时，同 timing_sensitivity）；"
          f"目标偏移 = 曝光时刻机器人正前方 {rc['target_distance_m']:g} m 的点，到决策时刻在机器人系里挪了多远（陈旧的代价）。", "",
          "## 汇总（各命令里最差的）", "", md_table(["抖动", "方式", "|ω| p95 rad/s", "模糊 p95 px", "允许错位 ms", "陈旧 均值 / 最大 ms",
                                              "目标偏移 均值 / 最大 cm"], summ), ""]
    for m, rows in tables.items():
        md += [f"## 动态抖动 ×{m:g}", "", md_table(["命令", "方式", *hdr], rows), ""]
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:8 + len(summ)]))


if __name__ == "__main__":
    main()
