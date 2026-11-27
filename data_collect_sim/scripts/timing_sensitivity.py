"""Ground-point error from image / IMU time misalignment (phase 3 supplement, step 3.2).

    uv run python scripts/timing_sensitivity.py [--frame-select]   # -> outputs/hd1910/timing/report.{md,json}

The image is exposed at t; the robot back-projects a pixel to the floor with the camera pose of
t + delta (configs/timing.yaml offsets_ms). Ground points at the configured distances straight
ahead of (and beside) the camera at t: project with the true pose -> pixel -> back-project with the
shifted pose -> floor; error = horizontal distance to the true point. Two cases:
  attitude  only the IMU / head-kinematics part is mistimed: camera pitch / roll and height from
            t + delta, heading and floor position from t (the target is expressed relative to the
            robot at the image time) -- the one image / IMU alignment is about;
  full      the whole pose of t + delta (also the robot's own motion: as if the image were used as
            if it were taken at t + delta).
Per command (stand / walking / turning) and dynamic shake multiplier (1.0, 2.0): p50 / p95 by
distance, the fraction of points visible in the model crop, and the largest |delta| keeping the
1 m p95 below 5 cm (fine grid). Poses between policy ticks: rotation slerp + linear position.
--frame-select: also at decisions (configs/frame_select.yaml window, evaluated every 0.1 s): the
selected frame vs the latest frame (no selection); poses from the ticks and the 30 fps candidates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.shake import ShakeInjector  # noqa: E402
from duckrt.testing import md_table  # noqa: E402


def record_poses(rt, cmd, seed, settle_s, measure_s, per_tick=None, cands=None) -> dict:
    rt.reset(seed=seed)
    if cands is not None:
        cands.reset()
    ts, Ts, extra = [], [], []
    nxt = 0.0
    while rt.t < settle_s + measure_s - 1e-9:
        if rt.t >= nxt - 1e-9:
            rt.send(Mode.STAND if not any(cmd) else Mode.WALK_FLAT, cmd)
            nxt += rt.upper_period
        rt.tick()
        ts.append(rt.t)
        Ts.append(rt.camera.extrinsics().T_world_cam.copy())
        if per_tick is not None:
            extra.append(per_tick(rt))
    ts, Ts = np.array(ts), np.array(Ts)
    if cands is not None and cands.items:                # merge the candidate poses (true, at substeps)
        ct = np.array([c["t"] for c in cands.items])
        ts = np.concatenate([ts, ct])
        Ts = np.concatenate([Ts, np.array([c["T_world_cam"] for c in cands.items])])
        ts, ui = np.unique(np.round(ts, 9), return_index=True)
        Ts = Ts[ui]
    return {"t": ts, "T": Ts, "extra": extra, "t0": settle_s}


def decision_grid(t0: float, t_end: float, rate_hz: float, fps: float, seed: int) -> np.ndarray:
    """Decision instants every 1 / rate_hz, each jittered by U(0, 1 / fps): the control loop is not locked
    to the camera clock (the latest frame is 0-33 ms old)."""
    base = np.arange(t0, t_end - 1.0 / fps, 1.0 / rate_hz)
    return base + np.random.default_rng([seed, 31]).uniform(0.0, 1.0 / fps, len(base))


def decision_pairs(cands, t0: float, t_end: float, fs_cfg: dict, window_s: float, rate_hz: float, seed: int = 0):
    """(selected times, latest times, selections) for decisions every 1 / rate_hz in [t0 + window, t_end]."""
    from duckrt.frame_select import select_frame

    t, m = cands.arrays()
    sel, lat, out = [], [], []
    for td in decision_grid(t0 + window_s, t_end, rate_hz, float(fs_cfg["camera_fps"]), seed):
        s = select_frame(t, m, td, window_s, float(fs_cfg.get("tie_tol_rad_s", 0.0)))
        if s is None:
            continue
        sel.append(s.t)
        lat.append(float(t[s.latest_index]))
        out.append((td, s))
    return sel, lat, out


def _log(R):
    v, _ = cv2.Rodrigues(R)
    return v.ravel()


def _exp(v):
    R, _ = cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))
    return R


def interp_T(t: np.ndarray, T: np.ndarray, tq: float) -> np.ndarray:
    i = int(np.clip(np.searchsorted(t, tq) - 1, 0, len(t) - 2))
    s = (tq - t[i]) / (t[i + 1] - t[i])
    out = np.eye(4)
    out[:3, :3] = T[i, :3, :3] @ _exp(s * _log(T[i, :3, :3].T @ T[i + 1, :3, :3]))
    out[:3, 3] = (1 - s) * T[i, :3, 3] + s * T[i + 1, :3, 3]
    return out


def heading(R: np.ndarray) -> float:
    f = R[:, 2]
    return float(np.arctan2(f[1], f[0]))


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ground_points(T: np.ndarray, dists, lats) -> np.ndarray:
    psi = heading(T[:3, :3])
    f, l = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
    c = T[:2, 3]
    return np.array([[*(c + d * f + y * l), 0.0] for d in dists for y in lats])


def backproject_error(P: np.ndarray, T_true: np.ndarray, T_used: np.ndarray, miss: float) -> np.ndarray:
    rc = (P - T_true[:3, 3]) @ T_true[:3, :3]          # rays in the camera frame (pixel directions)
    rw = rc @ T_used[:3, :3].T
    c = T_used[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -c[2] / rw[:, 2]
    hit = (rw[:, 2] < 0) & (lam > 0)
    Q = c[None, :] + lam[:, None] * rw
    err = np.where(hit, np.linalg.norm(Q[:, :2] - P[:, :2], axis=1), miss)
    return np.minimum(err, miss)


def attitude_only(T_t: np.ndarray, T_d: np.ndarray) -> np.ndarray:
    """pitch / roll / height from T_d, heading and floor position from T_t."""
    out = np.eye(4)
    out[:3, :3] = Rz(heading(T_t[:3, :3]) - heading(T_d[:3, :3])) @ T_d[:3, :3]
    out[:3, 3] = [T_t[0, 3], T_t[1, 3], T_d[2, 3]]
    return out


def visible(P: np.ndarray, T: np.ndarray, Km: np.ndarray, n: int) -> np.ndarray:
    rc = (P - T[:3, 3]) @ T[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = Km[0, 0] * rc[:, 0] / rc[:, 2] + Km[0, 2]
        v = Km[1, 1] * rc[:, 1] / rc[:, 2] + Km[1, 2]
    return (rc[:, 2] > 0) & (u >= -0.5) & (u <= n - 0.5) & (v >= -0.5) & (v <= n - 0.5)


def errors(run: dict, deltas_s, cfg, Km, n, times=None) -> dict:
    """{mode: array (n_delta, n_samples, n_points)}, visibility (n_samples, n_points)."""
    t, T = run["t"], run["T"]
    if times is None:
        times = [tt for tt in t if run["t0"] <= tt <= t[-1] - 0.11]
    dists, lats = cfg["distances_m"], cfg["lateral_m"]
    out = {"attitude": np.zeros((len(deltas_s), len(times), len(dists) * len(lats))),
           "full": np.zeros((len(deltas_s), len(times), len(dists) * len(lats)))}
    vis = np.zeros((len(times), len(dists) * len(lats)), bool)
    for j, tq in enumerate(times):
        Tt = interp_T(t, T, tq)
        P = ground_points(Tt, dists, lats)
        vis[j] = visible(P, Tt, Km, n)
        for i, d in enumerate(deltas_s):
            Td = interp_T(t, T, tq + d)
            out["full"][i, j] = backproject_error(P, Tt, Td, cfg["miss_error_m"])
            out["attitude"][i, j] = backproject_error(P, Tt, attitude_only(Tt, Td), cfg["miss_error_m"])
    return {**out, "vis": vis}


def by_distance(e: np.ndarray, cfg) -> np.ndarray:
    """(n_delta, n_samples, n_points) -> (n_delta, n_dist, n_samples * n_lat)."""
    nd, nl = len(cfg["distances_m"]), len(cfg["lateral_m"])
    return e.reshape(e.shape[0], e.shape[1], nd, nl).transpose(0, 2, 1, 3).reshape(e.shape[0], nd, -1)


def threshold_ms(run_errs_fine: np.ndarray, deltas_fine_ms: np.ndarray, goal_m: float) -> tuple[float, float]:
    """Largest delta (each sign) such that p95 stays < goal for all |delta'| <= delta. run_errs_fine: (n_delta, N)."""
    p95 = np.percentile(run_errs_fine, 95, axis=1)
    res = []
    for sgn in (1, -1):
        best = 0.0
        for d in sorted(deltas_fine_ms[np.sign(deltas_fine_ms) == sgn], key=abs):
            if p95[list(deltas_fine_ms).index(d)] < goal_m:
                best = abs(d)
            else:
                break
        res.append(best)
    return res[0], res[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame-select", action="store_true", help="also evaluate at frame_select decision frames (step 4)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    set_robot("hd1910")
    cfg = load_yaml(CONFIG_DIR / "timing.yaml")
    sh = load_yaml(CONFIG_DIR / "shake.yaml")
    out = output_dir("hd1910", "timing")
    pp = Preprocess()
    Km, n = pp.K_model, pp.model_size
    deltas_ms = np.array(cfg["offsets_ms"], float)
    gmax = max(abs(deltas_ms))
    fine_ms = np.arange(-gmax, gmax + 1e-9, cfg["fine_step_ms"])
    fine_ms = fine_ms[fine_ms != 0]
    gi = cfg["distances_m"].index(cfg["goal"]["distance_m"])
    rt = SimRuntime(load_sim_cfg(), camera_cfg=load_camera_cfg(), seed=0)
    dt = rt.policies["walk_flat"].period
    seeds = list(range(1 if args.quick else cfg["seeds"]))
    sc = None
    if args.frame_select:
        from duckrt.frame_select import SimCandidates

        fs_cfg = load_yaml(CONFIG_DIR / "frame_select.yaml")
        sc = SimCandidates(rt, fs_cfg)
    rep = {"config": cfg, "results": {}}
    rows_main, rows_thr = [], []
    for m in cfg["multipliers"]:
        rt.camera.enable_shake(ShakeInjector(sh, seed=0, multiplier=m, dt=dt) if m != 1.0 else None)
        for name in cfg["commands"]:
            cmd = sh["stats"]["commands"][name]
            acc = {"attitude": [], "full": [], "vis": [], "att_fine": []}
            acc_sel = {"sel": [], "nosel": [], "sel_fine": [], "nosel_fine": []} if args.frame_select else None
            for s in seeds:
                if rt.camera.shake is not None:
                    rt.camera.shake.seed = s
                run = record_poses(rt, cmd, s, cfg["settle_s"], cfg["measure_s"] / (2 if args.quick else 1), cands=sc)
                e = errors(run, deltas_ms / 1000, cfg, Km, n)
                acc["attitude"].append(by_distance(e["attitude"], cfg))
                acc["full"].append(by_distance(e["full"], cfg))
                acc["vis"].append(e["vis"].reshape(len(e["vis"]), len(cfg["distances_m"]), -1).transpose(1, 0, 2).reshape(len(cfg["distances_m"]), -1))
                one = {**cfg, "distances_m": [cfg["goal"]["distance_m"]]}
                acc["att_fine"].append(errors(run, fine_ms / 1000, one, Km, n)["attitude"].reshape(len(fine_ms), -1))
                if args.frame_select:
                    ts_sel, ts_lat, _ = decision_pairs(sc, run["t0"], run["t"][-1] - 0.11, fs_cfg, fs_cfg["window_s"],
                                                       fs_cfg["report"]["stats_decision_hz"], seed=s)
                    for key, times in (("sel", ts_sel), ("nosel", ts_lat)):
                        acc_sel[key].append(by_distance(errors(run, deltas_ms / 1000, cfg, Km, n, times=times)["attitude"], cfg))
                        acc_sel[key + "_fine"].append(errors(run, fine_ms / 1000, one, Km, n, times=times)["attitude"].reshape(len(fine_ms), -1))
            att = np.concatenate(acc["attitude"], 2)
            full = np.concatenate(acc["full"], 2)
            vis = np.concatenate(acc["vis"], 1).mean(1)
            fine = np.concatenate(acc["att_fine"], 1)
            thr = threshold_ms(fine, fine_ms, cfg["goal"]["p95_m"])
            res = {"p50_attitude": np.percentile(att, 50, axis=2).tolist(), "p95_attitude": np.percentile(att, 95, axis=2).tolist(),
                   "p50_full": np.percentile(full, 50, axis=2).tolist(), "p95_full": np.percentile(full, 95, axis=2).tolist(),
                   "visible_fraction": vis.tolist(), "threshold_ms_pos_neg": thr}
            if args.frame_select:
                for key in ("sel", "nosel"):
                    a_ = np.concatenate(acc_sel[key], 2)
                    f_ = np.concatenate(acc_sel[key + "_fine"], 1)
                    res[key] = {"p95_attitude": np.percentile(a_, 95, axis=2).tolist(),
                                "threshold_ms_pos_neg": threshold_ms(f_, fine_ms, cfg["goal"]["p95_m"])}
            rep["results"][f"m{m:g}/{name}"] = res
            p95 = np.array(res["p95_attitude"])
            for k, dms in enumerate(deltas_ms):
                if dms <= 0:
                    continue
                kneg = list(deltas_ms).index(-dms)
                rows_main.append([f"×{m:g}", name, f"{dms:+.0f} / {-dms:+.0f}",
                                  *[f"{100 * p95[k, j]:.1f} / {100 * p95[kneg, j]:.1f}" for j in range(len(cfg["distances_m"]))],
                                  f"{100 * np.array(res['p95_full'])[k, gi]:.1f}"])
            row = [f"×{m:g}", name, f"+{thr[0]:.0f} / −{thr[1]:.0f}", " / ".join(f"{v:.0%}" for v in vis)]
            if args.frame_select:
                tn, ts = res["nosel"]["threshold_ms_pos_neg"], res["sel"]["threshold_ms_pos_neg"]
                row.insert(3, f"+{tn[0]:.0f} / −{tn[1]:.0f}")
                row.insert(4, f"+{ts[0]:.0f} / −{ts[1]:.0f}")
            rows_thr.append(row)
            print(f"  m {m:g} {name}: 1 m p95 @ +-33 ms {100 * p95[list(deltas_ms).index(33), gi]:.1f}/{100 * p95[list(deltas_ms).index(-33), gi]:.1f} cm; "
                  f"threshold +{thr[0]:.0f}/-{thr[1]:.0f} ms")
    rt.backend.close()
    walk = [k for k in rep["results"] if "/stand" not in k]
    worst = {m: min(min(rep["results"][k]["threshold_ms_pos_neg"]) for k in walk if k.startswith(f"m{m:g}/")) for m in cfg["multipliers"]}
    rep["conclusion_ms"] = worst
    if args.frame_select:
        rep["conclusion_fs_ms"] = {m: [min(min(rep["results"][k][key]["threshold_ms_pos_neg"]) for k in walk if k.startswith(f"m{m:g}/"))
                                       for key in ("nosel", "sel")] for m in cfg["multipliers"]}
    dh = " / ".join(f"{d:g} m" for d in cfg["distances_m"])
    md = [f"# 图像 / IMU 时间错位的地面点误差（hd1910，{len(seeds)} seed × {cfg['measure_s']:g} s，每个策略步一个样本）", "",
          "图像在 t 曝光，反投影用 t + δ 的相机位姿。地面点在相机水平正前方（和左右各 0.25 m）。"
          "**attitude**：只有 IMU / 头部运动学那部分错时（俯仰、横滚、高度取 t + δ，朝向和平面位置取 t）——这就是图像 / IMU 对齐的问题；"
          "**full**：整个位姿取 t + δ（还包括机器人自身移动）。误差 = 反投影点和真值的水平距离；射线打不到地面记 10 m。", "",
          f"## 结论：1 m 处 p95 < {100 * cfg['goal']['p95_m']:.0f} cm 允许的最大错位（attitude，所有行走 / 转向命令里最差的）", "",
          *[f"- 动态抖动 ×{m:g}：**±{v:.0f} ms**" for m, v in worst.items()], "",
          *([f"挑帧（窗口 {fs_cfg['window_s']} s，按 {fs_cfg['report']['stats_decision_hz']} Hz 统计决策）：决策时用最新帧（不挑）vs 挑的帧：",
             *[f"- 动态抖动 ×{m:g}：不挑 **±{v[0]:.0f} ms** → 挑帧 **±{v[1]:.0f} ms**" for m, v in rep['conclusion_fs_ms'].items()], ""]
            if args.frame_select else []),
          md_table(["抖动", "命令", "允许错位 +δ / −δ ms（每个策略步）", *(["决策·不挑", "决策·挑帧"] if args.frame_select else []),
                    f"模型视野内比例（{dh}）"], rows_thr), "",
          f"## p95 误差 cm（attitude；+δ / −δ），按距离 {dh}；最后一列 full 1 m", "",
          md_table(["抖动", "命令", "δ ms", *[f"{d:g} m" for d in cfg["distances_m"]], "full 1 m"], rows_main), "",
          "p50 和 full 的全部数值在 report.json。0.3 m 的点行走时大多在模型视野外（截取下沿约 0.4 m），误差照几何算。"]
    tag = "report_frame_select" if args.frame_select else "report"
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
