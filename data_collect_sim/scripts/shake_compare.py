"""Compare a real walking log with the simulated shake (phase 3 supplement, step 2.2).

    uv run python scripts/shake_compare.py real_walk.csv [--sim outputs/hd1910/shake/sim.json]
    uv run python scripts/shake_compare.py --self-test          # synthetic "real" log, known scale 1.5

Input format and recording procedure: docs/real_walk_log.md (CSV or parquet: t, segment, cmd_vx /
cmd_vy / cmd_wz, the IMU quaternion and / or gyro as the robot reports them, optional 14 joint
encoder columns). Per segment (first settle_s dropped): trunk pitch / roll relative to gravity
(IMU, SFLP decode with the calibrated mount), trunk angular speed, and -- when joint columns are
present -- the camera pitch / roll from head forward kinematics; the same statistics as
scripts/shake_stats.py (std, peak-to-peak, main frequency, gait-band RMS). Side by side with
sim.json; the real / sim ratio of the gait-band RMS over the walking segments gives the suggested
injection multiplier range (configs/shake.yaml multiplier_range) so that the simulation covers the
robot. Assumption (stated in the report): the camera's extra shake scales like the trunk's.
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

from duckrt.config import CONFIG_DIR, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.imu import make_imu  # noqa: E402
from duckrt.shake import band_scale, rate_stats, series_stats  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

SEG_TO_SIM = {"stand": "stand", "vx0.2": "vx_0.2", "vx0.3": "vx_0.3", "turn+0.6": "turn_+0.6", "turn-0.6": "turn_-0.6",
              "vx0.15": "vx_0.15", "vx0.4": "vx_0.4"}


def read_table(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        t = pq.read_table(path)
        return {c: np.asarray(t.column(c).to_pylist(), dtype=object if c == "segment" else float) for c in t.column_names}
    import csv

    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    return {c: np.array([r[c] for r in rows], dtype=object if c == "segment" else float) for c in cols}


def euler_zyx(q) -> tuple[float, float, float]:
    w, x, y, z = q
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return pitch, roll, yaw


def quat_zyx(yaw: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    cy, sy, cp, sp, cr, sr = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(p / 2), math.sin(p / 2), math.cos(r / 2), math.sin(r / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def analyse(log: dict, cfg: dict, joints_fk=True) -> dict:
    sh = load_yaml(CONFIG_DIR / "shake.yaml")
    band = (sh["band_rel"][0] * sh["gait_freq_hz"], sh["band_rel"][1] * sh["gait_freq_hz"])
    imu = make_imu(load_sim_cfg(robot="hd1910")["robot"])
    t = log["t"]
    seg = log["segment"]
    has_q = all(f"imu_q{c}" in log for c in "wxyz")
    has_g = all(f"gyro_{c}" in log for c in "xyz")
    from duckrt.upstream import OBSERVATION_DOF_ORDER

    has_j = joints_fk and all(n in log for n in OBSERVATION_DOF_ORDER)
    kin = None
    if has_j and has_q:
        from real_ground_check import Kinematics
        from duckrt.evaluation import cam_angles
        kin = Kinematics()
    out = {}
    settle = cfg["settle_s"]
    for name in dict.fromkeys(seg):
        idx = np.nonzero(seg == name)[0]
        tt = t[idx]
        keep = idx[tt >= tt[0] + settle]
        if len(keep) < 32:
            continue
        fs = 1.0 / np.median(np.diff(t[keep]))
        r = {"n": int(len(keep)), "fs_hz": float(fs), "duration_s": float(t[keep][-1] - t[keep][0])}
        if has_q:
            pr = np.array([euler_zyx(imu.body_quat(np.array([log[f"imu_q{c}"][i] for c in "wxyz"])))[:2] for i in keep])
            r["trunk_pitch"] = series_stats(pr[:, 0], fs, band)
            r["trunk_roll"] = series_stats(pr[:, 1], fs, band)
        if has_g:
            gb = np.array([imu.obs_gyro(np.array([log[f"gyro_{c}"][i] for c in "xyz"])) for i in keep])
            r["trunk_w"] = rate_stats(gb)
        if kin is not None:
            cam = []
            for i in keep[:: max(1, int(round(fs / 50)))]:
                kin.set_pose({n: log[n][i] for n in OBSERVATION_DOF_ORDER}, [log[f"imu_q{c}"][i] for c in "wxyz"])
                cam.append(cam_angles(kin.T_world_cam()))
            cam = np.array(cam)
            fsc = fs / max(1, int(round(fs / 50)))
            r["cam_pitch"] = series_stats(cam[:, 0], fsc, band)
            r["cam_roll"] = series_stats(cam[:, 1], fsc, band)
        out[str(name)] = r
    return out


def compare(real: dict, sim: dict, cfg: dict) -> tuple[list, dict]:
    rows, ratios = [], []
    for seg, r in real.items():
        sname = SEG_TO_SIM.get(seg)
        s = sim["commands"].get(sname) if sname else None
        row = [seg, sname or "—"]
        for ax in ("trunk_pitch", "trunk_roll", "cam_pitch", "cam_roll"):
            if ax in r and s is not None and ax in s:
                ra = r[ax]["gait_rms"] / max(s[ax]["gait_rms"], 1e-9)
                row.append(f"{s[ax]['gait_rms']:.2f} / {r[ax]['gait_rms']:.2f} (×{ra:.2f})")
                if seg != "stand" and ax.startswith("trunk") and seg in SEG_TO_SIM:
                    ratios.append(ra)
            elif ax in r:
                row.append(f"— / {r[ax]['gait_rms']:.2f}")
            else:
                row.append("—")
        row.append(f"{r['trunk_roll']['main_hz']:.2f}" if "trunk_roll" in r else "—")
        rows.append(row)
    sug = None
    if ratios:
        lo, hi = min(ratios) / cfg["margin"], max(ratios) * cfg["margin"]
        sug = {"multiplier_range": [round(max(cfg["clip"][0], lo), 2), round(min(cfg["clip"][1], hi), 2)],
               "ratios": [round(x, 3) for x in ratios]}
    return rows, sug


def self_test(out: Path, cfg: dict) -> Path:
    """A synthetic 'real' log from the simulator: trunk pitch / roll gait band x scale + noise."""
    from duckrt.config import load_camera_cfg
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime
    from duckrt.upstream import OBSERVATION_DOF_ORDER

    st = cfg["self_test"]
    sh = load_yaml(CONFIG_DIR / "shake.yaml")
    rt = SimRuntime(load_sim_cfg(), camera_cfg=load_camera_cfg(), seed=0)
    b = rt.backend
    cols = {k: [] for k in ["t", "segment", "cmd_vx", "cmd_vy", "cmd_wz", "pitch", "roll", "yaw", "wx", "wy", "wz"] + OBSERVATION_DOF_ORDER}
    for seg, (cmd, dur) in st["segments"].items():
        rt.reset(seed=0)
        nxt = 0.0
        t0 = len(cols["t"]) * 0.02
        while rt.t < dur - 1e-9:
            if rt.t >= nxt - 1e-9:
                rt.send(Mode.STAND if not any(cmd) else Mode.WALK_FLAT, cmd)
                nxt += rt.upper_period
            rt.tick()
            p, r, y = euler_zyx(b.base_quat())
            w = b.base_ang_vel_body()
            for k, v in zip(["t", "segment", "cmd_vx", "cmd_vy", "cmd_wz", "pitch", "roll", "yaw", "wx", "wy", "wz"],
                            [t0 + rt.t, seg, *cmd, p, r, y, *w]):
                cols[k].append(v)
            for n, q in zip(OBSERVATION_DOF_ORDER, b.joint_pos()):
                cols[n].append(q)
    k, fs = st["scale"], 50.0
    band = (sh["band_rel"][0] * sh["gait_freq_hz"], sh["band_rel"][1] * sh["gait_freq_hz"])
    rng = np.random.default_rng(0)
    seg = np.array(cols["segment"], dtype=object)
    imu = make_imu(load_sim_cfg()["robot"])
    P, R, Y = (np.array(cols[c], float) for c in ("pitch", "roll", "yaw"))
    W = np.stack([np.array(cols[c], float) for c in ("wx", "wy", "wz")], -1)
    for name in dict.fromkeys(seg):
        i = seg == name
        P[i] = band_scale(P[i], fs, *band, k) + rng.normal(0, st["noise_deg"], i.sum())
        R[i] = band_scale(R[i], fs, *band, k) + rng.normal(0, st["noise_deg"], i.sum())
        for a in (0, 1):
            W[i, a] = band_scale(W[i, a], fs, *band, k) + rng.normal(0, st["noise_rad_s"], i.sum())
    import csv

    p = out / "fake_real_walk.csv"
    names = ["t", "segment", "cmd_vx", "cmd_vy", "cmd_wz", "imu_qw", "imu_qx", "imu_qy", "imu_qz", "gyro_x", "gyro_y", "gyro_z"]
    with open(p, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(names)
        for j in range(len(cols["t"])):
            qs = imu.sensor_quat(quat_zyx(Y[j], P[j], R[j]))
            gs = imu.sensor_gyro(W[j])
            wr.writerow([f"{cols['t'][j]:.4f}", seg[j], *cols["cmd_vx"][j:j + 1], cols["cmd_vy"][j], cols["cmd_wz"][j],
                         *[f"{v:.7f}" for v in qs], *[f"{v:.6f}" for v in gs]])
    rt.backend.close()
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", type=Path)
    ap.add_argument("--sim", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    set_robot("hd1910")
    cfg = load_yaml(CONFIG_DIR / "shake_compare.yaml")
    out = args.out or output_dir("hd1910", "shake", "compare")
    out.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        args.log = self_test(out, cfg)
    if args.log is None:
        ap.error("give a log or --self-test")
    sim = json.loads((args.sim or output_dir("hd1910", "shake") / "sim.json").read_text())
    real = analyse(read_table(args.log), cfg)
    rows, sug = compare(real, sim, cfg)
    rep = {"log": str(args.log), "real": real, "suggestion": sug}
    title = "自测（合成的'真机'记录，躯干步态频段 ×" + f"{cfg['self_test']['scale']:g}）" if args.self_test else f"真机记录 {args.log.name}"
    md = [f"# shake_compare：{title}", "",
          md_table(["段", "仿真命令", "躯干俯仰 步态 RMS ° 仿真 / 真机", "躯干横滚", "相机俯仰（需关节列）", "相机横滚", "真机横滚主频 Hz"], rows), ""]
    if "vx0.1" in real and "trunk_roll" in real["vx0.1"]:
        g = real["vx0.1"]["trunk_roll"]["gait_rms"]
        steps = g > cfg["step_detect_roll_gait_rms_deg"]
        rep["vx0.1_steps"] = bool(steps)
        md += [f"vx 0.1 是否迈步：**{'是' if steps else '否'}**（躯干横滚步态 RMS {g:.2f}°，阈值 {cfg['step_detect_roll_gait_rms_deg']}°；仿真里不迈步）。", ""]
    if sug:
        md += [f"建议的抖动注入倍数范围：**{sug['multiplier_range']}**（行走段的真机 / 仿真躯干步态 RMS 比 {sug['ratios']}，"
               f"两端各留 ×{cfg['margin']} 余量）。假设：相机的额外抖动和躯干按同一比例变化。写进 configs/shake.yaml multiplier_range。"]
    if args.self_test:
        got = sug["ratios"] if sug else []
        ok = bool(got) and all(abs(r / cfg["self_test"]["scale"] - 1) <= cfg["self_test"]["tolerance"] for r in got)
        rep["self_test_pass"] = ok
        md += ["", f"自测：找回的比例 {got}，设定 {cfg['self_test']['scale']}，容差 {cfg['self_test']['tolerance']:.0%} → **{'PASS' if ok else 'FAIL'}**"]
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if args.self_test:
        sys.exit(0 if rep["self_test_pass"] else 1)


if __name__ == "__main__":
    main()
