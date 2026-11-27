"""Image / IMU clock offset from a walking recording (phase 3 supplement, step 3.3).

    uv run python scripts/real_sync_check.py --frames DIR --frame-times frames.csv --imu imu.csv [--raw]
    uv run python scripts/real_sync_check.py --self-test     # sim recording, frames stamped 40 ms late

Capture procedure and the clocks to record: docs/real_camera_check.md "图像 / IMU 时间对齐".

Inputs
  frames       image files; frame-times CSV with columns `file, t` (t = the frame's timestamp on the
               clock to be checked, e.g. mediad's captured_at, seconds). --raw: 1280x720 raw-tap frames
               (undistorted + rotated upright with the calibration here); otherwise already upright.
  imu          CSV: t (same clock as the IMU samples' own timestamps), gyro_x / gyro_y / gyro_z (sensor
               frame, rad/s, as the robot reports them), optional joint encoder columns (names as the
               policy card; the four head joints are what matter).
Method
  1. camera rotation between consecutive frames from tracked features: Shi-Tomasi + pyramidal LK with
     a forward-backward check, bearing vectors through the upright intrinsics, 2-point RANSAC +
     Kabsch (pure rotation; the walking translation is ~1 cm per frame and mostly low-frequency);
     omega_img = log(dR) / dt, camera (OpenCV) frame, at the pair's mid time.
  2. gyro into the camera frame: trunk gyro (duckrt.imu decode) rotated by the trunk -> camera rotation
     from head forward kinematics (encoder columns, else the standing pose), plus the head joints' own
     rotation rate (finite differences of that rotation).
  3. for every lag L: the gyro averaged over each frame pair's interval shifted by -L (an exact box
     filter through the running integral), both high-passed (1 s moving average removed), normalised
     correlation summed over the 3 axes; the peak (parabolic refinement) is the offset:
         image timestamp = true exposure (image centre) + offset, in the IMU clock.
     Uncertainty: the same on 8 s windows (4 s hop): spread and standard error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.imu import make_imu  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

HEAD = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]


# -- 1. rotation from images ---------------------------------------------------------------------
def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R minimising sum |b - R a|^2 (rows are unit vectors)."""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def rotation_between(g0, g1, K, mask, cfg, rng) -> tuple[np.ndarray | None, int]:
    p0 = cv2.goodFeaturesToTrack(g0, cfg["max_features"], 0.01, cfg["min_distance_px"], mask=mask)
    if p0 is None or len(p0) < cfg["min_inliers"]:
        return None, 0
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < cfg["fb_max_px"])
    a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if len(a) < cfg["min_inliers"]:
        return None, int(len(a))
    Kinv = np.linalg.inv(K)

    def bear(p):
        v = np.c_[p, np.ones(len(p))] @ Kinv.T
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    A, B = bear(a), bear(b)
    thr = cfg["ransac_px"] / K[0, 0]
    best = None
    for _ in range(cfg["ransac_iters"]):
        i = rng.choice(len(A), 2, replace=False)
        R = kabsch(A[i], B[i])
        inl = np.linalg.norm(B - A @ R.T, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < cfg["min_inliers"]:
        return None, int(best.sum())
    R = kabsch(A[best], B[best])
    inl = np.linalg.norm(B - A @ R.T, axis=1) < thr
    return kabsch(A[inl], B[inl]), int(inl.sum())


def image_rates(files: list[Path], t: np.ndarray, raw: bool, cfg: dict, pp: Preprocess):
    """omega (camera OpenCV frame) for each consecutive pair: (t0, t1, omega (3,), n_inliers)."""
    W = cfg["work_width"]
    K = pp.K_upright_at(W)
    H = int(round(W * pp.up_h / pp.up_w))
    mask = None
    if raw:
        white = np.full((pp.raw_h, pp.raw_w, 3), 255, np.uint8)
        valid = cv2.resize(pp.raw_to_upright(white)[..., 0], (W, H), interpolation=cv2.INTER_AREA) > 250
        mask = cv2.erode(valid.astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    rng = np.random.default_rng(0)
    out = []
    prev = None
    for k, f in enumerate(files):
        img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        if raw:
            img = pp.raw_to_upright(img)
        g = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            R, n = rotation_between(prev, g, K, mask, cfg, rng)
            dt = t[k] - t[k - 1]
            if R is not None and dt > 0:
                # b1 = R b0  ->  camera rotated by R^T (camera frame): omega = log(R^T) / dt
                v, _ = cv2.Rodrigues(R.T)
                out.append((t[k - 1], t[k], v.ravel() / dt, n))
            else:
                out.append((t[k - 1], t[k], np.full(3, np.nan), n))
        prev = g
    return out


# -- 2. gyro in the camera frame -----------------------------------------------------------------
def gyro_in_camera(imu_log: dict, has_joints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from real_ground_check import Kinematics

    kin = Kinematics()
    imu = make_imu(load_sim_cfg(robot="hd1910")["robot"])
    trunk = kin.m.body(kin.cfg["robot"]["trunk_body"]).id
    level = imu.sensor_quat(np.array([1.0, 0.0, 0.0, 0.0]))
    t = imu_log["t"]
    mj_to_cv = np.diag([1.0, -1.0, -1.0])
    Rtc = []
    for i in range(len(t)):
        kin.set_pose({n: imu_log[n][i] for n in has_joints}, level)
        Rtc.append(kin.d.xmat[trunk].reshape(3, 3).T @ kin.d.cam_xmat[kin.cid].reshape(3, 3) @ mj_to_cv)
    Rtc = np.array(Rtc)
    w_trunk = np.array([imu.obs_gyro(np.array([imu_log["gyro_x"][i], imu_log["gyro_y"][i], imu_log["gyro_z"][i]])) for i in range(len(t))])
    w = np.einsum("nji,nj->ni", Rtc, w_trunk)             # R_tc^T w_trunk
    if has_joints:
        rel = np.zeros_like(w)
        for i in range(len(t)):
            a, b = max(i - 1, 0), min(i + 1, len(t) - 1)
            v, _ = cv2.Rodrigues(Rtc[a].T @ Rtc[b])
            rel[i] = v.ravel() / (t[b] - t[a])
        w = w + rel
    return t, w


# -- 3. correlation --------------------------------------------------------------------------------
def highpass(x: np.ndarray, n: int) -> np.ndarray:
    k = np.ones(n) / n
    pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    return x - np.stack([np.convolve(pad[:, a], k, mode="valid") for a in range(x.shape[1])], 1)


def correlate(pairs, t_imu, w_imu, lags_s, hp_n) -> np.ndarray:
    t0 = np.array([p[0] for p in pairs])
    t1 = np.array([p[1] for p in pairs])
    x = np.array([p[2] for p in pairs])
    good = np.all(np.isfinite(x), 1)
    # running integral of the gyro
    I = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (w_imu[1:] + w_imu[:-1]) * np.diff(t_imu)[:, None], 0)])

    def integ(tq):
        return np.stack([np.interp(tq, t_imu, I[:, a]) for a in range(3)], 1)

    xg = x.copy()
    xg[~good] = 0.0
    xh = highpass(np.where(good[:, None], x, np.nanmean(x[good], 0)), hp_n)
    out = np.full(len(lags_s), np.nan)
    for j, L in enumerate(lags_s):
        a, b = t0 - L, t1 - L
        inside = good & (a >= t_imu[0]) & (b <= t_imu[-1])
        if inside.sum() < 30:
            continue
        y = (integ(b) - integ(a)) / (b - a)[:, None]
        yh = highpass(y, hp_n)
        xs, ys = xh[inside], yh[inside]
        out[j] = float((xs * ys).sum() / np.sqrt((xs ** 2).sum() * (ys ** 2).sum()))
    return out


def peak(lags_s, c) -> tuple[float, float]:
    j = int(np.nanargmax(c))
    if 0 < j < len(c) - 1 and np.all(np.isfinite(c[j - 1:j + 2])):
        d = c[j - 1] - 2 * c[j] + c[j + 1]
        dj = 0.5 * (c[j - 1] - c[j + 1]) / d if d != 0 else 0.0
    else:
        dj = 0.0
    step = lags_s[1] - lags_s[0]
    return float(lags_s[j] + dj * step), float(c[j])


def analyse(files, t_frames, imu_log, raw: bool, cfg: dict, out: Path) -> dict:
    pp = Preprocess()
    from duckrt.upstream import OBSERVATION_DOF_ORDER

    joints = [n for n in OBSERVATION_DOF_ORDER if n in imu_log]
    pairs = image_rates(files, t_frames, raw, cfg, pp)
    t_imu, w_imu = gyro_in_camera(imu_log, joints)
    lags = np.arange(-cfg["max_lag_ms"], cfg["max_lag_ms"] + 1e-9, cfg["lag_step_ms"]) / 1000
    fps = 1.0 / np.median(np.diff(t_frames))
    hp_n = max(3, int(round(cfg["highpass_s"] * fps)) | 1)
    c = correlate(pairs, t_imu, w_imu, lags, hp_n)
    off, cmax = peak(lags, c)
    # per axis (sign / mount sanity)
    per_axis = {}
    for a, name in enumerate("xyz"):
        pa = [(p[0], p[1], np.where(np.arange(3) == a, p[2], 0.0), p[3]) for p in pairs]
        ca = correlate(pa, t_imu, w_imu * (np.arange(3) == a), lags, hp_n)
        per_axis[name] = float(np.interp(off, lags, ca))
    # windows
    wins = []
    tm = np.array([0.5 * (p[0] + p[1]) for p in pairs])
    s = tm[0]
    while s + cfg["window_s"] <= tm[-1] + 1e-9:
        sel = [p for p, tt in zip(pairs, tm) if s <= tt < s + cfg["window_s"]]
        cw = correlate(sel, t_imu, w_imu, lags, hp_n)
        if np.any(np.isfinite(cw)):
            o, cm = peak(lags, cw)
            wins.append({"start_s": float(s - tm[0]), "offset_ms": 1000 * o, "corr": cm})
        s += cfg["hop_s"]
    wo = np.array([w["offset_ms"] for w in wins])
    n_ind = max(1.0, len(wins) * cfg["hop_s"] / cfg["window_s"])
    rep = {"offset_ms": 1000 * off, "corr_peak": cmax, "per_axis_corr": per_axis,
           "windows": wins, "window_std_ms": float(wo.std()) if len(wo) > 1 else None,
           "stderr_ms": float(wo.std() / math.sqrt(n_ind)) if len(wo) > 1 else None,
           "frames": len(files), "pairs_ok": int(sum(np.all(np.isfinite(p[2])) for p in pairs)),
           "median_inliers": float(np.median([p[3] for p in pairs])), "head_joints_used": [j for j in joints if j in HEAD],
           "fps": float(fps)}
    plot(out, lags, c, off, pairs, t_imu, w_imu)
    return rep


def plot(out: Path, lags, c, off, pairs, t_imu, w_imu) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, figsize=(10, 9))
    ax[0].plot(1000 * lags, c)
    ax[0].axvline(1000 * off, color="r", ls="--")
    ax[0].set_xlabel("lag (image stamp - IMU) [ms]")
    ax[0].set_ylabel("correlation")
    ax[0].grid(alpha=0.3)
    tm = np.array([0.5 * (p[0] + p[1]) for p in pairs])
    x = np.array([p[2] for p in pairs])
    t_end = tm[0] + 10.0
    for a, name in enumerate(("x (pitch)", "y (yaw)", "z (roll)")):
        sel = tm < t_end
        ax[a + 1].plot(tm[sel] - off, x[sel, a], ".-", ms=3, lw=0.8, label="images (shifted by -offset)")
        si = (t_imu >= tm[0] - off) & (t_imu < t_end)
        ax[a + 1].plot(t_imu[si], w_imu[si, a], lw=0.8, label="gyro in camera frame")
        ax[a + 1].set_ylabel(f"omega {name}")
        ax[a + 1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sync.png", dpi=110)
    plt.close(fig)


# -- self-test -------------------------------------------------------------------------------------
def make_self_test(d: Path, cfg: dict) -> tuple[list[Path], np.ndarray, dict]:
    from duckrt.augment import motion
    from duckrt.config import load_camera_cfg
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime
    from duckrt.upstream import OBSERVATION_DOF_ORDER

    st = cfg["self_test"]
    shutil.rmtree(d, ignore_errors=True)
    (d / "frames").mkdir(parents=True)
    rng = np.random.default_rng(st["seed"])
    rt = SimRuntime(load_sim_cfg(), camera_cfg=load_camera_cfg(), render_head=True, seed=st["seed"])
    rt.camera.fps = float(st["fps"])
    b = rt.backend
    m = b.model
    jadr = {n: (m.jnt_qposadr[m.joint(n).id], m.jnt_qposadr[m.joint(f"passive_{n}_backlash").id] if f"passive_{n}_backlash" in
                [m.joint(i).name for i in range(m.njnt)] else None) for n in OBSERVATION_DOF_ORDER}
    K = rt.camera.K
    segs = []
    t = 0.0
    for cmd, dur in st["segments"]:
        segs.append((t, t + dur, cmd))
        t += dur
    imu = {k: [] for k in ["t", "gyro_x", "gyro_y", "gyro_z", *OBSERVATION_DOF_ORDER]}
    files, stamps = [], []
    nxt = 0.0
    w_cam = np.zeros(3)
    while rt.t < t - 1e-9:
        if rt.t >= nxt - 1e-9:
            cmd = next(c for a, bb, c in segs if a <= rt.t < bb)
            rt.send(Mode.STAND if not any(cmd) else Mode.WALK_FLAT, cmd)
            nxt += rt.upper_period
        jq = {n: float(b.data.qpos[qa] + (b.data.qpos[ba] if ba is not None else 0.0)) for n, (qa, ba) in jadr.items()}
        state, frame = rt.tick()          # state (gyro) is read at the tick start, = the instant of jq
        if frame is not None:
            img = frame.image
            if st["motion_aug"]:
                img = motion(img, K, w_cam, st["exposure_ms"] / 1000, st["readout_ms"] / 1000).image
            img = np.clip(img.astype(np.float32) + rng.normal(0, st["image_noise"], img.shape), 0, 255).astype(np.uint8)
            f = d / "frames" / f"{len(files):05d}.jpg"
            cv2.imwrite(str(f), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, st["jpeg_quality"]])
            files.append(f)
            stamps.append(frame.t_exposure + st["offset_ms"] / 1000 + rng.normal(0, st["stamp_jitter_ms"] / 1000))
        w_cam = rt.camera.angular_velocity(b.data)
        g = state.gyro + rng.normal(0, st["gyro_noise_rad_s"], 3)
        imu["t"].append(state.t)
        imu["gyro_x"].append(g[0]), imu["gyro_y"].append(g[1]), imu["gyro_z"].append(g[2])
        for n, q in jq.items():
            imu[n].append(q)
    rt.backend.close()
    with open(d / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "t"])
        for f, s in zip(files, stamps):
            w.writerow([f.name, f"{s:.6f}"])
    with open(d / "imu.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(imu))
        for i in range(len(imu["t"])):
            w.writerow([f"{imu[k][i]:.6f}" for k in imu])
    return files, np.array(stamps), {k: np.array(v, float) for k, v in imu.items()}


def read_csv(p: Path) -> dict:
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([r[k] for r in rows], dtype=object if k == "file" else float) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path)
    ap.add_argument("--frame-times", type=Path)
    ap.add_argument("--imu", type=Path)
    ap.add_argument("--raw", action="store_true", help="frames are 1280x720 raw-tap images (undistort + rotate here)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    set_robot("hd1910")
    cfg = load_yaml(CONFIG_DIR / "sync_check.yaml")
    out = args.out or output_dir("hd1910", "camera_check", "sync" + ("_selftest" if args.self_test else ""))
    out.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        files, stamps, imu_log = make_self_test(out / "data", cfg)
        raw = False
    else:
        ft = read_csv(args.frame_times)
        files = [args.frames / f for f in ft["file"]]
        stamps = ft["t"]
        imu_log = read_csv(args.imu)
        raw = args.raw
    order = np.argsort(stamps)
    files, stamps = [files[i] for i in order], np.asarray(stamps)[order]
    rep = analyse(files, stamps, imu_log, raw, cfg, out)
    L = [f"# 图像 / IMU 时间偏移：{'自测（仿真，帧时间戳故意晚 ' + str(cfg['self_test']['offset_ms']) + ' ms）' if args.self_test else '真机记录'}", "",
         f"**偏移 = {rep['offset_ms']:.1f} ms**（图像时间戳 − 真实曝光时刻〔画面中心〕，IMU 时钟；正 = 图像戳晚）；"
         f"相关峰 {rep['corr_peak']:.3f}；8 s 窗口：标准差 {rep['window_std_ms']:.1f} ms，标准误 {rep['stderr_ms']:.1f} ms（{len(rep['windows'])} 个窗口）。", "",
         f"帧 {rep['frames']}（{rep['fps']:.1f} fps），可用帧对 {rep['pairs_ok']}，每对内点中位 {rep['median_inliers']:.0f}；"
         f"头部关节列：{rep['head_joints_used'] or '无（按站姿算相机朝向，头部自己的转动不计）'}。", "",
         "各轴在该偏移处的相关（相机系 x 俯仰 / y 偏航 / z 横滚；负值 = 轴向或安装方向不对）：" +
         ", ".join(f"{k} {v:.2f}" for k, v in rep["per_axis_corr"].items()), "",
         md_table(["窗口起点 s", "偏移 ms", "相关峰"], [[f"{w['start_s']:.0f}", f"{w['offset_ms']:.1f}", f"{w['corr']:.3f}"] for w in rep["windows"]]), "",
         "图：`sync.png`（相关曲线、对齐后的前 10 s 角速度）。"]
    if args.self_test:
        err = rep["offset_ms"] - cfg["self_test"]["offset_ms"]
        rep["self_test_error_ms"] = err
        rep["self_test_pass"] = bool(abs(err) < cfg["self_test"]["tolerance_ms"])
        L += ["", f"自测：设定 {cfg['self_test']['offset_ms']} ms，估计 {rep['offset_ms']:.1f} ms，误差 {err:+.1f} ms，"
                  f"要求 < {cfg['self_test']['tolerance_ms']} ms → **{'PASS' if rep['self_test_pass'] else 'FAIL'}**"
                  f"（帧戳抖动 {cfg['self_test']['stamp_jitter_ms']} ms、陀螺噪声 {cfg['self_test']['gyro_noise_rad_s']} rad/s、"
                  f"图像噪声 σ {cfg['self_test']['image_noise']}、JPEG {cfg['self_test']['jpeg_quality']}、"
                  f"{'运动模糊 + 卷帘' if cfg['self_test']['motion_aug'] else '无运动模糊'}）。"]
        shutil.rmtree(out / "data", ignore_errors=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if args.self_test:
        sys.exit(0 if rep["self_test_pass"] else 1)


if __name__ == "__main__":
    main()
