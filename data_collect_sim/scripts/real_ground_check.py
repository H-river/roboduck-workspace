"""Offline check of the head camera on the REAL robot from one raw frame (step 2.6; no robot needed).

    uv run python scripts/real_ground_check.py shot.yaml [--out outputs/real_ground_check/<name>]
    uv run python scripts/real_ground_check.py --self-test     # synthetic shot from the simulator

shot.yaml (procedure: docs/real_camera_check.md):
    image: shot_raw.png                  # raw 1280 x 720 frame as streamed (optional; overlay only)
    imu_quat: [w, x, y, z]               # IMU (SFLP) quaternion, sensor frame, as the robot reports it
    joints: {left_hip_yaw: 0.0, ...}     # encoder angles [rad] of the 14 policy joints at the shot
                                         # (at least the 4 head joints; missing legs = HOME pose)
    origin: feet_center                  # where the ground positions are measured from: feet_center
                                         # (midpoint of the two foot sites, on the floor) or trunk
    markers:
      - {name: f0.3, ground_m: [0.30, 0.00], pixel_raw: [u, v]}     # pixel_raw: marker centre in the raw frame
      - {name: l0.5, ground_m: [0.50, 0.30], detect: true}          # or: find it (see --detect-color)

What it does: robot pose from forward kinematics of the hd1910 model (joints + IMU roll / pitch,
yaw = 0, lowest foot point on the floor), camera pose from the configured mount, then each marker
pixel raw -> undist -> upright (duckrt.preprocess, the same code as the sim / VLA) -> ray ->
floor -> robot frame, against the measured position. Then the pitch / roll / height correction
of the camera mount that minimises the error (Gauss-Newton; reported, never written back).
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

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from duckrt.camera import HEAD_CAM, extrinsics_from_data, head_cam_local_pose, pixel_to_ground  # noqa: E402
from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, resolve  # noqa: E402
from duckrt.imu import make_imu  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

ROBOT = "hd1910"


class Kinematics:
    """hd1910 model for forward kinematics only (no actuators / physics needed)."""

    def __init__(self):
        from duckrt.actuation_hd1910 import make_actuator
        from duckrt.scene.builder import build_world, read_keyframe

        self.cfg = load_sim_cfg(robot=ROBOT)
        self.cam_cfg = load_camera_cfg(robot=ROBOT)
        self.world = build_world(self.cfg, make_actuator(self.cfg["actuator"], self._joint_names()), camera_cfg=self.cam_cfg)
        self.m = self.world.model
        self.d = mujoco.MjData(self.m)
        self.home = read_keyframe(self.cfg)[1]
        self.imu = make_imu(self.cfg["robot"])
        self.pp = Preprocess(load_yaml(self.cam_cfg["head_camera"]["intrinsics_from"]))
        self.cid = self.m.camera(HEAD_CAM).id
        self.nominal_cam = (self.m.cam_pos[self.cid].copy(), self.m.cam_quat[self.cid].copy())

    @staticmethod
    def _joint_names():
        from duckrt.upstream import OBSERVATION_DOF_ORDER
        return list(OBSERVATION_DOF_ORDER)

    def set_pose(self, joints: dict, imu_quat) -> None:
        m, d = self.m, self.d
        d.qpos[:] = 0
        d.qpos[3:7] = [1, 0, 0, 0]
        for name, q in self.home.items():
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
        for name, q in joints.items():       # encoder reading = motor + backlash: put it on the motor joint
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = float(q)
            bl = f"passive_{name}_backlash"
            d.qpos[m.jnt_qposadr[m.joint(bl).id]] = 0.0
        qb = self.imu.body_quat(np.asarray(imu_quat, float))
        w, x, y, z = qb                         # keep roll / pitch, drop yaw
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        qy = np.array([math.cos(yaw / 2), 0, 0, -math.sin(yaw / 2)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qy, qb)
        d.qpos[3:7] = q / np.linalg.norm(q)
        d.qpos[2] = 0.3
        mujoco.mj_kinematics(m, d)
        zmin = min(self._lowest(g) for g in self.cfg["robot"]["foot_geoms"])
        d.qpos[2] -= zmin
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)

    def _lowest(self, gname: str) -> float:
        m, d = self.m, self.d
        g = m.geom(gname).id
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())

    def origin(self, kind: str) -> np.ndarray:
        d, m = self.d, self.m
        if kind == "trunk":
            p = d.xpos[m.body(self.cfg["robot"]["trunk_body"]).id].copy()
        elif kind == "feet_center":
            p = 0.5 * (d.site_xpos[m.site("left_foot").id] + d.site_xpos[m.site("right_foot").id])
        else:
            raise ValueError(f"origin {kind!r}")
        p[2] = 0.0
        return p

    def set_mount_correction(self, dpitch_deg: float, droll_deg: float, dz_m: float) -> None:
        hc = self.cam_cfg["head_camera"]
        so = hc["site_pose_override"]
        off = np.asarray(hc["pos_offset_m"], float) + np.array([0.0, 0.0, dz_m])
        pos, quat = head_cam_local_pose(so["pos"], so["quat"], off, hc["pitch_down_deg"] + dpitch_deg,
                                        hc.get("roll_deg", 0.0) + droll_deg, hc.get("yaw_deg", 0.0))
        self.m.cam_pos[self.cid], self.m.cam_quat[self.cid] = pos, quat
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

    def T_world_cam(self) -> np.ndarray:
        trunk = self.d.xpos[self.m.body("trunk_base").id]
        return extrinsics_from_data(self.m, self.d, HEAD_CAM, trunk, 0.0).T_world_cam


def predict(kin: Kinematics, markers: list[dict], origin: np.ndarray) -> list:
    pp = kin.pp
    T = kin.T_world_cam()
    out = []
    for mk in markers:
        up = pp.undist_to_upright_px(pp.raw_to_undist_px(np.asarray(mk["pixel_raw"], float)))
        g = pixel_to_ground(up[0], up[1], pp.K_upright, T)
        out.append(None if g is None else (g[:2] - origin[:2]))
    return out


def solve(kin, markers, origin, iters=15):
    """Gauss-Newton on (pitch deg, roll deg, height m) of the mount correction."""
    x = np.zeros(3)
    truth = np.array([m["ground_m"] for m in markers], float)

    def resid(p):
        kin.set_mount_correction(*p)
        pr = predict(kin, markers, origin)
        return np.concatenate([(q - t) if q is not None else np.array([1.0, 1.0]) for q, t in zip(pr, truth)])

    h = np.array([0.01, 0.01, 1e-4])
    for _ in range(iters):
        r = resid(x)
        J = np.stack([(resid(x + h * e) - r) / h[i] for i, e in enumerate(np.eye(3))], -1)
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        x = x + dx
        if np.abs(dx).max() < 1e-6:
            break
    kin.set_mount_correction(0, 0, 0)
    return x


def detect(img: np.ndarray, color: str, kin: Kinematics, markers: list[dict], origin: np.ndarray,
           max_match_px: float = 40.0) -> None:
    """Fill pixel_raw of markers with `detect: true`: blobs of the given colour in the raw frame,
    matched to the marker's predicted raw pixel (nominal camera)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    ranges = {"red": [((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (180, 255, 255))],
              "green": [((40, 80, 60), (85, 255, 255))], "blue": [((95, 120, 60), (130, 255, 255))]}[color]
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    blobs = [cents[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4]
    pp, T = kin.pp, kin.T_world_cam()
    from duckrt.camera import ground_to_pixel
    used: set[int] = set()
    for mk in markers:
        if not mk.get("detect"):
            continue
        g = np.array([mk["ground_m"][0] + origin[0], mk["ground_m"][1] + origin[1], 0.0])
        pu = ground_to_pixel(g, pp.K_upright, T, pp.up_w, pp.up_h)   # None outside the undistorted view
        if pu is None or not blobs:
            mk["detect_note"] = "outside the camera view (nominal mount)"
            continue
        praw = pp.undist_to_raw_px(pp.upright_to_undist_px(np.array(pu)))
        free = [i for i in range(len(blobs)) if i not in used]
        if not free:
            continue
        i = min(free, key=lambda k: np.linalg.norm(blobs[k] - praw))
        dist = float(np.linalg.norm(blobs[i] - praw))
        if dist > max_match_px:
            mk["detect_note"] = f"no blob within {max_match_px} px of the prediction (nearest {dist:.0f} px)"
            continue
        used.add(i)
        mk["pixel_raw"] = [float(blobs[i][0]), float(blobs[i][1])]
        mk["detected_from_prediction_px"] = dist


def self_test(out: Path) -> Path:
    """Synthetic shot: render the sim upright camera standing, turn it into a raw frame with the
    calibrated distortion, put red discs on the floor, write shot.yaml."""
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime
    from duckrt.evaluation import hold

    cfg = load_sim_cfg(robot=ROBOT)
    cam = load_camera_cfg(robot=ROBOT)
    pts = [(0.3, 0.0), (0.5, 0.0), (0.5, 0.3), (0.5, -0.3), (1.0, 0.0), (0.7, 0.3)]

    def extra(spec):
        spec.visual.quality.offsamples = 0
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1440, 2560
        for i, (x, y) in enumerate(pts):
            g = spec.worldbody.add_geom()
            g.name, g.type, g.size, g.pos = f"mk{i}", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.015, 0.0003, 0], [x, y, 0.0003]
            g.rgba, g.contype, g.conaffinity = [0.9, 0.05, 0.05, 1], 0, 0

    rt = SimRuntime(cfg, camera_cfg=cam, extra_spec_fn=extra, seed=0)
    hold(rt, 2.0, Mode.STAND)
    b = rt.backend
    joints = dict(zip(b.joint_names, b.joint_pos().tolist()))
    # robot sits at the origin in the sim; express the marker positions relative to the feet centre
    d, m = b.data, b.model
    fc = 0.5 * (d.site_xpos[m.site("left_foot").id] + d.site_xpos[m.site("right_foot").id])
    yaw = b.base_yaw()
    c, s = math.cos(yaw), math.sin(yaw)
    up = b.render(HEAD_CAM, 1440, 2560)                   # upright at 2 x the real resolution
    pp = rt.camera.pp
    v, u = np.mgrid[0:pp.raw_h, 0:pp.raw_w].astype(np.float64)
    upx = pp.undist_to_upright_px(pp.raw_to_undist_px(np.stack([u, v], -1)))
    mx = ((upx[..., 0] + 0.5) * 2 - 0.5).astype(np.float32)
    my = ((upx[..., 1] + 0.5) * 2 - 0.5).astype(np.float32)
    raw = cv2.remap(up, mx, my, cv2.INTER_AREA if False else cv2.INTER_LINEAR)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "shot_raw.png"), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
    rel = [[float(c * (x - fc[0]) + s * (y - fc[1])), float(-s * (x - fc[0]) + c * (y - fc[1]))] for x, y in pts]
    shot = {"image": "shot_raw.png", "imu_quat": b.imu_quat().tolist(), "joints": joints, "origin": "feet_center",
            "markers": [{"name": f"mk{i}", "ground_m": [round(r[0], 5), round(r[1], 5)], "detect": True} for i, r in enumerate(rel)],
            "note": "synthetic shot from the simulator (--self-test): the correction should be ~0"}
    p = out / "shot.yaml"
    p.write_text(yaml.safe_dump(shot, sort_keys=False))
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot", nargs="?", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--detect-color", default="red", choices=["red", "green", "blue"])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--max-match-px", type=float, default=40.0, help="detection: max distance blob <-> predicted pixel")
    args = ap.parse_args()
    if args.self_test:
        out = args.out or output_dir("real_ground_check", "self_test")
        args.shot = self_test(out)
    if args.shot is None:
        ap.error("give shot.yaml or --self-test")
    shot = yaml.safe_load(args.shot.read_text())
    out = args.out or output_dir("real_ground_check", args.shot.stem)
    kin = Kinematics()
    kin.set_pose(shot.get("joints", {}), shot["imu_quat"])
    origin = kin.origin(shot.get("origin", "feet_center"))
    img = None
    if shot.get("image"):
        ip = (args.shot.parent / shot["image"]) if not Path(shot["image"]).is_absolute() else Path(shot["image"])
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (kin.pp.raw_h, kin.pp.raw_w):
            raise SystemExit(f"{ip}: {img.shape[1]} x {img.shape[0]}, expected the raw {kin.pp.raw_w} x {kin.pp.raw_h}")
    if any(mk.get("detect") for mk in shot["markers"]):
        if img is None:
            raise SystemExit("detect: true needs the image")
        detect(img, args.detect_color, kin, shot["markers"], origin, args.max_match_px)
    skipped = [(mk["name"], mk.get("detect_note", "no pixel")) for mk in shot["markers"] if mk.get("pixel_raw") is None]
    markers = [mk for mk in shot["markers"] if mk.get("pixel_raw") is not None]
    pred = predict(kin, markers, origin)
    corr = solve(kin, markers, origin)
    kin.set_mount_correction(*corr)
    pred_c = predict(kin, markers, origin)
    T = kin.T_world_cam()
    rows, rep = [], {"markers": [], "correction": {"pitch_down_deg": float(corr[0]), "roll_deg": float(corr[1]),
                                                    "height_m": float(corr[2])},
                     "camera_height_m": float(T[2, 3])}
    for mk, p, pc in zip(markers, pred, pred_c):
        e = None if p is None else float(np.linalg.norm(p - np.asarray(mk["ground_m"])))
        ec = None if pc is None else float(np.linalg.norm(pc - np.asarray(mk["ground_m"])))
        rep["markers"].append({"name": mk["name"], "ground_m": mk["ground_m"], "pixel_raw": mk["pixel_raw"],
                               "predicted_m": None if p is None else p.round(4).tolist(), "err_m": e, "err_corrected_m": ec})
        rows.append([mk["name"], mk["ground_m"], [round(v, 1) for v in mk["pixel_raw"]],
                     "—" if p is None else p.round(3).tolist(), "—" if e is None else f"{e * 100:.1f}",
                     "—" if ec is None else f"{ec * 100:.1f}"])
    # crop rule (scripts/choose_crop.py) applied to the camera pitch measured here (after the correction)
    from duckrt.evaluation import cam_angles
    cc = load_yaml(CONFIG_DIR / "crop.yaml")
    pitch_meas = cam_angles(T)[0]
    r0_rule = kin.pp.r0_for_pitch(pitch_meas, cc["horizon_margin_deg"])
    rep["camera_pitch_down_deg"] = float(pitch_meas)
    rep["crop_r0_rule"] = {"r0": r0_rule, "horizon_margin_deg": cc["horizon_margin_deg"], "configured_r0": kin.pp.r0}
    md = [f"# real_ground_check：{args.shot}", "",
          md_table(["标记", "实测位置 m", "raw 像素", "预测位置 m", "误差 cm", "修正后误差 cm"], rows), "",
          f"让误差最小的相机安装修正：俯仰 {corr[0]:+.2f}°（正 = 更向下）、横滚 {corr[1]:+.2f}°、高度 {corr[2] * 100:+.2f} cm"
          "（相对 configs/robots/hd1910.yaml 的 head_camera 安装值；不自动写回）。", "",
          f"按这张图修正后的相机俯角 {pitch_meas:+.2f}°（鸭子自己站着时拍的，即站立俯角），用 `scripts/choose_crop.py` 的同一规则"
          f"（上沿在水平线上方 {cc['horizon_margin_deg']:g}°）算出 r0 = **{r0_rule}**（现在配置的是 {kin.pp.r0}）。", "",
          *([f"未使用的标记：" + "；".join(f"{n}（{why}）" for n, why in skipped), ""] if skipped else [])]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
