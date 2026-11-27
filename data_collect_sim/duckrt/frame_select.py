"""Decision-frame selection (phase 3 supplement, step 4): use the steadiest recent frame.

The VLA decides at decision_hz (2 Hz). Instead of the latest camera frame it may take, among the
frames exposed in the last window_s (30 fps candidates), the one where the camera turned slowest
(least motion blur, least sensitivity to the image / IMU time alignment); the price is staleness
(the image is older than the decision).

Pure part (no simulator; also what the robot runs):
    decision_times(t_start, t_end, cfg)                -> decision instants
    metric(gyro_body, head_joint_vel=None, cfg)        -> angular-motion metric per candidate
    select_frame(cand_t, cand_metric, t_decision, window_s) -> Selection | None
        minimum metric in (t_decision - window_s, t_decision]; ties (within tie_tol of the minimum,
        configs/frame_select.yaml tie_tol_rad_s) -> the latest candidate.
Metric (configs/frame_select.yaml metric.source):
  trunk_gyro (default)  |(gyro_x, gyro_y)| of the measured trunk gyro (trunk frame: x forward = roll
                        rate, y left = pitch rate); optionally + weight x |head joint velocities|;
  camera_fk             |W . omega_cam| with omega_cam the CAMERA angular velocity the robot can compute
                        from the trunk gyro and the head joint velocities through the head kinematics
                        (OpenCV camera frame: x = pitch, y = pan, z = roll; W = camera_axes_weight, default
                        pitch + pan = what blurs the image centre).

Simulation part:
    SimCandidates(rt, cfg)   snapshots the kinematics at every 30 fps candidate time (physics-substep
                             hook, no rendering) and renders only the frame that is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from duckrt.config import CONFIG_DIR, load_yaml


# -- pure part -------------------------------------------------------------------------------------
@dataclass
class Selection:
    index: int                  # into the candidate arrays
    t: float                    # exposure time of the selected frame
    staleness: float            # t_decision - t
    metric: float
    latest_index: int           # the frame that would be used without selection (latest <= t_decision)
    window: list[int] = field(default_factory=list)   # candidate indices in the window


def load_cfg() -> dict:
    return load_yaml(CONFIG_DIR / "frame_select.yaml")


def decision_times(t_start: float, t_end: float, cfg: dict) -> np.ndarray:
    """Decision instants every 1 / decision_hz from t_start + window_s (a full window behind each)."""
    p = 1.0 / float(cfg["decision_hz"])
    t0 = t_start + float(cfg["window_s"])
    return np.arange(t0, t_end + 1e-9, p)


def metric(gyro_body: np.ndarray, head_joint_vel: np.ndarray | None = None, cfg: dict | None = None,
           cam_w_meas: np.ndarray | None = None) -> np.ndarray:
    """gyro_body (..., 3) trunk-frame rad/s; head_joint_vel (..., n) rad/s or None; cam_w_meas (..., 3)
    camera-frame rad/s computed from those through the head kinematics (needed for source camera_fk)."""
    cfg = cfg or load_cfg()
    mc = cfg["metric"]
    if mc.get("source", "trunk_gyro") == "camera_fk":
        if cam_w_meas is None:
            raise ValueError("metric.source camera_fk needs cam_w_meas")
        return np.linalg.norm(np.asarray(cam_w_meas, float) * np.asarray(mc["camera_axes_weight"], float), axis=-1)
    g = np.asarray(gyro_body, float)
    m = np.hypot(g[..., 0], g[..., 1])
    if mc.get("head_joint_vel") and head_joint_vel is not None:
        m = m + float(mc["head_joint_weight"]) * np.linalg.norm(np.asarray(head_joint_vel, float), axis=-1)
    return m


def select_frame(cand_t, cand_metric, t_decision: float, window_s: float, tie_tol: float = 1e-12) -> Selection | None:
    t = np.asarray(cand_t, float)
    m = np.asarray(cand_metric, float)
    idx = np.nonzero((t > t_decision - window_s + 1e-9) & (t <= t_decision + 1e-9))[0]
    if len(idx) == 0:
        return None
    mmin = m[idx].min()
    ties = idx[m[idx] <= mmin + tie_tol]
    i = int(ties[np.argmax(t[ties])])
    latest = int(idx[np.argmax(t[idx])])
    return Selection(index=i, t=float(t[i]), staleness=float(t_decision - t[i]), metric=float(m[i]),
                     latest_index=latest, window=[int(k) for k in idx])


# -- simulation part -------------------------------------------------------------------------------
class SimCandidates:
    """Snapshot of every 30 fps candidate exposure (kinematics only; render on demand).

    Hooks SimRuntime.on_substep (called at each physics substep, at the same instant a scheduled frame
    would be exposed). Each candidate keeps: t, the measured trunk gyro (+ injected shake rate, as the
    recorder's gyro_body_meas), head joint velocities, the metric, the TRUE camera angular velocity
    (OpenCV camera frame), T_world_cam, base position / yaw, the measurable camera attitude, and what is
    needed to render it later (qpos, qvel, the camera's local pose incl. the dynamic shake)."""

    def __init__(self, rt, cfg: dict | None = None, keep_s: float | None = None, sensing: dict | None = None,
                 phase_s: float = 0.0, extra_fn=None):
        """phase_s: first candidate at rt.t + phase_s (the camera clock is not locked to the control loop:
        give a random phase in [0, 1 / camera_fps) so the latest frame is 0-33 ms old at a decision).
        extra_fn(scratch MjData with the candidate's kinematics) -> dict merged into each snapshot.
        Every candidate also carries `metric_alt`: the metric of the OTHER source (trunk_gyro <-> camera_fk),
        so both selections can be recorded (select(..., alt=True))."""
        import copy

        import mujoco

        self.rt, self.cfg = rt, cfg or load_cfg()
        self.extra_fn = extra_fn
        src = self.cfg["metric"].get("source", "trunk_gyro")
        self.alt_source = "camera_fk" if src == "trunk_gyro" else "trunk_gyro"
        self.alt_cfg = copy.deepcopy(self.cfg)
        self.alt_cfg["metric"]["source"] = self.alt_source
        self.sensing = sensing or load_yaml(CONFIG_DIR / "shake.yaml")["sensing"]
        self.period = 1.0 / float(self.cfg["camera_fps"])
        self.keep_s = keep_s                     # None = keep everything (reports); else a rolling buffer
        b = rt.backend
        self.scratch = mujoco.MjData(b.model)
        self.head_vadr = np.array([b.model.jnt_dofadr[b.model.joint(n).id] for n in self.cfg["metric"]["head_joints"]])
        hj = self.cfg["metric"]["head_joints"]
        self.head_jid = [b.model.joint(n).id for n in hj]
        self.head_bl_vadr = None
        if getattr(b, "has_backlash", False):
            self.head_jid += [b.model.joint(f"passive_{n}_backlash").id for n in hj]
            self.head_bl_vadr = np.array([b.model.jnt_dofadr[b.model.joint(f"passive_{n}_backlash").id]
                                          for n in self.cfg["metric"]["head_joints"]])
        self.items: list[dict] = []
        self.phase_s = float(phase_s)
        self.next_t = rt.t + self.phase_s
        self._prev = rt.on_substep
        rt.on_substep = self._on_substep

    def detach(self) -> None:
        if self.rt.on_substep == self._on_substep:
            self.rt.on_substep = self._prev

    def reset(self, phase_s: float | None = None) -> None:
        if phase_s is not None:
            self.phase_s = float(phase_s)
        self.items = []
        self.next_t = self.rt.t + self.phase_s

    def _on_substep(self, rt) -> None:
        if self._prev is not None:
            self._prev(rt)
        b = rt.backend
        if b.time < self.next_t - 1e-9:
            return
        self.next_t += self.period
        self.items.append(self.snapshot())
        if self.keep_s is not None:
            while self.items and self.items[0]["t"] < b.time - self.keep_s:
                self.items.pop(0)

    def snapshot(self) -> dict:
        import mujoco

        from duckrt.backend_sim import yaw_of
        from duckrt.camera import HEAD_CAM, _MJ_TO_CV, extrinsics_from_data

        rt, b, cam = self.rt, self.rt.backend, self.rt.camera
        m, d, s = b.model, b.data, self.scratch
        s.qpos[:], s.qvel[:], s.time = d.qpos, d.qvel, d.time
        mujoco.mj_kinematics(m, s)
        mujoco.mj_comPos(m, s)
        mujoco.mj_comVel(m, s)
        mujoco.mj_camlight(m, s)
        res = np.zeros(6)
        mujoco.mj_objectVelocity(m, s, mujoco.mjtObj.mjOBJ_CAMERA, cam.cid, res, 1)
        dyn_rate = cam._dyn_rate_cam.copy() if cam.real else np.zeros(3)
        w_cam = _MJ_TO_CV @ (res[:3] + dyn_rate)
        qb = d.qpos[b.free_qadr + 3:b.free_qadr + 7].copy()
        base_pos = d.qpos[b.free_qadr:b.free_qadr + 3].copy()
        ext = extrinsics_from_data(m, s, HEAD_CAM, base_pos, yaw_of(qb))
        # measured trunk gyro (as gyro_body_meas, without noise): body rate + injected shake rate
        g = d.qvel[b.free_vadr + 3:b.free_vadr + 6].copy()
        if self.sensing["gyro_body_meas"]["includes_dynamic_shake"] and cam.real and cam.shake is not None:
            Rb = np.zeros(9)
            mujoco.mju_quat2Mat(Rb, qb)
            g = g + Rb.reshape(3, 3).T @ (ext.T_world_cam[:3, :3] @ (_MJ_TO_CV @ dyn_rate))
        hv = d.qvel[self.head_vadr].copy()
        if self.head_bl_vadr is not None:
            hv = hv + d.qvel[self.head_bl_vadr]
        # camera rate as the robot computes it: trunk gyro + head joint rates through the head kinematics
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, qb)
        w_world = Rb.reshape(3, 3) @ g
        for j in self.head_jid:
            w_world = w_world + s.xaxis[j] * d.qvel[m.jnt_dofadr[j]]
        w_meas = ext.T_world_cam[:3, :3].T @ w_world
        extra = self.extra_fn(s) if self.extra_fn is not None else {}
        return {**extra, "t": float(d.time), "gyro_meas": g, "head_qd": hv, "cam_w_meas": w_meas,
                "metric": float(metric(g, hv, self.cfg, w_meas)), "metric_alt": float(metric(g, hv, self.alt_cfg, w_meas)),
                "cam_w": w_cam, "T_world_cam": ext.T_world_cam.copy(), "T_robot_cam": ext.T_robot_cam.copy(),
                "base_pos": base_pos, "base_yaw": float(yaw_of(qb)),
                "cam_att_meas": np.array(cam.measurable_attitude(s)) if cam.real else np.full(2, np.nan),
                "_qpos": d.qpos.copy(), "_qvel": d.qvel.copy(),
                "_cam_pos": m.cam_pos[cam.cid].copy(), "_cam_quat": m.cam_quat[cam.cid].copy()}

    def metric_array(self, cfg: dict) -> np.ndarray:
        """The metric of every candidate under another configuration (report comparisons)."""
        if not self.items:
            return np.zeros(0)
        return metric(np.array([c["gyro_meas"] for c in self.items]), np.array([c["head_qd"] for c in self.items]), cfg,
                      np.array([c["cam_w_meas"] for c in self.items]))

    def arrays(self, alt: bool = False) -> tuple[np.ndarray, np.ndarray]:
        k = "metric_alt" if alt else "metric"
        return np.array([c["t"] for c in self.items]), np.array([c[k] for c in self.items])

    def select(self, t_decision: float, window_s: float | None = None, alt: bool = False) -> Selection | None:
        t, mt = self.arrays(alt)
        return select_frame(t, mt, t_decision, float(window_s if window_s is not None else self.cfg["window_s"]),
                            float(self.cfg.get("tie_tol_rad_s", 0.0)))

    def render(self, item: dict, width: int, height: int, segmentation: bool = False) -> np.ndarray:
        """RGB image of a snapshotted candidate (render copy set to its state; the camera's local pose
        temporarily set to the snapshotted one); segmentation=True: (H, W) geom ids (-1 none)."""
        import mujoco

        from duckrt.camera import HEAD_CAM

        b, cam = self.rt.backend, self.rt.camera
        m, rd = b.model, b.rdata
        keep = (m.cam_pos[cam.cid].copy(), m.cam_quat[cam.cid].copy())
        try:
            m.cam_pos[cam.cid], m.cam_quat[cam.cid] = item["_cam_pos"], item["_cam_quat"]
            rd.qpos[:], rd.qvel[:], rd.time = item["_qpos"], item["_qvel"], item["t"]
            mujoco.mj_kinematics(m, rd)
            mujoco.mj_comPos(m, rd)
            mujoco.mj_camlight(m, rd)
            r = b._renderer(width, height)
            r.update_scene(rd, camera=HEAD_CAM, scene_option=b._scene_option)
            if segmentation:
                r.enable_segmentation_rendering()
                try:
                    seg = r.render().copy()
                finally:
                    r.disable_segmentation_rendering()
                img = seg[..., 0].astype(np.int64)
                img[seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
            else:
                img = r.render().copy()
        finally:
            m.cam_pos[cam.cid], m.cam_quat[cam.cid] = keep
        return img
