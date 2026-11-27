"""Executor: turns ideal-VLA (or VLA) outputs into runtime commands. ALL state lives here.

    odo = Odometry(cfg["odometry"], rng)                # PLACEHOLDER model: true motion + drift noise
    ex = Executor(cfg, skills, K_model_nominal, odo)
    ex.new_stage("flag")                                # the upper layer moves through the sub-instructions
    ex.on_vla(out, t_exposure, T_robot_cam_meas)        # at the VLA rate (2 Hz)
    c = ex.step(t, imu_pitch_deg, kick_active, detector) # at the executor rate (10 Hz) -> ExecCmd
    if c.done: ...next stage...                          # arrival / kick done is decided HERE, not by the VLA

What the executor may use (all available on the robot): the VLA output (skill, model-image pixel), the
camera pose it computes itself (IMU x head FK x calibrated mount: T_robot_cam_meas), its odometry, the
IMU pitch, whether a kick is playing, and (kick only) a local ball detection after the head-down look.

State machine (configs/oracle.yaml executor):
  wait       no VLA output yet / output too old              -> STAND
  follow     go to the latest VLA point (tracked by odometry); a fresh point nearer than lock_m (and not on
             a ramp) LOCKS it                                 -> phase committed
  search     VLA says search: turn in place towards the side the point was last seen (latched for the
             whole search; default side when never seen); a new point ends it
  committed  walk to the locked ground point by odometry; arrival radius -> stage done (flag), crossing done
             (ramp, fallback) or the kick sequence
  ramp       cross_ramp after the IMU saw the climb: direction of the VLA point only (no flat-ground
             distance); done after the descent, once flat again for flat_after_m
  kick       settle -> head_down (head command, then local detection: privileged + noise in simulation, or
             none = ball assumed at the pre-kick geometry from the locked point + odometry) -> head_up ->
             kick_window (heading hold, vy for the lateral offset) -> KICK when the ball estimate is in the
             window -> kick_after -> done
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from duckrt.messages import Mode


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def se2_apply(pose, p):
    """pose (x, y, yaw) applied to a point given in that pose's frame -> parent frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * p[0] - s * p[1], pose[1] + s * p[0] + c * p[1]])


def se2_inv_apply(pose, p):
    """parent-frame point -> the pose's frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = np.asarray(p, float)[:2] - np.asarray(pose[:2], float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


class Odometry:
    """PLACEHOLDER (until the robot's odometry is measured): the true planar motion between updates,
    expressed in the previous robot frame, with a per-episode translation scale error and yaw-rate bias,
    plus random-walk noise. Starts at the true pose (odom frame = world frame at t0, then drifts)."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.scale = 1.0 + float(rng.normal(0.0, cfg["trans_scale_sigma"]))
        self.yaw_bias = float(rng.normal(0.0, cfg["yaw_bias_rad_s_sigma"]))
        self.pose = None
        self._true = None
        self._t = None
        self.hist: list[tuple[float, np.ndarray]] = []

    def update(self, t: float, true_xy, true_yaw: float) -> np.ndarray:
        true = np.array([true_xy[0], true_xy[1], true_yaw], float)
        if self.pose is None:
            self.pose, self._true, self._t = true.copy(), true, t
        else:
            dt = max(t - self._t, 1e-6)
            d = se2_inv_apply(self._true, true[:2])
            dpsi = wrap(true[2] - self._true[2])
            dist = float(np.linalg.norm(d))
            c = self.cfg
            d_est = self.scale * d + self.rng.normal(0.0, c["xy_rw_m_per_sqrt_m"] * math.sqrt(dist + 1e-12), 2)
            dpsi_est = dpsi + self.yaw_bias * dt + float(self.rng.normal(0.0, c["yaw_rw_rad_per_sqrt_s"] * math.sqrt(dt)))
            xy = se2_apply(self.pose, d_est)
            self.pose = np.array([xy[0], xy[1], wrap(self.pose[2] + dpsi_est)])
            self._true, self._t = true, t
        self.hist.append((t, self.pose.copy()))
        if len(self.hist) > 200:
            del self.hist[:-200]
        return self.pose

    def pose_at(self, t: float) -> np.ndarray:
        """Odometry pose at time t (linear between updates; the oldest / newest outside)."""
        h = self.hist
        if t <= h[0][0]:
            return h[0][1].copy()
        for (t0, p0), (t1, p1) in zip(h[:-1], h[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1e-9)
                return np.array([p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]), wrap(p0[2] + a * wrap(p1[2] - p0[2]))])
        return h[-1][1].copy()


class Disturbance:
    """Command disturbance during collection (labels are unaffected): segments starting as a Poisson
    process; each lasts duration_s and adds a heading-rate bias (random sign) and scales vx."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.until = -1.0
        self.wz, self.vx_scale = 0.0, 1.0
        self.next_check = None
        self.log: list[tuple[float, float, float, float]] = []   # (t_start, t_end, wz, vx_scale)

    def active(self, t: float) -> bool:
        return t < self.until

    def apply(self, t: float, phase: str, cmd, dt: float):
        c = self.cfg
        if not c.get("enabled", False) or phase not in c["phases"]:
            return tuple(cmd)
        if not self.active(t) and self.rng.uniform() < 1.0 - math.exp(-c["rate_hz"] * dt):
            dur = float(self.rng.uniform(*c["duration_s"]))
            self.until = t + dur
            self.wz = float(self.rng.uniform(*c["wz_bias"])) * (1 if self.rng.uniform() < 0.5 else -1)
            self.vx_scale = float(self.rng.uniform(*c["vx_scale"]))
            self.log.append((t, t + dur, self.wz, self.vx_scale))
        if not self.active(t):
            return tuple(cmd)
        vx, vy, wz = cmd
        return (vx * self.vx_scale, vy, wz + self.wz)


@dataclass
class ExecCmd:
    mode: Mode
    cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_cmd: tuple | None = None
    kick_foot: str | None = None
    phase: str = "wait"
    done: bool = False
    fail: str | None = None
    info: dict = field(default_factory=dict)


LOCKED_PHASES = ("committed", "kick_settle", "head_down", "head_up", "kick_turn", "kick_window", "kick", "kick_after", "done")
LABEL_PHASE = {"wait": "wait", "follow": "follow", "search": "search", "ramp": "ramp", "head_down": "head_down"}


def label_phase(exec_phase: str) -> str:
    """Phase written into the labels: everything after a lock (walk to the locked point, the kick
    sequence) is 'committed'; the head-down look is 'head_down'."""
    return LABEL_PHASE.get(exec_phase, "committed")


class Executor:
    def __init__(self, cfg: dict, skills, K_model: np.ndarray, odo: Odometry, kick_geometry: dict):
        self.cfg = cfg["executor"]
        self.skills = skills
        self.K_inv = np.linalg.inv(np.asarray(K_model, float))
        self.odo = odo
        self.kick_geom = kick_geometry          # pre_kick_back_m / pre_kick_lateral_m (the planning convention)
        self.stage_kind = None
        self.log: list[dict] = []
        self.pitch_lp = None
        self._t_prev = None

    # -- stage control ---------------------------------------------------------------------------------
    def new_stage(self, kind: str) -> None:
        self.stage_kind = kind
        self.phase = "wait"
        self.point_odom = None          # latest VLA point (odom frame) and its time
        self.point_t = -1e9
        self.point_dironly = False
        self.last_side = 0              # memory: side (+1 left / -1 right) of the last point seen; 0 = never
        self.search_dir = 0
        self.search_time = 0.0
        self.n_searches = 0
        self.search_dirs: list[int] = []
        self.lock_odom = None
        self.lock_info = None
        self.t_phase = None
        self.ramp_up = self.ramp_down = False
        self.ramp_flat_from = None
        self.ball_odom = None
        self.kick_heading = None
        self.detect_info = None
        self.last_vla = None
        self.n_unlocks = 0
        self.last_pr = None             # robot-frame point (at exposure) of the last VLA output (diagnostics)

    # -- geometry --------------------------------------------------------------------------------------
    def pixel_to_robot(self, uv, T_robot_cam: np.ndarray):
        """(point on the robot-frame ground plane z = 0 or None, bearing [rad] of the pixel ray)."""
        d = T_robot_cam[:3, :3] @ (self.K_inv @ np.array([uv[0], uv[1], 1.0]))
        t = T_robot_cam[:3, 3]
        bearing = math.atan2(d[1], d[0])
        if d[2] >= -1e-6:
            return None, bearing
        s = -t[2] / d[2]
        return (t + s * d)[:2], bearing

    def _robot_point(self):
        return se2_inv_apply(self.odo.pose, self.point_odom) if self.point_odom is not None else None

    # -- inputs ----------------------------------------------------------------------------------------
    def on_vla(self, out, t_exposure: float, T_robot_cam_meas: np.ndarray, now: float) -> None:
        self.last_vla = out
        c = self.cfg
        if self.phase == "confirm":                      # flag arrival check: is there still a point further on?
            if out.uv is not None:
                p_r, _ = self.pixel_to_robot(out.uv, T_robot_cam_meas)
                if p_r is not None and np.linalg.norm(p_r) >= c["confirm"]["min_point_m"]:
                    self.n_unlocks += 1
                    self.lock_odom = None
                    self.phase = "follow"
                    self.point_odom = se2_apply(self.odo.pose_at(t_exposure), p_r)
                    self.point_t = now
                    self.point_dironly = False
            return
        if self.phase in LOCKED_PHASES:
            return                                        # locked: VLA outputs are not used
        if out.uv is None:
            # search label (configured search skill, a fixed convention): turn towards the side the point was
            # last seen, else the default side; an explicit turn_right is always a right turn. Latched while
            # the search lasts.
            if self.phase != "search":
                self.phase = "search"
                self.n_searches += 1
                if out.skill == "turn_right":
                    self.search_dir = -1
                else:
                    self.search_dir = self.last_side or (1 if c["search"]["default_dir"] == "left" else -1)
                self.search_dirs.append(self.search_dir)
            return
        p_r, bearing = self.pixel_to_robot(out.uv, T_robot_cam_meas)
        pose_e = self.odo.pose_at(t_exposure)
        on_ramp = self.stage_kind == "cross_ramp" and self.ramp_up and self.ramp_flat_from is None
        if p_r is None or on_ramp:
            # direction only: a point 1 m along the pixel's bearing (no flat-ground distance)
            p_r = np.array([math.cos(bearing), math.sin(bearing)]) * c["ramp"]["dir_point_m"]
            self.point_dironly = True
        else:
            self.point_dironly = False
        self.point_odom = se2_apply(pose_e, p_r)
        self.point_t = now
        self.last_pr = (np.asarray(p_r, float).copy(), bool(self.point_dironly))
        rp = self._robot_point()
        self.last_side = 1 if math.atan2(rp[1], rp[0]) >= 0 else -1
        d_exp = float(np.linalg.norm(p_r))
        lockable = (self.stage_kind == "flag" or (self.stage_kind == "kick" and out.skill == "approach_kick_left")
                    or (self.stage_kind == "cross_ramp" and self.ramp_down))   # ramp: only the exit point, after the descent
        if not self.point_dironly and d_exp < c["lock_m"]:
            if lockable:
                self.lock_odom = self.point_odom.copy()
                self.lock_info = {"t": now, "d_at_lock": d_exp, "pose_at_lock": self.odo.pose.copy()}
                self._set("committed", now)
                return
        self.phase = "ramp" if on_ramp else "follow"

    def _set(self, phase: str, t: float) -> None:
        self.phase, self.t_phase = phase, t

    # -- drive laws ------------------------------------------------------------------------------------
    def _goto(self, p_r, f, dironly=False):
        bearing = math.atan2(p_r[1], p_r[0])
        d = float(np.linalg.norm(p_r))
        if abs(math.degrees(bearing)) > f["turn_in_place_deg"]:
            return (0.0, 0.0, math.copysign(f["turn_wz"], bearing))
        vx = f["vx_max"] if (dironly or d > f["slow_m"]) else f["vx_min"]
        return (vx, 0.0, float(np.clip(f["k_yaw"] * bearing, -f["wz_max"], f["wz_max"])))

    def _ramp_update(self, t: float, pitch_deg: float, cmd) -> None:
        r = self.cfg["ramp"]
        straight = cmd[0] > 0.05 and abs(cmd[2]) <= r["straight_wz_max"]
        if self._t_prev is None or not straight:
            self._t_prev = t
            return
        a = min(1.0, (t - self._t_prev) / r["pitch_lp_s"])
        self._t_prev = t
        self.pitch_lp = pitch_deg if self.pitch_lp is None else self.pitch_lp + a * (pitch_deg - self.pitch_lp)
        dev = self.pitch_lp - r["flat_pitch_deg"]
        if not self.ramp_up and dev < -r["up_thresh_deg"]:
            self.ramp_up = True
        elif self.ramp_up and not self.ramp_down and dev > r["down_thresh_deg"]:
            self.ramp_down = True
        elif self.ramp_down and self.ramp_flat_from is None and abs(dev) < r["flat_thresh_deg"]:
            self.ramp_flat_from = self.odo.pose[:2].copy()

    def _arrive(self, t: float) -> None:
        """At the locked point: kick -> settle (kick sequence), flag -> confirm, ramp -> done."""
        self._set({"kick": "kick_settle", "flag": "confirm"}.get(self.stage_kind, "done"), t)

    # -- one executor tick -------------------------------------------------------------------------------
    def step(self, t: float, imu_pitch_deg: float, kick_active: bool, detector=None) -> ExecCmd:
        c = self.cfg
        f = c["follow"]
        ph = self.phase
        if ph in ("follow", "ramp") and t - self.point_t > c["vla_stale_s"]:
            ph = self.phase = "wait"
        if ph == "wait":
            return ExecCmd(Mode.STAND, phase="wait")
        if ph == "search":
            self.search_time += self.cfg_dt
            if self.search_time > c["search"]["timeout_s"]:
                return ExecCmd(Mode.STAND, phase="search", fail="search_timeout")
            wz = c["search"]["wz"]["left" if self.search_dir > 0 else "right"]
            return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, self.search_dir * wz), phase="search")
        if ph in ("follow", "ramp"):
            cmd = self._goto(self._robot_point(), f if ph == "follow" else {**f, **c["ramp"]["follow"]}, self.point_dironly)
            if self.stage_kind == "cross_ramp":
                self._ramp_update(t, imu_pitch_deg, cmd)
                if self.ramp_flat_from is not None and np.linalg.norm(self.odo.pose[:2] - self.ramp_flat_from) >= c["ramp"]["flat_after_m"]:
                    self._set("done", t)
                    return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "imu_descent"})
            return ExecCmd(Mode.WALK_FLAT, cmd, phase=ph)
        if ph == "committed":
            p = se2_inv_apply(self.odo.pose, self.lock_odom)
            d = float(np.linalg.norm(p))
            arrive = c["arrive_m"][self.stage_kind]
            if d < arrive or (p[0] < 0 and d < 2 * arrive):
                self._arrive(t)
                return ExecCmd(Mode.STAND, phase=self.phase, done=self.phase == "done", info={"how": "lock_arrival"})
            if self.stage_kind == "cross_ramp":
                self._ramp_update(t, imu_pitch_deg, (f["vx_min"], 0.0, 0.0))
            if p[0] < c["committed"]["behind_x"] and d < c["committed"]["near_m"]:      # passed it: arrived
                self._arrive(t)
                return ExecCmd(Mode.STAND, phase=self.phase, done=self.phase == "done", info={"how": "lock_arrival_passed"})
            if d < c["committed"]["near_m"]:   # close: gentle steering only (sharp turns here toppled the robot)
                w = float(np.clip(f["k_yaw"] * math.atan2(p[1], p[0]), -c["committed"]["near_wz_max"], c["committed"]["near_wz_max"]))
                return ExecCmd(Mode.WALK_FLAT, (f["vx_min"], 0.0, w), phase="committed")
            return ExecCmd(Mode.WALK_FLAT, self._goto(p, {**f, "vx_max": f["vx_min"]}), phase="committed")
        if ph == "confirm":
            if t - self.t_phase >= c["confirm"]["wait_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "lock_arrival_confirmed", "unlocks": self.n_unlocks})
            return ExecCmd(Mode.STAND, phase="confirm")
        k = c["kick"]
        if ph == "kick_settle":
            if t - self.t_phase >= k["settle_s"]:
                self._set("head_down", t)
            return ExecCmd(Mode.STAND, phase=ph)
        if ph == "head_down":
            if t - self.t_phase >= k["head_down_s"]:
                det = detector() if (detector is not None and k["detect"] != "lock_odometry") else None
                if det is not None:
                    self.ball_odom = se2_apply(self.odo.pose, det)
                    self.detect_info = {"source": "detector", "ball_robot": [float(det[0]), float(det[1])]}
                else:   # only the locked point + odometry: ball where the planning convention puts it
                    pl = self.lock_info["pose_at_lock"]
                    u = self.lock_odom - pl[:2]
                    u = u / max(np.linalg.norm(u), 1e-6)
                    n = np.array([-u[1], u[0]])
                    g = self.kick_geom
                    self.ball_odom = self.lock_odom + g["pre_kick_back_m"] * u + g["pre_kick_lateral_m"] * n
                    self.detect_info = {"source": "lock_odometry"}
                self._set("head_up", t)
                return ExecCmd(Mode.STAND, phase="head_up")
            return ExecCmd(Mode.STAND, head_cmd=tuple(k["head_down_cmd"]), phase="head_down")
        if ph == "head_up":
            if t - self.t_phase >= k["head_up_s"]:
                # heading that puts the ball on the kicking-foot line: rotate by th with -sin(th) x + cos(th) y = foot_y
                b = se2_inv_apply(self.odo.pose, self.ball_odom)
                rho = math.hypot(b[0], b[1])
                th = math.atan2(b[1], b[0]) - math.asin(max(-1.0, min(1.0, k["foot_y"] / max(rho, 1e-6))))
                self.kick_heading = float(wrap(self.odo.pose[2] + th))
                self.detect_info["turn_deg"] = math.degrees(th)
                self._set("kick_turn" if abs(math.degrees(th)) > k["turn_min_deg"] else "kick_window", t)
            return ExecCmd(Mode.STAND, phase=ph)
        if ph == "kick_turn":
            err = wrap(self.kick_heading - self.odo.pose[2])
            if abs(math.degrees(err)) < k["turn_tol_deg"] or t - self.t_phase > k["turn_timeout_s"]:
                self._set("kick_window", t)
                return ExecCmd(Mode.STAND, phase="kick_window")
            return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, math.copysign(self.cfg["follow"]["turn_wz"], err)), phase=ph)
        if ph == "kick_window":
            b = se2_inv_apply(self.odo.pose, self.ball_odom)
            ey = b[1] - k["foot_y"]
            if t - self.t_phase < 1e-6 + 1.5 * self.cfg_dt and abs(ey) > k["y_abort"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", fail="kick_misaligned", info={"ball_robot": [float(b[0]), float(b[1])], "at": "window_start"})
            if b[0] <= k["trigger_x"] and abs(ey) <= k["y_tol"]:
                self._set("kick", t)
                self.detect_info["ball_robot_at_trigger"] = [float(b[0]), float(b[1])]
                return ExecCmd(Mode.KICK, kick_foot=k["foot"], phase="kick")
            if b[0] < k["abort_x"] or t - self.t_phase > k["window_timeout_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", fail="kick_misaligned",
                               info={"ball_robot": [float(b[0]), float(b[1])]})
            wz = float(np.clip(k["k_heading"] * wrap(self.kick_heading - self.odo.pose[2]), -k["wz_max"], k["wz_max"]))
            # lateral correction only while the ball is still far: kicking out of a sideways step toppled the robot
            vy = float(np.clip(k["k_vy"] * ey, -k["vy_max"], k["vy_max"])) if b[0] > k["vy_until_x"] else 0.0
            return ExecCmd(Mode.WALK_FLAT, (k["vx"], vy, wz), phase=ph)
        if ph == "kick":
            if t - self.t_phase > 0.15 and not kick_active:
                self._set("kick_after", t)
            return ExecCmd(Mode.STAND, phase="kick")
        if ph == "kick_after":
            if t - self.t_phase >= k["after_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "kick_done"})
            return ExecCmd(Mode.STAND, phase=ph)
        return ExecCmd(Mode.STAND, phase=ph, done=(ph == "done"))

    @property
    def cfg_dt(self) -> float:
        return 1.0 / float(self.cfg["rate_hz"])
