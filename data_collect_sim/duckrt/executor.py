"""Executor: turns ideal-VLA (or VLA) outputs into runtime commands. ALL state lives here.

    odo = Odometry(cfg["odometry"], rng)                  # PLACEHOLDER model: true motion + drift noise
    ex = Executor(cfg, K_model, odo)
    ex.new_stage("flag", t)                               # the upper layer moves through the sub-instructions
    ex.on_vla(out, t_exposure, T_robot_cam_meas, now)     # each VLA output, when it ARRIVES (after the inference delay)
    c = ex.step(t, imu_pitch_deg, kick_active, detector)  # 10 Hz -> ExecCmd; c.done: stage finished (executor's call)

The executor only uses what the robot has: the VLA output (skill, model-image pixel), the camera pose it computes itself
(IMU x head FK x calibrated mount: T_robot_cam_meas at the frame's exposure), its odometry (which also bridges the
inference delay: the point is placed with the odometry pose at the exposure time), the IMU pitch, whether a kick is
playing, and in the kick sequence a local ball detection after the look-down.

Phases (label phase in brackets; only "vla" frames are for training):
  settle     [settle]     after a stage switch / at the start: stand settle_s, then wait for a VLA output
  follow     [vla]        walk to the latest VLA point (odometry-tracked, heading closed loop on the IMU yaw)
  turn       [vla]        VLA said turn_right / turn_left (no point): turn in place that way (no direction memory)
  stand      [vla]        VLA said stand (wait stage): stand; the wait stage ends after its duration
  ramp       [vla]        cross_ramp after the IMU saw the climb: direction of the point only (no flat projection)
  committed  [committed]  a fresh point nearer than lock_m (flat ground) was LOCKED: walk to it by odometry, VLA ignored
  confirm    [committed]  flag: at the locked point, read the next VLA output(s); a point >= confirm.min_point_m away
                          means the locked point was not the path's end -> unlock and follow, else the stage is done
  look_down  [look_down]  kick: stood kick.stand_back_m before the locked point (the ball): head down, local detection
  kick_turn / kick_window / kick / kick_after  [kick]  turn so the ball is on the left-foot line (+ the measured shot
                          bias), small straight steps (no side steps) until the ball estimate is in the window, KICK
Dead zones (SKILLS_REPORT): forward >= vx_min 0.15, in-place |wz| >= 0.4; side steps are not used.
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
    """PLACEHOLDER (until the robot's odometry is measured): the true planar motion between updates, expressed in the
    previous robot frame, with a per-episode translation scale error and yaw-rate bias, plus random-walk noise.
    Starts at the true pose (odom frame = world frame at t0, then drifts)."""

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
        if len(self.hist) > 300:
            del self.hist[:-300]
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
    """Command disturbance during collection (labels unaffected): segments start as a Poisson process; a segment is
    either a heading pull (wz bias, random sign, for duration_s) or a short pause (zero command for pause_s)."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.until = -1.0
        self.kind = None
        self.wz = 0.0
        self.log: list[dict] = []

    def active(self, t: float) -> bool:
        return t < self.until

    def apply(self, t: float, phase: str, cmd, dt: float):
        c = self.cfg
        if not c.get("enabled", False) or phase not in c["phases"]:
            return tuple(cmd)
        if not self.active(t) and self.rng.uniform() < 1.0 - math.exp(-c["rate_hz"] * dt):
            if self.rng.uniform() < c["pause_fraction"]:
                self.kind, dur, self.wz = "pause", float(self.rng.uniform(*c["pause_s"])), 0.0
            else:
                self.kind, dur = "heading", float(self.rng.uniform(*c["duration_s"]))
                self.wz = float(self.rng.uniform(*c["wz_bias"])) * (1 if self.rng.uniform() < 0.5 else -1)
            self.until = t + dur
            self.log.append({"t0": t, "t1": t + dur, "kind": self.kind, "wz": self.wz})
        if not self.active(t):
            return tuple(cmd)
        if self.kind == "pause":
            return (0.0, 0.0, 0.0)
        vx, vy, wz = cmd
        return (vx, vy, wz + self.wz)


@dataclass
class ExecCmd:
    mode: Mode
    cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_cmd: tuple | None = None
    kick_foot: str | None = None
    phase: str = "settle"
    done: bool = False
    fail: str | None = None
    info: dict = field(default_factory=dict)


LOCKED_PHASES = ("committed", "confirm_wait", "look_down", "kick_turn", "kick_window", "kick_stop", "kick_check", "kick_raise",
                 "kick_back", "kick", "kick_after", "done")
_LABEL_PHASE = {"settle": "settle", "follow": "vla", "turn": "vla", "stand": "vla", "ramp": "vla", "walk_out": "vla",
                "committed": "committed", "confirm": "committed", "confirm_wait": "committed", "done": "committed",
                "look_down": "look_down", "kick_turn": "kick", "kick_window": "kick", "kick_stop": "kick",
                "kick_check": "look_down", "kick_raise": "kick", "kick_back": "kick", "kick": "kick", "kick_after": "kick"}


def label_phase(exec_phase: str) -> str:
    """Contract phase (configs/vla_io.yaml phases) of an executor phase."""
    return _LABEL_PHASE.get(exec_phase, "committed")


class Executor:
    def __init__(self, cfg: dict, K_model: np.ndarray, odo: Odometry):
        self.cfg = cfg["executor"]
        self.K_inv = np.linalg.inv(np.asarray(K_model, float))
        self.odo = odo
        self.pitch_lp = None
        self._t_prev = None
        self.stage_kind = None

    # -- stage control ---------------------------------------------------------------------------------
    def new_stage(self, kind: str, t: float, duration_s: float | None = None) -> None:
        self.stage_kind = kind
        self.duration_s = duration_s
        self.t_stage = t
        self._set("settle", t)
        self.point_odom = None
        self.point_t = -1e9
        self.point_dironly = False
        self.turn_dir = 0
        self.turn_time = 0.0
        self.n_turns = 0
        self.turn_log: list[tuple[float, int]] = []   # (t start, dir) of each turn segment
        self.lock_odom = None
        self.lock_info = None
        self.n_unlocks = 0
        self.ramp_up = self.ramp_down = False     # ever seen (diagnostics)
        self.on_ramp = False
        self.ramp_flat_from = None
        self._ramp_hold, self._t_prev_hold = 0.0, None
        self.stage_dist = 0.0           # odometry path length in this stage
        self._confirm_yaw0 = None
        self._prev_pt = None
        self.up_at_dist = None
        self.up_xy = None                 # odometry position where the IMU saw the climb
        self.flat_walk_m = 0.0            # straight forward walking off the ramp since it was last on it
        self._flat_xy = None
        self.n_back_ignored = 0
        self.walk_out_m = 0.0             # walked by the walk-out (cross_ramp, after the crossing, nothing to follow)
        self._wo_xy = None
        self._last_xy = None
        self.ball_odom = None
        self.kick_heading = None
        self.detect_info = None
        self.n_detect_fail = 0
        self.n_checks = 0
        self.last_pr = None
        self.stand_since = None

    def _set(self, phase: str, t: float) -> None:
        self.phase, self.t_phase = phase, t

    # -- geometry --------------------------------------------------------------------------------------
    def pixel_to_robot(self, uv, T_robot_cam: np.ndarray):
        """(point on the robot-frame ground plane z = 0 or None, bearing [rad] of the pixel ray)."""
        d = T_robot_cam[:3, :3] @ (self.K_inv @ np.array([uv[0], uv[1], 1.0]))
        tt = T_robot_cam[:3, 3]
        bearing = math.atan2(d[1], d[0])
        if d[2] >= -1e-6:
            return None, bearing
        s = -tt[2] / d[2]
        return (tt + s * d)[:2], bearing

    def robot_point(self, p_odom):
        return se2_inv_apply(self.odo.pose, p_odom)

    def _aim(self, t: float) -> None:
        """Heading that puts the ball (ball_odom) on the kicking foot's line (+ the measured shot bias); -> kick_turn."""
        k = self.cfg["kick"]
        b = self.robot_point(self.ball_odom)
        rho = math.hypot(b[0], b[1])
        th = math.atan2(b[1], b[0]) - math.asin(max(-1.0, min(1.0, k["foot_y"] / max(rho, 1e-6))))
        # + measured shot bias compensation (SKILLS_REPORT: after-walk kick goes bias_deg to the side)
        self.kick_heading = float(wrap(self.odo.pose[2] + th + math.radians(k["bias_comp_deg"])))
        self.detect_info["turn_deg"] = math.degrees(th) + k["bias_comp_deg"]
        self._set("kick_turn", t)

    # -- VLA input -------------------------------------------------------------------------------------
    def on_vla(self, out, t_exposure: float, T_robot_cam_meas: np.ndarray, now: float) -> None:
        c = self.cfg
        if self.phase in LOCKED_PHASES or (self.phase == "settle" and now - self.t_phase < c["settle_s"]):
            return                                            # locked / settling: VLA outputs are not used
        if self.phase == "confirm":                           # flag arrival check
            if out.uv is not None:
                p_r, _ = self.pixel_to_robot(out.uv, T_robot_cam_meas)
                if p_r is not None and self._points_back(p_r, t_exposure):
                    self.n_back_ignored += 1
                elif p_r is not None and np.linalg.norm(p_r) >= c["confirm"]["min_point_m"]:
                    self._confirm_yaw0 = None
                    self.n_unlocks += 1
                    self.lock_odom = None
                    self._take_point(p_r, False, t_exposure, now)
                    self._set("follow", now)
            return
        if out.skill == "stand":
            if self.phase != "stand":
                self._set("stand", now)
                self.stand_since = now
            return
        if out.uv is None:                                    # turn label: turn that way, no memory
            d = 1 if out.skill == "turn_left" else -1
            if self.phase != "turn" or d != self.turn_dir:
                self.turn_dir = d
                self.n_turns += 1
                self.turn_log.append((now, d))
                self._set("turn", now)
            return
        p_r, bearing = self.pixel_to_robot(out.uv, T_robot_cam_meas)
        if p_r is not None and self._points_back(p_r, t_exposure):
            self.n_back_ignored += 1              # back over the crossed ramp: as if there were nothing to follow
            if self.phase != "turn":
                self.turn_dir = -1
                self.n_turns += 1
                self.turn_log.append((now, -1))
                self._set("turn", now)
            return
        on_ramp = self.stage_kind == "cross_ramp" and self.on_ramp
        dironly = p_r is None or (on_ramp and not self.ramp_down)
        if dironly:            # direction only: a point dir_point_m along the pixel's bearing (no flat-ground distance)
            p_r = np.array([math.cos(bearing), math.sin(bearing)]) * c["ramp"]["dir_point_m"]
        self._take_point(p_r, dironly, t_exposure, now)
        d_exp = float(np.linalg.norm(p_r))
        # the path's END stays put in the world while the robot walks; look-ahead / pulled-back points move with it
        st = c["stationary"]
        stationary = False
        if self._prev_pt is not None and not dironly and now - self._prev_pt[2] <= st["max_gap_s"]:
            moved = float(np.linalg.norm(self.odo.pose[:2] - self._prev_pt[1]))
            stationary = moved >= st["min_robot_move_m"] and float(np.linalg.norm(self.point_odom - self._prev_pt[0])) <= st["tol_m"]
        self._prev_pt = None if dironly else (self.point_odom.copy(), self.odo.pose[:2].copy(), now)
        # cross_ramp: not while pitched on the ramp (no flat-ground distance there)
        # cross_ramp: not on the climb; on the descent (seen by the IMU) the exit point may be locked, else it drops out
        # of the picture before the pitch reads flat again (the distance is then a little short: fine for "crossed")
        lockable = (self.stage_kind in ("flag", "kick") or (self.stage_kind == "cross_ramp" and (not on_ramp or self.ramp_down))) and stationary
        if not dironly and lockable and d_exp < c["lock_m"]:
            self.lock_odom = self.point_odom.copy()
            self.lock_info = {"t": now, "d_at_lock": d_exp, "pose_at_lock": self.odo.pose.tolist(), "skill": out.skill}
            self._set("committed", now)
            return
        self._set("ramp" if on_ramp else "follow", now)

    def _from_climb_m(self) -> float:
        return float(np.linalg.norm(self.odo.pose[:2] - self.up_xy)) if self.up_xy is not None else 0.0

    def _walk_out(self, t: float, imu_pitch_deg: float, dt: float):
        """cross_ramp, search turn, off the ramp and >= walk_out_from_m from the climb: instead of turning in place (which
        never adds the straight flat walking `_crossed` needs; closed loop: the model often stops just past the exit), face
        away from the climb point and walk straight, at most walk_out_max_m. None = not applicable (turn as usual)."""
        r = self.cfg["ramp"]
        if (self.stage_kind != "cross_ramp" or self.up_xy is None or self.on_ramp or self._from_climb_m() < r["walk_out_from_m"]
                or self.walk_out_m >= r["walk_out_max_m"] or self.turn_time < r["walk_out_after_s"]):
            return None
        v = self.odo.pose[:2] - self.up_xy
        e = wrap(math.atan2(v[1], v[0]) - float(self.odo.pose[2]))
        if self._wo_xy is None:   # straight-line odometry displacement from the walk-out's start (not the command: the
            self._wo_xy = self.odo.pose[:2].copy()   # walk is slower than commanded; not the path: the gait sways sideways)
        self.walk_out_m = float(np.linalg.norm(self.odo.pose[:2] - self._wo_xy))
        if self.walk_out_m >= r["walk_out_max_m"]:
            return None
        if abs(e) > math.radians(r["walk_out_align_deg"]):
            cmd = (0.0, 0.0, math.copysign(self.cfg["turn"]["wz"], e))
        else:
            cmd = (r["walk_out_vx"], 0.0, float(np.clip(2.0 * e, -r["straight_wz_max"], r["straight_wz_max"])))
        self._ramp_update(t, imu_pitch_deg, cmd)
        return ExecCmd(Mode.WALK_FLAT, cmd, phase="walk_out")

    def _points_back(self, p_r, t_exposure: float) -> bool:
        """cross_ramp, after the climb: does this point lead back towards where the IMU saw the climb (over the ramp
        just crossed)? Seen from beyond the exit, the (symmetric) ramp looks like it does before the crossing and a
        memoryless VLA points at it again (2026-11-28: the completion turn was released and the robot walked back)."""
        r = self.cfg["ramp"]
        if self.stage_kind != "cross_ramp" or self.up_xy is None or self._from_climb_m() < r["back_filter_m"]:
            return False
        q = se2_apply(self.odo.pose_at(t_exposure), np.asarray(p_r, float)) - self.odo.pose[:2]
        b = self.up_xy - self.odo.pose[:2]
        if np.linalg.norm(q) < 1e-6:
            return False
        ang = math.degrees(math.acos(float(np.clip(q @ b / (np.linalg.norm(q) * np.linalg.norm(b)), -1.0, 1.0))))
        return ang <= r["back_cone_deg"]

    def _crossed(self) -> bool:
        """cross_ramp done by the executor's own state: climb seen, now flat and this far (straight line, odometry)
        from the climb position. Used only when the VLA has nothing to follow (IMU alone gives false climbs)."""
        r = self.cfg["ramp"]
        # + walked straight on flat ground since the ramp: turning on the descent reads flat when facing across the slope,
        # and a false climb before the ramp made the distance alone too short (2026-11-28, oracle gate: 2 / 36 early)
        return (self.stage_kind == "cross_ramp" and self.up_xy is not None and not self.on_ramp
                and self._from_climb_m() >= r["crossed_m"] and self.flat_walk_m >= r["crossed_flat_walk_m"])

    def _take_point(self, p_r, dironly: bool, t_exposure: float, now: float) -> None:
        self.point_odom = se2_apply(self.odo.pose_at(t_exposure), p_r)
        self.point_t = now
        self.point_dironly = dironly
        self.last_pr = (np.asarray(p_r, float).copy(), dironly)

    # -- drive laws ------------------------------------------------------------------------------------
    def _goto(self, p_r, f, dironly=False, near=False):
        bearing = math.atan2(p_r[1], p_r[0])
        d = float(np.linalg.norm(p_r))
        if not near and abs(math.degrees(bearing)) > f["turn_in_place_deg"]:
            return (0.0, 0.0, math.copysign(f["turn_wz"], bearing))
        vx = f["vx_max"] if (dironly or d > f["slow_m"]) else f["vx_min"]
        wmax = self.cfg["committed"]["near_wz_max"] if near else f["wz_max"]
        return (vx, 0.0, float(np.clip(f["k_yaw"] * bearing, -wmax, wmax)))

    def _ramp_update(self, t: float, pitch_deg: float, cmd) -> None:
        """on_ramp (not latched): the low-passed IMU pitch deviates from the flat value by more than the up / down
        threshold for hold_s of straight walking; back to flat when it stays within flat_thresh for hold_s."""
        r = self.cfg["ramp"]
        straight = cmd[0] > 0.05 and abs(cmd[2]) <= r["straight_wz_max"]
        xy = self.odo.pose[:2].copy()
        if self.on_ramp:
            self.flat_walk_m = 0.0
        elif straight and self._flat_xy is not None:
            self.flat_walk_m += float(np.linalg.norm(xy - self._flat_xy))
        self._flat_xy = xy
        if self._t_prev is None:
            self._t_prev = t
            return
        a = min(1.0, (t - self._t_prev) / r["pitch_lp_s"])
        dt = t - self._t_prev
        self._t_prev = t
        self.pitch_lp = pitch_deg if self.pitch_lp is None else self.pitch_lp + a * (pitch_deg - self.pitch_lp)
        dev = self.pitch_lp - r["flat_pitch_deg"]
        if not self.on_ramp:      # entering: only while walking straight (turns rock the trunk pitch)
            want = straight and (dev < -r["up_thresh_deg"] or dev > r["down_thresh_deg"])
            need = r["hold_s"]
        else:                     # leaving: whatever the robot does (turning near the exit kept it "on the ramp")
            want = not (abs(dev) < r["flat_thresh_deg"])
            need = r["leave_hold_s"]
        self._ramp_hold = self._ramp_hold + dt if want != self.on_ramp else 0.0
        if self._ramp_hold >= need:
            self.on_ramp = want
            self._ramp_hold = 0.0
            if want and dev < 0 and not self.ramp_up:
                self.ramp_up = True
                self.up_at_dist = self.stage_dist
                self.up_xy = self.odo.pose[:2].copy()
            self.ramp_down = self.ramp_down or (want and dev > 0)
            if not want and self.ramp_down and self.ramp_flat_from is None:
                self.ramp_flat_from = self.stage_dist

    def _arrive(self, t: float) -> ExecCmd:
        if self.stage_kind == "kick":
            p = self.robot_point(self.lock_odom)
            b = math.atan2(p[1], p[0])
            if abs(math.degrees(b)) > self.cfg["kick"]["face_tol_deg"] and t - self.t_phase < 6.0:
                return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, math.copysign(self.cfg["follow"]["turn_wz"], b)), phase="committed")
            self._set("look_down", t)
            return ExecCmd(Mode.STAND, phase="look_down")
        if self.stage_kind in ("flag", "cross_ramp"):
            self._set("confirm", t)
            return ExecCmd(Mode.STAND, phase="confirm")
        self._set("done", t)
        return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "lock_arrival"})

    # -- one executor tick -------------------------------------------------------------------------------
    def step(self, t: float, imu_pitch_deg: float, kick_active: bool, detector=None) -> ExecCmd:
        c = self.cfg
        f = c["follow"]
        ph = self.phase
        xy = self.odo.pose[:2]
        if self._last_xy is not None:
            self.stage_dist += float(np.linalg.norm(xy - self._last_xy))
        self._last_xy = xy.copy()
        dt = 1.0 / float(c["rate_hz"])
        if ph in ("follow", "ramp") and t - self.point_t > c["vla_stale_s"]:
            ph = "settle"
            self._set("settle", t - c["settle_s"])          # wait for a fresh output (no settle delay)
        if ph == "settle":
            return ExecCmd(Mode.STAND, phase="settle")
        if ph == "stand":
            if self.stage_kind == "wait" and self.duration_s is not None and t - self.stand_since >= self.duration_s:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "wait_elapsed"})
            return ExecCmd(Mode.STAND, phase="stand")
        if ph == "turn":
            wo = None
            if self.stage_kind == "cross_ramp" and c["ramp"]["walk_out"]:
                wo = self._walk_out(t, imu_pitch_deg, dt)      # updates the ramp state itself
                if wo is None:   # keep the ramp state current while turning (it was only updated while walking: a search
                    # turn started at the foot of the descent kept "on the ramp" latched and the crossing never completed)
                    self._ramp_update(t, imu_pitch_deg, (0.0, 0.0, self.turn_dir * c["turn"]["wz"]))
            if self._crossed():                   # crossed and nothing left to follow: the ramp stage is done
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True,
                               info={"how": "climb_odometry", "from_climb_m": self._from_climb_m(), "unlocks": self.n_unlocks,
                                     "back_ignored": self.n_back_ignored})
            self.turn_time += dt
            if self.turn_time > c["turn"]["timeout_s"]:
                return ExecCmd(Mode.STAND, phase="turn", fail="search_timeout")
            if wo is not None:
                return wo
            return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, self.turn_dir * c["turn"]["wz"]), phase="turn")
        if ph in ("follow", "ramp"):
            self.turn_time = 0.0
            p = self.robot_point(self.point_odom)
            cmd = self._goto(p, f if ph == "follow" else {**f, **c["ramp"]["follow"]}, self.point_dironly)
            if self.stage_kind == "cross_ramp":
                self._ramp_update(t, imu_pitch_deg, cmd)
            return ExecCmd(Mode.WALK_FLAT, cmd, phase=ph)
        if ph == "committed" and t - self.t_phase > c["committed"]["timeout_s"]:
            self.n_unlocks += 1               # cannot reach the locked point (e.g. against a rail): back to the VLA
            self.lock_odom = None
            self._set("settle", t - c["settle_s"])
            return ExecCmd(Mode.STAND, phase="settle")
        if ph == "committed":
            p = self.robot_point(self.lock_odom)
            d = float(np.linalg.norm(p))
            cc = c["committed"]
            if self.stage_kind == "kick":
                target = c["kick"]["stand_back_m"]          # stop this far before the locked point (the ball)
                if d <= target + c["arrive_m"]["kick"] or p[0] < target * 0.5:
                    return self._arrive(t)
                near = d < target + cc["near_m"]
            else:
                arrive = c["arrive_m"][self.stage_kind]
                if d < arrive or (p[0] < cc["behind_x"] and d < cc["near_m"]):
                    return self._arrive(t)
                near = d < cc["near_m"]
            if self.stage_kind == "cross_ramp":
                self._ramp_update(t, imu_pitch_deg, (f["vx_min"], 0.0, 0.0))
            return ExecCmd(Mode.WALK_FLAT, self._goto(p, {**f, "vx_max": f["vx_min"]}, near=near), phase="committed")
        if ph == "confirm":
            if self.stage_kind == "cross_ramp" and not self.ramp_up:
                # no climb seen by the IMU (seen in 29 / 29 real crossings): the locked point is not past the ramp -> go on
                self.n_unlocks += 1
                self.lock_odom = None
                self._set("settle", t - c["settle_s"])
                return ExecCmd(Mode.STAND, phase="settle")
            if self.stage_kind in c["confirm"]["turn_full_circle"]:
                if self._confirm_yaw0 is None:
                    self._confirm_yaw0, self._confirm_turned = float(self.odo.pose[2]), 0.0
                    self._confirm_prev = float(self.odo.pose[2])
                self._confirm_turned += abs(wrap(float(self.odo.pose[2]) - self._confirm_prev))
                self._confirm_prev = float(self.odo.pose[2])
                if self._confirm_turned < 2 * math.pi and t - self.t_phase < c["confirm"]["turn_timeout_s"]:
                    return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, -c["turn"]["wz"]), phase="confirm")
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "lock_arrival_full_turn", "unlocks": self.n_unlocks})
            if t - self.t_phase >= c["confirm"]["wait_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "lock_arrival_confirmed", "unlocks": self.n_unlocks})
            return ExecCmd(Mode.STAND, phase="confirm")
        k = c["kick"]
        if ph == "look_down":
            el = t - self.t_phase
            if el < k["settle_s"]:
                return ExecCmd(Mode.STAND, phase="look_down")
            if el < k["settle_s"] + k["head_down_s"]:
                return ExecCmd(Mode.STAND, head_cmd=tuple(k["head_down_cmd"]), phase="look_down")
            det = detector() if (detector is not None and k["detect"] != "lock_odometry") else None
            if det is None and k["detect"] != "lock_odometry":
                self.n_detect_fail += 1                    # not in view: give up the sequence, back to the VLA
                if self.n_detect_fail > k["max_detect_fail"]:
                    return ExecCmd(Mode.STAND, phase="look_down", fail="ball_not_detected")
                self.lock_odom = None
                self._set("settle", t)
                return ExecCmd(Mode.STAND, phase="settle")
            if det is not None:
                self.ball_odom = se2_apply(self.odo.pose, det)
                self.detect_info = {"source": "detector", "ball_robot": [float(det[0]), float(det[1])]}
            else:              # only the locked point + odometry: the ball is the locked point
                self.ball_odom = self.lock_odom.copy()
                self.detect_info = {"source": "lock_odometry"}
            self._aim(t)
            return ExecCmd(Mode.STAND, phase="kick_turn")
        if ph == "kick_turn":
            err = wrap(self.kick_heading - self.odo.pose[2])
            if t - self.t_phase < k["head_up_s"]:
                return ExecCmd(Mode.STAND, phase="kick_turn")     # head back up first
            if abs(math.degrees(err)) < k["turn_tol_deg"] or t - self.t_phase > k["head_up_s"] + k["turn_timeout_s"]:
                self._set("kick_window", t)
                return ExecCmd(Mode.STAND, phase="kick_window")
            return ExecCmd(Mode.WALK_FLAT, (0.0, 0.0, math.copysign(f["turn_wz"], err)), phase="kick_turn")
        if ph == "kick_window":
            b = self.robot_point(self.ball_odom)
            ey = b[1] - k["foot_y"]
            if b[0] <= k["stop_x"] and abs(ey) <= k["y_tol"]:
                self._set("kick_stop", t)          # stop, then kick from standing (kicks out of a walk toppled it)
                return ExecCmd(Mode.STAND, phase="kick_stop")
            if b[0] < k["abort_x"] or t - self.t_phase > k["window_timeout_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", fail="kick_misaligned", info={"ball_robot": [float(b[0]), float(b[1])]})
            if b[0] < k["straight_x"]:
                return ExecCmd(Mode.WALK_FLAT, (k["vx"], 0.0, 0.0), phase="kick_window")      # straight steps into the kick
            off = float(np.clip(k["k_lat_rad_per_m"] * ey, -math.radians(k["lat_max_deg"]), math.radians(k["lat_max_deg"])))
            wz = float(np.clip(k["k_heading"] * wrap(self.kick_heading + off - self.odo.pose[2]), -k["wz_max"], k["wz_max"]))
            return ExecCmd(Mode.WALK_FLAT, (k["vx"], 0.0, wz), phase="kick_window")
        if ph == "kick_stop":
            if t - self.t_phase < k["stop_s"]:
                return ExecCmd(Mode.STAND, phase="kick_stop")
            if k.get("recheck") and detector is not None and k["detect"] != "lock_odometry":
                self._set("kick_check", t)      # look down again before kicking: the walk since the look-down was odometry only
                return ExecCmd(Mode.STAND, head_cmd=tuple(k["head_down_cmd"]), phase="kick_check")
            b = self.robot_point(self.ball_odom)
            ey = b[1] - k["foot_y"]
            if k["abort_x"] <= b[0] <= k["window_x_max"] and abs(ey) <= k["y_tol"]:
                self._set("kick", t)
                self.detect_info["ball_robot_at_trigger"] = [float(b[0]), float(b[1])]
                return ExecCmd(Mode.KICK, kick_foot=k["foot"], phase="kick")
            self._set("done", t)
            return ExecCmd(Mode.STAND, phase="done", fail="kick_misaligned", info={"ball_robot": [float(b[0]), float(b[1])], "at": "stop"})
        if ph == "kick_check":
            if t - self.t_phase < k["check_head_down_s"]:
                return ExecCmd(Mode.STAND, head_cmd=tuple(k["head_down_cmd"]), phase="kick_check")
            det = detector()
            self.n_checks += 1
            if det is None and self.n_checks > 1:
                # after backing off and walking in again the ball is not where it was: it was pushed away -> do not kick
                # blind, give the stage back to the VLA (it finds the ball again; the stage timeout bounds this)
                self.detect_info["recheck"] = self.detect_info.get("recheck", []) + [None]
                self.lock_odom = None
                self.n_checks = 0
                self._set("settle", t)
                return ExecCmd(Mode.STAND, phase="settle")
            if det is None:                      # first check, not in the picture: decide on the odometry estimate as before
                b = self.robot_point(self.ball_odom)
                self.detect_info["recheck"] = self.detect_info.get("recheck", []) + [None]
            else:
                self.ball_odom = se2_apply(self.odo.pose, det)
                b = np.asarray(det, float)
                self.detect_info["recheck"] = self.detect_info.get("recheck", []) + [[float(b[0]), float(b[1])]]
            ey = b[1] - k["foot_y"]
            if k["abort_x"] <= b[0] <= k["window_x_max"] and abs(ey) <= k["y_tol"]:
                self.detect_info["ball_robot_at_trigger"] = [float(b[0]), float(b[1])]
                self._set("kick_raise", t)       # head back up, then kick from standing
                return ExecCmd(Mode.STAND, phase="kick_raise")
            if det is None or self.n_checks >= k["max_checks"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", fail="kick_misaligned",
                               info={"ball_robot": [float(b[0]), float(b[1])], "at": "check", "checks": self.n_checks})
            # out of the window: back off to the look-down distance and approach again (turning / stepping in this close
            # pushed the ball away: A/B 2026-11-28, 54 % vs 64 % without the re-check)
            self._set("kick_back", t)
            return ExecCmd(Mode.STAND, phase="kick_back")
        if ph == "kick_raise":
            if t - self.t_phase < k["head_up_s"]:
                return ExecCmd(Mode.STAND, phase="kick_raise")
            self._set("kick", t)
            return ExecCmd(Mode.KICK, kick_foot=k["foot"], phase="kick")
        if ph == "kick_back":
            if t - self.t_phase < k["head_up_s"]:
                return ExecCmd(Mode.STAND, phase="kick_back")
            b = self.robot_point(self.ball_odom)
            if b[0] < k["back_to_x"] and t - self.t_phase < k["head_up_s"] + k["back_timeout_s"]:
                return ExecCmd(Mode.WALK_FLAT, (-k["back_vx"], 0.0, 0.0), phase="kick_back")
            self._aim(t)
            return ExecCmd(Mode.STAND, phase="kick_turn")
        if ph == "kick":
            if t - self.t_phase > 0.15 and not kick_active:
                self._set("kick_after", t)
            return ExecCmd(Mode.STAND, phase="kick")
        if ph == "kick_after":
            if t - self.t_phase >= k["after_s"]:
                self._set("done", t)
                return ExecCmd(Mode.STAND, phase="done", done=True, info={"how": "kick_done"})
            return ExecCmd(Mode.STAND, phase="kick_after")
        return ExecCmd(Mode.STAND, phase=ph, done=(ph == "done"))
