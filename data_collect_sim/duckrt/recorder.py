"""Episode recorder: hangs on SimRuntime.on_tick (the runtime's loop is not modified).

One table row per upper-layer tick (row_hz, configs/recorder.yaml), stored in steps.parquet;
upright head-camera frames at image_hz as JPEG (the model image is NOT stored: duckrt.dataset
re-derives it with duckrt.preprocess, so a new crop needs no re-recording).

Timing: on_tick(state, frame, command) runs after the tick's physics; `state` and the frame were
taken at the tick's start (frame exposure = state.t, the runtime camera clock is set to image_hz).
Privileged values are snapshotted at the end of every tick, i.e. at the start of the next one, so
each row's privileged block is at the same time as its robot-side block (row t = state.t).

Row columns (ROW_SCHEMA): index (episode_id, step, t, image_file, image_t); robot-side (imu_quat,
gyro, imu_pitch_roll, joint_pos, joint_vel, head_q); measurable camera / motion (cam_att_meas,
gyro_body_meas, see below); truth at the row / exposure time (cam_ang_vel, cam_dyn_offset); command (cmd_mode, cmd, head_cmd,
body_cmd, cmd_seq, skill_id, subinstr_text, subinstr_id); runtime (phase, fall_flag, events);
camera (T_world_cam, T_robot_cam: of the frame when there is one, else at the row time);
privileged (base_pos, base_quat, base_yaw, base_lin_vel, ball_pos, ball_vel; ball = the module "ball" when
there is one, i.e. the TARGET ball, not a distractor). Labels are NOT row columns: an oracle collector
(scripts/record_oracle.py) logs them into extra tables (log_row -> <name>.parquet, LABEL_SCHEMA).

Schema 3 (2026-11-28, oracle collection): extra tables (labels / visible / decision_labels /
decision_visible / exec), collector hooks on_frame(step, frame, snapshot) and on_decision(row, variants),
and the decision stream records the frames chosen by BOTH metrics (trunk_gyro and camera_fk): the
configured one in the original columns (metric_source), the other in alt_* columns.

Schema 2 (phase 3 supplement): with dynamic camera shake the trunk attitude and the picture no longer
agree, so two attitudes are kept for the VLA input:
  imu_pitch_roll  trunk pitch / roll [rad] from the IMU quaternion: unaffected by any camera perturbation;
  cam_att_meas    camera pitch / roll relative to gravity [deg] as the robot can compute it (body pose x head
                  FK x nominal mount): INCLUDES the dynamic shake (the IMU would see that motion), EXCLUDES
                  the mount offset (nothing measures it), plus configs/shake.yaml sensing noise / delay.
  gyro_body_meas  trunk gyro [rad/s, trunk frame] + (optionally) the injected shake's rate + noise.
  cam_ang_vel     true camera angular velocity [rad/s, camera OpenCV frame] incl. the dynamic shake.
  cam_dyn_offset  dynamic shake offsets [pitch, roll, yaw deg (cam_angles convention), height m].
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from duckrt.config import CONFIG_DIR, ROOT, load_yaml, resolve

SCHEMA_VERSION = 3
F32, F64 = pa.float32(), pa.float64()


def _vec(t, n):
    return pa.list_(t, n)


ROW_SCHEMA = pa.schema([
    ("episode_id", pa.string()), ("step", pa.int32()), ("t", F64),
    ("image_file", pa.string()), ("image_t", F64),
    ("imu_quat", _vec(F64, 4)), ("gyro", _vec(F32, 3)), ("imu_pitch_roll", _vec(F32, 2)),
    ("joint_pos", _vec(F32, 14)), ("joint_vel", _vec(F32, 14)), ("head_q", _vec(F32, 4)),
    ("cam_att_meas", _vec(F32, 2)), ("gyro_body_meas", _vec(F32, 3)), ("cam_ang_vel", _vec(F32, 3)),
    ("cam_dyn_offset", _vec(F32, 4)),
    ("cmd_mode", pa.string()), ("cmd", _vec(F32, 3)), ("head_cmd", _vec(F32, 4)), ("body_cmd", _vec(F32, 6)),
    ("cmd_seq", pa.int64()), ("skill_id", pa.int16()), ("subinstr_text", pa.string()), ("subinstr_id", pa.int32()),
    ("phase", pa.string()), ("fall_flag", pa.bool_()), ("events", pa.list_(pa.string())),
    ("T_world_cam", _vec(F64, 16)), ("T_robot_cam", _vec(F64, 16)),
    ("base_pos", _vec(F64, 3)), ("base_quat", _vec(F64, 4)), ("base_yaw", F64), ("base_lin_vel", _vec(F64, 3)),
    ("ball_pos", _vec(F64, 3)), ("ball_vel", _vec(F64, 3)),
])
# decision stream (phase 3 supplement step 4, duckrt.frame_select): one row per VLA decision (decision_hz),
# the steadiest frame of the last window_s ("sel") and the one that would be used without selection
# ("nosel" = latest candidate); both rendered from 30 fps kinematic snapshots into decision_frames/.
DECISION_SCHEMA = pa.schema([
    ("episode_id", pa.string()), ("k", pa.int32()), ("t_decision", F64), ("row_step", pa.int32()),
    ("image_file", pa.string()), ("t_exposure", F64), ("staleness_s", F64), ("metric", F32),
    ("cam_ang_vel", _vec(F32, 3)), ("gyro_body_meas", _vec(F32, 3)), ("cam_att_meas", _vec(F32, 2)),
    ("T_world_cam", _vec(F64, 16)), ("T_robot_cam", _vec(F64, 16)), ("base_pos", _vec(F64, 3)), ("base_yaw", F64),
    ("cand_t", pa.list_(F64)), ("cand_metric", pa.list_(F32)), ("cand_cam_ang_vel_norm", pa.list_(F32)),
    ("nosel_image_file", pa.string()), ("nosel_t_exposure", F64), ("nosel_staleness_s", F64), ("nosel_metric", F32),
    ("nosel_cam_ang_vel", _vec(F32, 3)), ("nosel_T_world_cam", _vec(F64, 16)), ("nosel_T_robot_cam", _vec(F64, 16)),
    # schema 3: which metric chose image_file, and the frame chosen by the other metric (alt_*)
    ("metric_source", pa.string()), ("alt_metric_source", pa.string()), ("cand_metric_alt", pa.list_(F32)),
    ("alt_image_file", pa.string()), ("alt_t_exposure", F64), ("alt_staleness_s", F64), ("alt_metric", F32),
    ("alt_cam_ang_vel", _vec(F32, 3)), ("alt_T_world_cam", _vec(F64, 16)), ("alt_T_robot_cam", _vec(F64, 16)),
])
# labels.parquet (one row per saved fixed-interval frame, key episode_id / step) and decision_labels.parquet
# (one row per decision and frame variant), written by scripts/record_oracle.py from duckrt.ideal_vla:
LABEL_SCHEMA = {"skill_gt": "int16, skill id (configs/skills.yaml) of the ideal VLA for this frame",
                "point_uv": "float32[2], model-image pixel of the PATH LOOK-AHEAD point: the farthest point 0.65-0.8 m "
                            "(configs/oracle.yaml ideal_vla.lookahead_m) along the A* path, or the path's end when nearer, that "
                            "lies on walkable ground visible in the model image; NOT the target's own contact point. NaN when "
                            "the label has no point (search)",
                "point_world": "float64[3], the same point in the world (relabel with another crop / K)",
                "point_valid": "bool, the label has a point",
                "reason": "ok / target_not_visible / path_offscreen / no_path",
                "phase": "executor phase at that frame: follow / search / ramp (train), committed (after a lock), "
                         "head_down (kick look-down), wait",
                "train": "bool, the frame is used for training (phase in configs/oracle.yaml collect.train_phases)"}
# extra tables (log_row); None = schema inferred
_F2, _F3 = _vec(F32, 2), _vec(F64, 3)
LABEL_TABLE_SCHEMA = pa.schema([      # contract fields: configs/vla_io.yaml labels
    ("episode_id", pa.string()), ("step", pa.int32()), ("t", F64), ("image_file", pa.string()),
    ("stream", pa.string()),            # fixed (fixed-interval frames) / latest / sel_trunk_gyro / sel_camera_fk (decision frames)
    ("k", pa.int32()),                  # decision index (decision streams)
    ("stage", pa.int32()), ("stage_kind", pa.string()), ("subinstr_text", pa.string()), ("subinstr_id", pa.int32()),
    ("skill_id", pa.int16()), ("skill_name", pa.string()), ("point_valid", pa.bool_()), ("target_uv", _F2),
    ("patch_index", pa.int16()), ("patch_offset", _F2), ("point_world", _F3), ("path_s", F32), ("path_len", F32),
    ("reason", pa.string()), ("target_area_px", pa.int32()),
    ("phase", pa.string()), ("exec_phase", pa.string()), ("train_mask", pa.bool_()), ("stage_ok", pa.bool_()),
    ("cam_att_meas_rad", _F2), ("imu_pitch_roll_rad", _F2), ("cam_ang_vel", _vec(F32, 3)), ("staleness_s", F32),
    ("T_world_cam", _vec(F64, 16)),
])
VISIBLE_TABLE_SCHEMA = pa.schema([
    ("episode_id", pa.string()), ("step", pa.int32()), ("stream", pa.string()), ("k", pa.int32()), ("variant", pa.string()),
    ("object_id", pa.string()), ("object_type", pa.string()), ("in_image", pa.bool_()), ("area_px", pa.int32()),
    ("bbox_uv", _vec(pa.int32(), 4)), ("in_view_frac", F32), ("occluded_frac", F32), ("n_facing", pa.int32()),
    ("n_in_view", pa.int32()), ("n_seen", pa.int32()),
])
TABLE_SCHEMAS = {"labels": LABEL_TABLE_SCHEMA,
                 "visible": VISIBLE_TABLE_SCHEMA, "decision_visible": VISIBLE_TABLE_SCHEMA}
INDEX_SCHEMA = pa.schema([("episode_id", pa.string()), ("status", pa.string()), ("path", pa.string()),
                          ("source", pa.string()), ("success", pa.bool_()), ("failure_reason", pa.string()),
                          ("duration_s", F64), ("n_rows", pa.int32()), ("n_frames", pa.int32()), ("layout", pa.string()),
                          ("scene_seed", pa.int64()), ("robot", pa.string()), ("created", pa.string())])


def repo_commit() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": sha, "dirty": dirty}
    except Exception as e:  # noqa: BLE001
        return {"commit": None, "error": str(e)}


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("_") or k in ("_arena_size", "_arena_centre")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


class Recorder:
    def __init__(self, rt, root: str | Path | None = None, cfg: dict | None = None):
        self.rt = rt
        self.cfg = cfg or load_yaml(CONFIG_DIR / "recorder.yaml")
        self.root = resolve(root or self.cfg["default_root"])
        self.row_period = 1.0 / float(self.cfg["row_hz"])
        self.img_period = 1.0 / float(self.cfg["image_hz"])
        self.active = False
        self._prev_on_tick = rt.on_tick
        rt.on_tick = self._on_tick
        if rt.camera is None or not getattr(rt.camera, "real", False):
            raise RuntimeError("the recorder needs the real-camera model (robot camera config with intrinsics_from)")
        self.debug_types = set(self.cfg.get("debug_segmentation_types") or [])
        self.sensing = load_yaml(CONFIG_DIR / "shake.yaml")["sensing"]
        self.fsel = load_yaml(CONFIG_DIR / "frame_select.yaml")
        self.cands = None
        self.overhead_s = 0.0
        self.on_frame = None             # collector hook: (step, FrameMsg, snapshot dict) for every saved frame
        self.on_decision = None          # collector hook: (decision row, {variant: (candidate, rgb, seg | None)})
        self.cand_extra_fn = None        # SimCandidates extra_fn (e.g. the executor's measurable camera pose)
        self.segment = False             # render a segmentation with every frame (labels need it)

    # -- episode control -----------------------------------------------------------------------
    def start(self, source: str, episode_id: str | None = None, scene: dict | None = None, extra_meta: dict | None = None) -> str:
        """source: teleop / script / oracle. scene: {layout, scene_seed, randomization, ...} (meta)."""
        if self.active:
            raise RuntimeError("episode already recording")
        rt = self.rt
        self.episode_id = episode_id or f"{dt.datetime.now():%Y%m%d_%H%M%S}_{source}_{np.random.default_rng().integers(1 << 30):08x}"
        self.dir = self.root / "_incoming" / self.episode_id
        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "frames").mkdir(parents=True)
        (self.dir / "decision_frames").mkdir()
        self.source, self.scene, self.extra_meta = source, dict(scene or {}), dict(extra_meta or {})
        self.rows: list[dict] = []
        self.debug_rows: list[dict] = []
        self.n_frames = 0
        self.t0 = rt.t
        self.next_row_t = rt.t
        self.next_img_t = rt.t
        rt.render_head = True
        rt.camera.fps = float(self.cfg["image_hz"])
        rt.next_frame_t = rt.t
        if self.debug_types or self.segment:
            rt.camera.debug_segmentation = True
        self.tables: dict[str, list[dict]] = {}
        self.annotation = {"skill_id": None, "subinstr_text": None, "subinstr_id": None}
        self._events: list[str] = []
        self._kick_prev = rt.switcher.kick is not None
        self._fall_prev = rt.switcher.fall_flag
        sseed = (self.scene.get("scene_seed") or 0) if isinstance(self.scene.get("scene_seed"), int) else 0
        self._sense_rng = np.random.default_rng([int(sseed), 21])
        self._att_hist: list[np.ndarray] = []
        self._snap = self._snapshot()
        from duckrt.frame_select import SimCandidates

        phase = float(np.random.default_rng([int(sseed), 22]).uniform(0.0, 1.0 / float(self.fsel["camera_fps"])))
        self._cand_phase = phase
        self.cands = SimCandidates(rt, self.fsel, keep_s=float(self.fsel["window_s"]) + 0.2, sensing=self.sensing, phase_s=phase,
                                   extra_fn=self.cand_extra_fn)
        self.decisions: list[dict] = []
        self.next_dec_t = rt.t + float(self.fsel["window_s"])
        self.active = True
        return self.episode_id

    def log_row(self, table: str, row: dict) -> None:
        """Append a row to an extra table, written as <episode>/<table>.parquet by stop()."""
        self.tables.setdefault(table, []).append(row)

    def annotate(self, skill_id: int | None = None, subinstr_text: str | None = None, subinstr_id: int | None = None) -> None:
        """Sticky annotations written into every following row (executor / oracle / script)."""
        self.annotation = {"skill_id": skill_id, "subinstr_text": subinstr_text, "subinstr_id": subinstr_id}

    def _detach(self) -> None:
        if self.cands is not None:
            self.cands.detach()
            self.cands = None

    def discard(self) -> None:
        if self.active:
            shutil.rmtree(self.dir, ignore_errors=True)
        self.active = False
        self._detach()
        self.rt.camera.debug_segmentation = False

    def stop(self, success: bool, failure_reason: str | None = None) -> Path:
        """Write steps.parquet + meta.json, move the episode to <root>/<id> (or <root>/failed/<id>), update the index."""
        if not self.active:
            raise RuntimeError("not recording")
        self.active = False
        self._detach()
        self.rt.camera.debug_segmentation = False
        tbl = pa.Table.from_pylist(self.rows, schema=ROW_SCHEMA)
        pq.write_table(tbl, self.dir / "steps.parquet")
        pq.write_table(pa.Table.from_pylist(self.decisions, schema=DECISION_SCHEMA), self.dir / "decisions.parquet")
        for name, rows in self.tables.items():
            if rows:
                pq.write_table(pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS.get(name)), self.dir / f"{name}.parquet")
        meta = self._meta(success, failure_reason)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        if self.debug_rows:
            (self.dir / "debug_segmentation.json").write_text(json.dumps(self.debug_rows))
        status = "ok" if success else "failed"
        dest = (self.root / self.episode_id) if success else (self.root / "failed" / self.episode_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(self.dir), str(dest))
        try:
            self.dir.parent.rmdir()   # _incoming, when empty
        except OSError:
            pass
        self._update_index(meta, status, dest)
        return dest

    # -- per tick ------------------------------------------------------------------------------
    def _on_tick(self, state, frame, command) -> None:
        if self._prev_on_tick is not None:
            self._prev_on_tick(state, frame, command)
        if not self.active:
            return
        w0 = time.perf_counter()
        sw = self.rt.switcher
        kick_now = sw.kick is not None
        if kick_now and not self._kick_prev:
            self._events.append(f"kick_start@{state.t:.3f}")
        if self._kick_prev and not kick_now:
            self._events.append(f"kick_end@{state.t:.3f}")
        if sw.fall_flag and not self._fall_prev:
            self._events.append(f"fall@{state.t:.3f}")
        self._kick_prev, self._fall_prev = kick_now, sw.fall_flag
        if state.t >= self.next_row_t - 1e-9:
            img_file = img_t = None
            ext = None
            if frame is not None and frame.t_exposure >= self.next_img_t - 1e-9:
                img_file = f"{len(self.rows):06d}.jpg"
                bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg["jpeg_quality"])])
                (self.dir / "frames" / img_file).write_bytes(buf.tobytes())
                img_t = float(frame.t_exposure)
                ext = frame.cam_extrinsics
                self.n_frames += 1
                self.next_img_t += self.img_period
                if self.debug_types and "segmentation" in frame.meta:
                    self.debug_rows.append({"step": len(self.rows), **self._debug_centroids(frame)})
            self.rows.append(self._row(state, command, img_file, img_t, ext))
            if img_file is not None and self.on_frame is not None:
                self.on_frame(len(self.rows) - 1, frame, self._snap)
            self._events = []
            self.next_row_t += self.row_period
        if state.t >= self.next_dec_t - 1e-9:
            self._decide(state.t)
            self.next_dec_t += 1.0 / float(self.fsel["decision_hz"])
        self._snap = self._snapshot()
        self.overhead_s += time.perf_counter() - w0

    def _write_jpg(self, path: Path, img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg["jpeg_quality"])])
        path.write_bytes(buf.tobytes())

    def _decide(self, t_d: float) -> None:
        """Decision k at t_d (= this tick's state time; only candidates exposed at or before t_d)."""
        sel = self.cands.select(t_d)
        if sel is None:
            return
        alt = self.cands.select(t_d, alt=True)
        items, cam = self.cands.items, self.rt.camera
        c, cl, ca = items[sel.index], items[sel.latest_index], items[alt.index]
        k = len(self.decisions)
        f_sel = f"{k:05d}_sel.jpg"
        rgb = {sel.index: self.cands.render(c, cam.width, cam.height)}
        self._write_jpg(self.dir / "decision_frames" / f_sel, rgb[sel.index])
        files = {sel.index: f_sel}
        f_nosel = f_sel
        if sel.latest_index != sel.index:
            f_nosel = f"{k:05d}_latest.jpg" if self.fsel["recorder"]["render_nosel"] else None
            if f_nosel:
                rgb[sel.latest_index] = self.cands.render(cl, cam.width, cam.height)
                self._write_jpg(self.dir / "decision_frames" / f_nosel, rgb[sel.latest_index])
                files[sel.latest_index] = f_nosel
        if alt.index not in files:
            f_alt = f"{k:05d}_alt.jpg"
            rgb[alt.index] = self.cands.render(ca, cam.width, cam.height)
            self._write_jpg(self.dir / "decision_frames" / f_alt, rgb[alt.index])
            files[alt.index] = f_alt
        win = [items[i] for i in sel.window]
        self.decisions.append({
            "episode_id": self.episode_id, "k": k, "t_decision": t_d, "row_step": len(self.rows) - 1,
            "image_file": f_sel, "t_exposure": c["t"], "staleness_s": sel.staleness, "metric": c["metric"],
            "cam_ang_vel": c["cam_w"].tolist(), "gyro_body_meas": c["gyro_meas"].tolist(), "cam_att_meas": c["cam_att_meas"].tolist(),
            "T_world_cam": c["T_world_cam"].ravel().tolist(), "T_robot_cam": c["T_robot_cam"].ravel().tolist(),
            "base_pos": c["base_pos"].tolist(), "base_yaw": c["base_yaw"],
            "cand_t": [x["t"] for x in win], "cand_metric": [x["metric"] for x in win],
            "cand_cam_ang_vel_norm": [float(np.linalg.norm(x["cam_w"])) for x in win],
            "nosel_image_file": f_nosel, "nosel_t_exposure": cl["t"], "nosel_staleness_s": t_d - cl["t"], "nosel_metric": cl["metric"],
            "nosel_cam_ang_vel": cl["cam_w"].tolist(), "nosel_T_world_cam": cl["T_world_cam"].ravel().tolist(),
            "nosel_T_robot_cam": cl["T_robot_cam"].ravel().tolist(),
            "metric_source": self.fsel["metric"].get("source", "trunk_gyro"), "alt_metric_source": self.cands.alt_source,
            "cand_metric_alt": [x["metric_alt"] for x in win],
            "alt_image_file": files[alt.index], "alt_t_exposure": ca["t"], "alt_staleness_s": alt.staleness, "alt_metric": ca["metric_alt"],
            "alt_cam_ang_vel": ca["cam_w"].tolist(), "alt_T_world_cam": ca["T_world_cam"].ravel().tolist(),
            "alt_T_robot_cam": ca["T_robot_cam"].ravel().tolist()})
        if self.on_decision is not None:
            src = self.fsel["metric"].get("source", "trunk_gyro")
            variants = {}
            for name, idx in (("nosel", sel.latest_index), (f"sel_{src}", sel.index), (f"sel_{self.cands.alt_source}", alt.index)):
                if idx in rgb:
                    seg = self.cands.render(items[idx], cam.width, cam.height, segmentation=True) if self.segment else None
                    variants[name] = (items[idx], rgb[idx], seg, files[idx])
            self.on_decision(self.decisions[-1], variants)

    def _snapshot(self) -> dict:
        b = self.rt.backend
        ball = None
        for ms in self.rt.backend.world.modules:
            if ms.type == "ball" and (ball is None or ms.id == "ball"):   # the target ball when there are two
                ball = ms
        cam = self.rt.camera
        ext = cam.extrinsics()
        sc = self.sensing
        att = np.asarray(cam.measurable_attitude(b.data), float)
        self._att_hist.append(att)
        d = int(sc["cam_att_meas"]["delay_ticks"])
        del self._att_hist[:-(d + 1)]
        att_meas = self._att_hist[0] + self._sense_rng.normal(0.0, float(sc["cam_att_meas"]["noise_deg"]), 2) \
            if sc["cam_att_meas"]["noise_deg"] > 0 else self._att_hist[0].copy()
        gyro_b = b.base_ang_vel_body()
        if sc["gyro_body_meas"]["includes_dynamic_shake"] and cam.shake is not None:
            from duckrt.camera import _MJ_TO_CV
            w_world = ext.T_world_cam[:3, :3] @ (_MJ_TO_CV @ cam._dyn_rate_cam)
            Rb = np.zeros(9)
            import mujoco as _mj
            _mj.mju_quat2Mat(Rb, b.base_quat())
            gyro_b = gyro_b + Rb.reshape(3, 3).T @ w_world
        if sc["gyro_body_meas"]["noise_rad_s"] > 0:
            gyro_b = gyro_b + self._sense_rng.normal(0.0, float(sc["gyro_body_meas"]["noise_rad_s"]), 3)
        dyn = cam.dynamic
        out = {"base_pos": b.base_pos(), "base_quat": b.base_quat(), "base_yaw": b.base_yaw(),
               "base_lin_vel": b.base_lin_vel_world(), "ext": ext, "ball_pos": None, "ball_vel": None,
               "cam_att_meas": att_meas, "gyro_body_meas": gyro_b, "cam_ang_vel": cam.angular_velocity(b.data),
               "cam_dyn_offset": [dyn["pitch_deg"], -dyn["roll_deg"], dyn["yaw_deg"], dyn["height_m"]]}
        if ball is not None:
            m = b.model
            j = m.joint(f"mod_{ball.id}_free").id
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
            out["ball_pos"], out["ball_vel"] = b.data.qpos[qa:qa + 3].copy(), b.data.qvel[va:va + 3].copy()
        return out

    def _row(self, state, cmd, img_file, img_t, ext) -> dict:
        s = self._snap
        ext = ext or s["ext"]
        qb = self.rt.backend.imu.body_quat(state.imu_quat)
        w, x, y, z = qb
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        sw = self.rt.switcher
        phase = sw.mode.value + (f":{sw.kick.phase}" if sw.kick is not None else "")
        a = self.annotation
        return {
            "episode_id": self.episode_id, "step": len(self.rows), "t": float(state.t), "image_file": img_file, "image_t": img_t,
            "imu_quat": state.imu_quat.tolist(), "gyro": state.gyro.tolist(), "imu_pitch_roll": [pitch, roll],
            "joint_pos": state.joint_pos.tolist(), "joint_vel": state.joint_vel.tolist(), "head_q": self.rt.backend.head_q().tolist(),
            "cam_att_meas": list(map(float, s["cam_att_meas"])), "gyro_body_meas": list(map(float, s["gyro_body_meas"])),
            "cam_ang_vel": list(map(float, s["cam_ang_vel"])), "cam_dyn_offset": list(map(float, s["cam_dyn_offset"])),
            "cmd_mode": None if cmd is None else cmd.mode.value if hasattr(cmd.mode, "value") else str(cmd.mode),
            "cmd": [0.0, 0.0, 0.0] if cmd is None else list(cmd.cmd),
            "head_cmd": [0.0] * 4 if (cmd is None or cmd.head_cmd is None) else list(cmd.head_cmd),
            "body_cmd": [0.0] * 6 if (cmd is None or cmd.body_cmd is None) else list(cmd.body_cmd),
            "cmd_seq": None if cmd is None else int(cmd.seq),
            "skill_id": a["skill_id"], "subinstr_text": a["subinstr_text"], "subinstr_id": a["subinstr_id"],
            "phase": phase, "fall_flag": bool(state.fall_flag), "events": list(self._events),
            "T_world_cam": ext.T_world_cam.ravel().tolist(), "T_robot_cam": ext.T_robot_cam.ravel().tolist(),
            "base_pos": s["base_pos"].tolist(), "base_quat": s["base_quat"].tolist(), "base_yaw": float(s["base_yaw"]),
            "base_lin_vel": s["base_lin_vel"].tolist(),
            "ball_pos": None if s["ball_pos"] is None else s["ball_pos"].tolist(),
            "ball_vel": None if s["ball_vel"] is None else s["ball_vel"].tolist(),
        }

    def _debug_centroids(self, frame) -> dict:
        """Model-image centroid / area of each module of the debug types, from the segmentation
        rendered with the frame (same exposure)."""
        seg = frame.meta["segmentation"]
        pp = self.rt.camera.pp
        m = self.rt.backend.model
        out = {}
        for inst in self.rt.backend.world.modules:
            if inst.type not in self.debug_types:
                continue
            gids = [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"mod_{inst.id}_")
                    and m.geom(g).name.endswith(("_mat", "_zone", "_sphere"))]
            w = pp.upright_to_model(np.isin(seg, gids).astype(np.float32))
            s = float(w.sum())
            if s <= 0:
                out[inst.id] = None
                continue
            v, u = np.mgrid[0:w.shape[0], 0:w.shape[1]]
            out[inst.id] = {"u": float((u * w).sum() / s), "v": float((v * w).sum() / s), "area_px": s,
                            "touches_edge": bool(w[0].any() or w[-1].any() or w[:, 0].any() or w[:, -1].any())}
        return out

    # -- meta / index --------------------------------------------------------------------------
    def _meta(self, success: bool, failure_reason: str | None) -> dict:
        rt = self.rt
        c = rt.camera
        pp = c.pp
        cards = {}
        for role, pol in rt.policies.items():
            cards[role] = {"card": pol.card.name, "onnx": str(pol.card.onnx), "onnx_sha256": _sha256(pol.card.onnx)}
        mods = []
        for st in rt.backend.module_states():
            mods.append(_jsonable({k: st[k] for k in ("id", "type", "definition", "pos", "yaw", "params", "rgba", "sites", "footprint")}))
        return _jsonable({
            "schema_version": SCHEMA_VERSION, "episode_id": self.episode_id, "source": self.source,
            "success": bool(success), "failure_reason": failure_reason,
            "duration_s": float(rt.t - self.t0), "t_start": float(self.t0), "n_rows": len(self.rows), "n_frames": self.n_frames,
            "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "repo": repo_commit(),
            "robot": rt.cfg["robot_name"], "policies": cards,
            "layout": self.scene.get("layout"), "scene_seed": self.scene.get("scene_seed"),
            "randomization": self.scene.get("randomization", {}), "scene_extra": {k: v for k, v in self.scene.items()
                                                                                   if k not in ("layout", "scene_seed", "randomization")},
            "modules": mods,
            "camera": {"image_frame": "upright", "render_size": [c.width, c.height], "K_upright_render": c.K,
                       "K_model": c.K_model, "perturbation": c.perturbation, "image_hz": self.cfg["image_hz"],
                       "jpeg_quality": self.cfg["jpeg_quality"],
                       "crop": {"r0": pp.r0, "size": pp.crop, "model_size": pp.model_size,
                                "note": "crop used at recording time; duckrt.dataset applies the CURRENT camera_real.yaml crop"},
                       "camera_real_yaml_sha256": _sha256(resolve(c.cfg["intrinsics_from"]))},
            "row_hz": self.cfg["row_hz"], "labels_planned": LABEL_SCHEMA, "sensing": self.sensing,
            "frame_select": self.fsel, "decisions": {"file": "decisions.parquet", "frames_dir": "decision_frames", "n": len(self.decisions),
                                                     "camera_phase_s": self._cand_phase},
            "shake": None if c.shake is None else {"multiplier": c.shake.m, "seed": c.shake.seed, "phase0_rad": c.shake.phi0,
                                                   "gait_freq_hz": c.shake.f0, "config": c.shake.cfg},
            **self.extra_meta,
        })

    def _update_index(self, meta: dict, status: str, dest: Path) -> None:
        import fcntl

        with open(self.root / ".index.lock", "w") as lk:      # several recording processes share one root
            fcntl.flock(lk, fcntl.LOCK_EX)
            self._update_index_locked(meta, status, dest)

    def _update_index_locked(self, meta: dict, status: str, dest: Path) -> None:
        p = self.root / "index.parquet"
        rows = pq.read_table(p).to_pylist() if p.exists() else []
        rows = [r for r in rows if r["episode_id"] != meta["episode_id"]]
        lay = meta.get("layout")
        rows.append({"episode_id": meta["episode_id"], "status": status, "path": str(dest.relative_to(self.root)),
                     "source": meta["source"], "success": meta["success"], "failure_reason": meta["failure_reason"],
                     "duration_s": meta["duration_s"], "n_rows": meta["n_rows"], "n_frames": meta["n_frames"],
                     "layout": lay.get("name") if isinstance(lay, dict) else lay, "scene_seed": meta.get("scene_seed"),
                     "robot": meta["robot"], "created": meta["created"]})
        pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), p)
