"""Oracle data collection: ideal VLA (pure label function) -> executor (all state) -> simulation, recorded.

    uv run python scripts/record_oracle.py [--templates single_flag flag_then_kick] [--seeds 4] [--root DIR]
        [--kick-detect privileged_noisy|lock_odometry] [--workers 4] [--seed-offset 0]

Per episode (configs/oracle.yaml): a generated scene (duckrt.scene.randomize, train split seeds), camera mount
perturbation + random dynamic shake, the hd1910 runtime, duckrt.recorder (segmentation with every frame).
* Ideal VLA (duckrt.ideal_vla) on every saved fixed-interval frame (labels.parquet) and on every decision frame
  variant (nosel / sel_trunk_gyro / sel_camera_fk: decision_labels.parquet); the visible set of each frame
  (visible.parquet / decision_visible.parquet). The executor is driven by the decision variant of
  collect.drive_frame at decision_hz.
* Executor (duckrt.executor) at 10 Hz; its command gets the collection disturbance (labels unaffected);
  exec.parquet logs every executor tick (phase, commands, odometry vs truth, lock, search side).
* The upper layer (this script) moves to the next sub-instruction when the executor says done, after a
  TRUTH check that is evaluation only: flag (root on the mat), cross_ramp (crossed end to end), kick (goal).
Writes <root>/<episode>/..., <root>/index.parquet and the gate report <root>/report.md / report.json
(success per stage kind, failure reasons, search side flips / yaw oscillation, kick, label statistics).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, resolve, set_robot  # noqa: E402

TRAIN_SPLIT_MAX = 1_000_000


def deep_set(d: dict, dotted: str, value) -> None:
    *path, last = dotted.split(".")
    for k in path:
        d = d[k]
    d[last] = value


def _imu_pitch_deg(rt) -> float:
    w, x, y, z = rt.backend.imu.body_quat(rt.backend.imu_quat())
    return math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))


def run_episode(job: dict) -> dict:
    try:
        return _run_episode(job)
    except Exception as e:  # noqa: BLE001  (one broken episode must not stop the batch)
        import traceback

        return {"episode_id": f"oracle_{job['template']}_s{job['seed']}", "template": job["template"], "seed": job["seed"], "ok": False,
                "fail": f"exception: {type(e).__name__}: {e}", "stages": [], "events": [], "path": "", "duration_s": 0.0, "n_stages": 0,
                "kinds": [], "traceback": traceback.format_exc()}


def _run_episode(job: dict) -> dict:
    set_robot("hd1910")
    import mujoco

    from duckrt.camera import robot_frame
    from duckrt.evaluation import fallen
    from duckrt.executor import Disturbance, Executor, Odometry, label_phase, se2_inv_apply
    from duckrt.ideal_vla import VlaInput, ideal_vla
    from duckrt.messages import Mode
    from duckrt.nav import Grid, StageNav
    from duckrt.recorder import Recorder
    from duckrt.runtime import SimRuntime
    from duckrt.scene.randomize import _rect_dist, generate
    from duckrt.shake import ShakeInjector
    from duckrt.skills import load_skills
    from duckrt.visibility import VisibilityModel

    cfg, template, seed, root = job["cfg"], job["template"], int(job["seed"]), job["root"]
    cc = cfg["collect"]
    scene = generate(seed, template)
    rcfg = load_yaml(CONFIG_DIR / "randomize.yaml")
    sim_cfg, cam_cfg = load_sim_cfg(), load_camera_cfg()
    rt = SimRuntime(sim_cfg, layout=scene.layout, appearance=scene.appearance, camera_cfg=cam_cfg, render_head=True, seed=seed)
    cam, b = rt.camera, rt.backend
    cam.set_perturbation(scene.camera_perturbation)
    sh_cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    shake_m = None
    if cc.get("shake"):
        shake_m = ShakeInjector.sample_multiplier(sh_cfg, seed) if cc["shake"] == "random" else float(cc["shake"])
        cam.enable_shake(ShakeInjector(sh_cfg, seed=seed, multiplier=shake_m, dt=rt.policies["walk_flat"].period))
    rt.reset(seed=seed)
    m = b.model

    # executor camera model: true mount + calibration residual (PLACEHOLDER residual sizes)
    rng = np.random.default_rng([seed, 31])
    cm = cfg["executor"]["camera_model"]
    pert_cal = copy.deepcopy(cam.perturbation)
    pert_cal["pitch_deg"] += float(rng.normal(0, cm["residual_pitch_deg"]))
    pert_cal["roll_deg"] += float(rng.normal(0, cm["residual_roll_deg"]))
    pert_cal["height_m"] += float(rng.normal(0, cm["residual_height_m"]))

    def meas_pose(data) -> dict:
        R, p = cam._world_R_cv(data, pert_cal, cam.dynamic)
        T_wc = np.eye(4)
        T_wc[:3, :3], T_wc[:3, 3] = R, p
        q = data.qpos[b.free_qadr + 3:b.free_qadr + 7]
        bp = data.qpos[b.free_qadr:b.free_qadr + 3]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        T = np.linalg.inv(robot_frame(bp, yaw)) @ T_wc
        T[2, 3] -= b.ground_height(float(bp[0]), float(bp[1]))
        return {"T_robot_cam_meas": T}

    rec = Recorder(rt, root=root)
    rec.segment = True
    rec.cand_extra_fn = meas_pose
    vis = VisibilityModel(rt)
    grid = Grid.from_reachability(scene.reachability)
    from duckrt.scene.randomize import occupancy
    rc_tight = {**rcfg["reachability"], "pole_margin_m": 0.0}
    W_, H_ = scene.samples["arena_size_m"]
    gen_insts = [inst for inst in b.world.modules if inst.type != "arena"]
    occ_t, res_t, org_t = occupancy(W_, H_, gen_insts, [(i.pos, i.params["radius_m"]) for i in gen_insts if i.type == "ball"],
                                    rc_tight, rcfg["robot"]["radius_m"])
    los = Grid(occ_t, res_t, org_t)
    navs = [StageNav(grid, st["plan"], cfg["ideal_vla"]["corridor_m"], los_grid=los) for st in scene.stages]
    skills = load_skills()
    skill_ids = {s.name: s.id for s in skills.skills}
    odo = Odometry(cfg["odometry"], np.random.default_rng([seed, 32]))
    dist = Disturbance(cfg["disturbance"], np.random.default_rng([seed, 33]))
    det_rng = np.random.default_rng([seed, 34])
    kick_geom = {k: rcfg["reachability"][k] for k in ("pre_kick_back_m", "pre_kick_lateral_m")}
    ex = Executor(cfg, skills, cam.K_model, odo, kick_geom)
    fsel = load_yaml(CONFIG_DIR / "frame_select.yaml")
    drive = cc["drive_frame"]
    if drive == "auto":
        drive = f"sel_{fsel['metric'].get('source', 'trunk_gyro')}" if fsel.get("enabled") else "nosel"
    train_phases = set(cc["train_phases"])
    robot_bodies = {i for i in range(m.nbody) if m.body_rootid[i] == b.trunk_id}
    geom_mod = {}
    for inst in b.world.modules:
        for gname in inst.geoms:
            geom_mod[m.geom(gname).id] = (inst.id, inst.type, gname)
    balls = {inst.id: m.jnt_qposadr[m.joint(f"mod_{inst.id}_free").id] for inst in b.world.modules if inst.type == "ball"}
    zones = [inst.footprint() for inst in b.world.modules if inst.type == "forbidden_zone"]

    def states_from_qpos(qpos):
        out = b.module_states()
        for st in out:
            if st["id"] in balls:
                a = balls[st["id"]]
                st["pos"] = np.asarray(qpos[a:a + 3], float).copy()
        return out

    st_i = 0
    stage = scene.stages[0]
    ex.new_stage(stage["kind"])
    eid = f"oracle_{template}_s{seed}" + (job.get("suffix") or "")
    rec.start("oracle", episode_id=eid, scene={
        "layout": scene.layout, "scene_seed": seed, "randomization": scene.samples,
        "generator": scene.meta(), "template": template, "task_text": scene.task_text},
        extra_meta={"oracle": {"config": cfg, "drive_frame": drive, "camera_calibrated_mount": pert_cal, "shake_multiplier": shake_m,
                               "odometry": {"scale": odo.scale, "yaw_bias_rad_s": odo.yaw_bias}}})
    last_skill = [None]

    def vla_for(T_wc, K, seg, robot_xy, states):
        seg_m = vis.model_seg(seg)
        objs = vis.visible_set(seg_m, T_wc, K, states)
        inp = VlaInput(stage_kind=stage["kind"], subinstr_text=stage["text"], target_ids=(stage["target"],), visible=objs,
                       ground_mask=vis.ground_mask(seg_m), T_world_cam=T_wc, K_model=K, robot_xy=np.asarray(robot_xy[:2], float))
        return ideal_vla(inp, navs[min(st_i, len(navs) - 1)], b.ground_height, cfg, skill_ids), objs

    def label_row(stream, step, t, img, k, variant, out, objs):
        ph = label_phase(ex.phase)
        tgt = objs.get(stage["target"], {})
        return {"episode_id": eid, "step": step, "t": t, "image_file": img, "stream": stream, "k": k, "variant": variant,
                "stage": min(st_i, len(navs) - 1), "stage_kind": stage["kind"], "subinstr_text": stage["text"], "skill_gt": out.skill_id,
                "skill_name": out.skill, "point_valid": out.uv is not None,
                "point_uv": list(out.uv) if out.uv is not None else [math.nan, math.nan],
                "point_world": list(out.point_world) if out.point_world is not None else [math.nan] * 3,
                "path_s": out.path_s if out.path_s is not None else math.nan, "path_len": out.path_len if out.path_len is not None else math.nan,
                "reason": out.reason, "target_area_px": int(tgt.get("area_px", 0)), "phase": ph, "exec_phase": ex.phase,
                "train": ph in train_phases}

    def vis_rows(stream, step, k, variant, objs):
        for oid, o in objs.items():
            yield {"episode_id": eid, "step": step, "stream": stream, "k": k, "variant": variant, "object_id": oid,
                   "object_type": o["type"], "in_image": o["in_image"], "area_px": o["area_px"], "bbox_uv": o["bbox_uv"],
                   "in_view_frac": o["in_view_frac"], "occluded_frac": o["occluded_frac"], "n_facing": o["n_facing"],
                   "n_in_view": o["n_in_view"], "n_seen": o["n_seen"]}

    def on_frame(step, frame, snap):
        out, objs = vla_for(frame.cam_extrinsics.T_world_cam, frame.meta["K_model"], frame.meta["segmentation"], snap["base_pos"],
                            states_from_qpos(b.data.qpos))
        img = rec.rows[step]["image_file"]
        rec.log_row("labels", label_row("fixed", step, float(frame.t_exposure), img, None, None, out, objs))
        for r in vis_rows("fixed", step, None, None, objs):
            rec.log_row("visible", r)

    def on_decision(row, variants):
        for name, (item, _rgb, seg, f) in variants.items():
            out, objs = vla_for(item["T_world_cam"], cam.K_model, seg, item["base_pos"], states_from_qpos(item["_qpos"]))
            rec.log_row("decision_labels", label_row("decision", row["row_step"], float(item["t"]), f, row["k"], name, out, objs))
            for r in vis_rows("decision", row["row_step"], row["k"], name, objs):
                rec.log_row("decision_visible", r)
            if name == drive:
                ex.on_vla(out, float(item["t"]), item["T_robot_cam_meas"], rt.t)
                last_skill[0] = out.skill_id
                if out.point_world is not None and ex.last_pr is not None:   # executor projection vs truth (diagnostics)
                    tr = se2_inv_apply((*item["base_pos"][:2], item["base_yaw"]), out.point_world)
                    est, dironly = ex.last_pr
                    rec.log_row("vla_points", {"t": float(item["t"]), "stage": st_i, "exec_phase": ex.phase, "dironly": dironly,
                                               "true_robot": tr.tolist(), "est_robot": est.tolist(),
                                               "d_true": float(np.linalg.norm(tr)), "d_est": float(np.linalg.norm(est)),
                                               "bearing_err_deg": math.degrees(math.atan2(est[1], est[0]) - math.atan2(tr[1], tr[0]))})

    rec.on_frame, rec.on_decision = on_frame, on_decision

    def detector():
        if "ball" not in balls:
            return None
        a = balls["ball"]
        bp = b.data.qpos[a:a + 2]
        p = se2_inv_apply((*b.base_pos()[:2], b.base_yaw()), bp)
        return p + det_rng.normal(0, cfg["executor"]["kick"]["detect_noise_m"], 2)

    # truth bookkeeping (evaluation only)
    results, events = [], []
    t_stage0 = rt.t
    fail = None
    ramp_track = {"min_u": math.inf, "max_u": -math.inf, "on": False, "lat_max": 0.0}
    kick_t = None
    ball0 = None
    period = rt.upper_period
    next_ex = rt.t
    contacts_seen = set()
    end_t = None
    dt_ex = 1.0 / cfg["executor"]["rate_hz"]

    def stage_truth(st, ec) -> tuple[bool, str, dict]:
        p = b.base_pos()[:2]
        if st["kind"] == "flag":
            fm = b.module_state(st["target"])
            on_mat = _rect_dist(p, fm["footprint"]) == 0.0
            d = float(np.linalg.norm(p - np.asarray(st["plan"]["goal_xy"])))
            return on_mat, ("ok" if on_mat else "false_arrival"), {"dist_to_stand_point_m": d,
                                                                   "dist_to_flag_centre_m": float(np.linalg.norm(p - fm["pos"][:2]))}
        if st["kind"] == "cross_ramp":
            rs = b.module_state(st["target"])
            L = rs["params"]["total_length_m"]
            ok = ramp_track["min_u"] < 0.05 and ramp_track["max_u"] > L - 0.05
            return ok, ("ok" if ok else "not_crossed"), dict(ramp_track)
        return False, "kick_pending", {}

    while True:
        if rt.t >= next_ex - 1e-9:
            next_ex += period
            pose_true = (b.base_pos()[:2], b.base_yaw())
            odo.update(rt.t, *pose_true)
            if end_t is not None:
                rt.send(Mode.STAND)
                if rt.t >= end_t:
                    break
            elif kick_t is not None:      # kick done by the executor: watch the ball (evaluation)
                rt.send(Mode.STAND)
                gs = b.module_state(stage["goal"])
                bp = b.data.qpos[balls["ball"]:balls["ball"] + 3]
                c, s = math.cos(gs["yaw"]), math.sin(gs["yaw"])
                dx, dy = bp[0] - gs["pos"][0], bp[1] - gs["pos"][1]
                gx, gy = c * dx + s * dy, -s * dx + c * dy
                r = float(m.geom_size[m.geom("mod_ball_sphere").id][0])
                scored = gx > r and abs(gy) < gs["params"]["width_m"] / 2
                if scored or rt.t - kick_t > cc["kick_watch_s"]:
                    results.append({"stage": st_i, "kind": "kick", "ok": bool(scored), "reason": "ok" if scored else "kick_missed",
                                    "t": rt.t - t_stage0, "detect": ex.detect_info, "lock": ex.lock_info and {k: (v.tolist() if hasattr(v, "tolist") else v)
                                                                                                               for k, v in ex.lock_info.items()},
                                    "n_searches": ex.n_searches, "search_dirs": ex.search_dirs})
                    kick_t = None
                    if not scored:
                        fail = "kick_missed"
                        break
                    st_i += 1
                    if st_i >= len(scene.stages):
                        end_t = rt.t + cc["end_stand_s"]
                    else:
                        stage = scene.stages[st_i]
                        ex.new_stage(stage["kind"])
                        t_stage0 = rt.t
            else:
                ec = ex.step(rt.t, _imu_pitch_deg(rt), rt.switcher.kick is not None, detector)
                cmd = dist.apply(rt.t, ec.phase, ec.cmd, dt_ex) if ec.mode == Mode.WALK_FLAT else ec.cmd
                rt.send(ec.mode, cmd, head_cmd=ec.head_cmd, kick_foot=ec.kick_foot)
                if ec.mode == Mode.KICK:
                    events.append({"t": rt.t, "event": "kick_trigger", **(ex.detect_info or {})})
                rec.annotate(skill_id=last_skill[0], subinstr_text=stage["text"], subinstr_id=st_i)
                pr = ex._robot_point() if ex.point_odom is not None else None
                rec.log_row("exec", {"episode_id": eid, "t": rt.t, "stage": st_i, "stage_kind": stage["kind"], "exec_phase": ec.phase,
                                     "label_phase": label_phase(ec.phase), "mode": ec.mode.value, "cmd_exec": list(ec.cmd), "cmd_sent": list(cmd),
                                     "disturbed": bool(dist.active(rt.t)), "odom": odo.pose.tolist(),
                                     "true": [float(pose_true[0][0]), float(pose_true[0][1]), float(pose_true[1])],
                                     "point_robot": None if pr is None else pr.tolist(), "locked": ex.lock_odom is not None,
                                     "search_dir": int(ex.search_dir) if ec.phase == "search" else 0, "imu_pitch_deg": _imu_pitch_deg(rt),
                                     "pitch_lp": ex.pitch_lp, "ramp_up": ex.ramp_up, "ramp_down": ex.ramp_down,
                                     "yaw_rate": float(b.base_vel_robot()[2])})
                if ec.fail:
                    results.append({"stage": st_i, "kind": stage["kind"], "ok": False, "reason": ec.fail, "t": rt.t - t_stage0,
                                    "info": ec.info, "n_searches": ex.n_searches, "search_dirs": ex.search_dirs})
                    fail = ec.fail
                    break
                if ec.done:
                    if stage["kind"] == "kick":
                        kick_t = next((e["t"] for e in reversed(events) if e["event"] == "kick_trigger"), rt.t)
                    else:
                        ok, why, info = stage_truth(stage, ec)
                        results.append({"stage": st_i, "kind": stage["kind"], "ok": ok, "reason": why, "t": rt.t - t_stage0,
                                        "how": ec.info.get("how"), "info": info, "n_searches": ex.n_searches, "search_dirs": ex.search_dirs,
                                        "lock": ex.lock_info and {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ex.lock_info.items()}})
                        if not ok:
                            fail = why
                            break
                        st_i += 1
                        if st_i >= len(scene.stages):
                            end_t = rt.t + cc["end_stand_s"]
                        else:
                            stage = scene.stages[st_i]
                            ex.new_stage(stage["kind"])
                            t_stage0 = rt.t
                if rt.t - t_stage0 > cc["stage_timeout_s"]:
                    results.append({"stage": st_i, "kind": stage["kind"], "ok": False, "reason": "timeout", "t": rt.t - t_stage0,
                                    "n_searches": ex.n_searches, "search_dirs": ex.search_dirs})
                    fail = "timeout"
                    break
        rt.tick()
        # failure checks (truth)
        if fallen(rt):
            fail = "fall"
        p = b.base_pos()[:2]
        if any(_rect_dist(p, z) == 0.0 for z in zones):
            events.append({"t": rt.t, "event": "forbidden_zone"})
            if "forbidden_zone" in cc["fail_on"]:
                fail = "forbidden_zone"
        for i in range(b.data.ncon):
            con = b.data.contact[i]
            for ga, gb in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if m.geom_bodyid[ga] in robot_bodies and gb in geom_mod:
                    mid, mtype, gname = geom_mod[gb]
                    if mtype == "ball":
                        if mid == "ball" and kick_t is None and ex.phase not in ("kick", "kick_after") and (mid, "touch") not in contacts_seen:
                            contacts_seen.add((mid, "touch"))
                            events.append({"t": rt.t, "event": "ball_touch_before_kick", "ball": mid})
                        continue
                    if gname.endswith("_pole") and (_rect_dist(p, b.module_state(mid)["footprint"]) == 0.0
                                                    or (stage["kind"] == "flag" and stage["target"] == mid)):
                        if (mid, "pole_on_mat") not in contacts_seen:      # the pole of the flag being stood on: benign
                            contacts_seen.add((mid, "pole_on_mat"))
                            events.append({"t": rt.t, "event": "pole_touch_on_mat", "geom": gname})
                        continue
                    if mtype in ("obstacle", "goal") or gname.endswith(("_pole", "_rail_l", "_rail_r")) or "_wall_" in gname:
                        if (mid, gname) not in contacts_seen:
                            contacts_seen.add((mid, gname))
                            events.append({"t": rt.t, "event": "obstacle_contact", "geom": gname})
                        if "obstacle_contact" in cc["fail_on"]:
                            fail = fail or "obstacle_contact"
        if stage["kind"] == "cross_ramp":
            rs = b.module_state(stage["target"])
            c, s = math.cos(rs["yaw"]), math.sin(rs["yaw"])
            d = p - rs["pos"][:2]
            u, lat = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            if abs(lat) < rs["params"]["width_m"] / 2:
                ramp_track["min_u"] = min(ramp_track["min_u"], u)
                ramp_track["max_u"] = max(ramp_track["max_u"], u)
                ramp_track["lat_max"] = max(ramp_track["lat_max"], abs(lat))
        if fail is not None:
            if not results or results[-1]["stage"] != st_i:
                results.append({"stage": st_i, "kind": stage["kind"], "ok": False, "reason": fail, "t": rt.t - t_stage0,
                                "n_searches": ex.n_searches, "search_dirs": ex.search_dirs})
            break
    ok = fail is None and len([r for r in results if r["ok"]]) == len(scene.stages)
    rec.extra_meta["oracle"]["stages"] = results
    rec.extra_meta["oracle"]["events"] = events
    rec.extra_meta["oracle"]["disturbance_segments"] = dist.log
    dest = rec.stop(ok, None if ok else fail)
    b.close()
    return {"episode_id": eid, "template": template, "seed": seed, "ok": ok, "fail": fail, "stages": results, "events": events,
            "path": str(dest), "duration_s": rt.t, "n_stages": len(scene.stages), "kinds": [st["kind"] for st in scene.stages],
            "unlocks": ex.n_unlocks}


# -- report ---------------------------------------------------------------------------------------------
def search_oscillation(ep_path: Path) -> dict:
    """Per search segment: yaw-rate sign flips (robot actually rocking left/right) and executor side changes."""
    import pyarrow.parquet as pq

    p = ep_path / "exec.parquet"
    if not p.exists():
        return {}
    t = pq.read_table(p).to_pylist()
    segs, cur = [], None
    for r in t:
        if r["exec_phase"] == "search":
            if cur is None:
                cur = {"stage": r["stage"], "dirs": set(), "yaw": []}
            cur["dirs"].add(r["search_dir"])
            cur["yaw"].append(r["yaw_rate"])
        elif cur is not None:
            segs.append(cur)
            cur = None
    if cur is not None:
        segs.append(cur)
    out = {"n_search_segments": len(segs), "segments_with_side_change": 0, "yaw_sign_flips": 0, "search_s": 0.0, "net_turn_sign_flips": 0}
    for sg in segs:
        out["segments_with_side_change"] += int(len(sg["dirs"]) > 1)
        y = np.array(sg["yaw"])
        y = y[np.abs(y) > 0.05]
        out["yaw_sign_flips"] += int((np.diff(np.sign(y)) != 0).sum()) if len(y) > 1 else 0
        out["search_s"] += len(sg["yaw"]) * 0.1
        # net turning direction over 1 s windows (the gait itself rocks the instantaneous yaw rate)
        yw = np.array(sg["yaw"])
        if len(yw) >= 10:
            net = np.convolve(yw, np.ones(10) / 10, mode="valid")
            net = net[np.abs(net) > 0.05]
            out["net_turn_sign_flips"] = out.get("net_turn_sign_flips", 0) + (int((np.diff(np.sign(net)) != 0).sum()) if len(net) > 1 else 0)
    # side flips between consecutive searches of the same stage
    by_stage = defaultdict(list)
    for sg in segs:
        by_stage[sg["stage"]].append(next(iter(sg["dirs"])) if sg["dirs"] else 0)
    out["side_flips_between_searches"] = sum(int((np.diff(v) != 0).sum()) for v in by_stage.values() if len(v) > 1)
    return out


def label_stats(ep_path: Path) -> dict:
    import pyarrow.parquet as pq

    out = {}
    for name in ("labels", "decision_labels"):
        p = ep_path / f"{name}.parquet"
        if not p.exists():
            continue
        rows = pq.read_table(p).to_pylist()
        out[name] = {"n": len(rows), "train": sum(r["train"] for r in rows), "phase": dict(Counter(r["phase"] for r in rows)),
                     "skill": dict(Counter(r["skill_name"] for r in rows if r["train"])),
                     "reason": dict(Counter(r["reason"] for r in rows if r["train"]))}
    return out


def write_report(root: Path, eps: list[dict], cfg: dict, title: str, wall_s: float) -> None:
    by_kind = defaultdict(lambda: {"n": 0, "ok": 0, "reasons": Counter(), "t": []})
    reached = Counter()
    for e in eps:
        for r in e["stages"]:
            k = by_kind[r["kind"]]
            k["n"] += 1
            k["ok"] += int(r["ok"])
            k["reasons"][r["reason"]] += 1
            if r["ok"]:
                k["t"].append(r["t"])
        for kind in e["kinds"][len(e["stages"]):]:
            reached[kind] += 1          # stages never started (an earlier stage failed)
    osc = {e["episode_id"]: search_oscillation(Path(e["path"])) if e["path"] else {} for e in eps}
    lab = {e["episode_id"]: label_stats(Path(e["path"])) if e["path"] else {} for e in eps}
    kicks = [r for e in eps for r in e["stages"] if r["kind"] == "kick"]
    lines = [f"# {title}", "", f"- {len(eps)} episodes, {sum(e['ok'] for e in eps)} ok; wall {wall_s:.0f} s; "
             f"sim {sum(e['duration_s'] for e in eps):.0f} s", f"- config: configs/oracle.yaml (kick detect: {cfg['executor']['kick']['detect']}, "
             f"drive frame: {cfg['collect']['drive_frame']}, disturbance {'on' if cfg['disturbance']['enabled'] else 'off'})", "",
             "## Per stage kind", "", "| stage | attempted | ok | rate | median time s | failures |", "|---|---|---|---|---|---|"]
    for kind, k in sorted(by_kind.items()):
        fails = ", ".join(f"{r} {n}" for r, n in k["reasons"].items() if r != "ok") or "-"
        lines.append(f"| {kind} | {k['n']} | {k['ok']} | {k['ok'] / max(k['n'], 1):.0%} | "
                     f"{np.median(k['t']) if k['t'] else float('nan'):.1f} | {fails} |")
    if reached:
        lines += ["", "Not started (an earlier stage failed): " + ", ".join(f"{k} {n}" for k, n in reached.items())]
    lines += ["", "## Episodes", "", "| episode | ok | stages (kind: result, time s, searches, side sequence) | search s | side changes "
              "within a search | side flips between searches | net turn reversals while searching (1 s mean yaw rate) | events |", "|---|---|---|---|---|---|---|---|"]
    for e in eps:
        o = osc[e["episode_id"]]
        st = "; ".join(f"{r['kind']}: {r['reason']} {r['t']:.1f}s, {r.get('n_searches', 0)}x {''.join('L' if d > 0 else 'R' for d in r.get('search_dirs', []))}"
                       for r in e["stages"])
        ev = Counter(x["event"] for x in e["events"])
        lines.append(f"| {e['episode_id']} | {'✔' if e['ok'] else '✘ ' + str(e['fail'])} | {st} | {o.get('search_s', 0):.1f} | "
                     f"{o.get('segments_with_side_change', 0)} | {o.get('side_flips_between_searches', 0)} | {o.get('net_turn_sign_flips', 0)} | "
                     f"{', '.join(f'{k} {n}' for k, n in ev.items()) or '-'} |")
    if kicks:
        lines += ["", "## Kick", "", "| episode | result | detection | ball (robot frame) at trigger | lock distance m |", "|---|---|---|---|---|"]
        for e in eps:
            for r in e["stages"]:
                if r["kind"] != "kick":
                    continue
                d = r.get("detect") or {}
                bt = d.get("ball_robot_at_trigger")
                lk = r.get("lock") or {}
                lines.append(f"| {e['episode_id']} | {r['reason']} | {d.get('source', '-')} | "
                             f"{'-' if bt is None else f'({bt[0]:+.3f}, {bt[1]:+.3f})'} | {lk.get('d_at_lock', float('nan')):.2f} |")
    tot = Counter()
    for v in lab.values():
        for name in ("labels", "decision_labels"):
            if name in v:
                tot[f"{name}_n"] += v[name]["n"]
                tot[f"{name}_train"] += v[name]["train"]
    sk, rs, ph = Counter(), Counter(), Counter()
    for v in lab.values():
        if "decision_labels" in v:
            sk.update(v["decision_labels"]["skill"])
            rs.update(v["decision_labels"]["reason"])
            ph.update(v["decision_labels"]["phase"])
    lines += ["", "## Labels", "", f"- fixed-interval frames: {tot['labels_n']} ({tot['labels_train']} train); decision-frame variants: "
              f"{tot['decision_labels_n']} ({tot['decision_labels_train']} train)",
              f"- decision labels by phase: {dict(ph)}", f"- train decision labels by skill: {dict(sk)}", f"- by reason: {dict(rs)}"]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    (root / "report.json").write_text(json.dumps({"episodes": eps, "oscillation": osc, "labels": lab}, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", nargs="*")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--kick-detect", choices=["privileged_noisy", "lock_odometry"])
    ap.add_argument("--set", nargs="*", default=[], help="config overrides a.b.c=value (yaml value)")
    ap.add_argument("--title", default="Oracle collection: gate report")
    args = ap.parse_args()
    import yaml

    cfg = load_yaml(CONFIG_DIR / "oracle.yaml")
    if args.kick_detect:
        cfg["executor"]["kick"]["detect"] = args.kick_detect
    for kv in args.set:
        k, v = kv.split("=", 1)
        deep_set(cfg, k, yaml.safe_load(v))
    cc = cfg["collect"]
    templates = args.templates or cc["templates"]
    n = args.seeds or cc["seeds"]
    root = resolve(args.root or cc["root"])
    root.mkdir(parents=True, exist_ok=True)
    jobs = [{"cfg": cfg, "template": t, "seed": args.seed_offset + s, "root": str(root)} for t in templates for s in range(n)]
    assert all(j["seed"] < TRAIN_SPLIT_MAX for j in jobs)
    t0 = time.time()
    eps = []
    with ProcessPoolExecutor(max_workers=args.workers or cc["workers"]) as pool:
        for e in pool.map(run_episode, jobs):
            print(f"  {e['episode_id']}: {'ok' if e['ok'] else 'FAILED ' + str(e['fail'])}  "
                  + "; ".join(f"{r['kind']} {r['reason']} {r['t']:.1f}s" for r in e["stages"]), flush=True)
            eps.append(e)
    write_report(root, eps, cfg, args.title, time.time() - t0)
    print(f"report: {root / 'report.md'}")


if __name__ == "__main__":
    main()
