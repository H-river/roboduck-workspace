"""One oracle episode: scene -> ideal VLA (labels) -> contract encode / decode -> inference delay -> executor -> sim.

    summary = run_episode(cfg, seed, template, root)   # cfg = configs/oracle.yaml (dict); template None = from the seed

Per episode: a generated scene (duckrt.scene.randomize; the seed's split), camera mount perturbation, random dynamic
shake, the hd1910 runtime and duckrt.recorder (segmentation with every frame). Every frame is labelled with the ideal
VLA at its exposure state: the fixed-interval frames (stream "fixed") and, per decision (2 Hz), the latest frame
("latest") and the frames chosen by the two selection metrics ("sel_trunk_gyro", "sel_camera_fk"). The executor is
driven by the latest frame's output (configs/oracle.yaml collect.drive_frame), after encode + decode through the
format contract and an inference delay drawn per episode. Tables written next to steps.parquet:
labels.parquet (contract fields + phase / train_mask / stage_ok + both attitudes), visible.parquet (visible set of
every labelled frame), exec.parquet (every executor tick), vla_points.parquet (executor projection vs truth).
Stage success is TRUTH (evaluation only, configs/oracle.yaml gates); frames of stages that succeeded keep
stage_ok = true even if a later stage fails (the episode then goes to failed/).
"""

from __future__ import annotations

import copy
import math

import numpy as np

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, set_robot


def _pitch_roll(q) -> tuple[float, float]:
    w, x, y, z = q
    return (math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))), math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def run_episode(cfg: dict, seed: int, template: str | None, root: str, episode_id: str | None = None, policy=None) -> dict:
    """policy: None = the ideal VLA drives the executor (data collection); else a callable
    (model_image uint8, subinstr_text, att_rad) -> (skill_id, uv | None, info) (e.g. duckrt.vla_policy.OnnxVLA) drives it,
    on the same frames, with the same delay; labels are still the ideal VLA's (agreement in exec / policy tables)."""
    set_robot("hd1910")
    import mujoco

    from duckrt import vla_io
    from duckrt.camera import robot_frame
    from duckrt.evaluation import _fall_height
    from duckrt.executor import Disturbance, Executor, Odometry, label_phase, se2_inv_apply, wrap
    from duckrt.ideal_vla import VlaInput, ideal_vla
    from duckrt.messages import Mode
    from duckrt.nav import Grid, StageNav
    from duckrt.recorder import Recorder
    from duckrt.runtime import SimRuntime
    from duckrt.scene.randomize import _rect_dist, block_ramp_sides, generate, occupancy
    from duckrt.shake import ShakeInjector
    from duckrt.visibility import VisibilityModel

    cc, gates = cfg["collect"], cfg["gates"]
    scene = generate(int(seed), template)
    template = scene.template
    rcfg = load_yaml(CONFIG_DIR / "randomize.yaml")
    rt = SimRuntime(load_sim_cfg(), layout=scene.layout, appearance=scene.appearance, camera_cfg=load_camera_cfg(),
                    render_head=True, seed=int(seed))
    cam, b = rt.camera, rt.backend
    m = b.model
    cam.set_perturbation(scene.camera_perturbation)
    sh_cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    shake_m = None
    if cc.get("shake"):
        shake_m = ShakeInjector.sample_multiplier(sh_cfg, int(seed)) if cc["shake"] == "random" else float(cc["shake"])
        cam.enable_shake(ShakeInjector(sh_cfg, seed=int(seed), multiplier=shake_m, dt=rt.policies["walk_flat"].period))
    rt.reset(seed=int(seed))

    # executor camera model: true mount + calibration residual (PLACEHOLDER residual sizes)
    rng = np.random.default_rng([int(seed), 31])
    cm = cfg["executor"]["camera_model"]
    pert_cal = copy.deepcopy(cam.perturbation)
    pert_cal["pitch_deg"] += float(rng.normal(0, cm["residual_pitch_deg"]))
    pert_cal["roll_deg"] += float(rng.normal(0, cm["residual_roll_deg"]))
    pert_cal["height_m"] += float(rng.normal(0, cm["residual_height_m"]))
    latency = float(rng.uniform(*cfg["latency"]["range_s"]))

    def meas_pose(data) -> dict:
        R, p = cam._world_R_cv(data, pert_cal, cam.dynamic)
        T_wc = np.eye(4)
        T_wc[:3, :3], T_wc[:3, 3] = R, p
        q = data.qpos[b.free_qadr + 3:b.free_qadr + 7]
        bp = data.qpos[b.free_qadr:b.free_qadr + 3]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        T = np.linalg.inv(robot_frame(bp, yaw)) @ T_wc
        T[2, 3] -= b.ground_height(float(bp[0]), float(bp[1]))
        return {"T_robot_cam_meas": T, "imu_pitch_roll_rad": list(_pitch_roll(q))}

    rec = Recorder(rt, root=root)
    rec.segment = True
    rec.cand_extra_fn = meas_pose
    vis = VisibilityModel(rt)
    valid_mask = vis.valid
    grid = Grid.from_reachability(scene.reachability)
    W_, H_ = scene.samples["arena_size_m"]
    insts = [i for i in b.world.modules if i.type != "arena"]
    balls_xy = [(i.pos, i.params["radius_m"]) for i in insts if i.type == "ball"]
    ramp_ids = [i.id for i in insts if i.type == "ramp"]     # walked over along its axis: not a sight-line obstacle
    occ_t, res_t, org_t = occupancy(W_, H_, insts, balls_xy, {**rcfg["reachability"], "pole_margin_m": 0.0},
                                    cfg["ideal_vla"]["los_robot_radius_m"], exclude=ramp_ids)
    ramps = [i for i in insts if i.type == "ramp"]
    rs_out, rs_lane = cfg["ideal_vla"]["ramp_side_clearance_m"], cfg["ideal_vla"]["ramp_lane_margin_m"]
    los = Grid(block_ramp_sides(occ_t, org_t, res_t, ramps, rs_out, rs_lane), res_t, org_t)
    occ_e, _, _ = occupancy(W_, H_, insts, balls_xy, rcfg["reachability"], rcfg["robot"]["radius_m"], exclude=ramp_ids)
    end_grid = Grid(block_ramp_sides(occ_e, org_t, res_t, ramps, rs_out, rs_lane), res_t, org_t)
    navs = [None if st["kind"] == "wait" else StageNav(grid, st["plan"], cfg["ideal_vla"]["ramp_corridor_m"] if st["kind"] == "cross_ramp"
                                                       else cfg["ideal_vla"]["corridor_m"], los_grid=los, end_grid=end_grid)
            for st in scene.stages]
    skill_ids = {n: i for i, n in enumerate(vla_io.skill_names())}
    odo = Odometry(cfg["odometry"], np.random.default_rng([int(seed), 32]))
    dist = Disturbance(cfg["disturbance"], np.random.default_rng([int(seed), 33]))
    det_rng = np.random.default_rng([int(seed), 34])
    ex = Executor(cfg, cam.K_model, odo)
    drive = cc["drive_frame"]
    drive = {"nosel": "latest"}.get(drive, drive)
    robot_bodies = {i for i in range(m.nbody) if m.body_rootid[i] == b.trunk_id}
    geom_mod = {m.geom(g).id: (inst.id, inst.type, g) for inst in b.world.modules for g in inst.geoms}
    balls = {inst.id: m.jnt_qposadr[m.joint(f"mod_{inst.id}_free").id] for inst in b.world.modules if inst.type == "ball"}
    zones = [inst.footprint() for inst in b.world.modules if inst.type == "forbidden_zone"]
    walk_geoms = set(int(g) for g in vis.ground_ids)
    _gid = np.zeros(1, dtype=np.int32)
    _grp = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)

    def ground_z(x: float, y: float) -> float:
        """Height of the WALKABLE surface (floor, mats, zones, ramp surfaces) under (x, y). backend.ground_height takes
        any group-0 geom, so under a flag's cloth / pole it reported ~0.2 m (false falls, wrong label heights)."""
        z0 = 2.0
        for _ in range(6):
            d = mujoco.mj_ray(m, b.data, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]), _grp, 1, -1, _gid)
            if d < 0:
                return 0.0
            if int(_gid[0]) in walk_geoms:
                return float(z0 - d)
            z0 = z0 - d - 1e-4
        return 0.0

    fall_h = _fall_height()

    def fallen_now() -> bool:
        p_ = b.base_pos()
        return bool(rt.switcher.fall_flag or b.has_nan() or p_[2] - ground_z(float(p_[0]), float(p_[1])) < fall_h)
    split = scene.split
    eid = episode_id or f"{split}_s{int(seed):07d}_{template}"

    def states_from_qpos(qpos):
        out = b.module_states()
        for st in out:
            if st["id"] in balls:
                a = balls[st["id"]]
                st["pos"] = np.asarray(qpos[a:a + 3], float).copy()
        return out

    S = {"i": 0, "t0": 0.0}
    stage = scene.stages[0]
    rec.start("oracle", episode_id=eid, scene={
        "layout": scene.layout, "scene_seed": int(seed), "randomization": scene.samples,
        "generator": scene.meta(), "template": template, "task_text": scene.task_text, "split": split},
        extra_meta={"oracle": {"config": cfg, "drive_frame": drive, "camera_calibrated_mount": pert_cal, "shake_multiplier": shake_m,
                               "latency_s": latency, "odometry": {"scale": odo.scale, "yaw_bias_rad_s": odo.yaw_bias},
                               "contract": vla_io.contract_info(), "split": split, "template": template}})
    ex.new_stage(stage["kind"], rt.t, stage.get("duration_s"))
    vocab = vla_io.instruction_vocab()

    def vla_for(T_wc, K, seg, robot_xy, qpos):
        si = min(S["i"], len(scene.stages) - 1)
        st = scene.stages[si]
        states = states_from_qpos(qpos)
        seg_m = vis.model_seg(seg)
        objs = vis.visible_set(seg_m, T_wc, K, states)
        txy = None
        if st.get("target") in balls:
            a = balls[st["target"]]
            txy = (float(qpos[a]), float(qpos[a + 1]))
        inp = VlaInput(stage_kind=st["kind"], subinstr_text=st["text"], target_ids=(st["target"],) if st.get("target") else (),
                       visible=objs, ground_mask=vis.ground_mask(seg_m), T_world_cam=T_wc, K_model=K,
                       robot_xy=np.asarray(robot_xy[:2], float), valid_mask=valid_mask, target_xy=txy)
        return ideal_vla(inp, navs[si], ground_z, cfg, skill_ids), objs, si, st

    def label(stream, step, t, img, k, out, objs, si, st, att_deg, pr_rad, w_cam, stale, T_wc):
        ph = label_phase(ex.phase)
        f = vla_io.label_fields(out.skill_id, out.uv, valid_mask)
        rec.log_row("labels", {
            "episode_id": eid, "step": step, "t": t, "image_file": img, "stream": stream, "k": k, "stage": si,
            "stage_kind": st["kind"], "subinstr_text": st["text"], "subinstr_id": vocab.index(st["text"]),
            "skill_id": out.skill_id, "skill_name": out.skill, "point_valid": f["point_valid"], "target_uv": f["target_uv"],
            "patch_index": f["patch_index"], "patch_offset": f["patch_offset"],
            "point_world": list(out.point_world) if out.point_world is not None else [math.nan] * 3,
            "path_s": out.path_s if out.path_s is not None else math.nan, "path_len": out.path_len if out.path_len is not None else math.nan,
            "reason": out.reason, "target_area_px": int(objs.get(st.get("target"), {}).get("area_px", 0)) if st.get("target") else 0,
            "phase": ph, "exec_phase": ex.phase, "train_mask": ph in vla_io.contract()["train_phases"], "stage_ok": None,
            "cam_att_meas_rad": [math.radians(a) for a in att_deg], "imu_pitch_roll_rad": list(pr_rad),
            "cam_ang_vel": list(map(float, w_cam)), "staleness_s": stale, "T_world_cam": np.asarray(T_wc).ravel().tolist()})
        for oid, o in objs.items():
            rec.log_row("visible", {"episode_id": eid, "step": step, "stream": stream, "k": k, "variant": stream, "object_id": oid,
                                    "object_type": o["type"], "in_image": o["in_image"], "area_px": o["area_px"], "bbox_uv": o["bbox_uv"],
                                    "in_view_frac": o["in_view_frac"], "occluded_frac": o["occluded_frac"], "n_facing": o["n_facing"],
                                    "n_in_view": o["n_in_view"], "n_seen": o["n_seen"]})

    def on_frame(step, frame, snap):
        T_wc = frame.cam_extrinsics.T_world_cam
        out, objs, si, st = vla_for(T_wc, frame.meta["K_model"], frame.meta["segmentation"], snap["base_pos"], b.data.qpos)
        q = snap["base_quat"]
        label("fixed", step, float(frame.t_exposure), rec.rows[step]["image_file"], None, out, objs, si, st,
              snap["cam_att_meas"], _pitch_roll(q), snap["cam_ang_vel"], 0.0, T_wc)

    pending: list[tuple[float, object, float, np.ndarray]] = []     # (deliver at, output, t_exposure, T_robot_cam_meas)
    last_skill = [None]

    def on_decision(row, variants):
        names = {"nosel": "latest"}
        for name, (item, _rgb, seg, f) in variants.items():  # noqa: B007
            stream = names.get(name, name)
            out, objs, si, st = vla_for(item["T_world_cam"], cam.K_model, seg, item["base_pos"], item["_qpos"])
            label(stream, row["row_step"], float(item["t"]), f, row["k"], out, objs, si, st, item["cam_att_meas"],
                  item["imu_pitch_roll_rad"], item["cam_w"], float(row["t_decision"] - item["t"]), item["T_world_cam"])
            if stream == drive:
                sid, uv = vla_io.roundtrip(out.skill_id, out.uv, valid_mask)      # what a contract-trained model can express
                out2 = type(out)(sid, out.skill, uv, out.point_world, out.reason, out.path_s, out.path_len)
                if policy is not None:
                    import cv2   # same JPEG round trip as the recorded training frames (recorder jpeg_quality)

                    ok_, buf = cv2.imencode(".jpg", cv2.cvtColor(_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(rec.cfg["jpeg_quality"])])
                    mimg = cam.pp.upright_to_model(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
                    att = [math.radians(v) for v in item["cam_att_meas"]]
                    psid, puv, pinfo = policy(mimg, st["text"], att)
                    rec.log_row("policy", {"t": float(item["t"]), "stage": si, "ideal_skill": out.skill_id, "policy_skill": psid,
                                           "ideal_uv": list(out.uv) if out.uv else None, "policy_uv": list(puv) if puv else None,
                                           "p_point": pinfo["p_point"], "p_skill": pinfo["p_skill"]})
                    out2 = type(out)(psid, vla_io.skill_names()[psid], puv, None, "policy", None, None)
                    sid = psid
                pending.append((float(row["t_decision"]) + latency, out2, float(item["t"]), item["T_robot_cam_meas"]))
                last_skill[0] = sid
                if out.point_world is not None:
                    tr = se2_inv_apply((*item["base_pos"][:2], item["base_yaw"]), out.point_world)
                    rec.log_row("vla_points", {"t": float(item["t"]), "stage": si, "true_robot": tr.tolist(),
                                               "d_true": float(np.linalg.norm(tr)), "uv": list(uv) if uv else None,
                                               "T_robot_cam_meas": np.asarray(item["T_robot_cam_meas"]).ravel().tolist()})

    rec.on_frame, rec.on_decision = on_frame, on_decision
    from duckrt.visibility import VisibilityModel as _VM  # noqa: F401

    def detector():
        """Local ball detection stand-in: privileged position + noise, only if the ball is in the look-down picture."""
        tgt = stage.get("target")
        if tgt not in balls:
            return None
        seg = b.render("head_cam", cam.width, cam.height, segmentation=True)
        objs = vis.visible_set(vis.model_seg(seg), cam.extrinsics().T_world_cam, cam.K_model, states_from_qpos(b.data.qpos))
        if objs.get(tgt, {}).get("area_px", 0) < cfg["executor"]["kick"]["detect_min_px"]:
            return None
        a = balls[tgt]
        p = se2_inv_apply((*b.base_pos()[:2], b.base_yaw()), b.data.qpos[a:a + 2])
        return p + det_rng.normal(0, cfg["executor"]["kick"]["detect_noise_m"], 2)

    results, events = [], []
    fail = None
    period = rt.upper_period
    next_ex = rt.t
    contacts_seen = set()
    end_t = None
    hold = None                      # flag: truth hold check after the executor's arrival
    kick = None                      # kick: ball watch after the trigger
    ramp_track = {"min_u": math.inf, "max_u": -math.inf, "off_rails": False}
    dt_ex = 1.0 / cfg["executor"]["rate_hz"]

    def finish_stage(ok: bool, why: str, info: dict | None = None):
        nonlocal stage, end_t, fail
        results.append({"stage": S["i"], "kind": stage["kind"], "ok": bool(ok), "reason": why, "t": rt.t - S["t0"],
                        "info": info or {}, "n_turns": ex.n_turns, "turn_log": ex.turn_log, "unlocks": ex.n_unlocks,
                        "lock": ex.lock_info, "detect": ex.detect_info})
        if not ok:
            fail = why
            return
        S["i"] += 1
        if S["i"] >= len(scene.stages):
            end_t = rt.t + cc["end_stand_s"]
        else:
            stage = scene.stages[S["i"]]
            ex.new_stage(stage["kind"], rt.t, stage.get("duration_s"))
            S["t0"] = rt.t
            ramp_track.update({"min_u": math.inf, "max_u": -math.inf, "off_rails": False, "was_on": False})

    while fail is None:
        if rt.t >= next_ex - 1e-9:
            next_ex += period
            odo.update(rt.t, b.base_pos()[:2], b.base_yaw())
            while pending and pending[0][0] <= rt.t + 1e-9:
                _, o, te, T = pending.pop(0)
                ex.on_vla(o, te, T, rt.t)
            if end_t is not None:
                rt.send(Mode.STAND)
                if rt.t >= end_t:
                    break
            elif hold is not None:                         # flag truth: inside the mat for flag_hold_s
                rt.send(Mode.STAND)
                fm = b.module_state(stage["target"])
                hold["in"] = hold["in"] and _rect_dist(b.base_pos()[:2], fm["footprint"]) == 0.0
                if rt.t - hold["t"] >= gates["flag_hold_s"] - 1e-9:
                    d = float(np.linalg.norm(b.base_pos()[:2] - fm["pos"][:2]))
                    finish_stage(hold["in"], "ok" if hold["in"] else "false_arrival", {"dist_to_flag_centre_m": d})
                    hold = None
            elif kick is not None:                         # kick truth: ball speed / direction, goal
                rt.send(Mode.STAND)
                a = balls[stage["target"]]
                bp, bv = b.data.qpos[a:a + 3].copy(), b.data.qvel[m.jnt_dofadr[m.joint(f"mod_{stage['target']}_free").id]:][:3].copy()
                sp = float(np.linalg.norm(bv[:2]))
                if sp > kick["peak"]:
                    kick["peak"], kick["dir"] = sp, math.atan2(bv[1], bv[0])
                gs = b.module_state(stage["goal"])
                c_, s_ = math.cos(gs["yaw"]), math.sin(gs["yaw"])
                dx, dy = bp[0] - gs["pos"][0], bp[1] - gs["pos"][1]
                gx, gy = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
                r = float(m.geom_size[m.geom(f"mod_{stage['target']}_sphere").id][0])
                kick["goal"] = kick["goal"] or (gx > r and abs(gy) < gs["params"]["width_m"] / 2)
                if rt.t - kick["t"] >= cc["kick_watch_s"]:
                    shot = stage["plan"]["shot_dir_rad"]
                    err = math.degrees(abs(wrap(kick["dir"] - shot))) if kick["dir"] is not None else 180.0
                    ok = kick["peak"] >= gates["kick_min_speed"] and err <= gates["kick_max_dir_err_deg"]
                    finish_stage(ok, "ok" if ok else ("kick_weak" if kick["peak"] < gates["kick_min_speed"] else "kick_direction"),
                                 {"peak_speed": kick["peak"], "dir_err_deg": err, "goal": bool(kick["goal"])})
                    kick = None
            else:
                ec = ex.step(rt.t, math.degrees(_pitch_roll(b.base_quat())[0]), rt.switcher.kick is not None, detector)
                cmd = dist.apply(rt.t, ec.phase, ec.cmd, dt_ex) if ec.mode == Mode.WALK_FLAT else ec.cmd
                rt.send(ec.mode, cmd, head_cmd=ec.head_cmd, kick_foot=ec.kick_foot)
                if ec.mode == Mode.KICK:
                    kick = {"t": rt.t, "peak": 0.0, "dir": None, "goal": False}
                    a_ = balls[stage["target"]]
                    true_b = se2_inv_apply((*b.base_pos()[:2], b.base_yaw()), b.data.qpos[a_:a_ + 2])
                    events.append({"t": rt.t, "event": "kick_trigger", **(ex.detect_info or {}), "ball_robot_true": true_b.tolist()})
                rec.annotate(skill_id=last_skill[0], subinstr_text=stage["text"], subinstr_id=S["i"])
                pr = ex.robot_point(ex.point_odom) if ex.point_odom is not None else None
                rec.log_row("exec", {"t": rt.t, "stage": S["i"], "stage_kind": stage["kind"], "exec_phase": ec.phase,
                                     "label_phase": label_phase(ec.phase), "mode": ec.mode.value, "cmd_exec": list(ec.cmd),
                                     "cmd_sent": list(cmd), "disturbed": bool(dist.active(rt.t)), "odom": odo.pose.tolist(),
                                     "true": [float(b.base_pos()[0]), float(b.base_pos()[1]), float(b.base_yaw())],
                                     "point_robot": None if pr is None else pr.tolist(), "locked": ex.lock_odom is not None,
                                     "turn_dir": int(ex.turn_dir) if ec.phase == "turn" else 0, "pitch_lp": ex.pitch_lp,
                                     "ramp_up": ex.ramp_up, "ramp_down": ex.ramp_down, "yaw_rate": float(b.base_vel_robot()[2])})
                if ec.fail:
                    finish_stage(False, ec.fail, ec.info)
                    break
                if ec.done and kick is None:
                    if stage["kind"] == "flag":
                        hold = {"t": rt.t, "in": True}
                    elif stage["kind"] == "cross_ramp":
                        L = b.module_state(stage["target"])["params"]["total_length_m"]
                        ok = ramp_track["min_u"] < 0.05 and ramp_track["max_u"] > L - 0.05 and not ramp_track["off_rails"]
                        finish_stage(ok, "ok" if ok else ("off_rails" if ramp_track["off_rails"] else "not_crossed"), dict(ramp_track))
                    elif stage["kind"] == "wait":
                        finish_stage(True, "ok")
                    elif stage["kind"] == "kick" and kick is None:
                        finish_stage(False, "kick_not_triggered")
                if fail is None and rt.t - S["t0"] > cc["stage_timeout_s"] and hold is None and kick is None and end_t is None:
                    finish_stage(False, "timeout")
                    break
        rt.tick()
        if fallen_now():
            finish_stage(False, "fall")
            break
        p = b.base_pos()[:2]
        if zones and any(_rect_dist(p, z) == 0.0 for z in zones):
            events.append({"t": rt.t, "event": "forbidden_zone"})
            if "forbidden_zone" in cc["fail_on"]:
                finish_stage(False, "forbidden_zone")
                break
        bad = None
        for i in range(b.data.ncon):
            con = b.data.contact[i]
            for ga, gb in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if m.geom_bodyid[ga] in robot_bodies and gb in geom_mod:
                    mid, mtype, gname = geom_mod[gb]
                    if mtype == "ball":
                        if (mid, "touch") not in contacts_seen and ex.phase not in ("kick", "kick_after", "kick_window"):
                            contacts_seen.add((mid, "touch"))
                            events.append({"t": rt.t, "event": "ball_touch", "ball": mid})
                        continue
                    if gname.endswith("_pole") and (_rect_dist(p, b.module_state(mid)["footprint"]) == 0.0
                                                    or (stage["kind"] == "flag" and stage.get("target") == mid)):
                        if (mid, "pole") not in contacts_seen:
                            contacts_seen.add((mid, "pole"))
                            events.append({"t": rt.t, "event": "pole_touch_target_flag", "geom": gname})
                        continue
                    if gname.endswith(("_rail_l", "_rail_r")) or "_wall_" in gname:     # low curbs (4-5 cm): event only
                        if (mid, gname) not in contacts_seen:
                            contacts_seen.add((mid, gname))
                            events.append({"t": rt.t, "event": "curb_touch", "geom": gname})
                        continue
                    if mtype in ("obstacle", "goal") or gname.endswith("_pole"):
                        if (mid, gname) not in contacts_seen:
                            contacts_seen.add((mid, gname))
                            events.append({"t": rt.t, "event": "obstacle_contact", "geom": gname})
                        bad = bad or "obstacle_contact"
        if bad and "obstacle_contact" in cc["fail_on"]:
            finish_stage(False, bad)
            break
        if stage["kind"] == "cross_ramp":
            rs = b.module_state(stage["target"])
            c_, s_ = math.cos(rs["yaw"]), math.sin(rs["yaw"])
            d = p - rs["pos"][:2]
            u, lat = c_ * d[0] + s_ * d[1], -s_ * d[0] + c_ * d[1]
            L = rs["params"]["total_length_m"]
            if abs(lat) < rs["params"]["width_m"] / 2 + 0.1:
                ramp_track["min_u"] = min(ramp_track["min_u"], u)
                ramp_track["max_u"] = max(ramp_track["max_u"], u)
            inside = 0.05 < u < L - 0.05
            if inside and abs(lat) < rs["params"]["width_m"] / 2 - 0.02:
                ramp_track["was_on"] = True
            if inside and ramp_track.get("was_on") and abs(lat) > rs["params"]["width_m"] / 2 - gates["ramp_rail_margin_m"]:
                ramp_track["off_rails"] = True      # got onto the ramp, then left it over the side
    ok_stages = {r["stage"]: r["ok"] for r in results}
    for row in rec.tables.get("labels", []):
        row["stage_ok"] = bool(ok_stages.get(row["stage"], False))
    ok = fail is None and len(ok_stages) == len(scene.stages) and all(ok_stages.values())
    rec.extra_meta["oracle"].update({"stages": results, "events": events, "disturbance_segments": dist.log})
    dest = rec.stop(ok, None if ok else fail)
    b.close()
    return {"episode_id": eid, "seed": int(seed), "split": split, "template": template, "ok": ok, "fail": fail, "stages": results,
            "events": events, "path": str(dest), "duration_s": rt.t, "n_stages": len(scene.stages),
            "kinds": [st["kind"] for st in scene.stages], "latency_s": latency, "shake": shake_m}
