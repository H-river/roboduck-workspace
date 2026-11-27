"""Reference rollout of the vendor HD1910 walk in the official training environment (DR off).

Runs in mjlab_microduck's venv (mjlab 1.3.0 + mujoco-warp + torch) with the OFFICIAL training
code and BAM on the path, never duckrt. Called by scripts/check_parity_hd1910.py:

    env PYTHONPATH=../third_party/bam:../third_party/microduck_rl/src:../third_party/Microduck-kissqy/microduck-hd1910/training-console/training \
        ../mjlab_microduck/.venv/bin/python scripts/parity_hd1910_mjlab_rollout.py --cmd 0.2 0 0 --steps 400 --out ...

Environment = Mjlab-VelStand-Rough-Backlash-MicroDuck (play cfg) made comparable:
  terrain plane; every randomisation event and every curriculum removed; terminations other
  than time_out removed; obs corruption off; IMU misalignment 0 and IMU delay 0 (joint_vel keeps
  its fixed 1-step training delay); actuator = the vendor's Hd1910BacklashActuatorCfg
  (hd1910_actuator.hardware_actuator(backlash=True)) with vin / drop gain fixed and a fixed lag;
  body masses / inertias from the walk contract (vendor mass recipe); the one geom the training
  build disabled (right foot shell, contract model.entity_compiled.geoms[139]) disabled the same
  way; reset pose fixed; twist pinned, head / body pose commands pinned to 0.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
from onnx.reference import ReferenceEvaluator

TASK = "Mjlab-VelStand-Rough-Backlash-MicroDuck"
KEEP_EVENTS = ("reset_base", "reset_robot_joints", "expand_bam_friction_fields", "reset_action_history")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.2, 0.0, 0.0])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lag", type=int, default=4)
    ap.add_argument("--vin", type=float, default=7.7)
    ap.add_argument("--drop-gain", type=float, default=0.1)
    ap.add_argument("--z", type=float, default=0.12)
    ap.add_argument("--gravity", type=float, default=-9.81)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import mujoco
    import mjlab_microduck.tasks  # noqa: F401  registers the official tasks
    import hd1910_actuator
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    contract = json.loads(Path(args.contract).read_text())
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 1000.0
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    for name in list(cfg.events):
        if name not in KEEP_EVENTS:
            cfg.events.pop(name)
    cfg.events["reset_base"].params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (args.z, args.z), "yaw": (0.0, 0.0)}
    cfg.curriculum = {}
    for name in list(cfg.terminations):
        if name != "time_out":
            cfg.terminations.pop(name)
    cfg.sim.mujoco.gravity = (0.0, 0.0, args.gravity)
    terms = cfg.observations["actor"].terms
    for n in ("base_ang_vel", "projected_gravity"):
        terms[n].params["max_angle_deg"] = 0.0
        terms[n].delay_min_lag = terms[n].delay_max_lag = 0
    cfg.observations["actor"].enable_corruption = False

    robot = cfg.scene.entities["robot"]
    act = hd1910_actuator.hardware_actuator(backlash=True)
    act = dataclasses.replace(act, vin_range=(args.vin, args.vin), vin_drop_gain_range=(args.drop_gain, args.drop_gain),
                              delay_min_lag=args.lag, delay_max_lag=args.lag)
    base_spec_fn = robot.spec_fn
    bodies = contract["model"]["bodies"]

    def spec_fn():
        spec = base_spec_fn()
        for b in bodies:
            sb = spec.body(b["name"])
            sb.explicitinertial = True
            sb.mass = b["mass_kg"]
            sb.ipos = b["ipos"]
            sb.iquat = b["iquat"]
            sb.inertia = b["inertia"]
            sb.fullinertia = [np.nan] * 6
        hits = [g for g in spec.geoms if not g.name and g.parent.name == "ankle_right" and g.meshname == "foot_right"
                and (g.contype or g.conaffinity)]
        assert len(hits) == 1
        hits[0].contype = hits[0].conaffinity = 0
        return spec

    robot = dataclasses.replace(robot, spec_fn=spec_fn,
                                articulation=dataclasses.replace(robot.articulation, actuators=(act,)))
    cfg.scene.entities["robot"] = robot

    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env.reset()
    twist = env.command_manager.get_term("twist")
    head = env.command_manager.get_term("head_pose")
    body = env.command_manager.get_term("body_pose")
    cmd = torch.tensor(args.cmd, dtype=torch.float32, device=env.device)

    def pin():
        twist.vel_command_b[:] = cmd
        twist.is_standing_env[:] = False
        twist.is_heading_env[:] = False
        if hasattr(twist, "is_forward_env"):
            twist.is_forward_env[:] = False
        twist.time_left[:] = 1e9
        head._command[:] = 0.0
        body._command[:] = 0.0
        head.time_left[:] = 1e9
        body.time_left[:] = 1e9

    pin()
    obs = env.observation_manager.compute_group("actor")
    ev = ReferenceEvaluator(args.onnx)
    data = env.sim.data
    rec = {k: [] for k in ("qpos", "qvel", "obs", "action", "time")}
    for _ in range(args.steps + 1):
        o = obs[0].cpu().numpy().astype(np.float32)
        a = ev.run(None, {"obs": o[None, :]})[0][0]
        rec["qpos"].append(data.qpos[0].cpu().numpy().astype(np.float64))
        rec["qvel"].append(data.qvel[0].cpu().numpy().astype(np.float64))
        rec["obs"].append(o)
        rec["action"].append(a.astype(np.float32))
        rec["time"].append(float(env.episode_length_buf[0].item()) * env.step_dt)
        pin()
        obs_dict, *_ = env.step(torch.from_numpy(a[None, :]).to(env.device))
        obs = obs_dict["actor"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(env.sim.mj_model, str(out.with_suffix(".mjb")))
    np.savez(out, **{k: np.asarray(v) for k, v in rec.items()}, joint_names=np.array(env.scene["robot"].joint_names),
             lag=args.lag, vin=args.vin, drop_gain=args.drop_gain, cmd=np.array(args.cmd), z=args.z, gravity=args.gravity,
             mujoco_version=mujoco.__version__)
    print(f"[mjlab] saved {out} ({args.steps} steps, device {args.device})")
    env.close()


if __name__ == "__main__":
    main()
