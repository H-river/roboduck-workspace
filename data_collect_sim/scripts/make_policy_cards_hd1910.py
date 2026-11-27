"""Generate policy cards for the vendor's HD1910 policies from their deployment contracts.

    uv run python scripts/make_policy_cards_hd1910.py        # -> configs/policies/hd1910_walk.yaml, hd1910_kick_left.yaml

Sources (third_party/, fetched by scripts/fetch_third_party.sh; nothing is copied into git):
  <policy dir>/deployment-contract.json   (training readback: observations, actions, commands,
                                           physics, model, actuator)
  <policy dir>/deployment-execution.json  (walk only: the deploy runtime's target filter)
  <policy dir>/deployment-profile.toml    (kick: one-shot window)
  <policy dir>/policy.onnx                (I/O shapes, metadata)
Every value carries its JSON key path as a YAML comment. Checks (raise on mismatch): ONNX
61 -> 14, joint order == OBSERVATION_DOF_ORDER, home == contract model.joints home_rad, obs
term functions == the ones duckrt/obs.py implements. kick_right: no weights in third_party
(NOTES.md, third stage §0.1-A3) -> no card. Test-filled fields (validated_on) survive a rerun.
"""

from __future__ import annotations

import hashlib
import math
import json
import sys
import tomllib
from pathlib import Path

import onnxruntime as ort
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duckrt.config import CONFIG_DIR, ROOT  # noqa: E402
from duckrt.upstream import OBSERVATION_DOF_ORDER  # noqa: E402

V_REL = "../third_party/Microduck-kissqy/microduck-hd1910"
V = (ROOT / V_REL).resolve()
OUT = CONFIG_DIR / "policies"
OBS_DIMS = {"base_ang_vel": 3, "projected_gravity": 3, "joint_pos": 14, "joint_vel": 14, "actions": 14,
            "command": 3, "head_command": 4, "body_command": 6}
# contract observation term -> function names duckrt/obs.py implements for it
OBS_FUNCS = {
    "base_ang_vel": {"mjlab_microduck.tasks.mdp.base_ang_vel_imu_misaligned"},
    "projected_gravity": {"mjlab_microduck.tasks.mdp.projected_gravity_imu_misaligned"},
    "joint_pos": {"mjlab_microduck.tasks.mdp.joint_pos_rel_backlash"},
    "joint_vel": {"mjlab_microduck.tasks.mdp.joint_vel_rel_backlash"},
    "actions": {"mjlab.envs.mdp.observations.last_action"},
    "command": {"mjlab.envs.mdp.observations.generated_commands"},
    "head_command": {"mjlab.envs.mdp.observations.generated_commands", "mjlab_microduck.tasks.mdp.zero_command_padding"},
    "body_command": {"mjlab.envs.mdp.observations.generated_commands", "mjlab_microduck.tasks.mdp.zero_command_padding"},
}
MESH_REL = "../third_party/microduck_rl/src/mjlab_microduck/robot/microduck"


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def onnx_check(path: Path) -> dict:
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    i, o = s.get_inputs()[0], s.get_outputs()[0]
    if i.shape[-1] != 61 or o.shape[-1] != 14:
        raise ValueError(f"{path}: {i.shape} -> {o.shape}, expected 61 -> 14")
    meta = s.get_modelmeta().custom_metadata_map
    if meta["joint_names"].split(",") != OBSERVATION_DOF_ORDER:
        raise ValueError(f"{path}: ONNX joint_names != OBSERVATION_DOF_ORDER")
    return meta


def obs_layout(c: dict) -> list[tuple[str, int, str]]:
    terms = c["observations"]["terms"]
    if list(terms) != list(OBS_DIMS):
        raise ValueError(f"obs terms {list(terms)} != {list(OBS_DIMS)}")
    if c["observations"].get("history_length") not in (None, 0):
        raise ValueError("observation history is not supported")
    out = []
    for name, t in terms.items():
        func = t["func"]["callable"]
        if func not in OBS_FUNCS[name]:
            raise ValueError(f"obs term {name}: {func} not implemented")
        if t.get("scale") is not None or t.get("clip") is not None or t.get("history_length", 0) != 0:
            raise ValueError(f"obs term {name} has scale / clip / history")
        n = t.get("noise")
        noise = f"noise U({n['n_min']}, {n['n_max']})" if n else "no noise"
        dl = f"delay {t['delay_min_lag']}-{t['delay_max_lag']} steps"
        if t["delay_min_lag"] != t["delay_max_lag"]:
            dl += f" (resampled every {t['delay_update_period']} steps)" if t["delay_update_period"] else ""
        p = {k: v for k, v in (t.get("params") or {}).items() if k != "asset_cfg"}
        ps = f" {json.dumps(p)}" if p else ""
        out.append((name, OBS_DIMS[name], f"{func.split('.')[-1]}{ps}; train {noise}, {dl}; contract observations.terms.{name}"))
    return out


def common(c: dict, policy_dir: str) -> dict:
    meta = onnx_check(V / "firmware/policies" / policy_dir / "policy.onnx")
    joints = c["runtime_joint_order"]
    if joints != OBSERVATION_DOF_ORDER:
        raise ValueError("contract runtime_joint_order != OBSERVATION_DOF_ORDER")
    home = [float(x) for x in c["runtime_home_rad"]]
    jhome = {j["name"]: j.get("home_rad") for j in c["model"]["joints"]}
    if any(abs(jhome[n] - h) > 1e-9 for n, h in zip(joints, home)):
        raise ValueError("runtime_home_rad != model.joints home_rad")
    act = c["actions"]["joint_pos"]
    assert act["use_default_offset"] and act["clip"] is None and float(act["scale"]) == 1.0
    assert c["trained_action_scale"] == 1.0 and c["obs_normalizer"] == "baked_in_onnx"
    mj = c["training_physics"]["simulation"]["mujoco"]
    a = c["model"]["actuators"][0]
    return {"meta": meta, "joints": joints, "home": home, "mj": mj, "act": a}


def actuator_block(a: dict) -> dict:
    return {"implementation": a["implementation"], "params_json": a["parameter_file"]["name"],
            "params_sha256": a["parameter_file"]["sha256"], "kp_fw": a["kp_fw"], "vin_range": a["vin_range"],
            "vin_drop_gain_range": a["vin_drop_gain_range"], "vin_min": a["vin_min"],
            "delay_steps": [a["delay_min_lag"], a["delay_max_lag"]], "stiff_frictionloss": a["stiff_frictionloss"]}


def sim_block(c: dict, policy_dir: str, mjcf: str, mj: dict) -> dict:
    cpath = V / "firmware/policies" / policy_dir / "deployment-contract.json"
    return {"mjcf": f"{MESH_REL}/{mjcf}", "sim_dt": mj["timestep"],
            "decimation": int(round(1.0 / (c["control_hz"] * mj["timestep"]))),
            "solver": {"iterations": mj["iterations"], "ls_iterations": mj["ls_iterations"],
                       "ccd_iterations": mj["ccd_iterations"]},
            "task": c["task"], "contract": f"{V_REL}/firmware/policies/{policy_dir}/deployment-contract.json",
            "contract_sha256": sha256(cpath),
            "onnx_sha256": sha256(V / "firmware/policies" / policy_dir / "policy.onnx"),
            "training_source": c["training_source"], "target_firmware": c["target_firmware"]["version"]}


def card_text(name: str, fields: list) -> str:
    lines = [f"# Policy card: {name}",
             "# Generated by scripts/make_policy_cards_hd1910.py from the vendor deployment contract;",
             "# do not hand-edit except the test-filled fields (validated_on).", ""]
    for key, value, comment in fields:
        if comment:
            lines.append(f"# {comment}")
        if key == "obs_layout":
            lines.append("obs_layout:")
            lines += [f"  - {{name: {n}, dim: {d}}}   # {note}" for n, d, note in value]
            continue
        if isinstance(value, (dict, list)):
            lines.append(yaml.safe_dump({key: value}, default_flow_style=None, allow_unicode=True, width=10_000,
                                        sort_keys=False).rstrip())
        else:
            lines.append(f"{key}: " + yaml.safe_dump(value, allow_unicode=True, width=10_000).strip().removesuffix("...").strip())
    return "\n".join(lines) + "\n"


def kept(name: str, key: str, default):
    p = OUT / f"{name}.yaml"
    if p.exists():
        old = yaml.safe_load(p.read_text()) or {}
        return old.get(key, default)
    return default


def make_walk() -> str:
    pd = "walk"
    c = json.loads((V / "firmware/policies/walk/deployment-contract.json").read_text())
    assert c["task"] == "Mjlab-VelStand-Rough-Backlash-MicroDuck" and c["input_dim"] == 61
    k = common(c, pd)
    tw = c["commands"]["twist"]
    r = tw["ranges"]
    cur = c["training_physics"]["curricula"]
    head_rng = cur["head_pose_range"]["params"]["range_stages"][0]["ranges"]
    body_rng = cur["body_pose_range"]["params"]["range_stages"][0]["ranges"]
    assert len(cur["head_pose_range"]["params"]["range_stages"]) == 1
    standing = cur["standing_envs"]["params"]["standing_stages"][-1]["rel_standing_envs"]
    ex = json.loads((V / "firmware/policies/walk/deployment-execution.json").read_text())
    assert ex["model_sha256"] == sha256(V / "firmware/policies/walk/policy.onnx") and ex["mode"] == "uniform"
    maxwz = max(abs(r["ang_vel_z"][0]), abs(r["ang_vel_z"][1]))
    name = "hd1910_walk"
    fields = [
        ("name", name, None),
        ("onnx", f"{V_REL}/firmware/policies/walk/policy.onnx",
         f"vendor walk (VelStand rough + backlash, iteration {json.loads((V / 'firmware/policies/walk/deployment-runtime.json').read_text())['source_iteration']}); sha256 {sha256(V / 'firmware/policies/walk/policy.onnx')[:16]}…"),
        ("control_hz", float(c["control_hz"]), "contract control_hz"),
        ("obs_layout", obs_layout(c), "contract observations.terms (concatenated, enable_corruption true, no history); IMU terms via duckrt.imu sflp_pollen (NOTES third stage §0.4)"),
        ("obs_history", 1, "contract observations.history_length null"),
        ("obs_scales", {}, "scale / clip null on every term"),
        ("action", {"type": "joint_pos_offset", "scale": 1.0}, f"contract action_mapping: {c['action_mapping']}"),
        ("joint_names", k["joints"], "contract runtime_joint_order == ONNX metadata joint_names == OBSERVATION_DOF_ORDER"),
        ("default_q", k["home"], "contract runtime_home_rad (== model.joints home_rad)"),
        ("command_range", {"vx": r["lin_vel_x"], "vy": r["lin_vel_y"], "wz": r["ang_vel_z"]}, "contract commands.twist.ranges"),
        ("command_rules", {"turn_in_place_wz_max": maxwz, "turn_in_place_wz_min": round(0.4 * maxwz, 6), "forward_only_vx": 0.3,
                           "turn_in_place_fraction": tw["rel_turn_in_place_envs"], "forward_only_fraction": tw["rel_forward_envs"],
                           "standing_fraction": standing, "resample_s": tw["resampling_time_range"]},
         "turn-in-place: vx = vy = 0, |wz| in [0.4 max, max] (RL/tasks/mdp.py:4711-4738); forward-only vx = max(|vx|, 0.3) (mjlab 1.3.0 velocity_command.py:91-99); standing fraction = curricula.standing_envs last stage"),
        ("validated_on", kept(name, "validated_on", ""), "filled by the hd1910 skills report (scripts/hd1910_skills.py)"),
        ("handoff", {"needs_stand_before": False, "settle_s": None}, "walk is continuous; STAND = this policy with zero command"),
        ("duration_s", None, "continuous policy"),
        ("actuator", actuator_block(k["act"]), "contract model.actuators[0] (Hd1910BacklashActuatorCfg); sim port duckrt/actuation_hd1910.py"),
        ("sim", sim_block(c, pd, "robot_allcollisions_backlash.xml", k["mj"]),
         "contract training_physics.simulation.mujoco; model = RL/tasks/__init__.py:252-260 (allcollisions backlash)"),
        ("task", {
            "obs_defaults": {"head_command": [0.0] * 4, "body_command": [0.0] * 6},
            "head_command_range": head_rng,
            "body_command_range": body_rng,
            "head_command_resample_s": c["commands"]["head_pose"]["resampling_time_range"],
            "deploy_target_filter": {"head_alpha": ex["head_lowpass"], "legs_alpha": ex["legs_lowpass"],
                                     "action_scale": ex["action_scale"], "source": "walk/deployment-execution.json"},
        }, "head / body command: rad (m) deltas from HOME / nominal stance, neutral 0 (NOTES third stage §0.3); ranges = contract training_physics.curricula.{head,body}_pose_range (single stage: warm-start collapse); deploy_target_filter = what the vendor runtime applies (V/robotd/src/control.rs:620-771)"),
    ]
    return name, card_text(name, fields)


def make_kick_left() -> str:
    pd = "kick_left"
    c = json.loads((V / "firmware/policies/kick_left/deployment-contract.json").read_text())
    assert c["task"] == "Mjlab-BallKickLeft-Flat-Backlash-MicroDuck" and c["input_dim"] == 61
    k = common(c, pd)
    prof = tomllib.loads((V / "firmware/policies/kick_left/deployment-profile.toml").read_text())
    sk = [s for s in prof["policy"]["skill"] if s["name"] == "kick_left"][0]
    assert sk["command"] == [0, 0, 0] and sk["unwind_s"] == 0.0 and not sk["chain"]
    dur = float(sk["duration"])
    ticks = round(dur * c["control_hz"])
    rb = c["training_physics"]["randomization_events"]["reset_ball"]["params"]
    gs = c["training_physics"]["randomization_events"]["set_ground_state"]["params"]
    rj = c["training_physics"]["randomization_events"]["reset_robot_joints"]["params"]
    tw = c["commands"]["twist"]["ranges"]
    ball_xml = (ROOT / MESH_REL / "ball.xml").read_text()
    assert 'size="0.035"' in ball_xml and 'mass="0.015"' in ball_xml and 'friction="0.5 0.005 0.0001"' in ball_xml
    name = "hd1910_kick_left"
    fields = [
        ("name", name, None),
        ("onnx", f"{V_REL}/firmware/policies/kick_left/policy.onnx",
         f"vendor kick_left (BallKickLeft flat + backlash, checkpoint 9999); sha256 {sha256(V / 'firmware/policies/kick_left/policy.onnx')[:16]}…"),
        ("control_hz", float(c["control_hz"]), "contract control_hz"),
        ("obs_layout", obs_layout(c), "contract observations.terms; head / body command are zero_command_padding (constant 0); the ball is NOT observed (blind kick)"),
        ("obs_history", 1, "contract observations.history_length null"),
        ("obs_scales", {}, "scale / clip null on every term"),
        ("action", {"type": "joint_pos_offset", "scale": 1.0}, f"contract action_mapping: {c['action_mapping']}"),
        ("joint_names", k["joints"], "contract runtime_joint_order == ONNX metadata == OBSERVATION_DOF_ORDER"),
        ("default_q", k["home"], "contract runtime_home_rad"),
        ("command_range", {"vx": [0.0, 0.0], "vy": [0.0, 0.0], "wz": [0.0, 0.0]},
         f"the deploy one-shot feeds exactly 0 (deployment-profile.toml command = {sk['command']}); training sampled vx {tw['lin_vel_x']}, vy {tw['lin_vel_y']}, wz {tw['ang_vel_z']} (contract commands.twist.ranges)"),
        ("command_rules", {}, None),
        ("validated_on", kept(name, "validated_on", ""), "filled by the hd1910 skills report (scripts/hd1910_skills.py)"),
        ("handoff", {"needs_stand_before": False, "settle_s": 0.0},
         "deploy runtime: no settle / zero-velocity precondition, control returns to walk on the tick the window ends, action history not reset (O/robotd/src/control.rs:357-382,441-503; NOTES third stage §0.5)"),
        ("duration_s", dur, f"one-shot window, deployment-profile.toml [[policy.skill]] duration (= {ticks} policy ticks); training episodes are 5 s"),
        ("actuator", actuator_block(k["act"]), "contract model.actuators[0]"),
        ("sim", sim_block(c, pd, "robot_groundcontact_backlash.xml", k["mj"]),
         "contract training_physics.simulation.mujoco; trained on the groundcontact backlash model (same bodies / joints as the walk's allcollisions model; the sim uses the walk's)"),
        ("task", {
            "kick_foot": "left",
            "window_ticks": ticks,
            "obs_defaults": {"head_command": [0.0] * 4, "body_command": [0.0] * 6},
            "deploy_target_filter": {"head_alpha": 1.0, "legs_alpha": 1.0, "source": "target_filter_passthrough (V/robotd/src/control.rs:724)"},
            "ball": {"radius": 0.035, "mass": 0.015, "diaginertia": [1.225e-05, 1.225e-05, 1.225e-05],
                     "friction": [0.5, 0.005, 0.0001], "source": f"{MESH_REL}/ball.xml"},
            "spawn": {"frame": "robot root (trunk_base) position, yaw-only frame", "offset_xy": rb["offset"],
                      "noise_xy": rb["noise_xy"], "z": "ball radius above the floor",
                      "source": "contract training_physics.randomization_events.reset_ball (RL/tasks/mdp.py:5913-5961)"},
            "start_state": (f"standing: z {gs['standing_z_min']}-{gs['standing_z_max']} m, tilt <= "
                            f"{round(math.degrees(gs['sitting_tilt_max']), 2)} deg, joints HOME + U{rj['position_range']} rad"),
            "episode_length_s": 5.0,
            "target_ball_speed": 1.0,
        }, "contract randomization_events reset_ball / set_ground_state / reset_robot_joints; episode 5 s (RL/tasks/microduck_ball_kick_env_cfg.py:74)"),
    ]
    return name, card_text(name, fields)


def main() -> None:
    for make in (make_walk, make_kick_left):
        name, text = make()
        p = OUT / f"{name}.yaml"
        p.write_text(text)
        print(f"wrote {p}")
    print("kick_right: no weights in third_party (packaging/models/67ad09d82f48… has only provenance) -> no card")


if __name__ == "__main__":
    main()
