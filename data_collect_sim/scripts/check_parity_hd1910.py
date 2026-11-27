"""Parity of the hd1910 sim against the official training environment (step 1.6, DR off).

    uv run python scripts/check_parity_hd1910.py [--steps 400]   # -> outputs/hd1910/parity/report.{json,md}

Reference rollouts: scripts/parity_hd1910_mjlab_rollout.py in mjlab_microduck's venv with the
official training code (third_party/microduck_rl @8d0db74), BAM @62bd8ce and the vendor's
HD1910 actuator on the path (run automatically when missing). Both sides: flat floor, the
contract's masses, vin 7.7 V, drop gain 0.1, actuator lag fixed at 4 physics steps, IMU
delay 0 / misalignment 0, joint_vel delay 1 (training), no target filter, head / body commands 0.

1. obs replay   each recorded mjlab state -> our MjData -> our observation (sensor synthesised in
                the SFLP convention, deploy decode, encoder = motor + backlash, joint_vel from the
                previous state) vs mjlab's, term by term. Criterion < 1e-5.
2. closed loop  our runtime from the same reset state and command: first step where the observation
                differs by > 1e-5, and the walking statistics (mean vx / vy / wz over the last 5 s,
                displacement) of both sides. Floating case (gravity 0, z 0.5, no contact) isolates
                the actuator port + articulated dynamics from the contact model.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duckrt.config import ROOT, load_sim_cfg, output_dir  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

WS = ROOT.parent
TP = WS / "third_party"
MJLAB_PY = WS / "mjlab_microduck" / ".venv" / "bin" / "python"
PYPATH = [TP / "bam", TP / "microduck_rl" / "src", TP / "Microduck-kissqy" / "microduck-hd1910" / "training-console" / "training"]
CASES = {
    "vx0.2": ((0.2, 0.0, 0.0), 0.12, -9.81),
    "vx0.3": ((0.3, 0.0, 0.0), 0.12, -9.81),
    "zero": ((0.0, 0.0, 0.0), 0.12, -9.81),
    "wz0.6": ((0.0, 0.0, 0.6), 0.12, -9.81),
    "wz-0.6": ((0.0, 0.0, -0.6), 0.12, -9.81),
    "float": ((0.2, 0.0, 0.0), 0.5, 0.0),
}
LAG, VIN, DROP, TOL = 4, 7.7, 0.1, 1e-5
OUT = output_dir("hd1910", "parity")


def sim_cfg(gravity: float) -> dict:
    cfg = copy.deepcopy(load_sim_cfg(robot="hd1910"))
    cfg["physics"]["gravity"] = [0.0, 0.0, gravity]
    # reset_target zeros = what mjlab's reset does (seeds the delay line with 0-rad targets, NOTES §1.2);
    # the default config keeps "hold" (physical)
    cfg["actuator"].update(vin=VIN, vin_drop_gain=DROP, delay={"mode": "fixed", "steps": LAG}, reset_target="zeros")
    cfg["runtime"]["target_filter"] = "training"
    cfg["observation"]["delay_steps"] = {"imu": 0, "joint_vel": 1}
    return cfg


def rollout(name, cmd, z, g, steps) -> dict:
    p = OUT / f"mjlab_{name}.npz"
    if not (p.exists() and len(np.load(p)["obs"]) >= steps + 1):
        cfg = load_sim_cfg(robot="hd1910")
        card_onnx = TP / "Microduck-kissqy/microduck-hd1910/firmware/policies/walk/policy.onnx"
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = os.pathsep.join(map(str, PYPATH))
        subprocess.run([str(MJLAB_PY), str(ROOT / "scripts" / "parity_hd1910_mjlab_rollout.py"), "--onnx", str(card_onnx),
                        "--contract", str((ROOT / cfg["robot"]["body_inertials_from_contract"]).resolve()),
                        "--cmd", *map(str, cmd), "--steps", str(steps), "--lag", str(LAG), "--vin", str(VIN),
                        "--drop-gain", str(DROP), "--z", str(z), "--gravity", str(g), "--out", str(p)],
                       check=True, cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    return dict(np.load(p))


def slices(card):
    out, i = {}, 0
    for t in card.obs_layout:
        out[t["name"]] = slice(i, i + t["dim"])
        i += t["dim"]
    return out


def obs_replay(rt: SimRuntime, rec) -> dict:
    b, pol = rt.backend, rt.policies["walk_flat"]
    sl = slices(pol.card)
    errs = {k: 0.0 for k in sl}
    pol.set_extra("head_command", np.zeros(4))
    pol.set_extra("body_command", np.zeros(6))
    prev_jv = None
    for k in range(len(rec["obs"])):
        b.data.qpos[:] = rec["qpos"][k]
        b.data.qvel[:] = rec["qvel"][k]
        mujoco.mj_forward(b.model, b.data)
        jv = b.joint_vel()
        last = rec["action"][k - 1] if k > 0 else np.zeros(14, np.float32)
        ours = pol.obs_builder.build(b.imu_quat(), b.imu_gyro(), b.joint_pos(), prev_jv if prev_jv is not None else jv,
                                     last, rec["cmd"], pol.extras)
        prev_jv = jv
        d = np.abs(ours.astype(np.float64) - rec["obs"][k].astype(np.float64))
        for n, s in sl.items():
            errs[n] = max(errs[n], float(d[s].max()))
    return {"max_abs_err": errs, "pass": all(e < TOL for e in errs.values())}


def stats(qpos, qvel, dt=0.02, last_s=5.0):
    n = int(last_s / dt)
    yaw = np.array([np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)) for q in qpos])
    yaw_u = np.unwrap(yaw)
    v = []
    for q, qd, y in zip(qpos, qvel, yaw):
        c, s = np.cos(y), np.sin(y)
        v.append([c * qd[0] + s * qd[1], -s * qd[0] + c * qd[1]])
    v = np.array(v)
    T = (len(qpos) - 1) * dt
    return {"mean_vx": float(v[-n:, 0].mean()), "mean_vy": float(v[-n:, 1].mean()),
            "mean_wz": float((yaw_u[-1] - yaw_u[-n - 1]) / (n * dt)),
            "disp_xy": [float(qpos[-1][0] - qpos[0][0]), float(qpos[-1][1] - qpos[0][1])], "yaw_end_deg": float(np.degrees(yaw_u[-1])),
            "duration_s": T, "min_z": float(min(q[2] for q in qpos))}


def closed_loop(rec, cmd, z, g, steps) -> dict:
    rt = SimRuntime(sim_cfg(g), roles={"walk_flat": "hd1910_walk", "stand": "hd1910_walk"}, seed=0)
    b = rt.backend
    b.data.qpos[:] = rec["qpos"][0]
    b.data.qvel[:] = rec["qvel"][0]
    mujoco.mj_forward(b.model, b.data)
    b.actuator.reset()
    first_div, qs, vs = None, [], []
    for k in range(steps + 1):
        qs.append(b.data.qpos.copy())
        vs.append(b.data.qvel.copy())
        rt.send(Mode.WALK_FLAT if any(cmd) else Mode.STAND, cmd)
        rt.tick()
        o = rt.switcher.active.last_obs
        if first_div is None and np.abs(o.astype(np.float64) - rec["obs"][k].astype(np.float64)).max() > TOL:
            first_div = k
    jq = b.qadr
    jerr = [float(np.abs(q[jq] - rec["qpos"][k][jq]).max()) for k, q in enumerate(qs[:50])]
    return {"first_obs_divergence_step": first_div, "joint_err_rad_steps_1_10_50": [jerr[1], jerr[10], jerr[-1]],
            "ours": stats(np.array(qs), np.array(vs)),
            "mjlab": stats(rec["qpos"][: steps + 1], rec["qvel"][: steps + 1])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    args = ap.parse_args()
    rep = {}
    for name in args.cases:
        cmd, z, g = CASES[name]
        print(f"[{name}] mjlab rollout")
        rec = rollout(name, cmd, z, g, args.steps)
        rec["cmd"] = np.asarray(cmd, float)
        rt = SimRuntime(sim_cfg(g), roles={"walk_flat": "hd1910_walk", "stand": "hd1910_walk"}, seed=0)
        if rt.backend.model.nq != rec["qpos"].shape[1]:
            raise SystemExit(f"nq {rt.backend.model.nq} != mjlab {rec['qpos'].shape[1]}")
        r = {"obs_replay": obs_replay(rt, rec), "closed_loop": closed_loop(rec, cmd, z, g, args.steps)}
        rep[name] = r
        print(json.dumps(r, default=float)[:600])
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    rows = []
    for n, r in rep.items():
        e = r["obs_replay"]["max_abs_err"]
        c = r["closed_loop"]
        rows.append([n, f"{max(e.values()):.1e}", c["first_obs_divergence_step"], " / ".join(f"{x:.1e}" for x in c["joint_err_rad_steps_1_10_50"]),
                     f"{c['mjlab']['mean_vx']:+.3f} / {c['ours']['mean_vx']:+.3f}",
                     f"{c['mjlab']['mean_vy']:+.3f} / {c['ours']['mean_vy']:+.3f}",
                     f"{c['mjlab']['mean_wz']:+.3f} / {c['ours']['mean_wz']:+.3f}",
                     f"{np.round(c['mjlab']['disp_xy'], 3).tolist()} / {np.round(c['ours']['disp_xy'], 3).tolist()}"])
    md = ["# hd1910 parity：官方训练环境（mjlab 1.3.0 + mujoco-warp，CPU）vs 本仓库裸 MuJoCo", "",
          f"DR 全关，lag {LAG}，vin {VIN}，掉压 {DROP}，无目标滤波，{args.steps} 个策略步（{args.steps * 0.02:.0f} s）。"
          "速度为最后 5 s 的平均（机器人 yaw 系）。", "",
          md_table(["工况", "① 观测重放最大误差", "② 闭环观测首次 > 1e-5 的步", "闭环关节误差 rad（第 1 / 10 / 50 步）", "vx mjlab / 我们", "vy mjlab / 我们",
                    "ωz mjlab / 我们", "位移 xy mjlab / 我们 (m)"], rows), ""]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
