"""Record a few short scripted episodes (recorder self-test data; step 4.1).

    uv run python scripts/record_demo.py [--root outputs/datasets/demo] [--episodes 3] [--debug-seg]

hd1910 on configs/recorder.yaml record_demo.layout (flat_single_flag): stand 0.5 s, walk to the
flag with a privileged-pose P controller (same law as course_video.py Course.goto, parameters in
configs/recorder.yaml record_demo.goto), stand, stop. Start pose jittered per seed. Each episode
is saved ok (arrived without falling) or failed (timeout / fall).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, set_robot  # noqa: E402
from duckrt.evaluation import fallen  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.recorder import Recorder  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.scene.builder import RobotStart, load_layout  # noqa: E402


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def drive(rt, rec, seconds, fn):
    """fn() -> (mode, cmd) or None (done), polled at the upper rate. Returns 'done' / 'timeout' / 'fall'."""
    t_end = rt.t + seconds
    nxt = rt.t
    while rt.t < t_end - 1e-9:
        if rt.t >= nxt - 1e-9:
            r = fn()
            if r is None:
                return "done"
            rt.send(*r)
            nxt += rt.upper_period
        rt.tick()
        if fallen(rt):
            return "fall"
    return "timeout"


def goto(rt, xy, g):
    b = rt.backend
    xy = np.asarray(xy, float)

    def fn():
        p, yaw = b.base_pos()[:2], b.base_yaw()
        d = xy - p
        if np.linalg.norm(d) < g["arrive_m"]:
            return None
        bearing = wrap(math.atan2(d[1], d[0]) - yaw)
        wz = float(np.clip(g["k_yaw"] * bearing, -g["wz_max"], g["wz_max"]))
        if abs(math.degrees(bearing)) < g["slow_bearing_deg"]:
            vx = max(g["vx_min"], g["vx_max"] * math.cos(bearing))
        else:
            vx = 0.0
            wz = math.copysign(max(abs(wz), 0.45), wz)   # turn-in-place needs |wz| >= 0.4 (trained range)
        return Mode.WALK_FLAT, (vx, 0.0, wz)
    return fn


def record_episodes(root, n: int | None = None, debug_seg: bool = False, extra_spec_fn=None, shake=None,
                    seeds: list[int] | None = None) -> list[Path]:
    """shake: None = off, a float = that multiplier for every episode, "random" = sampled per episode
    from configs/shake.yaml multiplier_range (seeded by the episode seed)."""
    rc = load_yaml(CONFIG_DIR / "recorder.yaml")
    dc = rc["record_demo"]
    if debug_seg:
        rc = dict(rc)
        rc["debug_segmentation_types"] = ["flag"]
    layout = load_layout(dc["layout"])
    sim_cfg, cam_cfg = load_sim_cfg(), load_camera_cfg()

    def spec_fn(spec):
        if debug_seg:
            spec.visual.quality.offsamples = 0   # exact segmentation ids at edges
        if extra_spec_fn:
            extra_spec_fn(spec)

    rt = SimRuntime(sim_cfg, layout=layout, camera_cfg=cam_cfg, render_head=True, seed=0, extra_spec_fn=spec_fn)
    rec = Recorder(rt, root=root, cfg=rc)
    flag = rt.backend.module_state("flag_red")["pos"][:2]
    base = rt.backend.world.robot_start
    out = []
    sh_cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    for k, seed in enumerate(seeds if seeds is not None else dc["seeds"][: (n or dc["episodes"])]):
        if shake is not None:
            from duckrt.shake import ShakeInjector

            m = ShakeInjector.sample_multiplier(sh_cfg, seed) if shake == "random" else float(shake)
            rt.camera.enable_shake(ShakeInjector(sh_cfg, seed=seed, multiplier=m, dt=rt.policies["walk_flat"].period))
        rng = np.random.default_rng(seed)
        j = dc["start_jitter"]
        start = RobotStart(pos=base.pos + np.array([*rng.uniform(-j["xy_m"], j["xy_m"], 2), 0.0]),
                           yaw=base.yaw + math.radians(rng.uniform(-j["yaw_deg"], j["yaw_deg"])), joint_pos=base.joint_pos)
        rt.reset(seed=seed, start=start)
        rec.start("script", episode_id=f"demo_{dc['layout']}_s{seed}",
                  scene={"layout": layout, "scene_seed": seed, "randomization": {"start_jitter": j, "start_xy": start.pos[:2].tolist(),
                                                                                 "start_yaw": start.yaw}})
        rec.annotate(skill_id=3, subinstr_text=dc["subinstruction"], subinstr_id=0)
        r1 = drive(rt, rec, 0.5, lambda: (Mode.STAND, (0, 0, 0)))
        rec.annotate(skill_id=0, subinstr_text=dc["subinstruction"], subinstr_id=0)
        r2 = drive(rt, rec, dc["goto"]["timeout_s"], goto(rt, flag, dc["goto"]))
        rec.annotate(skill_id=6, subinstr_text=dc["subinstruction"], subinstr_id=0)
        r3 = drive(rt, rec, dc["stand_after_s"], lambda: (Mode.STAND, (0, 0, 0))) if r2 == "done" else r2
        ok = r2 == "done" and r3 == "timeout"   # the final stand runs its full time
        reason = None if ok else (r2 if r2 != "done" else r3)
        out.append(rec.stop(ok, reason))
        print(f"  episode {k}: {'ok' if ok else 'FAILED ' + str(reason)} -> {out[-1]}")
    rt.backend.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/datasets/demo")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--debug-seg", action="store_true", help="also store segmentation centroids of the flag mats")
    ap.add_argument("--shake", default=None, help="dynamic camera shake: a multiplier, or 'random' (configs/shake.yaml)")
    args = ap.parse_args()
    set_robot("hd1910")
    shake = None if args.shake is None else (args.shake if args.shake == "random" else float(args.shake))
    record_episodes(args.root, args.episodes, args.debug_seg, shake=shake)


if __name__ == "__main__":
    main()
