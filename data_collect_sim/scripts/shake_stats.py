"""Camera shake statistics of the simulated walk (phase 3 supplement, step 2.1 / 2.5).

    uv run python scripts/shake_stats.py                    # -> outputs/hd1910/shake/sim.json + plots
    uv run python scripts/shake_stats.py --verify           # injection check: measured / set multiplier

For every command in configs/shake.yaml stats.commands (several seeds, after settling), at the
policy rate: camera pitch / roll relative to gravity, camera angular velocity (OpenCV camera frame,
true: mount body + dynamic shake), camera height, and the trunk IMU pitch / roll / gyro (what a real
walking log has, for scripts/shake_compare.py). Per command: std, peak-to-peak, main frequency,
gait-band RMS ([band_rel] x gait_freq_hz), angular-speed RMS / p95 / max.

--multiplier m: run with the dynamic shake injector at multiplier m (seeded).
--verify: the walking commands of stats.verify_commands at each verify multiplier; the ratio of the
camera gait-band RMS to the m = 1 run must match m within verify_tolerance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.evaluation import cam_angles, hold  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.shake import ShakeInjector, rate_stats, series_stats  # noqa: E402
from duckrt.testing import md_table  # noqa: E402


def trunk_pitch_roll(q) -> tuple[float, float]:
    w, x, y, z = q
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return pitch, roll


def record(rt: SimRuntime, cmd, seed: int, settle_s: float, measure_s: float, card) -> dict:
    """Per-tick series of one run."""
    rt.reset(seed=seed)
    b = rt.backend
    if cmd == "random":
        rng = np.random.default_rng(5000 + seed)
        r = card.command_range
        segs, t = [], 0.0
        while t < settle_s + measure_s:
            d = float(rng.uniform(2.0, 5.0))
            segs.append((t, t + d, [float(rng.uniform(*r[a])) for a in ("vx", "vy", "wz")]))
            t += d

        def cmd_at(tt):
            return next(c for a, bb, c in segs if a <= tt < bb)
    else:
        def cmd_at(_tt):
            return cmd
    rec = {k: [] for k in ("cam_pitch", "cam_roll", "cam_w", "cam_z", "trunk_pitch", "trunk_roll", "trunk_w")}

    def per(r):
        T = r.camera.extrinsics().T_world_cam
        p, ro = cam_angles(T)
        rec["cam_pitch"].append(p)
        rec["cam_roll"].append(ro)
        rec["cam_w"].append(r.camera.angular_velocity(b.data))
        rec["cam_z"].append(T[2, 3])
        tp, tr = trunk_pitch_roll(b.base_quat())
        rec["trunk_pitch"].append(tp)
        rec["trunk_roll"].append(tr)
        rec["trunk_w"].append(b.base_ang_vel_body())

    t_end = settle_s + measure_s
    nxt = 0.0
    while rt.t < t_end - 1e-9:
        if rt.t >= nxt - 1e-9:
            c = cmd_at(rt.t)
            rt.send(Mode.STAND if not any(c) else Mode.WALK_FLAT, c)
            nxt += rt.upper_period
        rt.tick()
        if rt.t > settle_s:
            per(rt)
    return {k: np.asarray(v) for k, v in rec.items()}


def stats_of(runs: list[dict], fs: float, band) -> dict:
    out = {}
    for k in ("cam_pitch", "cam_roll", "cam_z", "trunk_pitch", "trunk_roll"):
        per = [series_stats(r[k] * (1000.0 if k == "cam_z" else 1.0), fs, band) for r in runs]
        out[k] = {s: float(np.mean([p[s] for p in per])) for s in per[0]}
    for k in ("cam_w", "trunk_w"):
        per = [rate_stats(r[k]) for r in runs]
        out[k] = {s: float(np.mean([p[s] for p in per])) for s in per[0]}
    return out


def run_all(cfg, commands, multiplier: float | None, seeds) -> tuple[dict, dict]:
    sim_cfg, cam_cfg = load_sim_cfg(), load_camera_cfg()
    rt = SimRuntime(sim_cfg, camera_cfg=cam_cfg, seed=0)
    fs = 1.0 / rt.policies["walk_flat"].period
    if multiplier is not None:
        rt.camera.enable_shake(ShakeInjector(cfg, seed=0, multiplier=multiplier, dt=rt.policies["walk_flat"].period))
    band = (cfg["band_rel"][0] * cfg["gait_freq_hz"], cfg["band_rel"][1] * cfg["gait_freq_hz"])
    st, raw = {}, {}
    card = rt.policies["walk_flat"].card
    sc = cfg["stats"]
    for name in commands:
        cmd = sc["commands"][name]
        runs = []
        for s in seeds:
            if rt.camera.shake is not None:
                rt.camera.shake.seed = s
            runs.append(record(rt, cmd, s, sc["settle_s"], sc["measure_s"], card))
        st[name] = stats_of(runs, fs, band)
        raw[name] = runs[0]
        print(f"  {name}: cam pitch std {st[name]['cam_pitch']['std']:.2f} roll std {st[name]['cam_roll']['std']:.2f} "
              f"gait {st[name]['cam_pitch']['gait_rms']:.2f}/{st[name]['cam_roll']['gait_rms']:.2f} f {st[name]['cam_roll']['main_hz']:.2f}")
    rt.backend.close()
    return st, raw, fs


def plots(raw: dict, fs: float, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(raw)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 1.9 * len(names)), sharex=True)
    for ax, n in zip(np.atleast_1d(axes), names):
        r = raw[n]
        t = np.arange(len(r["cam_pitch"])) / fs
        ax.plot(t, r["cam_pitch"] - r["cam_pitch"].mean(), lw=0.8, label="camera pitch")
        ax.plot(t, r["cam_roll"] - r["cam_roll"].mean(), lw=0.8, label="camera roll")
        ax.plot(t, r["trunk_roll"] - r["trunk_roll"].mean(), lw=0.6, ls="--", label="trunk roll")
        ax.set_ylabel(f"{n}\n[deg]", fontsize=8)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("t [s] (mean removed)")
    fig.tight_layout()
    fig.savefig(out / "camera_shake_timeseries.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--multiplier", type=float, default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    set_robot("hd1910")
    cfg = load_yaml(CONFIG_DIR / "shake.yaml")
    sc = cfg["stats"]
    out = output_dir("hd1910", "shake")
    seeds = list(range(sc["seeds"]))
    if args.verify:
        res = {}
        for m in sc["verify_multipliers"]:
            print(f"[m = {m}]")
            res[m] = run_all(cfg, sc["verify_commands"], m, seeds)[0]
        rows, ok = [], True
        for name in sc["verify_commands"]:
            for ax in ("cam_pitch", "cam_roll"):
                base = res[1.0][name][ax]["gait_rms"]
                for m in sc["verify_multipliers"]:
                    meas = res[m][name][ax]["gait_rms"] / base
                    good = abs(meas / m - 1.0) <= sc["verify_tolerance"]
                    ok &= good
                    rows.append([name, ax, m, f"{res[m][name][ax]['gait_rms']:.3f}", f"{meas:.3f}", "✔" if good else "✘"])
        md = ["# 动态抖动注入自测（相机俯仰 / 横滚的步态频段 RMS，相对 m = 1）：" + ("PASS" if ok else "FAIL"), "",
              md_table(["命令", "轴", "设定倍数", "步态频段 RMS °", "测得倍数", f"误差 ≤ {sc['verify_tolerance']:.0%}"], rows)]
        (out / "verify.md").write_text("\n".join(md) + "\n")
        (out / "verify.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
        print("\n".join(md))
        sys.exit(0 if ok else 1)
    print("[stats]" + (f" multiplier {args.multiplier}" if args.multiplier is not None else ""))
    st, raw, fs = run_all(cfg, list(sc["commands"]), args.multiplier, seeds)
    tag = "sim" if args.multiplier is None else f"sim_m{args.multiplier:g}"
    walk = [n for n in st if n.startswith("vx_")]
    rep = {"robot": "hd1910", "fs_hz": fs, "seeds": seeds, "multiplier": args.multiplier, "band_rel": cfg["band_rel"],
           "gait_freq_hz_config": cfg["gait_freq_hz"],
           "gait_freq_hz_measured_walk_median": float(np.median([st[n]["cam_roll"]["main_hz"] for n in walk])),
           "commands": st}
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    plots(raw, fs, out)
    rows = []
    for n, s in st.items():
        rows.append([n, *[f"{s[a]['std']:.2f} / {s[a]['p2p']:.1f} / {s[a]['main_hz']:.2f} / {s[a]['gait_rms']:.2f}" for a in ("cam_pitch", "cam_roll")],
                     f"{s['cam_w']['rms']:.2f} / {s['cam_w']['p95']:.2f} / {s['cam_w']['max']:.2f}",
                     f"{s['cam_z']['std']:.1f} / {s['cam_z']['p2p']:.1f}",
                     f"{s['trunk_pitch']['gait_rms']:.2f} / {s['trunk_roll']['gait_rms']:.2f}", f"{s['trunk_w']['rms']:.2f}"])
    md = [f"# 仿真相机抖动（hd1910，{len(seeds)} seed × {sc['measure_s']:g} s，{fs:.0f} Hz；{tag}）", "",
          f"步态频段 = [{cfg['band_rel'][0]}, {cfg['band_rel'][1]}] × {cfg['gait_freq_hz']} Hz；行走时相机横滚主频中位 "
          f"{rep['gait_freq_hz_measured_walk_median']:.2f} Hz。俯仰 / 横滚是相机相对重力的角度；角速度是相机系真值（含动态抖动）。", "",
          md_table(["命令", "相机俯仰 std / 峰峰 / 主频 / 步态 RMS", "相机横滚 std / 峰峰 / 主频 / 步态 RMS", "相机角速度 rms / p95 / max rad/s",
                    "高度 std / 峰峰 mm", "躯干俯仰 / 横滚 步态 RMS °", "躯干角速度 rms"], rows), "",
          "图：`camera_shake_timeseries.png`（每种命令第一个 seed，去均值）。"]
    (out / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
