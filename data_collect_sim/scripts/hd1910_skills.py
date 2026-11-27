"""HD1910 skills report (step 1.5): collects the existing tests' results for --robot hd1910 and adds
the camera-pose and target-filter measurements. Report only, no gates.

    # first run the tests (each writes outputs/hd1910/<test>/...):
    uv run python scripts/walk_test.py --robot hd1910
    uv run python scripts/stop_test.py --robot hd1910
    uv run python scripts/symmetry_test.py --robot hd1910
    uv run python scripts/ramp_test.py --robot hd1910 --angles 0 3 5
    uv run python scripts/kick_test.py --robot hd1910 --no-card-update
    uv run python scripts/handoff_test.py --robot hd1910
    # then:
    uv run python scripts/hd1910_skills.py          # -> outputs/hd1910/SKILLS_REPORT.md, skills.json

Measured here (parameters in configs/tests.yaml hd1910_skills):
  * head camera pose standing and walking (height above the floor, pitch, roll: mean / std),
  * camera pitch with the head command at its trained extremes and with the head takeover,
  * the walk metrics again with runtime.target_filter = training (deploy-runtime filter off).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt import evaluation  # noqa: E402
from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, output_dir, set_robot  # noqa: E402
from duckrt.evaluation import cam_angles, fallen, hold, tilt_deg  # noqa: E402
from duckrt.messages import Mode  # noqa: E402
from duckrt.runtime import SimRuntime  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

ROBOT = "hd1910"
OUT = output_dir(ROBOT)


def jload(*parts):
    p = OUT.joinpath(*parts)
    return json.loads(p.read_text()) if p.exists() else None


def f3(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


# -- camera pose -----------------------------------------------------------------------------
def cam_pose_stats(rt: SimRuntime, seconds: float, mode: Mode, cmd=(0, 0, 0), **kw) -> dict:
    a = []

    def per(r):
        T = r.camera.extrinsics().T_world_cam
        p, roll = cam_angles(T)
        a.append((p, roll, T[2, 3] - r.backend.ground_height(T[0, 3], T[1, 3]), tilt_deg(r)))

    if kw:
        evaluation._run_kw(rt, seconds, mode, cmd, per, kw)
    else:
        hold(rt, seconds, mode, cmd, per_tick=per)
    a = np.array(a)
    return {"pitch_down_deg": float(a[:, 0].mean()), "pitch_std_deg": float(a[:, 0].std()),
            "roll_deg": float(a[:, 1].mean()), "roll_std_deg": float(a[:, 1].std()),
            "height_m": float(a[:, 2].mean()), "height_std_mm": float(a[:, 2].std() * 1000),
            "max_body_tilt_deg": float(a[:, 3].max()), "fell": bool(fallen(rt))}


def camera_section(cfg: dict, cam_cfg: dict, hc: dict) -> dict:
    rt = SimRuntime(cfg, camera_cfg=cam_cfg, seed=0)
    out = {}
    rt.reset(seed=0)
    hold(rt, hc["settle_s"], Mode.STAND)
    out["stand"] = cam_pose_stats(rt, hc["measure_s"], Mode.STAND)
    for v in hc["walk_speeds"]:
        rt.reset(seed=0)
        hold(rt, hc["settle_s"], Mode.WALK_FLAT, (v, 0, 0))
        out[f"walk_vx_{v:g}"] = cam_pose_stats(rt, hc["measure_s"], Mode.WALK_FLAT, (v, 0, 0))
    card = rt.policies["walk_flat"].card
    rng = card.task["head_command_range"]
    names = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
    out["head_command"] = []
    for label, frac in hc["head_command_cases"].items():
        # frac: per-joint fraction of the trained range end (+1 = upper end, -1 = lower end)
        cmd = [float(f) * (rng[i][1] if f >= 0 else -rng[i][0]) for i, f in enumerate(frac)]
        rt.reset(seed=0)
        hold(rt, hc["settle_s"], Mode.STAND)
        hold(rt, hc["head_settle_s"], Mode.STAND, head_cmd=cmd)
        s = cam_pose_stats(rt, hc["measure_s"], Mode.STAND, head_cmd=cmd)
        hq = rt.backend.head_q() - np.asarray(card.default_q)[[card.joint_names.index(n) for n in names]]
        s.update({"case": label, "head_cmd": [round(c, 3) for c in cmd], "head_delta_measured": hq.round(3).tolist()})
        out["head_command"].append(s)
    out["takeover"] = []
    for deg in hc["takeover_deg"]:
        rt.reset(seed=0)
        hold(rt, hc["settle_s"], Mode.STAND)
        hold(rt, hc["head_settle_s"], Mode.STAND, head_pitch_down_deg=deg)
        s = cam_pose_stats(rt, hc["measure_s"], Mode.STAND, head_pitch_down_deg=deg)
        s["pitch_down_deg_requested"] = deg
        out["takeover"].append(s)
    # walking with a head command (the walk was trained with random head commands while walking)
    out["walk_head"] = []
    for deg in hc["walk_takeover_deg"]:
        x = np.radians(deg) / 2
        rt.reset(seed=0)
        hold(rt, hc["settle_s"], Mode.WALK_FLAT, (hc["walk_head_vx"], 0, 0), head_cmd=[-x, x, 0, 0])
        s = cam_pose_stats(rt, hc["measure_s"], Mode.WALK_FLAT, (hc["walk_head_vx"], 0, 0), head_cmd=[-x, x, 0, 0])
        s["pitch_down_cmd_deg"] = deg
        s["vx"] = float(np.mean([rt.backend.base_vel_robot()[0]]))
        out["walk_head"].append(s)
    return out


# -- target filter comparison ------------------------------------------------------------------
def filter_section(card: str, acc: dict, fc: dict) -> dict:
    res = {}
    orig = evaluation.load_sim_cfg
    for mode in ("deploy", "training"):
        def patched(*a, _m=mode, **k):
            c = orig(*a, **k)
            c["runtime"]["target_filter"] = _m
            return c
        evaluation.load_sim_cfg = patched
        try:
            a = copy.deepcopy(acc)
            a["walk"]["random"]["seeds"] = fc["random_seeds"]
            r = evaluation.random_walk(card, a)
            s = evaluation.stop(card, a)
            y = evaluation.symmetry(card, a)
            t = evaluation.tracking(card, a)
        finally:
            evaluation.load_sim_cfg = orig
        stops = [x["stop_s"] for x in s["trials"] if x["stop_s"] is not None]
        res[mode] = {"random_no_fall": r["no_fall"], "random_n": r["n"],
                     "stop_median_s": float(np.median(stops)) if stops else None, "stop_max_s": s["max_stop_s"],
                     "stop_timeouts": sum(x["stop_s"] is None for x in s["trials"]),
                     "straight_yaw_rate": float(np.mean(y["straight_yaw_rates"])),
                     "turn": [(tt["cmd"], tt["w_pos"], tt["w_neg"]) for tt in y["turns"]],
                     "tracking": [(row["cmd"], row["mean"]) for row in t["rows"]]}
    return res


# -- report ----------------------------------------------------------------------------------------
def ratio(actual, cmd):
    return None if abs(cmd) < 1e-9 else actual / cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-filter", action="store_true", help="skip the training-filter comparison (~3 min)")
    args = ap.parse_args()
    set_robot(ROBOT)
    cfg, cam_cfg = load_sim_cfg(), load_camera_cfg()
    hc = load_yaml(CONFIG_DIR / "tests.yaml")["hd1910_skills"]
    walk_card = cfg["runtime"]["policies"]["walk_flat"]
    kick_card = cfg["runtime"]["policies"]["kick"]
    rep = {"date": str(date.today()), "robot": ROBOT, "target_filter": cfg["runtime"]["target_filter"],
           "model_check": jload("model_check.json"),
           "walk_test": jload("walk_test", walk_card, "report.json"),
           "stop": jload("stop_test", f"{walk_card}.json"), "symmetry": jload("symmetry_test", f"{walk_card}.json"),
           "ramp": [{k: v for k, v in r.items() if k != "trace"} for r in (jload("ramp_test", "report.json") or [])],
           "kick": jload("kick_test", "report.json"),
           "handoff": jload("handoff_test", f"{walk_card}__{kick_card}.json")}
    print("[camera]")
    rep["camera"] = camera_section(cfg, cam_cfg, hc["camera"])
    if not args.skip_filter:
        print("[target filter: deploy vs training]")
        rep["filter"] = filter_section(walk_card, evaluation.acceptance(), hc["filter"])
    (OUT / "skills.json").write_text(json.dumps(rep, indent=1, default=float))
    md = write(rep, hc)
    (OUT / "SKILLS_REPORT.md").write_text(md)
    print(md)


def write(rep: dict, hc: dict) -> str:
    L = [f"# HD1910 技能报告（{rep['date']}，`--robot hd1910`，只出报告、不设门槛）", "",
         f"仿真：裸 MuJoCo 3.16 + `duckrt/actuation_hd1910.py`；walk = 供货商 walk（VelStand rough backlash），kick = 供货商 kick_left；"
         f"关节目标滤波 `runtime.target_filter = {rep['target_filter']}`（deploy = 供货商运行时的头 0.5 / 腿 0.7 低通，见 NOTES 第三阶段 §0.1-A9）。"
         "各项来自同目录下各测试的输出（`walk_test/`、`stop_test/`、`symmetry_test/`、`ramp_test/`、`kick_test/`、`handoff_test/`），"
         "相机位姿与滤波对照由本脚本测。", ""]
    mc = rep.get("model_check") or {}
    L += [f"模型核对（`scripts/check_hd1910_model.py`）：总质量 {mc.get('total_mass_kg')} kg，刚体 / 关节 / {mc.get('robot_geoms')} 个几何与 contract 逐项一致："
          f"{'是' if not mc.get('problems') else mc.get('problems')}。", ""]

    # walk
    w = rep.get("walk_test") or {}
    L += ["## 1. 行走", ""]
    if w:
        r = w["random"]
        L += [f"- **20 seed × 60 s 随机命令**（命令在 card 范围 vx ±0.4、vy ±0.3、wz ±1.0 内均匀，每段 2–5 s）：**{r['n'] - r['no_fall']} 次摔倒**（{r['no_fall']}/{r['n']} 不摔）。"]
        st = w["settle"]
        L += [f"- 走（vx 0.2、wz 0.1，4 s）→ 零命令后站稳：中位 {f3(st['p50'], 2)} s，最大 {f3(st['max'], 2)} s，超时 {st['timeouts']} 次（walk_test settle）。"]
        z = w["zero_command"]
        L += [f"- 静止起步零命令 10 s：{z['verdict']}。"]
    s = rep.get("stop")
    if s:
        stops = [t["stop_s"] for t in s["trials"] if t["stop_s"] is not None]
        L += [f"- **零命令后的停住时间与 2 s 漂移**（acceptance.yaml walk.stop 的 13 种命令 × 3 seed，走 {''}3 s 后给零命令）："
              f"停住时间中位 {np.median(stops):.2f} s、最大 {s['max_stop_s']:.2f} s；停住后 2 s 内漂移最大 {s['max_drift_m'] * 100:.2f} cm；"
              f"超时 {sum(t['stop_s'] is None for t in s['trials'])}、摔倒 {sum(t['fell'] for t in s['trials'])}。"
              f"（XL330 门槛"
              f" ≤ 0.6 s 的只有 {sum(1 for t in stops if t <= 0.6 + 1e-9)}/{len(s['trials'])}，仅供参考。）", ""]
        rows = []
        for ci in sorted({t["ci"] for t in s["trials"]}):
            ts = [t for t in s["trials"] if t["ci"] == ci]
            rows.append([ts[0]["cmd"], " / ".join(f3(t["stop_s"], 2) for t in ts), " / ".join(f3((t["drift_m"] or 0) * 100, 2) for t in ts)])
        L += [md_table(["命令", "停住时间 s（3 seed）", "2 s 漂移 cm"], rows), ""]
    y = rep.get("symmetry")
    if y:
        L += [f"- **vx = 0.2 直走时的偏航角速度**（5 seed，各 8 s）：{np.mean(y['straight_yaw_rates']):+.3f} rad/s（{', '.join(f'{v:+.3f}' for v in y['straight_yaw_rates'])}；负 = 向右）。"]
        for t in y["turns"]:
            L += [f"- 命令 {t['cmd']} 与其镜像：实际 ωz {t['w_pos']:+.3f} / {t['w_neg']:+.3f} rad/s（比 {t['ratio']:.2f}）。"]
        lat = y["lateral"]
        L += [f"- 侧移 vy ±0.15：实际 {lat['v_pos']:+.3f} / {lat['v_neg']:+.3f} m/s。", ""]
    if w:
        rows = []
        for row in w["tracking"]:
            c, m = row["clipped_cmd"], row["mean"]
            rr = [ratio(m[i], c[i]) for i in range(3)]
            rows.append([row["cmd"], *[f"{m[i]:+.3f}" for i in range(3)], *[f3(x, 2) for x in rr], "摔" if row["fell"] else ""])
        L += ["### 命令跟踪（walk_test：保持 8 s 取后 5 s，3 seed；比例 = 实际 / 命令）", "",
              md_table(["命令 (vx, vy, wz)", "实际 vx", "实际 vy", "实际 wz", "vx 比", "vy 比", "wz 比", ""], rows), "",
              "原地转（vx = vy = 0）的训练范围是 |wz| ∈ [0.4, 1.0]，所以 ±0.375 落在训练分布外；左右原地转的实际转速见上表 ±0.375 / ±0.6 行和 symmetry 的 ±0.5 行。", ""]

    # ramps
    rp = rep.get("ramp")
    L += ["## 2. 坡道（ramp_test，`--angles 0 3 5`；A = 固定前进命令，B = 加航向 / 中线保持）", ""]
    if rp:
        groups: dict = {}
        for r in rp:
            key = (r["angle_deg"], r["direction"], "B 航向保持" if r["steer"] else "A 固定命令", r["cmd_vx"])
            groups.setdefault(key, []).append(r)
        rows = [[f"{a:g}°", d, v, f"{vx:.2f}", f"{sum(x['success'] for x in rs)}/{len(rs)}", sum(bool(x['fall']) for x in rs)]
                for (a, d, v, vx), rs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3]))]
        L += [md_table(["坡角", "方向", "变体", "vx 命令", "通过", "摔倒"], rows), "",
              "A 的失败主要是 1.1 节的右偏航漂移把机器人带出 0.4 m 宽的坡道（掉下护栏），不是爬坡能力；详见 `ramp_test/report.md`。", ""]
    else:
        L += ["（ramp_test 的结果缺失）", ""]

    # kick
    k = rep.get("kick")
    L += ["## 3. kick_left（kick_test，一次动作窗口 0.5 s = 25 步，球在 trunk 根节点 yaw 系下）", ""]
    if k:
        grid = k["grid"]
        ok = [g for g in grid if g["success"]]
        xs = sorted({g["offset"][0] for g in grid}); ys = sorted({g["offset"][1] for g in grid})
        L += [f"- 网格成功率 {len(ok)}/{len(grid)}（窗口中心 (0.09, +0.042)，偏移 {xs} × {ys}，每格 4 seed）；成功 = 球峰值速度 ≥ 0.3 m/s 且方向偏差 ≤ 30°。"]
        cen = [g for g in grid if g["offset"] == [0.0, 0.0]] + [v for v in k["verify"] if not v["after_walk"]]
        aw = k["after_walk"] + [v for v in k["verify"] if v["after_walk"]]
        L += [f"- 站立起步、窗口中心：{sum(g['success'] for g in cen)}/{len(cen)}，球峰值速度 {np.mean([g['ball_peak_speed'] for g in cen]):.2f} m/s，"
              f"方向偏差 {np.mean([g['dir_err_deg'] for g in cen]):+.1f} ± {np.std([g['dir_err_deg'] for g in cen]):.1f}°（负 = 偏右）。"]
        L += [f"- 走 3 s 后立即 KICK：{sum(g['success'] for g in aw)}/{len(aw)}，方向偏差 {np.mean([g['dir_err_deg'] for g in aw]):+.1f} ± {np.std([g['dir_err_deg'] for g in aw]):.1f}°。"]
        L += [f"- 全部成功的踢：方向偏差均值 {np.mean([g['dir_err_deg'] for g in ok]):+.1f}°；摔倒 {sum(g['fell'] for g in grid + aw)} 次。",
              "- 有效窗口（该格 ≥ 3/4 成功）：见 `kick_test/report.md` 的网格。", ""]
    h = rep.get("handoff")
    L += ["## 4. 走 → 停 → 踢 → 停 → 走（handoff_test，20 个循环一次跑完）", ""]
    if h:
        L += [f"- {h['cycles']} 个循环，摔倒 {h['falls']} 次，踢中 {h['kick_success']} 次（交接成功 = 不摔：{h['cycles'] - h['falls']}/{h['cycles']}）。", ""]

    # camera
    c = rep["camera"]
    L += ["## 5. 头部相机（光轴 = head_camera site +x，site 取供货商运行时 kinematics 版；俯角正 = 向下，横滚正 = 画面顺时针）", "",
          md_table(["状态", "离地高度 m", "高度 std mm", "俯角 °", "俯角 std °", "横滚 °", "横滚 std °"],
                   [[k2, f"{v['height_m']:.3f}", f"{v['height_std_mm']:.1f}", f"{v['pitch_down_deg']:+.1f}", f"{v['pitch_std_deg']:.2f}",
                     f"{v['roll_deg']:+.1f}", f"{v['roll_std_deg']:.2f}"] for k2, v in c.items() if k2 in ["stand"] + [x for x in c if x.startswith("walk_vx")]]), "",
          "### 头部命令取训练范围两端（站立，head_command 直接给）", "",
          md_table(["情况", "命令 [neck, head, yaw, roll] rad", "实测关节偏移", "俯角 °", "横滚 °", "机身最大倾斜 °", "摔"],
                   [[v["case"], v["head_cmd"], v["head_delta_measured"], f"{v['pitch_down_deg']:+.1f}", f"{v['roll_deg']:+.1f}",
                     f"{v['max_body_tilt_deg']:.1f}", "摔" if v["fell"] else ""] for v in c["head_command"]]), "",
          "### 头部接管 head_pitch_down_deg（STAND；换算成 head_command：neck −x/2、head +x/2）", "",
          md_table(["请求下压 °", "实际俯角 °", "离地高度 m", "机身最大倾斜 °", "摔"],
                   [[v["pitch_down_deg_requested"], f"{v['pitch_down_deg']:+.1f}", f"{v['height_m']:.3f}", f"{v['max_body_tilt_deg']:.1f}",
                     "摔" if v["fell"] else ""] for v in c["takeover"]]), "",
          f"### 边走边低头（vx {hc['camera']['walk_head_vx']}，head_command 同上换算）", "",
          md_table(["命令下压 °", "实际俯角 °", "俯角 std °", "机身最大倾斜 °", "摔"],
                   [[v["pitch_down_cmd_deg"], f"{v['pitch_down_deg']:+.1f}", f"{v['pitch_std_deg']:.2f}", f"{v['max_body_tilt_deg']:.1f}",
                     "摔" if v["fell"] else ""] for v in c["walk_head"]]), ""]

    f = rep.get("filter")
    if f:
        rows = []
        for mode in ("deploy", "training"):
            x = f[mode]
            trk = {tuple(cmd): m for cmd, m in x["tracking"]}
            rows.append([mode, f"{x['random_no_fall']}/{x['random_n']}", f3(x["stop_median_s"], 2), f3(x["stop_max_s"], 2), x["stop_timeouts"],
                         f"{x['straight_yaw_rate']:+.3f}", f3(trk.get((0.2, 0.0, 0.0), [None])[0]),
                         " / ".join(f"{a:+.2f}" for _, a, b in x["turn"][:1]) + " / " + " / ".join(f"{b:+.2f}" for _, a, b in x["turn"][:1])])
        L += ["## 6. 关节目标滤波对照（deploy = 供货商运行时实际在跑的；training = 训练时的无滤波映射）", "",
              md_table(["target_filter", f"随机命令不摔（{hc['filter']['random_seeds']} seed × 60 s）", "停住中位 s", "停住最大 s", "停不住",
                        "vx 0.2 偏航 rad/s", "vx 0.2 实际 vx", "原地转 ±0.5 实际 ωz"], rows), ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
