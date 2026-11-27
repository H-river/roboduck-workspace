"""Head-camera checks for the real-camera model (step 2.5; run by scripts/camera_check.py when the
robot's head camera has `intrinsics_from`, i.e. --robot hd1910). Parameters: configs/tests.yaml
camera_check_real.

1. full-chain projection: ground markers -> render upright (at verify_scale x the render size)
   -> duckrt.preprocess.upright_to_model() of each marker's mask -> intensity centroid in the
   224 x 224 model image -> pixel_to_ground(K_model, T_world_cam) -> error vs the truth.
2. visibility: 40 x 40 cm flag mats at 0.5 / 1 / 2 / 3 m fully inside the model image (4 corners
   inside, pixels present), standing and walking; the ball in the kick window; repeated with the
   head command at its trained extremes and with head takeovers.
3. self in frame: share of model-image pixels showing the robot itself, per body, and where.
4. gait jitter: camera pitch / roll while walking: std, peak-to-peak, dominant frequency.
"""

from __future__ import annotations

import copy
import math

import imageio.v2 as imageio
import mujoco
import numpy as np

from duckrt.camera import HEAD_CAM, ground_to_pixel, pixel_to_ground
from duckrt.evaluation import cam_angles, fallen, hold, tilt_deg
from duckrt.messages import Mode
from duckrt.runtime import SimRuntime
from duckrt.testing import md_table


def _markers(points, scale_px: tuple[int, int] | None = None):
    def fn(spec: mujoco.MjSpec) -> None:
        spec.visual.quality.offsamples = 0
        if scale_px:
            spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, scale_px[0])
            spec.visual.global_.offheight = max(spec.visual.global_.offheight, scale_px[1])
        for name, pos, size, kind in points:
            g = spec.worldbody.add_geom()
            g.name = name
            if kind == "mat":
                g.type, g.size = mujoco.mjtGeom.mjGEOM_BOX, [size / 2, size / 2, 0.0005]
                g.rgba = [0.85, 0.1, 0.1, 1]
            elif kind == "ball":
                g.type, g.size = mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0]
                g.rgba = [1.0, 0.55, 0.0, 1]
            else:
                g.type, g.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [size, 0.0002, 0]
                g.rgba = [0.1, 0.8, 0.1, 1]
            g.pos = list(pos)
            g.contype = g.conaffinity = 0
    return fn


def _rt(sim_cfg, cam_cfg, extra, seed=0) -> SimRuntime:
    return SimRuntime(sim_cfg, camera_cfg=cam_cfg, render_head=False, extra_spec_fn=extra, seed=seed)


def _seg_model(rt: SimRuntime, scale: int) -> tuple[np.ndarray, int, int]:
    """Segmentation of the upright image at scale x the render size."""
    c = rt.camera
    W, H = c.width * scale, c.height * scale
    return rt.backend.render(HEAD_CAM, W, H, segmentation=True), W, H


def _model_mask(pp, seg: np.ndarray, gids) -> np.ndarray:
    m = np.isin(seg, list(gids)).astype(np.float32)
    return pp.upright_to_model(m)


def _centroid(w: np.ndarray):
    s = w.sum()
    if s < 1e-6:
        return None
    v, u = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    return float((u * w).sum() / s), float((v * w).sum() / s), float(s)


def robot_geoms(m) -> dict[int, str]:
    """geom id -> body name for every geom of the robot subtree."""
    trunk = m.body("trunk_base").id
    out = {}
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        bb = b
        while bb not in (0, trunk):
            bb = m.body_parentid[bb]
        if bb == trunk:
            out[g] = m.body(b).name
    return out


# -- 1 ------------------------------------------------------------------------------------------
def projection(sim_cfg, cam_cfg, tc) -> dict:
    p = tc["projection"]
    pts = [(f"mk_{x:g}_{y:g}", (x, y, 0.0002), p["marker_radius_m"], "disc") for x in p["xs"] for y in p["ys"]]
    sc = int(p["verify_scale"])
    W0, H0 = cam_cfg["head_camera"]["render_size"]
    rt = _rt(sim_cfg, cam_cfg, _markers(pts, (W0 * sc, H0 * sc)))
    pp, c, b = rt.camera.pp, rt.camera, rt.backend
    out = []
    for label, setup in tc["projection"]["poses"].items():
        rt.reset(seed=0)
        hold(rt, tc["settle_s"], Mode.STAND)
        if setup.get("walk_cmd"):
            hold(rt, setup["walk_s"], Mode.WALK_FLAT, setup["walk_cmd"])
        if setup.get("head_pitch_down_deg") is not None:
            evaluation_kw = {"head_pitch_down_deg": setup["head_pitch_down_deg"]}
            from duckrt.evaluation import _run_kw
            _run_kw(rt, 2.0, Mode.STAND, (0, 0, 0), None, evaluation_kw)
        seg, W, H = _seg_model(rt, sc)
        ext = c.extrinsics()
        Km = c.K_model
        rows = []
        for name, pos, _, _ in pts:
            gid = b.model.geom(name).id
            w = _model_mask(pp, seg, [gid])
            cen = _centroid(w)
            truth = np.array(pos[:2])
            if cen is None or cen[2] < p["min_model_px"]:
                continue
            u, v, area = cen
            if not (2 <= u <= pp.model_size - 3 and 2 <= v <= pp.model_size - 3):
                continue  # touching the image edge: centroid is biased
            g = pixel_to_ground(u, v, Km, ext.T_world_cam, ground_z=0.0)
            if g is None:
                continue
            pr = ground_to_pixel([pos[0], pos[1], 0.0], Km, ext.T_world_cam)
            dist = float(np.linalg.norm(truth - ext.T_world_cam[:2, 3]))
            rows.append({"marker": name, "truth": truth.tolist(), "dist_from_camera_m": dist,
                         "ground_err_m": float(np.linalg.norm(g[:2] - truth)),
                         "pixel_err_px": None if pr is None else float(math.hypot(pr[0] - u, pr[1] - v)),
                         "model_px": [u, v], "area_px": area})
        near = [r for r in rows if r["dist_from_camera_m"] <= p["near_m"]]
        out.append({"label": label, "n": len(rows), "of": len(pts),
                    "max_err_near_m": max((r["ground_err_m"] for r in near), default=None), "n_near": len(near),
                    "rows": rows, "pitch_down_deg": cam_angles(ext.T_world_cam)[0]})
    ok = all(v["max_err_near_m"] is not None and v["max_err_near_m"] < p["tolerance_m"] for v in out)
    return {"poses": out, "pass": bool(ok), "tolerance_m": p["tolerance_m"], "near_m": p["near_m"]}


# -- 2 + 3 --------------------------------------------------------------------------------------
def _scene_points(tc, kick_spawn):
    v = tc["visibility"]
    pts = [(f"mat_{d:g}", (d, 0.0, 0.0005), v["flag_mat_m"], "mat") for d in v["flag_distances_m"]]
    pts += [("ball_kick", (kick_spawn[0], kick_spawn[1], v["ball_radius_m"]), v["ball_radius_m"], "ball")]
    return pts


def _case_setups(tc, walk_card):
    v = tc["visibility"]
    cases = [("stand", {}), ("walk_vx0.2", {"walk_cmd": [0.2, 0.0, 0.0], "walk_s": 3.0})]
    for label, frac in v["head_command_cases"].items():
        cases.append((f"head_{label}", {"head_frac": frac}))
    for deg in v["takeover_deg"]:
        cases.append((f"takeover_{deg:g}deg", {"head_pitch_down_deg": deg}))
    return cases


def visibility_and_self(sim_cfg, cam_cfg, tc, kick_spawn, out_dir) -> dict:
    v = tc["visibility"]
    pts = _scene_points(tc, kick_spawn)
    sc = int(v["scale"])
    W0, H0 = cam_cfg["head_camera"]["render_size"]
    rt = _rt(sim_cfg, cam_cfg, _markers(pts, (W0 * sc, H0 * sc)))
    pp, c, b = rt.camera.pp, rt.camera, rt.backend
    m = b.model
    rgeoms = robot_geoms(m)
    card = rt.policies["walk_flat"].card
    rng = card.task.get("head_command_range")
    res = []
    for label, s in _case_setups(tc, card.name):
        rt.reset(seed=0)
        hold(rt, tc["settle_s"], Mode.STAND)
        kw = {}
        if s.get("head_frac") is not None:
            kw["head_cmd"] = [float(f) * (rng[i][1] if f >= 0 else -rng[i][0]) for i, f in enumerate(s["head_frac"])]
        if s.get("head_pitch_down_deg") is not None:
            kw["head_pitch_down_deg"] = s["head_pitch_down_deg"]
        mode, cmd = (Mode.WALK_FLAT, s["walk_cmd"]) if s.get("walk_cmd") else (Mode.STAND, (0, 0, 0))
        from duckrt.evaluation import _run_kw
        _run_kw(rt, s.get("walk_s", 2.0), mode, cmd, None, kw) if kw else hold(rt, s.get("walk_s", 2.0), mode, cmd)
        # the kick-window ball is placed relative to the robot now
        root, yaw = b.base_pos(), b.base_yaw()
        cy, sy = math.cos(yaw), math.sin(yaw)
        gball = m.geom("ball_kick").id
        m.geom_pos[gball] = [root[0] + cy * kick_spawn[0] - sy * kick_spawn[1], root[1] + sy * kick_spawn[0] + cy * kick_spawn[1],
                             v["ball_radius_m"]]
        # mats straight ahead of the robot
        for d in v["flag_distances_m"]:
            gm = m.geom(f"mat_{d:g}").id
            m.geom_pos[gm] = [root[0] + cy * d, root[1] + sy * d, 0.0005]
            m.geom_quat[gm] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        seg, W, H = _seg_model(rt, sc)
        ext = c.extrinsics()
        Km = c.K_model
        flags = {}
        for d in v["flag_distances_m"]:
            gid = m.geom(f"mat_{d:g}").id
            area = float(_model_mask(pp, seg, [gid]).sum())
            half = v["flag_mat_m"] / 2
            corners = [np.array([root[0] + cy * (d + ex) - sy * ey, root[1] + sy * (d + ex) + cy * ey, 0.0])
                       for ex in (-half, half) for ey in (-half, half)]
            inside = sum(ground_to_pixel(p, Km, ext.T_world_cam, pp.model_size, pp.model_size) is not None for p in corners)
            flags[f"{d:g}"] = {"fully_visible": bool(inside == 4 and area > 0), "corners_in_image": inside,
                               "model_px": round(area, 1)}
        ball_w = _model_mask(pp, seg, [gball])
        bc = _centroid(ball_w)
        selfw = _model_mask(pp, seg, list(rgeoms))
        per_body: dict[str, float] = {}
        for gid, body in rgeoms.items():
            a = float(_model_mask(pp, seg, [gid]).sum()) if (seg == gid).any() else 0.0
            if a > 0:
                per_body[body] = per_body.get(body, 0.0) + a
        rows_any = np.nonzero(selfw.sum(1) > 0.5)[0]
        cols_any = np.nonzero(selfw.sum(0) > 0.5)[0]
        rec = {"case": label, "head_kw": kw, "pitch_down_deg": cam_angles(ext.T_world_cam)[0],
               "cam_height_m": float(ext.T_world_cam[2, 3]), "body_tilt_deg": tilt_deg(rt), "fell": bool(fallen(rt)),
               "flags": flags, "ball_kick_px": round(float(ball_w.sum()), 1),
               "ball_kick_centroid": None if bc is None else [round(bc[0], 1), round(bc[1], 1)],
               "self_fraction": float(selfw.sum() / pp.model_size**2),
               "self_rows": [int(rows_any.min()), int(rows_any.max())] if len(rows_any) else None,
               "self_cols": [int(cols_any.min()), int(cols_any.max())] if len(cols_any) else None,
               "self_by_body_px": {k2: round(v2, 1) for k2, v2 in sorted(per_body.items(), key=lambda kv: -kv[1])}}
        res.append(rec)
        if label in v["save_images"]:
            rgb = b.render(HEAD_CAM, c.width, c.height)
            imageio.imwrite(out_dir / f"upright_{label}.png", rgb)
            imageio.imwrite(out_dir / f"model_{label}.png", pp.upright_to_model(rgb))
    return {"cases": res}


# -- 4 ------------------------------------------------------------------------------------------
def jitter(sim_cfg, cam_cfg, tc) -> dict:
    j = tc["jitter"]
    rt = _rt(sim_cfg, cam_cfg, None)
    out = {}
    fs = 1.0 / rt.policies["walk_flat"].period
    for sp in j["speeds"]:
        rt.reset(seed=0)
        hold(rt, j["warmup_s"], Mode.WALK_FLAT, (sp, 0, 0))
        a = []
        hold(rt, j["duration_s"], Mode.WALK_FLAT, (sp, 0, 0),
             per_tick=lambda r: a.append((*cam_angles(r.camera.extrinsics().T_world_cam), r.camera.extrinsics().T_world_cam[2, 3])))
        a = np.array(a)
        rec = {}
        for k, name in ((0, "pitch"), (1, "roll")):
            x = a[:, k] - a[:, k].mean()
            spec = np.abs(np.fft.rfft(x))
            f = np.fft.rfftfreq(len(x), 1 / fs)
            sel = f > 0.3
            rec[name] = {"mean_deg": float(a[:, k].mean()), "std_deg": float(x.std()), "p2p_deg": float(np.ptp(x)),
                         "main_hz": float(f[sel][np.argmax(spec[sel])])}
        rec["height"] = {"mean_m": float(a[:, 2].mean()), "std_mm": float(a[:, 2].std() * 1000), "p2p_mm": float(np.ptp(a[:, 2]) * 1000)}
        out[f"{sp:g}"] = rec
    return out


def run(sim_cfg, cam_cfg, tc, kick_spawn, out_dir) -> dict:
    from duckrt.preprocess import Preprocess
    from duckrt.config import load_yaml

    pp = Preprocess(load_yaml(cam_cfg["head_camera"]["intrinsics_from"]))
    mask = pp.valid_model_mask()
    imageio.imwrite(out_dir / "valid_mask_model.png", (mask * 255).astype(np.uint8))
    rep = {"preprocess": pp.summary()}
    print("[1 projection]")
    rep["projection"] = projection(sim_cfg, cam_cfg, tc)
    print("[2-3 visibility / self]")
    rep["visibility"] = visibility_and_self(sim_cfg, cam_cfg, tc, kick_spawn, out_dir)
    print("[4 jitter]")
    rep["jitter"] = jitter(sim_cfg, cam_cfg, tc)
    return rep


def write_report(rep: dict, cam_cfg: dict) -> str:
    pp = rep["preprocess"]
    hc = cam_cfg["head_camera"]
    K = pp["K_model"]
    L = ["# camera_check（真机相机模型，`--robot hd1910`）", "",
         f"相机：`{hc['intrinsics_from']}`；仿真渲染 upright {hc['render_size'][0]}×{hc['render_size'][1]}（针孔，无畸变），"
         f"经 `duckrt/preprocess.py` 截取 r0 = {pp['crop_r0']}、缩放到 224 得到 model 图像。"
         f"model K：fx {K[0][0]:.2f}、fy {K[1][1]:.2f}、cx {K[0][2]:.2f}、cy {K[1][2]:.2f}。"
         f"畸变可逆极限：未畸变半径 {pp['radius_limit_undist_dist'][0]}、畸变半径 {pp['radius_limit_undist_dist'][1]}；"
         f"model 有效区域覆盖率 **{pp['valid_coverage']:.1%}**（`valid_mask_model.png`）。", ""]
    p = rep["projection"]
    L += [f"## 1. 全链路投影（地面标记 → upright 渲染 → model 图像 → 检测 → `pixel_to_ground`）：{'PASS' if p['pass'] else 'FAIL'}"
          f"（{p['near_m']} m 内误差 < {p['tolerance_m'] * 100:.0f} cm）", ""]
    rows = []
    for v in p["poses"]:
        bins = {}
        for r in v["rows"]:
            k = min((b for b in (0.5, 1.0, 1.5, 2.0, 3.0) if r["dist_from_camera_m"] <= b), default=99)
            bins.setdefault(k, []).append(r["ground_err_m"])
        rows.append([v["label"], f"{v['pitch_down_deg']:+.1f}", f"{v['n']}/{v['of']}", f3m(v["max_err_near_m"]),
                     *[f3m(max(bins[k])) if k in bins else "—" for k in (0.5, 1.0, 1.5, 2.0, 3.0)]])
    L += [md_table(["姿态", "俯角 °", "检测到 / 标记", f"≤ {p['near_m']} m 最大误差", "≤ 0.5 m", "0.5–1 m", "1–1.5 m", "1.5–2 m", "2–3 m"], rows),
          "", "（误差单位 cm；距离按相机到标记的水平距离分段；碰到图像边缘的标记不计。）", ""]
    vv = rep["visibility"]["cases"]
    L += ["## 2. 可见性（model 图像 224×224）", "",
          md_table(["情况", "俯角 °", "相机高 m", *[f"旗垫 {d} m" for d in vv[0]["flags"]], "kick 窗口的球（px）", "机身倾斜 °", "摔"],
                   [[c["case"], f"{c['pitch_down_deg']:+.1f}", f"{c['cam_height_m']:.3f}",
                     *[("完整" if f["fully_visible"] else f"{f['corners_in_image']}/4 角") for f in c["flags"].values()],
                     f"{c['ball_kick_px']:.0f}" + (f" @ {c['ball_kick_centroid']}" if c["ball_kick_centroid"] else ""),
                     f"{c['body_tilt_deg']:.1f}", "摔" if c["fell"] else ""] for c in vv]), ""]
    L += ["## 3. 自身入画（model 图像里机器人自己的像素）", "",
          md_table(["情况", "占比", "所在行", "所在列", "按刚体（px）"],
                   [[c["case"], f"{c['self_fraction']:.1%}", c["self_rows"], c["self_cols"],
                     ", ".join(f"{k}: {v:.0f}" for k, v in list(c["self_by_body_px"].items())[:4])] for c in vv]), ""]
    L += ["## 4. 步态抖动（相机相对重力，50 Hz）", "",
          md_table(["vx", "俯仰均值 °", "俯仰 std / 峰峰 °", "俯仰主频 Hz", "横滚 std / 峰峰 °", "横滚主频 Hz", "高度 std / 峰峰 mm"],
                   [[k, f"{v['pitch']['mean_deg']:+.1f}", f"{v['pitch']['std_deg']:.2f} / {v['pitch']['p2p_deg']:.1f}", f"{v['pitch']['main_hz']:.2f}",
                     f"{v['roll']['std_deg']:.2f} / {v['roll']['p2p_deg']:.1f}", f"{v['roll']['main_hz']:.2f}",
                     f"{v['height']['std_mm']:.1f} / {v['height']['p2p_mm']:.1f}"] for k, v in rep["jitter"].items()]), ""]
    return "\n".join(L) + "\n"


def f3m(x):
    return "—" if x is None else f"{x * 100:.2f}"
