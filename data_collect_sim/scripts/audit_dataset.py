"""Audit an oracle dataset (labels vs the format contract, geometry, statistics) -> <out>/audit.md, audit.json, PNGs.

    uv run python scripts/audit_dataset.py --root outputs/datasets/vla_v1 [--out <root>/audit] [--mosaic 200] [--reseg 200]

Checks (A = must pass):
 A1 field types / ranges (skill_id 0..7, patch_index -1..255, offset in [0, 1), phase in the contract, train_mask == phase vla)
 A2 patch_index / patch_offset re-encoded from target_uv with duckrt.vla_io (exact)
 A3 point_world re-projected with the frame's T_world_cam and the episode's K_model == target_uv (< 0.5 px)
 A4 point_valid only for skills that need a point; no point for turn / stand labels
 A5 independent segmentation check (--reseg N frames): the scene is rebuilt from the generator seed, a world camera is put at
    the frame's T_world_cam with the episode's K, and the label pixel must show walkable ground (or the ball for ball points)
 A6 split seed ranges do not overlap
Statistics: episodes / frames per split, template, stage outcome; skill / phase / stream distribution, point_valid and train
ratios; 16 x 16 heat map of label points; target distance; camera perturbation, shake, latency, disturbance samples.
--mosaic N: N random train frames with the label point drawn (mosaic_*.png).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from duckrt import vla_io  # noqa: E402
from duckrt.config import resolve  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402

SPLITS = {"train": (0, 1_000_000), "layout_holdout": (1_000_000, 1_100_000), "appearance_holdout": (2_000_000, 2_100_000)}


def episodes(root: Path):
    for p in sorted(root.glob("*/meta.json")) + sorted(root.glob("failed/*/meta.json")):
        if (p.parent / "labels.parquet").exists():
            yield p.parent


def project(p, K, T):
    T = np.asarray(T, float).reshape(4, 4)
    pc = T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])
    if pc[2] <= 1e-9:
        return None
    q = np.asarray(K, float) @ pc
    return q[0] / q[2], q[1] / q[2]


def reseg_check(samples, out: Path, n: int) -> dict:
    """A5: rebuild scenes, world camera at T_world_cam with K (model image), render segmentation, look at the label pixel."""
    import mujoco

    from duckrt.config import load_camera_cfg, load_sim_cfg, set_robot
    from duckrt.scene.randomize import generate

    set_robot("hd1910")
    from duckrt.runtime import SimRuntime

    pp = Preprocess()
    by_ep = defaultdict(list)
    for s in samples[:n]:
        by_ep[s["_ep"]].append(s)
    res = {"n": 0, "ground": 0, "ball": 0, "other": 0, "examples_bad": []}
    for ep, rows in by_ep.items():
        meta = json.loads((Path(ep) / "meta.json").read_text())
        sc = generate(int(meta["scene_seed"]), meta["scene_extra"]["template"])
        rt = SimRuntime(load_sim_cfg(), layout=sc.layout, appearance=sc.appearance, camera_cfg=load_camera_cfg(), render_head=False)
        b = rt.backend
        m = b.model
        steps = pq.read_table(Path(ep) / "steps.parquet", columns=["step", "base_pos", "base_quat", "ball_pos"]).to_pylist()
        names = [m.geom(i).name for i in range(m.ngeom)]
        ground = {i for i, nm in enumerate(names) if nm == "floor" or nm.endswith(("_mat", "_zone", "_up", "_top", "_down"))}
        ballg = {i for i, nm in enumerate(names) if nm.endswith("_sphere")}
        W = 224
        r = mujoco.Renderer(m, W, W)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        for s in rows:
            st = steps[s["step"]]
            d = b.data
            d.qpos[b.free_qadr:b.free_qadr + 3] = st["base_pos"]
            d.qpos[b.free_qadr + 3:b.free_qadr + 7] = st["base_quat"]
            if st["ball_pos"] is not None and "mod_ball_free" in [m.joint(j).name for j in range(m.njnt)]:
                a = m.jnt_qposadr[m.joint("mod_ball_free").id]
                d.qpos[a:a + 3] = st["ball_pos"]
            mujoco.mj_forward(m, d)
            T = np.asarray(s["T_world_cam"], float).reshape(4, 4)
            K = np.asarray(s["K_model"], float)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            fwd = T[:3, 2]
            cam.lookat[:] = T[:3, 3] + fwd
            cam.distance = 1.0
            cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
            cam.elevation = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
            m.vis.global_.fovy = math.degrees(2 * math.atan(W / 2 / K[1, 1]))
            r.update_scene(d, camera=cam, scene_option=opt)
            r.enable_segmentation_rendering()
            seg = r.render()[..., 0].astype(int)
            r.disable_segmentation_rendering()
            # the free camera is centred: shift the label pixel by the principal point offset
            u = s["target_uv"][0] - K[0, 2] + (W - 1) / 2
            v = s["target_uv"][1] - K[1, 2] + (W - 1) / 2
            ui, vi = int(round(u)), int(round(v))
            if not (0 <= ui < W and 0 <= vi < W):
                continue
            win = seg[max(0, vi - 1):vi + 2, max(0, ui - 1):ui + 2].ravel()
            res["n"] += 1
            if any(g in ground for g in win):
                res["ground"] += 1
            elif any(g in ballg for g in win):
                res["ball"] += 1
            else:
                res["other"] += 1
                if len(res["examples_bad"]) < 10:
                    res["examples_bad"].append({"ep": Path(ep).name, "step": s["step"], "stream": s["stream"], "uv": s["target_uv"],
                                                "geoms": [names[g] if g >= 0 else None for g in set(win)]})
        r.close()
        b.close()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mosaic", type=int, default=200)
    ap.add_argument("--reseg", type=int, default=200)
    a = ap.parse_args()
    root = resolve(a.root)
    out = Path(a.out) if a.out else root / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pp = Preprocess()
    valid = pp.valid_model_mask()
    phases = set(vla_io.contract()["phases"])
    errs = Counter()
    bad = defaultdict(list)
    stats = defaultdict(Counter)
    heat = np.zeros((16, 16), int)
    dists, lat, shake, pert = [], [], [], defaultdict(list)
    seeds = defaultdict(set)
    n_frames = 0
    point_samples = []
    RESERVOIR, res_rng, n_pts = max(5000, 2 * (a.mosaic + a.reseg)), np.random.default_rng(1), 0
    ep_rows = []
    for ep in episodes(root):
        meta = json.loads((ep / "meta.json").read_text())
        o = meta.get("oracle", {})
        split = o.get("split") or meta["scene_extra"].get("split")
        tmpl = o.get("template") or meta["scene_extra"].get("template")
        seeds[split].add(int(meta["scene_seed"]))
        stats["episodes"][split] += 1
        stats["template"][f"{split}:{tmpl}"] += 1
        for s in o.get("stages", []):
            stats["stage_outcome"][f"{s['kind']}:{'ok' if s['ok'] else s['reason']}"] += 1
        lat.append(o.get("latency_s"))
        shake.append(o.get("shake_multiplier"))
        for k, v in (meta["camera"].get("perturbation") or {}).items():
            if not isinstance(v, list):
                pert[k].append(v)
        stats["disturbance"]["segments"] += len(o.get("disturbance_segments", []))
        K = pp.model_K_from_upright(np.asarray(meta["camera"]["K_upright_render"]), int(meta["camera"]["render_size"][0]))
        ep_rows.append({"ep": ep.name, "split": split, "template": tmpl, "ok": meta["success"]})
        for r in pq.read_table(ep / "labels.parquet").to_pylist():
            n_frames += 1
            stats["stream"][r["stream"]] += 1
            stats["phase"][r["phase"]] += 1
            ok_train = bool(r["train_mask"] and r["stage_ok"])
            if ok_train:
                stats["train_skill"][r["skill_name"]] += 1
                stats["train_point_valid"][bool(r["point_valid"])] += 1
                stats["train_stream"][r["stream"]] += 1
            stats["skill"][r["skill_name"]] += 1
            # A1
            if not (0 <= r["skill_id"] <= 7) or r["phase"] not in phases or r["train_mask"] != (r["phase"] == "vla"):
                errs["A1"] += 1
                bad["A1"].append((ep.name, r["step"], r["stream"]))
            # A4
            if r["point_valid"] != vla_io.point_valid(r["skill_id"], r["target_uv"] if r["point_valid"] else None, valid) and r["point_valid"]:
                errs["A4"] += 1
            if r["point_valid"] and not vla_io.needs_point(r["skill_id"]):
                errs["A4"] += 1
            if r["point_valid"]:
                u, v = r["target_uv"]
                idx, off = vla_io.encode_point(u, v)
                if idx != r["patch_index"] or abs(off[0] - r["patch_offset"][0]) > 1e-5 or abs(off[1] - r["patch_offset"][1]) > 1e-5:
                    errs["A2"] += 1
                    bad["A2"].append((ep.name, r["step"]))
                if not (0 <= r["patch_offset"][0] < 1 and 0 <= r["patch_offset"][1] < 1):
                    errs["A1"] += 1
                q = project(r["point_world"], K, r["T_world_cam"]) if r["point_world"][0] == r["point_world"][0] else None
                if q is None or math.hypot(q[0] - u, q[1] - v) > 0.5:
                    errs["A3"] += 1
                    if len(bad["A3"]) < 10:
                        bad["A3"].append((ep.name, r["step"], r["stream"], r["target_uv"], q))
                if ok_train:
                    heat[r["patch_index"] // 16, r["patch_index"] % 16] += 1
                    cam = np.asarray(r["T_world_cam"]).reshape(4, 4)[:2, 3]
                    dists.append(float(np.linalg.norm(np.asarray(r["point_world"][:2]) - cam)))
                    # uniform reservoir sample (bounded memory: a 3.6 M-frame dataset kept every row before)
                    n_pts += 1
                    if len(point_samples) < RESERVOIR:
                        point_samples.append({**r, "_ep": str(ep), "K_model": K.tolist()})
                    elif (j := int(res_rng.integers(0, n_pts))) < RESERVOIR:
                        point_samples[j] = {**r, "_ep": str(ep), "K_model": K.tolist()}
            elif r["patch_index"] != -1:
                errs["A2"] += 1
    # A6
    overlap = {f"{x}/{y}": len(seeds[x] & seeds[y]) for x in seeds for y in seeds if x < y}
    in_range = {s: all(SPLITS[s][0] <= v < SPLITS[s][1] for v in seeds[s]) for s in seeds if s in SPLITS}
    a6 = all(v == 0 for v in overlap.values()) and all(in_range.values())
    # mosaic
    rng = np.random.default_rng(0)
    pick = [point_samples[i] for i in rng.choice(len(point_samples), min(a.mosaic, len(point_samples)), replace=False)] if point_samples else []
    tiles = []
    for s in pick:
        img_p = Path(s["_ep"]) / ("frames" if s["stream"] == "fixed" else "decision_frames") / s["image_file"]
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        mi = pp.upright_to_model(im)
        u, v = s["target_uv"]
        cv2.circle(mi, (int(round(u)), int(round(v))), 4, (0, 0, 255), 1)
        cv2.putText(mi, s["skill_name"][:10], (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        tiles.append(mi)
    for k in range(0, len(tiles), 100):
        chunk = tiles[k:k + 100]
        while len(chunk) % 10:
            chunk.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"mosaic_{k // 100}.png"), np.vstack([np.hstack(chunk[i:i + 10]) for i in range(0, len(chunk), 10)]))
    # heat map
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(heat, cmap="viridis")
    ax[0].set_title("label points per patch (train frames)")
    ax[1].hist(dists, bins=40)
    ax[1].set_title("label point distance from camera [m]")
    fig.tight_layout()
    fig.savefig(out / "heat_and_distance.png", dpi=100)
    plt.close(fig)
    a5 = reseg_check(point_samples[::max(1, len(point_samples) // max(a.reseg, 1))][: a.reseg], out, a.reseg) if a.reseg and point_samples else {}
    res = {"n_episodes": len(ep_rows), "n_frames": n_frames, "errors": dict(errs), "examples": {k: v[:10] for k, v in bad.items()},
           "A5_reseg": a5, "A6_split_overlap": overlap, "A6_seed_ranges_ok": in_range,
           "stats": {k: dict(v) for k, v in stats.items()}, "distance_m": {"p5": float(np.percentile(dists, 5)) if dists else None,
                                                                         "p50": float(np.median(dists)) if dists else None,
                                                                         "p95": float(np.percentile(dists, 95)) if dists else None},
           "latency_s": {"min": min(x for x in lat if x is not None), "max": max(x for x in lat if x is not None)} if any(lat) else {},
           "shake": {"min": min(x for x in shake if x is not None), "max": max(x for x in shake if x is not None)} if any(shake) else {},
           "camera_perturbation": {k: [float(np.min(v)), float(np.max(v))] for k, v in pert.items()}, "contract": vla_io.contract_info()}
    passed = {"A1": errs["A1"] == 0, "A2": errs["A2"] == 0, "A3": errs["A3"] == 0, "A4": errs["A4"] == 0,
              "A5": (a5.get("other", 1) <= 0.02 * max(a5.get("n", 1), 1)) if a5 else None, "A6": a6}
    res["passed"] = passed
    (out / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"# Dataset audit: `{root}`", "", f"- {len(ep_rows)} episodes, {n_frames} labelled frames; contract v{vla_io.contract_info()['version']}", "",
         "| check | result |", "|---|---|"]
    for k, v in passed.items():
        L.append(f"| {k} | {'✔' if v else ('-' if v is None else '✘')} {errs.get(k, '') if k in errs else ''} |")
    if a5:
        L += ["", f"A5 re-rendered segmentation at the label pixel: {a5['n']} frames, walkable ground {a5['ground']}, ball {a5['ball']}, other {a5['other']}"]
    L += ["", "## Statistics", ""] + [f"- {k}: {dict(v)}" for k, v in stats.items()]
    L += [f"- label point distance from the camera: {res['distance_m']}", f"- latency {res['latency_s']}, shake {res['shake']}",
          f"- camera perturbation ranges: {res['camera_perturbation']}", f"- split seed overlap: {overlap}; seed ranges ok: {in_range}",
          "", "Files: mosaic_*.png (label points drawn on train frames), heat_and_distance.png, audit.json"]
    (out / "audit.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
