"""Recorder / dataset self-test (step 4.4).

    uv run python scripts/check_dataset.py         # -> <root>/check_report.{md,json}; exit 1 if a check fails

1. record 3 episodes with scripts/record_demo.py's driver (flag segmentation stored per frame);
2. reload with duckrt.dataset: all ROW_SCHEMA columns present, t strictly increasing, every frame
   within one image period of its row, command seq consecutive (+1 per row), meta complete;
3. end-to-end geometry: for every frame where the flag mat is fully visible, project the mat's
   4 corners (meta modules = privileged) with the row's stored T_world_cam and the model K from
   the reader -> area centroid of the projected quadrilateral, vs the mat's centroid in a
   segmentation render taken with that frame (recorder debug); error < geometry_tolerance_px;
4. disk use per episode, recording overhead on the sim speed;
5. (--shake) the same seed recorded twice gives identical poses / measurable attitude / shake;
6. decision stream (decisions.parquet, frame_select): one decision per 1 / decision_hz after the first
   window, selected frame inside the window and no shakier than the latest one, the latest one at most
   one camera period old, every referenced frame file present.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from duckrt.camera import ground_to_pixel  # noqa: E402
from duckrt.config import CONFIG_DIR, load_camera_cfg, load_sim_cfg, load_yaml, resolve, set_robot  # noqa: E402
from duckrt.dataset import Dataset  # noqa: E402
from duckrt.recorder import ROW_SCHEMA  # noqa: E402
from duckrt.testing import md_table  # noqa: E402

META_KEYS = ["schema_version", "episode_id", "source", "success", "duration_s", "repo", "robot", "policies", "layout",
             "scene_seed", "randomization", "modules", "camera", "labels_planned", "sensing", "frame_select", "decisions"]


def poly_centroid(P: np.ndarray) -> np.ndarray:
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    return np.array([((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)])


def mat_corners(mod: dict) -> list[np.ndarray]:
    sx, sy = mod["params"]["mat_size_m"]
    c, s = math.cos(mod["yaw"]), math.sin(mod["yaw"])
    p = np.asarray(mod["pos"], float)
    out = []
    for ex, ey in ((-1, -1), (1, -1), (1, 1), (-1, 1)):     # counter-clockwise
        lx, ly = ex * sx / 2, ey * sy / 2
        out.append(np.array([p[0] + c * lx - s * ly, p[1] + s * lx + c * ly, 0.001]))
    return out


def check_episode(ep, img_period: float, tol: float) -> dict:
    r = {"episode_id": ep.meta["episode_id"], "rows": len(ep), "frames": len(ep.image_rows())}
    missing_cols = [f.name for f in ROW_SCHEMA if f.name not in ep.columns]
    r["columns_ok"] = not missing_cols
    r["missing_columns"] = missing_cols
    t = ep.column("t")
    r["t_monotonic"] = bool(np.all(np.diff(t) > 0))
    it = ep.column("image_t")
    rows = ep.image_rows()
    dt_img = np.abs(it[rows] - t[rows]) if rows else np.array([])
    r["max_image_row_dt_s"] = float(dt_img.max()) if len(dt_img) else None
    r["image_dt_ok"] = bool(len(dt_img) and dt_img.max() <= img_period + 1e-9)
    gaps = np.diff(rows) * float(ep.meta["row_hz"]) ** -1 if len(rows) > 1 else np.array([])
    r["max_frame_gap_s"] = float(gaps.max()) if len(gaps) else None
    seq = ep.column("cmd_seq")
    r["seq_consecutive"] = bool(np.all(np.diff(seq) == 1))
    r["meta_ok"] = all(k in ep.meta for k in META_KEYS)
    # geometry
    dbg_p = ep.path / "debug_segmentation.json"
    dbg = {d["step"]: d for d in json.loads(dbg_p.read_text())} if dbg_p.exists() else {}
    flags = [m for m in ep.meta["modules"] if m["type"] == "flag"]
    K = ep.K_model()
    n = ep.pp.model_size
    errs = []
    for i in rows:
        d = dbg.get(i)
        if not d:
            continue
        T = ep.T_world_cam(i)
        for fm in flags:
            seg = d.get(fm["id"])
            if seg is None or seg["touches_edge"]:
                continue
            px = [ground_to_pixel(c, K, T, n, n) for c in mat_corners(fm)]
            if any(p is None for p in px):
                continue    # not fully visible
            cen = poly_centroid(np.array(px))
            errs.append(float(np.hypot(cen[0] - seg["u"], cen[1] - seg["v"])))
    r["geometry_n"] = len(errs)
    r["geometry_max_px"] = max(errs) if errs else None
    r["geometry_mean_px"] = float(np.mean(errs)) if errs else None
    r["geometry_ok"] = bool(errs) and max(errs) < tol
    r.update(check_decisions(ep))
    r["disk_mb"] = sum(f.stat().st_size for f in ep.path.rglob("*") if f.is_file()) / 1e6
    r["frames_mb"] = sum(f.stat().st_size for f in (ep.path / "frames").iterdir()) / 1e6
    return r


def check_decisions(ep) -> dict:
    fs = ep.meta["frame_select"]
    n = ep.decisions.num_rows
    dur = float(ep.column("t")[-1] - ep.column("t")[0])
    n_exp = int(np.floor((dur - fs["window_s"]) * fs["decision_hz"] + 1e-9)) + 1
    st, nst = ep.decision_column("staleness_s"), ep.decision_column("nosel_staleness_s")
    m, nm = ep.decision_column("metric"), ep.decision_column("nosel_metric")
    files = [f for f in list(ep.decision_column("image_file")) + list(ep.decision_column("nosel_image_file")) if f]
    ok = (abs(n - n_exp) <= 1 and bool(np.all((st >= -1e-9) & (st < fs["window_s"] + 1e-9)))
          and bool(np.all(nst < 1.0 / fs["camera_fps"] + 0.006)) and bool(np.all(m <= nm + 1e-6))
          and all((ep.path / "decision_frames" / f).exists() for f in files))
    return {"decisions": n, "decisions_expected": n_exp, "staleness_mean_s": float(st.mean()) if n else None,
            "staleness_max_s": float(st.max()) if n else None, "decisions_ok": bool(ok)}


def overhead(seconds: float) -> dict:
    """Wall time of the same scripted drive: no camera / camera at image_hz / camera + recorder."""
    from duckrt.messages import Mode
    from duckrt.recorder import Recorder
    from duckrt.runtime import SimRuntime
    from duckrt.scene.builder import load_layout

    rc = load_yaml(CONFIG_DIR / "recorder.yaml")
    lay = load_layout(rc["record_demo"]["layout"])
    out = {}
    for label in ("no_camera", "camera_5hz", "recorder"):
        rt = SimRuntime(load_sim_cfg(), layout=lay, camera_cfg=load_camera_cfg(), render_head=label != "no_camera", seed=0)
        rt.camera.fps = float(rc["image_hz"])
        rec = None
        if label == "recorder":
            root = resolve("outputs/datasets/_overhead")
            shutil.rmtree(root, ignore_errors=True)
            rec = Recorder(rt, root=root, cfg=rc)
            rec.start("script", episode_id="overhead")
        w0 = time.perf_counter()
        rt.run(seconds, command_fn=lambda _t: (Mode.WALK_FLAT, (0.2, 0.0, 0.0)))
        wall = time.perf_counter() - w0
        if rec is not None:
            rec.stop(True)
            shutil.rmtree(resolve("outputs/datasets/_overhead"), ignore_errors=True)
        out[label] = {"sim_s": seconds, "wall_s": wall, "realtime_factor": seconds / wall}
        rt.backend.close()
    return out


def same_seed_twice(record_demo, root: Path, shake) -> dict:
    """Record the same seed twice (with the given shake): every row's camera pose, measurable
    attitude and dynamic offset must be identical."""
    out = {}
    for tag in ("a", "b"):
        r = root.parent / f"{root.name}_det_{tag}"
        shutil.rmtree(r, ignore_errors=True)
        record_demo.record_episodes(r, seeds=[0], shake=shake)
        ep = Dataset(r).episode(Dataset(r).episode_ids()[0])
        out[tag] = {k: ep.column(k) for k in ("T_world_cam", "cam_att_meas", "cam_dyn_offset", "t")}
        shutil.rmtree(r, ignore_errors=True)
    return {k: bool(out["a"][k].shape == out["b"][k].shape and np.array_equal(out["a"][k], out["b"][k])) for k in out["a"]}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shake", type=float, default=None, help="record with dynamic camera shake at this multiplier")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    set_robot("hd1910")
    import record_demo

    rc = load_yaml(CONFIG_DIR / "recorder.yaml")
    cc = rc["check_dataset"]
    root = resolve(args.root or (cc["root"] if args.shake is None else f"{cc['root']}_shake{args.shake:g}"))
    shutil.rmtree(root, ignore_errors=True)
    print("[1] record" + (f" (dynamic shake x{args.shake:g})" if args.shake is not None else ""))
    record_demo.record_episodes(root, rc["record_demo"]["episodes"], debug_seg=True, shake=args.shake)
    print("[2-3] reload / checks")
    ds = Dataset(root)
    res = [check_episode(ds.episode(e), 1.0 / rc["image_hz"], cc["geometry_tolerance_px"]) for e in ds.episode_ids()]
    print("[4] overhead")
    ov = overhead(cc["speed_seconds"])
    det = None
    if args.shake is not None:
        print("[5] same seed twice")
        det = same_seed_twice(record_demo, root, args.shake)
    checks = {
        "1_recorded": len(res) == rc["record_demo"]["episodes"],
        "2_columns_time_seq_meta": all(r["columns_ok"] and r["t_monotonic"] and r["image_dt_ok"] and r["seq_consecutive"] and r["meta_ok"] for r in res),
        "3_geometry": all(r["geometry_ok"] for r in res),
        "4_measured": True,
    }
    if det is not None:
        checks["5_same_seed_identical"] = all(det.values())
    checks["6_decision_stream"] = all(r["decisions_ok"] for r in res)
    rep = {"episodes": res, "overhead": ov, "checks": checks, "same_seed": det, "shake": args.shake, "pass": all(checks.values())}
    (root / "check_report.json").write_text(json.dumps(rep, indent=1, default=float))
    L = [f"# check_dataset：{'PASS' if rep['pass'] else 'FAIL'}" + (f"（动态抖动 ×{args.shake:g}）" if args.shake is not None else ""), "",
         md_table(["检查", "结果"], [[k, "✔" if v else "✘"] for k, v in checks.items()]), "",
         md_table(["episode", "行", "帧", "列齐全", "t 单调", "帧-行最大时差 s", "seq 连续", "meta", "几何（帧数 / 最大 / 平均 px）",
                   "决策帧（数 / 陈旧均值 / 最大 ms）", "磁盘 MB（其中帧）"],
                  [[r["episode_id"], r["rows"], r["frames"], r["columns_ok"], r["t_monotonic"], r["max_image_row_dt_s"],
                    r["seq_consecutive"], r["meta_ok"],
                    f"{r['geometry_n']} / {r['geometry_max_px']:.2f} / {r['geometry_mean_px']:.2f}" if r["geometry_n"] else "—",
                    f"{r['decisions']} / {1000 * r['staleness_mean_s']:.0f} / {1000 * r['staleness_max_s']:.0f}" if r["decisions"] else "—",
                    f"{r['disk_mb']:.2f} ({r['frames_mb']:.2f})"] for r in res]), "",
         "## 录制对仿真速度的影响（同一段 vx 0.2 行走，单进程墙钟）", "",
         md_table(["情况", "仿真 s", "墙钟 s", "实时倍率"],
                  [[k, f"{v['sim_s']:.0f}", f"{v['wall_s']:.2f}", f"x{v['realtime_factor']:.1f}"] for k, v in ov.items()]), "",
         f"每秒数据量：{np.mean([r['disk_mb'] / max(r['rows'] / rc['row_hz'], 1e-9) for r in res]):.3f} MB/s"
         f"（{rc['image_hz']} Hz 帧、JPEG 质量 {rc['jpeg_quality']}、360×640）。"]
    (root / "check_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
