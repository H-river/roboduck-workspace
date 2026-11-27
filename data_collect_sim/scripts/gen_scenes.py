"""Generate procedural scenes and check them (step 5.6).

    uv run python scripts/gen_scenes.py --n 200 --seed 0 --check [--template course] [--out outputs/gen_scenes]

Per scene: generate (duckrt.scene.randomize, timed), and with --check: build the hd1910 world with
its appearance (timed: compile), apply the camera perturbation, stand `stand_s` (no NaN, no
penetration beyond max_penetration_m, no |qvel| beyond max_qvel), render the top view and the
model image at the start. Writes a mosaic (one tile per scene: top view | model image), the
determinism check (same seed twice -> identical layout), resample rates, timings, scenes.json
(every scene's metadata). Parameters: configs/randomize.yaml check.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from duckrt.config import output_dir, set_robot  # noqa: E402
from duckrt.scene.randomize import generate, load_cfg  # noqa: E402
from duckrt.testing import md_table  # noqa: E402


def check_scene(args) -> dict:
    seed, template, tile = args
    set_robot("hd1910")
    import cv2
    import mujoco

    from duckrt.camera import HEAD_CAM, TOP_CAM
    from duckrt.config import load_camera_cfg, load_sim_cfg
    from duckrt.evaluation import hold
    from duckrt.messages import Mode
    from duckrt.runtime import SimRuntime

    cfg = load_cfg()
    ck = cfg["check"]
    t0 = time.perf_counter()
    sc = generate(seed, template)
    t_gen = time.perf_counter() - t0
    t1 = time.perf_counter()
    cam_cfg = load_camera_cfg()
    rt = SimRuntime(load_sim_cfg(), layout=sc.layout, camera_cfg=cam_cfg, appearance=sc.appearance, seed=seed)
    t_build = time.perf_counter() - t1
    rt.camera.set_perturbation(sc.camera_perturbation)
    b = rt.backend
    m, d = b.model, b.data
    t2 = time.perf_counter()
    pen, vmax, nan = 0.0, 0.0, False

    def per(r):
        nonlocal pen, vmax, nan
        if d.ncon:
            pen = max(pen, float(-d.contact.dist[:d.ncon].min()))
        vmax = max(vmax, float(np.abs(d.qvel).max()))
        nan |= b.has_nan()

    hold(rt, ck["stand_s"], Mode.STAND, per_tick=per)
    t_stand = time.perf_counter() - t2
    ok = (not nan) and pen <= ck["max_penetration_m"] and vmax <= ck["max_qvel"]
    # images: top view (aspect of the arena) | model image at the start
    W, H = sc.layout["arena_params"]["size_m"]
    th = tile
    tw = int(round(th * 1.5))
    top = b.render(TOP_CAM, tw * 2, th * 2)
    top = cv2.resize(top, (tw, th), interpolation=cv2.INTER_AREA)
    up = b.render(HEAD_CAM, rt.camera.width, rt.camera.height)
    model = rt.camera.pp.upright_to_model(up)
    model = cv2.resize(model, (th, th), interpolation=cv2.INTER_AREA)
    img = np.concatenate([top, model], axis=1)
    cv2.putText(img, f"{seed} {sc.template}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    if not ok:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 0, 0), 3)
    rt.backend.close()
    return {"seed": seed, "template": sc.template, "split": sc.split, "attempts": sc.attempts, "rejections": sc.samples["rejections"],
            "n_modules": len(sc.layout["modules"]), "t_generate_s": t_gen, "t_build_s": t_build, "t_stand_s": t_stand,
            "max_penetration_m": pen, "max_qvel": vmax, "nan": nan, "ok": bool(ok), "tile": img, "meta": sc.meta()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    set_robot("hd1910")
    cfg = load_cfg()
    ck = cfg["check"]
    out = Path(args.out) if args.out else output_dir("gen_scenes")
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.n))
    # determinism: generate every seed twice in this process
    t0 = time.perf_counter()
    first = [json.dumps(generate(s, args.template).meta(), sort_keys=True) for s in seeds]
    t_gen_all = time.perf_counter() - t0
    second = [json.dumps(generate(s, args.template).meta(), sort_keys=True) for s in seeds]
    same = sum(a == b for a, b in zip(first, second))
    rep = {"n": args.n, "seed0": args.seed, "template": args.template, "deterministic": f"{same}/{args.n}",
           "generate_wall_s": t_gen_all}
    metas = [json.loads(x) for x in first]
    if args.check:
        import cv2

        workers = args.workers or ck["workers"]
        ctx = mp.get_context("spawn")
        t1 = time.perf_counter()
        with ctx.Pool(workers) as pool:
            res = pool.map(check_scene, [(s, args.template, ck["tile_px"] // 2) for s in seeds])
        rep["check_wall_s"] = time.perf_counter() - t1
        rep["workers"] = workers
        rows = [{k: v for k, v in r.items() if k not in ("tile", "meta")} for r in res]
        rep["scenes"] = rows
        rep["all_ok"] = all(r["ok"] for r in rows)
        # mosaic
        tiles = [r["tile"] for r in res]
        per_row = ck["tiles_per_row"]
        th, tw = tiles[0].shape[:2]
        n_rows = (len(tiles) + per_row - 1) // per_row
        mosaic = np.full((n_rows * th, per_row * tw, 3), 30, np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, per_row)
            mosaic[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        cv2.imwrite(str(out / "mosaic.jpg"), cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "scenes.json").write_text(json.dumps(metas))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    md = write(rep, metas)
    (out / "report.md").write_text(md)
    print(md)
    sys.exit(0 if rep.get("all_ok", True) and same == args.n else 1)


def write(rep, metas) -> str:
    att = np.array([m["attempts"] for m in metas])
    from collections import Counter

    tmpl = Counter(m["template"] for m in metas)
    rej = Counter()
    for m in metas:
        rej.update(m["samples"]["rejections"])
    L = [f"# gen_scenes：{rep['n']} 个场景（seed {rep['seed0']}..{rep['seed0'] + rep['n'] - 1}）", "",
         f"- 同一 seed 两次生成完全相同：**{rep['deterministic']}**",
         f"- 模板分布：{dict(tmpl)}",
         f"- 重采：平均每个场景 {att.mean():.2f} 次尝试（重采率 {(att > 1).mean():.0%} 的场景至少重采一次，最多 {att.max()} 次）；原因 {dict(rej)}",
         f"- 生成耗时：共 {rep['generate_wall_s']:.2f} s（平均 {rep['generate_wall_s'] / rep['n'] * 1000:.0f} ms / 场景，含可达性 A*）"]
    if "scenes" in rep:
        s = rep["scenes"]
        tb = np.array([r["t_build_s"] for r in s])
        ts = np.array([r["t_stand_s"] for r in s])
        tg = np.array([r["t_generate_s"] for r in s])
        bad = [r for r in s if not r["ok"]]
        L += [f"- **检查（编译 + 站立 2 s，无 NaN / 穿透 / 爆炸）：{len(s) - len(bad)}/{len(s)} 通过**"
              + (f"；失败 {[(r['seed'], r['max_penetration_m'], r['max_qvel'], r['nan']) for r in bad]}" if bad else ""),
              f"- 最大穿透 {max(r['max_penetration_m'] for r in s) * 1000:.2f} mm，最大 |qvel| {max(r['max_qvel'] for r in s):.1f}",
              f"- 每个场景（单进程）：生成 {tg.mean() * 1000:.0f} ms，**构建 + 编译 {tb.mean():.2f} s**（p95 {np.percentile(tb, 95):.2f}），"
              f"站立 2 s {ts.mean():.2f} s；{rep['workers']} 进程并行墙钟 {rep['check_wall_s']:.0f} s",
              "", "拼图：`mosaic.jpg`（每格 = 俯视图 | 起点处的 model 图像，红框 = 检查失败）。", "",
              md_table(["模板", "数量", "平均模块数", "平均构建 s"],
                       [[t, n, f"{np.mean([r['n_modules'] for r in s if r['template'] == t]):.1f}",
                         f"{np.mean([r['t_build_s'] for r in s if r['template'] == t]):.2f}"] for t, n in tmpl.items()])]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
