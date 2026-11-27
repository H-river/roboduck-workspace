"""Preview oracle episodes: top view, labelled model frames, signals, video.

    uv run python scripts/preview_episode.py <episode dir or dataset root> [--video] [--frames 24]

Writes <episode>/preview/: top.png (arena, modules, occupancy, planned stage paths, true trajectory coloured
by label phase, odometry, lock points, VLA label points), frames.png (model images of the fixed-interval
stream with the label: point, skill, reason, phase; red border = not used for training), signals.png
(stage, label skill, executor phase, commands, disturbance, target size) and with --video video.mp4
(model image with the label + top view, 5 fps).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.config import CONFIG_DIR, load_yaml  # noqa: E402

PHASE_COL = {"follow": "#2a9d8f", "search": "#e9c46a", "ramp": "#8ab17d", "committed": "#e76f51", "head_down": "#9b5de5",
             "wait": "#999999"}
TYPE_COL = {"flag": None, "obstacle": "#555555", "forbidden_zone": "#1d3557", "goal": "#bbbbbb", "ball": "#f4a261", "ramp": "#a68a64"}


def _read(p: Path, name: str):
    f = p / f"{name}.parquet"
    return pq.read_table(f).to_pylist() if f.exists() else []


def top_view(ep: Path, meta: dict, ax, upto_t: float | None = None, small: bool = False) -> None:
    gen = meta["scene_extra"]["generator"]
    W, H = gen["samples"]["arena_size_m"]
    reach = gen["reachability"]
    occ = np.array([[c == "1" for c in row] for row in reach["occupancy_rows"]], float)
    ox, oy = reach["origin"]
    res = reach["resolution_m"]
    ax.imshow(occ, origin="lower", extent=[ox, ox + occ.shape[1] * res, oy, oy + occ.shape[0] * res], cmap="Greys", alpha=0.18,
              vmin=0, vmax=1)
    ax.add_patch(plt.Rectangle((-W / 2, -H / 2), W, H, fill=False, lw=1.5, color="k"))
    for mod in meta["modules"]:
        fp = mod.get("footprint")
        t = mod["type"]
        if t == "flag":
            col = np.asarray(mod["rgba"].get("flag", [1, 0, 0, 1])[:3])
            ax.add_patch(plt.Polygon(np.asarray(fp), color=col, alpha=0.45))
            if not small:
                ax.text(mod["pos"][0], mod["pos"][1], mod["id"].replace("flag_", ""), fontsize=7, ha="center")
        elif t == "ball":
            r = mod["params"]["radius_m"]
            ax.add_patch(plt.Circle(mod["pos"][:2], r, color=TYPE_COL["ball"] if mod["id"] == "ball" else "#6d597a"))
        elif fp is not None:
            ax.add_patch(plt.Polygon(np.asarray(fp), color=TYPE_COL.get(t, "#cccccc"), alpha=0.6))
    for k, path in enumerate(reach["paths"]):
        pa = np.asarray(path)
        ax.plot(pa[:, 0], pa[:, 1], ":", lw=1, color="#457b9d")
    ex = _read(ep, "exec")
    if ex:
        tt = np.array([r["t"] for r in ex])
        sel = tt <= (upto_t if upto_t is not None else 1e9)
        tr = np.array([r["true"] for r in ex])[sel]
        od = np.array([r["odom"] for r in ex])[sel]
        ph = [r["label_phase"] for r in ex]
        ph = [p for p, s in zip(ph, sel) if s]
        for i in range(1, len(tr)):
            ax.plot(tr[i - 1:i + 1, 0], tr[i - 1:i + 1, 1], color=PHASE_COL.get(ph[i], "k"), lw=2)
        if not small:
            ax.plot(od[:, 0], od[:, 1], "--", color="#555555", lw=0.8, label="odometry")
        if len(tr):
            x, y, yaw = tr[-1]
            ax.arrow(x, y, 0.15 * np.cos(yaw), 0.15 * np.sin(yaw), head_width=0.05, color="k")
    lab = [r for r in _read(ep, "decision_labels") if r["variant"] == meta["oracle"]["drive_frame"] and r["point_valid"]]
    if lab and not small:
        pw = np.array([r["point_world"] for r in lab if upto_t is None or r["t"] <= upto_t])
        if len(pw):
            ax.scatter(pw[:, 0], pw[:, 1], s=4, color="#264653", alpha=0.5, label="label points")
    for st in meta["oracle"]["stages"]:
        lk = st.get("lock")
        if lk and lk.get("pose_at_lock") is not None and not small:
            ax.plot(*lk["pose_at_lock"][:2], "x", color="#e76f51")
    ax.set_xlim(-W / 2 - 0.05, W / 2 + 0.05)
    ax.set_ylim(-H / 2 - 0.05, H / 2 + 0.05)
    ax.set_aspect("equal")
    if not small:
        ax.legend(loc="upper right", fontsize=7)


def annotate(img: np.ndarray, lab: dict | None, scale: int) -> np.ndarray:
    im = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    if lab is None:
        return im
    if lab["point_valid"]:
        u, v = lab["point_uv"]
        cv2.circle(im, (int(u * scale), int(v * scale)), 5 * scale // 2, (255, 30, 30), 2)
    txt = f"{lab['skill_name']} | {lab['reason']} | {lab['phase']}"
    cv2.putText(im, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * scale / 2, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, lab["subinstr_text"][:40], (4, im.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * scale / 2, (255, 255, 0), 1, cv2.LINE_AA)
    if not lab["train"]:
        cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (255, 0, 0), 3)
    return im


def preview(ep: Path, n_frames: int, video: bool) -> None:
    meta = json.loads((ep / "meta.json").read_text())
    out = ep / "preview"
    out.mkdir(exist_ok=True)
    pp = Preprocess(load_yaml(CONFIG_DIR / "camera_real.yaml"))
    o = meta.get("oracle", {})
    title = f"{meta['episode_id']}  {'OK' if meta['success'] else 'FAILED ' + str(meta['failure_reason'])}  |  " + \
        "; ".join(f"{s['kind']}: {s['reason']}" for s in o.get("stages", []))
    # top view
    fig, ax = plt.subplots(figsize=(8, 6.5))
    top_view(ep, meta, ax)
    ax.set_title(title + "\n" + meta["scene_extra"].get("task_text", ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "top.png", dpi=130)
    plt.close(fig)
    # frames
    labs = {r["step"]: r for r in _read(ep, "labels")}
    steps = pq.read_table(ep / "steps.parquet").to_pylist()
    img_steps = [i for i, r in enumerate(steps) if r["image_file"]]
    pick = img_steps[:: max(1, len(img_steps) // n_frames)][:n_frames]
    tiles = []
    for i in pick:
        bgr = cv2.imread(str(ep / "frames" / steps[i]["image_file"]))
        m = pp.upright_to_model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t = annotate(m, labs.get(i), 2)
        cv2.putText(t, f"t {steps[i]['t']:.1f}", (t.shape[1] - 60, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    if tiles:
        cols = 6
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
        cv2.imwrite(str(out / "frames.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    # signals
    ex = _read(ep, "exec")
    dl = [r for r in _read(ep, "decision_labels") if r["variant"] == o.get("drive_frame", "nosel")]
    if ex:
        fig, axs = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
        t = np.array([r["t"] for r in ex])
        phases = list(PHASE_COL)
        axs[0].scatter(t, [phases.index(r["label_phase"]) if r["label_phase"] in phases else -1 for r in ex], s=3,
                       c=[PHASE_COL.get(r["label_phase"], "k") for r in ex])
        axs[0].set_yticks(range(len(phases)), phases, fontsize=7)
        axs[0].set_title("executor phase (label phase)", fontsize=8)
        sk = sorted({r["skill_name"] for r in dl})
        axs[1].scatter([r["t"] for r in dl], [sk.index(r["skill_name"]) for r in dl], s=6, c=["k" if r["train"] else "r" for r in dl])
        axs[1].set_yticks(range(len(sk)), sk, fontsize=7)
        axs[1].set_title("ideal-VLA label (decision frames driving the executor; red = not for training)", fontsize=8)
        ce, cs = np.array([r["cmd_exec"] for r in ex]), np.array([r["cmd_sent"] for r in ex])
        axs[2].plot(t, cs[:, 0], label="vx sent")
        axs[2].plot(t, cs[:, 2], label="wz sent")
        axs[2].plot(t, ce[:, 2], ":", label="wz executor")
        dis = np.array([r["disturbed"] for r in ex])
        axs[2].fill_between(t, -1, 1, where=dis, color="orange", alpha=0.15, label="disturbance")
        axs[2].legend(fontsize=7, ncol=4)
        axs[3].plot([r["t"] for r in dl], [r["target_area_px"] for r in dl], ".", ms=3)
        axs[3].set_yscale("symlog")
        axs[3].set_title("target pixels in the model image", fontsize=8)
        axs[3].set_xlabel("t [s]")
        fig.suptitle(title, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "signals.png", dpi=110)
        plt.close(fig)
    if video:
        from duckrt.testing import VideoWriter

        vw = VideoWriter(out / "video.mp4", 5)
        for i in img_steps:
            bgr = cv2.imread(str(ep / "frames" / steps[i]["image_file"]))
            m = annotate(pp.upright_to_model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), labs.get(i), 2)
            fig, ax = plt.subplots(figsize=(4.48, 4.48), dpi=100)
            top_view(ep, meta, ax, upto_t=steps[i]["t"], small=True)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.tight_layout(pad=0.2)
            fig.canvas.draw()
            tv = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            plt.close(fig)
            tv = cv2.resize(tv, (m.shape[1], m.shape[0]))
            vw.add(np.hstack([m, tv]))
        vw.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    p = Path(args.path)
    eps = [p] if (p / "meta.json").exists() else sorted(q.parent for q in p.glob("*/meta.json")) + sorted(q.parent for q in p.glob("failed/*/meta.json"))
    for ep in eps:
        preview(ep, args.frames, args.video)
        print(f"  {ep / 'preview'}")


if __name__ == "__main__":
    main()
