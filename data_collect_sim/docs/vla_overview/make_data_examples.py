"""Data-example media for the overview page docs/vla_overview/index.html.

For each oracle episode: video of the decision frames (model image with the label: 16x16 patch grid, target patch,
label point, skill, sub-instruction, whether the frame is trained) + top view; stills of chosen frames; one
augmentation strip (raw + 3 training augmentations of the same frame, label point mapped).
Run from data_collect_sim (copy the episode dirs elsewhere first if you do not want anything written next to them):
    env -u PYTHONPATH uv run python docs/vla_overview/make_data_examples.py <out_dir> <episode dirs...>
The page used outputs/datasets/vla_v1_course/train_s0000000_course and outputs/datasets/vla_v1/train_s0000019_flag_then_kick.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from duckrt.augment import Augmenter  # noqa: E402
from duckrt.config import CONFIG_DIR, load_yaml  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402
from duckrt.testing import VideoWriter  # noqa: E402
from preview_episode import top_view  # noqa: E402

S = 2


def _txt(im, s, xy, col=(255, 255, 255), sc=0.5, outline=True):
    if outline:
        (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
        cv2.rectangle(im, (xy[0] - 4, xy[1] - h - 5), (xy[0] + w + 4, xy[1] + b + 2), (20, 20, 20), -1)
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)


def labelled(m, lab, grid=True):
    im = cv2.resize(m, (224 * S, 224 * S), interpolation=cv2.INTER_LINEAR)
    if grid:
        ov = im.copy()
        for k in range(1, 16):
            x = int(k * 14 * S)
            cv2.line(ov, (x, 0), (x, 224 * S), (255, 255, 255), 1)
            cv2.line(ov, (0, x), (224 * S, x), (255, 255, 255), 1)
        im = cv2.addWeighted(im, 0.82, ov, 0.18, 0)
    if lab["point_valid"]:
        pi = int(lab["patch_index"])
        r, c = divmod(pi, 16)
        cv2.rectangle(im, (c * 14 * S, r * 14 * S), ((c + 1) * 14 * S, (r + 1) * 14 * S), (255, 220, 0), 2)
        u, v = lab["target_uv"]
        cv2.circle(im, (int(u * S), int(v * S)), 7, (40, 255, 40), 2)
    if not lab["train_mask"]:
        cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (230, 60, 60), 4)
    return im


def tv_img(ep, meta, t):
    fig, ax = plt.subplots(figsize=(4.48, 4.48), dpi=100)
    top_view(ep, meta, ax, upto_t=t, small=True)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.canvas.draw()
    tv = cv2.resize(np.asarray(fig.canvas.buffer_rgba())[..., :3], (224 * S, 224 * S))
    plt.close(fig)
    return tv


def episode(ep: Path, out: Path, pp: Preprocess):
    meta = json.loads((ep / "meta.json").read_text())
    stages = meta["oracle"]["stages"]
    labs = [r for r in pq.read_table(ep / "labels.parquet").to_pylist() if r["stream"] == "latest" and r["image_file"]]
    vw = VideoWriter(out / f"data_{meta['oracle']['template']}.mp4", 5)
    stills, seen = [], set()
    for lab in labs:
        bgr = cv2.imread(str(ep / "decision_frames" / lab["image_file"]))
        if bgr is None:
            continue
        m = pp.upright_to_model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        im = labelled(m, lab)
        tv = tv_img(ep, meta, lab["t"])
        band = np.full((70, 224 * S * 2, 3), 25, np.uint8)
        si = int(lab["stage"]) if lab["stage"] is not None else -1
        sk = stages[si]["kind"] if 0 <= si < len(stages) else "-"
        _txt(band, f"{meta['episode_id']}  t {lab['t']:5.1f} s  stage {si + 1}/{len(stages)} ({sk})  phase: {lab['phase']}",
             (8, 20), outline=False)
        _txt(band, f"sub-instruction: {lab['subinstr_text']}", (8, 42), (255, 255, 120), outline=False)
        _txt(band, f"label skill: {lab['skill_name']}   point: {'patch ' + str(lab['patch_index']) if lab['point_valid'] else 'none'}"
             f"   {'TRAINED' if lab['train_mask'] else 'not trained (executor-only phase)'}", (8, 63),
             (170, 255, 170) if lab["train_mask"] else (255, 170, 170), outline=False)
        clean = im.copy()
        _txt(im, "head camera (model input 224x224)", (8, 20))
        vw.add(np.vstack([band, np.hstack([im, tv])]))
        key = (lab["subinstr_text"], lab["skill_name"], lab["train_mask"])
        if key not in seen and lab["t"] > 1.0:
            seen.add(key)
            stills.append((lab, clean))
    vw.close()
    return meta, stills


def aug_strip(ep: Path, out: Path, pp: Preprocess, t_pick: float):
    meta = json.loads((ep / "meta.json").read_text())
    cam = meta["camera"]
    K = pp.model_K_from_upright(np.asarray(cam["K_upright_render"], float), int(cam["render_size"][0]))
    labs = [r for r in pq.read_table(ep / "labels.parquet").to_pylist() if r["stream"] == "latest" and r["image_file"]
            and r["train_mask"] and r["point_valid"]]
    lab = min(labs, key=lambda r: abs(r["t"] - t_pick))
    m = pp.upright_to_model(cv2.cvtColor(cv2.imread(str(ep / "decision_frames" / lab["image_file"])), cv2.COLOR_BGR2RGB))
    aug = Augmenter()
    tiles = [labelled(m, lab, grid=False)]
    _txt(tiles[0], "recorded frame", (8, 22), sc=0.6)
    omega = np.asarray(lab["cam_ang_vel"], float) * 4.0   # stronger than this frame's own motion, to make blur visible
    seed, n = 0, 0
    while n < 3 and seed < 200:
        res = aug(m, K, omega, np.random.default_rng(seed))
        seed += 1
        if n < 2 and "motion" not in res.params:
            continue
        l2 = dict(lab)
        l2["target_uv"] = res.map_points(np.asarray(lab["target_uv"], float).reshape(1, 2))[0].tolist()
        im = labelled(res.image, l2, grid=False)
        _txt(im, "+ ".join(res.params.keys()) or "none", (8, 22), sc=0.6)
        tiles.append(im)
        n += 1
    cv2.imwrite(str(out / "augment.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return lab


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pp = Preprocess(load_yaml(CONFIG_DIR / "camera_real.yaml"))
    index = []
    for e in sys.argv[2:]:
        ep = Path(e)
        meta, stills = episode(ep, out, pp)
        tmpl = meta["oracle"]["template"]
        for j, (lab, im) in enumerate(stills[:12]):
            f = f"still_{tmpl}_{j}.jpg"
            cv2.imwrite(str(out / f), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            index.append({"file": f, "episode": meta["episode_id"], "t": round(lab["t"], 1), "sub": lab["subinstr_text"],
                          "skill": lab["skill_name"], "phase": lab["phase"], "train": bool(lab["train_mask"]),
                          "point_valid": bool(lab["point_valid"]), "patch": lab["patch_index"],
                          "uv": [round(x, 1) for x in lab["target_uv"]] if lab["point_valid"] else None})
        index.append({"episode_meta": meta["episode_id"], "template": tmpl, "duration_s": round(meta["duration_s"], 1),
                      "task_text": meta["scene_extra"].get("task_text", ""),
                      "stages": [{"kind": s["kind"], "ok": s["ok"], "reason": s["reason"]} for s in meta["oracle"]["stages"]],
                      "shake": meta["oracle"]["shake_multiplier"], "latency_s": meta["oracle"]["latency_s"]})
        tv = tv_img(ep, meta, 1e9)
        cv2.imwrite(str(out / f"top_{tmpl}.jpg"), cv2.cvtColor(tv, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    lab = aug_strip(Path(sys.argv[2]), out, pp, 8.0)
    index.append({"augment_from": lab["episode_id"], "t": lab["t"]})
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
