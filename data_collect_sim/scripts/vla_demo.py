"""One-command closed-loop demo of the trained VLA: run it in the simulator on held-out scenes of every template, then render
one video per episode.

    env -u PYTHONPATH uv run python scripts/vla_demo.py [--onnx ../vla_train/runs/release/vla.onnx] \
        [--templates single_flag two_flags flag_then_kick course] [--split layout_holdout] [--n 2] [--seed-offset 0]
        [--out outputs/vla_demo/<run name>] [--workers 4] [--videos-only]

The VLA (ONNX on the CPU, `text_table.npz` next to it) replaces the ideal VLA; executor, walk / stand / kick policies,
decision rhythm and inference delay are those of the closed-loop evaluation (scripts/run_vla.py, duckrt.oracle_episode).
Per episode: <out>/videos/<template>_s<seed>_{OK|FAIL}.mp4, 3 panels per decision (about 5 per second of sim time):
  head camera (model image) | the model's position heat map (softmax over the 16 x 16 patches), its point (red cross) and the
  ideal VLA's point for comparison (green circle) | top view (arena, modules, path so far coloured by executor phase).
  Text: sub-instruction, model skill (p), ideal skill, executor phase, stage. The heat map is recomputed with the same ONNX on
  the recorded decision frame (identical input; the summary reports how many decisions reproduce the logged output).
<out>/README.md: per-episode stage results and the video list. --videos-only re-renders from the recorded episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from duckrt import vla_io  # noqa: E402
from duckrt.config import CONFIG_DIR, load_yaml, resolve  # noqa: E402
from duckrt.preprocess import Preprocess  # noqa: E402

TEMPLATES = ["single_flag", "two_flags", "flag_then_kick", "course"]
S = 2   # model image (224) -> 448 in the video


def _txt(im, s, xy, col=(255, 255, 255), sc=0.5, outline=True):
    if outline:
        cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)


def render(ep: Path, onnx: str, video: Path) -> dict:
    import onnxruntime as ort
    from duckrt.testing import VideoWriter
    from preview_episode import top_view

    meta = json.loads((ep / "meta.json").read_text())
    pp = Preprocess(load_yaml(CONFIG_DIR / "camera_real.yaml"))
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    t = np.load(Path(onnx).with_name("text_table.npz"))
    vocab, emb, mask = [str(v) for v in t["vocab"]], t["emb"].astype(np.float32), t["skill_mask"].astype(bool)
    names = vla_io.skill_names()
    pol = pq.read_table(ep / "policy.parquet").to_pylist()
    labs = {round(r["t"], 4): r for r in pq.read_table(ep / "labels.parquet").to_pylist() if r["stream"] == "latest"}
    stages = meta["oracle"]["stages"]
    vw = VideoWriter(video, 5)
    same = n = 0
    last = None
    for row in pol:
        lab = labs.get(round(row["t"], 4))
        if lab is None or not lab["image_file"]:
            continue
        bgr = cv2.imread(str(ep / "decision_frames" / lab["image_file"]))
        if bgr is None:
            continue
        m = pp.upright_to_model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pl, off, sl = sess.run(None, {"image": m[None].astype(np.uint8), "text": emb[vocab.index(lab["subinstr_text"])][None],
                                      "att": np.asarray(lab["cam_att_meas_rad"], np.float32).reshape(1, 2)})
        d = vla_io.decode_outputs(pl[0], off[0], sl[0], mask)
        n += 1
        same += d["skill_id"] == row["policy_skill"]
        p = np.exp(pl[0] - pl[0].max())
        p = (p / p.sum()).reshape(16, 16)
        cam = cv2.resize(m, (224 * S, 224 * S), interpolation=cv2.INTER_LINEAR)
        hm = cv2.resize((p / p.max() * 255).astype(np.uint8), (224 * S, 224 * S), interpolation=cv2.INTER_CUBIC)
        heat = cv2.addWeighted(cam, 0.55, cv2.cvtColor(cv2.applyColorMap(hm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB), 0.45, 0)
        if row["ideal_uv"]:
            cv2.circle(heat, (int(row["ideal_uv"][0] * S), int(row["ideal_uv"][1] * S)), 9, (40, 255, 40), 2)
        if vla_io.needs_point(d["skill_id"]):
            u, v = d["uv"]
            cv2.drawMarker(heat, (int(u * S), int(v * S)), (255, 0, 0), cv2.MARKER_CROSS, 22, 3)
        fig, ax = plt.subplots(figsize=(4.48, 4.48), dpi=100)
        top_view(ep, meta, ax, upto_t=row["t"], small=True)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout(pad=0.2)
        fig.canvas.draw()
        tv = cv2.resize(np.asarray(fig.canvas.buffer_rgba())[..., :3], (224 * S, 224 * S))
        plt.close(fig)
        band = np.full((70, 224 * S * 3, 3), 25, np.uint8)
        si = int(row["stage"]) if row["stage"] is not None else -1
        sk = stages[si]["kind"] if 0 <= si < len(stages) else "-"
        _txt(band, f"{meta['episode_id']}  t {row['t']:5.1f} s  stage {si + 1}/{len(stages)} ({sk})  executor: {lab['exec_phase']}", (8, 20), outline=False)
        _txt(band, f"instruction: {lab['subinstr_text']}", (8, 42), (255, 255, 120), outline=False)
        _txt(band, f"model: {names[d['skill_id']]} (p {d['p_skill']:.2f}, point p {d['p_point']:.2f})   ideal: {names[row['ideal_skill']]}",
             (8, 63), (255, 170, 170) if d["skill_id"] != row["ideal_skill"] else (170, 255, 170), outline=False)
        _txt(cam, "head camera (model input)", (8, 20))
        _txt(heat, "model heat map  + model  o ideal", (8, 20))
        last = np.vstack([band, np.hstack([cam, heat, tv])])
        vw.add(last)
    if last is not None:   # end card: stage results, held 2 s
        end = last.copy()
        end[70:] = (end[70:] * 0.35).astype(np.uint8)
        _txt(end, f"{'SUCCESS' if meta['success'] else 'FAILED: ' + str(meta['failure_reason'])}", (40, 140), (255, 255, 255), 1.0)
        for i, s in enumerate(stages):
            _txt(end, f"stage {i + 1} {s['kind']}: {'ok' if s['ok'] else 'FAIL'} ({s['reason']})", (40, 190 + 34 * i),
                 (150, 255, 150) if s["ok"] else (255, 150, 150), 0.75)
        for _ in range(10):
            vw.add(end)
    vw.close()
    return {"decisions": n, "reproduced_skill": same}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="../vla_train/runs/release/vla.onnx", help="default: the released model (symlink runs/release)")
    ap.add_argument("--templates", nargs="*", default=TEMPLATES)
    ap.add_argument("--split", default="layout_holdout")
    ap.add_argument("--n", type=int, default=2, help="scenes per template")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--videos-only", action="store_true")
    ap.add_argument("--episode-timeout", type=float, default=900.0, help="seconds to wait for the next episode result")
    a = ap.parse_args()
    from run_vla import SPLIT_START, job
    from record_oracle import load_cfg

    onnx = str(resolve(a.onnx))
    out = resolve(a.out) if a.out else resolve(f"outputs/vla_demo/{Path(onnx).parent.name}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"cfg": None, "seed": SPLIT_START[a.split] + a.seed_offset + i, "template": t, "root": str(out / "episodes"),
             "eid": f"{t}_s{SPLIT_START[a.split] + a.seed_offset + i}", "onnx": onnx} for t in a.templates for i in range(a.n)]
    t0 = time.time()
    if not a.videos_only:
        cfg = load_cfg()
        for j in jobs:
            j["cfg"] = cfg
        import multiprocessing as mp

        res = []
        with mp.get_context("spawn").Pool(processes=a.workers, maxtasksperchild=2) as pool:
            it = pool.imap_unordered(job, jobs)
            for _ in jobs:   # a worker killed from outside (OOM) loses its task: do not wait forever (as run_vla.py)
                try:
                    res.append(it.next(timeout=a.episode_timeout))
                except mp.TimeoutError:
                    print(f"[demo] no result for {a.episode_timeout:.0f} s: giving up on {len(jobs) - len(res)} episodes", flush=True)
                    break
            pool.terminate()
        for r in res:
            if r.get("traceback"):
                print(r["traceback"])
        print(f"[demo] closed loop: {len(res)} episodes in {time.time() - t0:.0f} s", flush=True)
    L = [f"# VLA closed-loop demo ({a.split})", "", f"- model: `{onnx}`", f"- command: `{' '.join(sys.argv)}`", "",
         "| episode | result | stages | video |", "|---|---|---|---|"]
    for j in jobs:
        eps = list((out / "episodes").glob(f"{j['eid']}")) + list((out / "episodes" / "failed").glob(f"{j['eid']}"))
        if not eps or not (eps[0] / "policy.parquet").exists():
            L.append(f"| {j['eid']} | no episode | | |")
            continue
        ep = eps[0]
        meta = json.loads((ep / "meta.json").read_text())
        vid = out / "videos" / f"{j['eid']}_{'OK' if meta['success'] else 'FAIL'}.mp4"
        info = render(ep, onnx, vid)
        st = "; ".join(f"{s['kind']} {'ok' if s['ok'] else 'FAIL'}" for s in meta["oracle"]["stages"])
        L.append(f"| {j['eid']} | {'OK' if meta['success'] else 'FAIL ' + str(meta['failure_reason'])} | {st} | "
                 f"`videos/{vid.name}` ({info['decisions']} decisions, heat map reproduces the logged skill on "
                 f"{info['reproduced_skill']}/{info['decisions']}) |")
        print(L[-1], flush=True)
    (out / "README.md").write_text("\n".join(L) + "\n")
    print(f"[demo] done in {time.time() - t0:.0f} s: {out / 'README.md'}")


if __name__ == "__main__":
    main()
