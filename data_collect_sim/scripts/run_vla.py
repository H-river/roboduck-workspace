"""Closed-loop evaluation of a trained VLA: the model (ONNX) in place of the ideal VLA, same executor, same decision rhythm,
same inference delay; side by side with the ideal VLA on the same scenes.

    uv run python scripts/run_vla.py --onnx ../vla_train/runs/v1/vla.onnx --split layout_holdout --templates single_flag \
        --n 20 --root outputs/vla_eval/v1 [--workers 3] [--ideal]   # --ideal: also run the ideal VLA on the same seeds
Seeds: the first n seeds of the split for each template (the same scenes as the held-out data). Report: <root>/report.md
(per-stage success, model vs ideal; skill agreement of the model with the ideal-VLA label on the driving frames).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from duckrt.config import resolve  # noqa: E402
from record_oracle import load_cfg  # noqa: E402

SPLIT_START = {"layout_holdout": 1_000_000, "appearance_holdout": 2_000_000, "train": 0}


def job(j):
    try:
        from duckrt.oracle_episode import run_episode

        pol = None
        if j["onnx"]:
            from duckrt.vla_policy import OnnxVLA

            pol = OnnxVLA(j["onnx"])
        return run_episode(j["cfg"], j["seed"], j["template"], j["root"], j["eid"], policy=pol)
    except Exception as e:  # noqa: BLE001
        import traceback

        return {"episode_id": j["eid"], "ok": False, "fail": f"exception {e}", "stages": [], "path": "", "traceback": traceback.format_exc()}


def summarise(eps):
    k = defaultdict(lambda: [0, 0])
    for e in eps:
        for s in e["stages"]:
            k[s["kind"]][0] += 1
            k[s["kind"]][1] += int(s["ok"])
    return {kk: {"n": v[0], "ok": v[1], "rate": v[1] / max(v[0], 1)} for kk, v in k.items()}, sum(e["ok"] for e in eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--split", default="layout_holdout")
    ap.add_argument("--templates", nargs="*", default=["single_flag"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ideal", action="store_true")
    ap.add_argument("--episode-timeout", type=float, default=900.0, help="seconds to wait for the next result")
    a = ap.parse_args()
    cfg = load_cfg()
    root = resolve(a.root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.templates:
        for i in range(a.n):
            seed = SPLIT_START[a.split] + i
            jobs.append({"cfg": cfg, "seed": seed, "template": t, "root": str(root / "model"), "eid": f"model_{t}_s{seed}", "onnx": str(Path(a.onnx).resolve())})
            if a.ideal:
                jobs.append({"cfg": cfg, "seed": seed, "template": t, "root": str(root / "ideal"), "eid": f"ideal_{t}_s{seed}", "onnx": None})
    t0 = time.time()
    import multiprocessing as mp

    # a worker killed from outside (e.g. the OOM killer) loses its task and Pool then waits forever: wait for each
    # result with a timeout and report the episodes that never came back instead of hanging
    res = []
    with mp.get_context("spawn").Pool(processes=a.workers, maxtasksperchild=2) as pool:
        it = pool.imap_unordered(job, jobs)
        for _ in jobs:
            try:
                res.append(it.next(timeout=a.episode_timeout))
            except mp.TimeoutError:
                print(f"no result for {a.episode_timeout:.0f} s: giving up on the remaining {len(jobs) - len(res)} episodes", flush=True)
                break
        pool.terminate()
    lost = sorted({j["eid"] for j in jobs} - {r["episode_id"] for r in res})
    for r in res:
        if r.get("traceback"):
            print(r["traceback"])
    import pyarrow.parquet as pq

    lines = [f"# Closed-loop VLA evaluation ({a.split}, {', '.join(a.templates)}, {a.n} scenes each)", "",
             f"- model: `{a.onnx}`; wall {time.time() - t0:.0f} s" + (f"; NO RESULT (worker lost): {lost}" if lost else ""), ""]
    out = {}
    for t in a.templates:
        for who in ("model", "ideal") if a.ideal else ("model",):
            eps = [r for r in res if r["episode_id"].startswith(f"{who}_{t}_")]
            st, n_ok = summarise(eps)
            out[f"{who}:{t}"] = {"stages": st, "episodes_ok": n_ok, "n": len(eps),
                                 "fails": dict(Counter(r.get("fail") for r in eps if not r["ok"]))}
            lines.append(f"- **{who}**, {t}: episodes ok {n_ok}/{len(eps)}; " + "; ".join(f"{k} {v['ok']}/{v['n']}" for k, v in st.items())
                         + f"; failures {out[f'{who}:{t}']['fails']}")
    agree = Counter()
    for r in res:
        p = Path(r.get("path") or "") / "policy.parquet"
        if p.exists():
            for row in pq.read_table(p).to_pylist():
                agree["n"] += 1
                agree["same_skill"] += row["ideal_skill"] == row["policy_skill"]
    if agree["n"]:
        lines += ["", f"Skill agreement with the ideal VLA on the driving frames: {agree['same_skill'] / agree['n']:.1%} ({agree['n']} decisions)"]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    (root / "report.json").write_text(json.dumps({"summary": out, "episodes": res}, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
