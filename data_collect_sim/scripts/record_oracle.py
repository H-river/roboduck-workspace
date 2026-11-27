"""Oracle episodes, small runs + the per-stage gate report (duckrt/oracle_episode.py does one episode).

    uv run python scripts/record_oracle.py [--templates single_flag flag_then_kick] [--seeds 30] [--seed-offset 0]
        [--root DIR] [--workers 3] [--kick-detect privileged_noisy|lock_odometry] [--set a.b=value ...] [--report-only]

Writes episodes under <root> (failed ones under <root>/failed/), <root>/report.md and report.json: success per stage kind
against configs/oracle.yaml gates.thresholds, failure reasons, search (turn) durations and oscillation, kick details,
label statistics. Batch collection: scripts/collect.py.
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

import numpy as np  # noqa: E402

from duckrt.config import CONFIG_DIR, load_yaml, resolve  # noqa: E402


def deep_set(d: dict, dotted: str, value) -> None:
    *path, last = dotted.split(".")
    for k in path:
        d = d[k]
    d[last] = value


def load_cfg(overrides=(), kick_detect=None) -> dict:
    import yaml

    cfg = load_yaml(CONFIG_DIR / "oracle.yaml")
    if kick_detect:
        cfg["executor"]["kick"]["detect"] = kick_detect
    for kv in overrides:
        k, v = kv.split("=", 1)
        deep_set(cfg, k, yaml.safe_load(v))
    return cfg


def run_job(job: dict) -> dict:
    """One episode in a worker; never raises (a broken episode must not stop the batch)."""
    try:
        from duckrt.oracle_episode import run_episode

        return run_episode(job["cfg"], job["seed"], job.get("template"), job["root"], job.get("episode_id"))
    except Exception as e:  # noqa: BLE001
        import traceback

        return {"episode_id": job.get("episode_id") or f"s{job['seed']:07d}_{job.get('template')}", "seed": job["seed"],
                "template": job.get("template"), "ok": False, "fail": f"exception: {type(e).__name__}: {e}", "stages": [],
                "events": [], "path": "", "duration_s": 0.0, "n_stages": 0, "kinds": [], "traceback": traceback.format_exc()}


# -- report ---------------------------------------------------------------------------------------------
def turn_stats(ep: Path) -> dict:
    """Search = executor phase 'turn' segments: duration, how each ended, net-turn reversals (1 s mean yaw rate)."""
    import pyarrow.parquet as pq

    p = ep / "exec.parquet"
    if not p.exists():
        return {}
    rows = pq.read_table(p, columns=["t", "exec_phase", "turn_dir", "yaw_rate"]).to_pylist()
    segs, cur = [], None
    for r in rows:
        if r["exec_phase"] == "turn":
            if cur is None:
                cur = {"t0": r["t"], "dirs": [], "yaw": []}
            cur["dirs"].append(r["turn_dir"])
            cur["yaw"].append(r["yaw_rate"])
            cur["t1"] = r["t"]
        elif cur is not None:
            cur["end"] = r["exec_phase"]
            segs.append(cur)
            cur = None
    if cur is not None:
        cur["end"] = "episode_end"
        segs.append(cur)
    out = {"n": len(segs), "durations": [round(s["t1"] - s["t0"] + 0.1, 2) for s in segs], "dir_changes": 0, "net_reversals": 0,
           "found": sum(s["end"] in ("follow", "committed", "ramp") for s in segs)}
    for s in segs:
        d = [x for x in s["dirs"] if x]
        out["dir_changes"] += int(np.sum(np.diff(d) != 0)) if len(d) > 1 else 0
        y = np.array(s["yaw"])
        if len(y) >= 10:
            net = np.convolve(y, np.ones(10) / 10, mode="valid")
            net = net[np.abs(net) > 0.05]
            out["net_reversals"] += int(np.sum(np.diff(np.sign(net)) != 0)) if len(net) > 1 else 0
    return out


def label_stats(ep: Path) -> dict:
    import pyarrow.parquet as pq

    p = ep / "labels.parquet"
    if not p.exists():
        return {}
    t = pq.read_table(p, columns=["stream", "skill_name", "phase", "point_valid", "train_mask", "stage_ok", "reason"]).to_pylist()
    tr = [r for r in t if r["train_mask"] and r["stage_ok"]]
    return {"n": len(t), "by_stream": dict(Counter(r["stream"] for r in t)), "phase": dict(Counter(r["phase"] for r in t)),
            "train": len(tr), "train_skill": dict(Counter(r["skill_name"] for r in tr)),
            "train_point_valid": sum(r["point_valid"] for r in tr), "reason": dict(Counter(r["reason"] for r in tr))}


def write_report(root: Path, eps: list[dict], cfg: dict, title: str, wall_s: float) -> dict:
    thr = cfg["gates"]["thresholds"]
    kinds = defaultdict(lambda: {"n": 0, "ok": 0, "reasons": Counter(), "t": []})
    for e in eps:
        for r in e["stages"]:
            k = kinds[r["kind"]]
            k["n"] += 1
            k["ok"] += int(r["ok"])
            k["reasons"][r["reason"]] += 1
            if r["ok"]:
                k["t"].append(r["t"])
    ts = {e["episode_id"]: turn_stats(Path(e["path"])) if e.get("path") else {} for e in eps}
    ls = {e["episode_id"]: label_stats(Path(e["path"])) if e.get("path") else {} for e in eps}
    gate = {}
    L = [f"# {title}", "", f"- {len(eps)} episodes, {sum(e['ok'] for e in eps)} fully ok; wall {wall_s:.0f} s; sim {sum(e['duration_s'] for e in eps):.0f} s",
         f"- kick detection: {cfg['executor']['kick']['detect']}; drive frame: {cfg['collect']['drive_frame']}; "
         f"disturbance {'on' if cfg['disturbance']['enabled'] else 'off'}; contract v{load_yaml(CONFIG_DIR / 'vla_io.yaml')['version']}", "",
         "## Per stage (truth; configs/oracle.yaml gates)", "", "| stage | attempted | ok | rate | gate | pass | median time s | failures |",
         "|---|---|---|---|---|---|---|---|"]
    for kind, k in sorted(kinds.items()):
        rate = k["ok"] / max(k["n"], 1)
        g = thr.get(kind)
        gate[kind] = {"n": k["n"], "ok": k["ok"], "rate": rate, "gate": g, "pass": None if g is None else rate >= g}
        L.append(f"| {kind} | {k['n']} | {k['ok']} | {rate:.0%} | {'-' if g is None else f'{g:.0%}'} | "
                 f"{'-' if g is None else ('✔' if rate >= g else '✘')} | {np.median(k['t']) if k['t'] else float('nan'):.1f} | "
                 f"{', '.join(f'{r} {n}' for r, n in k['reasons'].items() if r != 'ok') or '-'} |")
    kicks = [r for e in eps for r in e["stages"] if r["kind"] == "kick"]
    if kicks:
        goals = sum(bool(r["info"].get("goal")) for r in kicks if r.get("info"))
        L += ["", f"Goals (report only): {goals} / {len(kicks)} kick stages; ball peak speed / direction error of the kicked ones: "
              + ", ".join(f"{r['info']['peak_speed']:.2f} m/s {r['info']['dir_err_deg']:.0f}°" for r in kicks if r.get("info", {}).get("peak_speed") is not None)]
    d = [x for v in ts.values() for x in v.get("durations", [])]
    if d:
        L += ["", f"Search (executor 'turn' segments): {len(d)} segments, found the target in {sum(v.get('found', 0) for v in ts.values())}; "
              f"duration median {np.median(d):.1f} s, p90 {np.percentile(d, 90):.1f} s, max {max(d):.1f} s; direction changes within a "
              f"segment {sum(v.get('dir_changes', 0) for v in ts.values())}; net-turn reversals (1 s mean yaw rate) "
              f"{sum(v.get('net_reversals', 0) for v in ts.values())}"]
    L += ["", "## Episodes", "", "| episode | ok | stages | events |", "|---|---|---|---|"]
    for e in eps:
        st = "; ".join(f"{r['kind']} {r['reason']} {r['t']:.1f}s" for r in e["stages"])
        ev = Counter(x["event"] for x in e.get("events", []))
        L.append(f"| {e['episode_id']} | {'✔' if e['ok'] else '✘ ' + str(e['fail'])} | {st} | {', '.join(f'{k} {n}' for k, n in ev.items()) or '-'} |")
    tot = Counter()
    for v in ls.values():
        tot["n"] += v.get("n", 0)
        tot["train"] += v.get("train", 0)
        tot["pv"] += v.get("train_point_valid", 0)
        for k2, n in v.get("train_skill", {}).items():
            tot["skill:" + k2] += n
    L += ["", "## Labels", "", f"- labelled frames {tot['n']}, train (phase vla and stage ok) {tot['train']}, of which point_valid {tot['pv']}",
          "- train frames by skill: " + ", ".join(f"{k[6:]} {n}" for k, n in tot.items() if k.startswith("skill:"))]
    (root / "report.md").write_text("\n".join(L) + "\n")
    (root / "report.json").write_text(json.dumps({"episodes": eps, "turns": ts, "labels": ls, "gates": gate}, indent=1, default=str))
    return gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", nargs="*")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--kick-detect", choices=["privileged_noisy", "lock_odometry"])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--title", default="Oracle collection: gate report")
    args = ap.parse_args()
    cfg = load_cfg(args.set, args.kick_detect)
    cc = cfg["collect"]
    root = resolve(args.root or cc["root"])
    root.mkdir(parents=True, exist_ok=True)
    jobs = [{"cfg": cfg, "template": t, "seed": args.seed_offset + s, "root": str(root)}
            for t in (args.templates or cc["templates"]) for s in range(args.seeds or cc["seeds"])]
    t0 = time.time()
    eps = []
    import multiprocessing as mp

    # multiprocessing.Pool (spawn): ProcessPoolExecutor(max_tasks_per_child=...) hung after replacing workers (CPython 3.13)
    with mp.get_context("spawn").Pool(processes=args.workers or cc["workers"], maxtasksperchild=2) as pool:
        for e in pool.imap_unordered(run_job, jobs):
            print(f"  {e['episode_id']}: {'ok' if e['ok'] else 'FAILED ' + str(e['fail'])}  "
                  + "; ".join(f"{r['kind']} {r['reason']} {r['t']:.1f}s" for r in e["stages"]), flush=True)
            if e.get("traceback"):
                print(e["traceback"], flush=True)
            eps.append(e)
    write_report(root, eps, cfg, args.title, time.time() - t0)
    print(f"report: {root / 'report.md'}")


if __name__ == "__main__":
    main()
